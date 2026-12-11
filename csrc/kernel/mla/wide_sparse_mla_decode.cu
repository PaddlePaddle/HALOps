// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Wide Sparse MLA Decode / Speculative Verify kernel (h_q=64, d_qk=704, d_v=640)
// for Blackwell (sm_100f / sm_103).
//
// Consumes 656-byte FP8 KV cache rows (512 e4m3 nope + 4 fp32 scales + 64 bf16 rope)
// together with BF16 (128 bf16) or FP8 (128 e4m3 + 1 fp32 scale = 132 B) low-rank
// rows directly in-kernel without materializing a wide BF16 KV copy.
//
// Architecture highlights:
//   - Zero-handshake 100% `.ws` 3-stage pipeline (B_TOPK=32, 214.5 KB SMEM <= 227 KB)
//   - Full Q_cz (640 dims) resident in TMEM (160 cols via UTCCP); Q_rope in SMEM
//   - Separate sRaw[3] allows TMA Gather4 to run 2 blocks ahead of PV
//   - Zero-spill WG2 FP8->BF16 dequantizer using `cvt.rn.bf16x2.e4m3x2`
//   - L2-concurrent wave-round-robin token swizzle for multi-token verify batches
//   - Exact-multiple split scheduler + zero-dummy-CTA BF16 PDL combine

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/barrier.h>
#include <cutlass/numeric_types.h>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "kernel/mla/mla_intrinsics.cuh"

namespace halops::mla::wide_decode {

using namespace cute;
using bf16 = cutlass::bfloat16_t;
using transac_bar_t = cutlass::arch::ClusterTransactionBarrier;
using cutlass::arch::NamedBarrier;
using cutlass::arch::fence_view_async_shared;

static constexpr int B_H = 64;
static constexpr int D_C = 512;
static constexpr int D_R = 128;
static constexpr int D_ROPE = 64;
static constexpr int D_V = D_C + D_R;      // 640
static constexpr int D_QK = D_V + D_ROPE;  // 704
static constexpr int FP8_ROW_BYTES = 656;

static constexpr int B_TOPK = 32;
static constexpr int NUM_BUFS = 3;
static constexpr int NUM_THREADS = 384;
static constexpr float LOG2_E = 1.4426950408889634f;
static constexpr float MAX_INIT_VAL = -1e30f;

enum NamedBarIds : int {
    NB_WG0_SYNC = 1,
    NB_WG0_W02 = 2,
    NB_WG0_W13 = 3,
};

struct TmemCols {
    static constexpr uint32_t O_C = 0;    // 256 cols: O[:, 0:512]
    static constexpr uint32_t O_Z = 256;  //  64 cols: O[:, 512:640]
    static constexpr uint32_t Q_C = 320;  // 128 cols: Q[:, 0:512]
    static constexpr uint32_t Q_Z = 448;  //  32 cols: Q[:, 512:640]
    static constexpr uint32_t P = 480;    //  32 cols: P (QK_rope + QK_z + QK_c)
};

CUTE_DEVICE __nv_bfloat162 fp8x2_to_bf16x2(uint16_t raw2) {
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
    return *reinterpret_cast<__nv_bfloat162*>(&out);
}

CUTE_DEVICE void st_shared_f4(void* ptr, const float4& val) {
    const uint32_t addr = cute::cast_smem_ptr_to_uint(ptr);
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(addr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
}

template <int NUM_TILES>
using SmemLayoutQTiles = decltype(coalesce(
    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                  Shape<Int<B_H>, Int<NUM_TILES * 64>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));

using SmemLayoutQ_Rope = SmemLayoutQTiles<1>;

template <int NUM_TILES>
using SmemLayoutKTiles = decltype(coalesce(
    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                  Shape<Int<B_TOPK>, Int<NUM_TILES * 64>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));

using SmemLayoutK_RopePad = decltype(coalesce(
    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                  Shape<Int<B_TOPK * 2>, Int<64>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));

template <int NUM_TILES>
using SmemLayoutKTiles_DualGemm = decltype(coalesce(
    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                  Shape<Int<B_TOPK * 2>, Int<NUM_TILES * 64>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));

template <int NUM_TILES>
using SmemLayoutVTiles = decltype(coalesce(
    composition(SmemLayoutKTiles<NUM_TILES>{},
                Layout<Shape<Int<NUM_TILES * 64>, Int<B_TOPK>>,
                       Stride<Int<B_TOPK>, _1>>{}),
    Shape<_1, _1>{}));

using SmemLayoutS = decltype(tile_to_shape(
    UMMA::Layout_K_INTER_Atom<bf16>{}, Shape<Int<B_H>, Int<B_TOPK>>{},
    Step<_1, _2>{}));

using SmemLayoutOBuf = decltype(tile_to_shape(
    UMMA::Layout_K_SW128_Atom<bf16>{}, Shape<Int<B_H>, Int<D_V>>{}));

struct alignas(1024) SharedStorage {
    union {
        struct {
            alignas(1024) bf16 q_cz[B_H * D_V];  // 80 KB
        } q_init;
        struct {
            alignas(1024) bf16 o_buf[B_H * D_V];  // 80 KB
        } o_epi;
        struct {
            struct {
                alignas(1024) bf16 k_c[B_TOPK * D_C];  // 32 KB
                alignas(1024) bf16 k_z[B_TOPK * D_R];  //  8 KB
            } v[NUM_BUFS];                             // 3 x 40 KB = 120 KB
        } kv;
    } u;

    alignas(1024) bf16 k_rope_pad[NUM_BUFS][B_TOPK * 2 * D_ROPE];  // 24 KB
    alignas(1024) uint8_t sRaw[NUM_BUFS][B_TOPK * D_C];            // 48 KB

    alignas(1024) bf16 sQ_rope[B_H * D_ROPE];                  //  8 KB
    alignas(128) float p_exchange_buf[4][32 * (B_TOPK / 2)];   //  8 KB
    alignas(128) bf16 sS[B_H * B_TOPK];                        //  4 KB

    alignas(16) float rowwise_max_buf[128];            // 512 B
    alignas(16) __nv_bfloat16 scales[NUM_BUFS][B_TOPK][4];  // 768 B
    alignas(16) int tma_coord[NUM_BUFS][B_TOPK];       // 384 B
    alignas(16) uint32_t valid_mask[NUM_BUFS];         //  12 B
    uint32_t tmem_start_addr;

    transac_bar_t bar_last_store_done;
    transac_bar_t bar_q_tma;
    transac_bar_t bar_q_utccp;

    transac_bar_t bar_coord_ready[NUM_BUFS];
    transac_bar_t bar_coord_free[NUM_BUFS];
    transac_bar_t bar_scale_ready[NUM_BUFS];
    transac_bar_t bar_scale_free[NUM_BUFS];

    transac_bar_t bar_raw_ready[NUM_BUFS];
    transac_bar_t bar_raw_free[NUM_BUFS];
    transac_bar_t bar_deq_ready[NUM_BUFS];
    transac_bar_t bar_zr_ready[NUM_BUFS];
    transac_bar_t bar_rope_free[NUM_BUFS];

    transac_bar_t bar_qk_done[NUM_BUFS];
    transac_bar_t bar_p_free;
    transac_bar_t bar_so_ready;
    transac_bar_t bar_sv_done[NUM_BUFS];
};

static_assert(sizeof(SharedStorage) <= 227 * 1024,
              "SharedStorage exceeds 227 KB!");

using TiledMMA_QK_CZ = decltype(make_tiled_mma(
    halops::mla::SM100_MMA_F16BF16_WS_TS_NOELECT<
        bf16, bf16, float, B_H, B_TOPK * 2, UMMA::Major::K,
        UMMA::Major::K>{}));
using TiledMMA_QK_Rope = decltype(make_tiled_mma(
    halops::mla::SM100_MMA_F16BF16_WS_SS_NOELECT<
        bf16, bf16, float, B_H, B_TOPK * 2, UMMA::Major::K,
        UMMA::Major::K>{}));
using TiledMMA_PV_C = decltype(make_tiled_mma(
    halops::mla::SM100_MMA_F16BF16_WS_SS_NOELECT<
        bf16, bf16, float, B_H, 256, UMMA::Major::K, UMMA::Major::MN>{}));
using TiledMMA_PV_Z = decltype(make_tiled_mma(
    halops::mla::SM100_MMA_F16BF16_WS_SS_NOELECT<
        bf16, bf16, float, B_H, 128, UMMA::Major::K, UMMA::Major::MN>{}));

struct KernelParams {
    const bf16* q_ptr;
    const bf16* q_rope_ptr;
    const uint8_t* kv_fp8_ptr;
    const bf16* z_buf_ptr;
    const uint8_t* z_fp8_ptr;
    int z_stride_bytes;
    const int* indices_ptr;
    const int* topk_len_ptr;
    const float* sink_ptr;
    bf16* out_ptr;
    bf16* o_accum_ptr;
    float* lse_accum_ptr;
    int T;
    int K;
    int N_pool;
    int blocks_per_tok;
    int num_ctas;
    int total_blocks;
    int swizzle_P;
    float sm_scale;
    CUtensorMap tmap_k_raw;
    CUtensorMap tmap_k_rope;
    CUtensorMap tmap_z;
    CUtensorMap tmap_o;
    CUtensorMap tmap_o_accum;
    CUtensorMap tmap_q_cz;
    CUtensorMap tmap_q_rope;
};

CUTE_DEVICE int cta_g_start(int p, int total_blocks, int num_ctas) {
    return int(((int64_t)total_blocks * p) / num_ctas);
}
CUTE_DEVICE int cta_g_end(int p, int total_blocks, int num_ctas) {
    return int(((int64_t)total_blocks * (p + 1)) / num_ctas);
}
CUTE_DEVICE int cta_of_gblock(int g, int total_blocks, int num_ctas) {
    return int((((int64_t)(g + 1) * num_ctas) - 1) / total_blocks);
}

// Exact bijection on [0, T): maps logical token lt to physical token so all
// num_ctas SMs concurrently execute contiguous physical tokens (keeping draft
// tokens of each request hot in L2).
CUTE_DEVICE int map_logical_to_phys_tok(int lt, int T, int P) {
    if (P <= 0 || T <= P) return lt;
    const int q = T / P;
    const int r = T - q * P;
    const int big_total = r * (q + 1);
    int c, k;
    if (lt < big_total) {
        c = lt / (q + 1);
        k = lt - c * (q + 1);
    } else {
        const int rem = lt - big_total;
        const int off = rem / q;
        c = r + off;
        k = rem - off * q;
    }
    return k * P + c;
}

struct Ring3 {
    int idx = 0;
    bool phase = 0;
    int count = 0;
    CUTE_DEVICE void step() {
        count++;
        idx++;
        if (idx == NUM_BUFS) {
            idx = 0;
            phase ^= 1;
        }
    }
};

CUTE_DEVICE void retrieve_mask_and_reduce_p16(
    uint32_t p_tmem_col_start, uint16_t vmask16, int warp_idx, int lane_idx,
    transac_bar_t& bar_p_free, float p_exchange_buf[4][32 * 16], float p[16]) {
    float p_peer[16];
    if (warp_idx < 2) {
        halops::mla::tmem_ld_32dp32bNx<16>(p_tmem_col_start, p);
        halops::mla::tmem_ld_32dp32bNx<16>(p_tmem_col_start + 16, p_peer);
    } else {
        halops::mla::tmem_ld_32dp32bNx<16>(p_tmem_col_start, p_peer);
        halops::mla::tmem_ld_32dp32bNx<16>(p_tmem_col_start + 16, p);
    }
    cutlass::arch::fence_view_async_tmem_load();
    halops::mla::tcgen05_before_thread_sync();
    bar_p_free.arrive();

    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
        if (!((vmask16 >> i) & 1u)) p[i] = -CUDART_INF_F;
    }

    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        st_shared_f4(&p_exchange_buf[warp_idx ^ 2][i * 128 + lane_idx * 4],
                     *reinterpret_cast<const float4*>(p_peer + i * 4));
    }
    NamedBarrier::arrive_and_wait(64, NB_WG0_W02 + (warp_idx & 1));
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        float2 t[2];
        *reinterpret_cast<float4*>(t) = *reinterpret_cast<const float4*>(
            &p_exchange_buf[warp_idx][i * 128 + lane_idx * 4]);
        float2* cur = reinterpret_cast<float2*>(p + i * 4);
        cur[0] = halops::mla::add_rn_f32x2(cur[0], t[0]);
        cur[1] = halops::mla::add_rn_f32x2(cur[1], t[1]);
    }
}

CUTE_DEVICE void rescale_O_all(float scale_factor) {
    const float2 sf = {scale_factor, scale_factor};
    float2 o[32];
    CUTE_UNROLL
    for (int ch = 0; ch < 5; ++ch) {
        halops::mla::tmem_ld_32dp32bNx<64>(ch * 64, o);
        cutlass::arch::fence_view_async_tmem_load();
        CUTE_UNROLL
        for (int i = 0; i < 32; ++i) {
            o[i] = halops::mla::mul_rn_f32x2(o[i], sf);
        }
        halops::mla::tmem_st_32dp32bNx<64>(ch * 64, o);
        cutlass::arch::fence_view_async_tmem_store();
    }
}

template <bool EVICT_FIRST_KV, bool FP8_Z>
__global__ void __launch_bounds__(NUM_THREADS, 1, 1)
wide_sparse_mla_decode_kernel(__grid_constant__ const KernelParams params) {
    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int local_tid = tid & 127;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = tid & 31;
    const int cta_id = blockIdx.x;

    const int g_start = cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    const int first_ltok = g_start / params.blocks_per_tok;
    const int last_ltok = (g_end - 1) / params.blocks_per_tok;

    extern __shared__ char smem_raw[];
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_raw);

    // Zero the permanent upper 32 rows (4 KB x 3) of k_rope_pad once per CTA.
    if (tid < 256) {
        const uint4 zero4{0, 0, 0, 0};
        CUTE_UNROLL
        for (int s = 0; s < NUM_BUFS; ++s) {
            reinterpret_cast<uint4*>(smem.k_rope_pad[s] + B_TOPK * D_ROPE)[tid] =
                zero4;
        }
    }

    if (warp_idx == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_raw);
            cute::prefetch_tma_descriptor(&params.tmap_k_rope);
            if constexpr (!FP8_Z) {
                cute::prefetch_tma_descriptor(&params.tmap_z);
            }
            cute::prefetch_tma_descriptor(&params.tmap_o);
            cute::prefetch_tma_descriptor(&params.tmap_o_accum);
            cute::prefetch_tma_descriptor(&params.tmap_q_cz);
            cute::prefetch_tma_descriptor(&params.tmap_q_rope);

            smem.bar_last_store_done.init(128);
            smem.bar_q_tma.init(1);
            smem.bar_q_utccp.init(1);
            for (int s = 0; s < NUM_BUFS; ++s) {
                smem.bar_coord_ready[s].init(32);
                smem.bar_coord_free[s].init(1 + 1 + 128);
                smem.bar_scale_ready[s].init(32);
                smem.bar_scale_free[s].init(128);
                smem.bar_raw_ready[s].init(1);
                smem.bar_raw_free[s].init(128);
                smem.bar_deq_ready[s].init(128);
                smem.bar_zr_ready[s].init(FP8_Z ? 32 : 1);
                smem.bar_rope_free[s].init(1);
                smem.bar_qk_done[s].init(1);
                smem.bar_sv_done[s].init(1);
            }
            smem.bar_p_free.init(128);
            smem.bar_so_ready.init(128);
            cutlass::arch::fence_barrier_init();
        }
        cute::TMEM::Allocator1Sm().allocate(512, &smem.tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
    }
    __syncthreads();

    struct TokJob {
        int tok;
        int start_b;
        int end_b;
        int topk_len;
        bool is_no_split;
        int accum_slot;
        bool tok_phase;
        bool is_last_tok;
    };

    auto for_each_tok = [&](auto fn) {
        bool tok_phase = 0;
        CUTE_NO_UNROLL
        for (int ltok = first_ltok; ltok <= last_ltok; ++ltok, tok_phase ^= 1) {
            const int tok_g0 = ltok * params.blocks_per_tok;
            const int start_b = max(0, g_start - tok_g0);
            const int end_b = min(params.blocks_per_tok, g_end - tok_g0);
            const int phys_tok =
                map_logical_to_phys_tok(ltok, params.T, params.swizzle_P);
            const int topk_len =
                params.topk_len_ptr
                    ? min(__ldg(params.topk_len_ptr + phys_tok), params.K)
                    : params.K;
            const int p_first =
                cta_of_gblock(tok_g0, params.total_blocks, params.num_ctas);
            const int p_last = cta_of_gblock(
                tok_g0 + params.blocks_per_tok - 1, params.total_blocks,
                params.num_ctas);
            const bool is_no_split = (p_first == p_last);
            const int accum_slot = 2 * cta_id + (ltok == first_ltok ? 0 : 1);
            TokJob job{phys_tok,    start_b,    end_b,     topk_len,
                       is_no_split, accum_slot, tok_phase, ltok == last_ltok};
            fn(job);
        }
    };

    constexpr int64_t KV_HINT = EVICT_FIRST_KV
                                    ? (int64_t)TMA::CacheHintSm90::EVICT_FIRST
                                    : (int64_t)TMA::CacheHintSm90::EVICT_NORMAL;

    if (wg_idx == 0) {
        // WG0 (Warps 0..3): Softmax + O Rescale + TMA Epilogue (232 regs, 0 spill)
        cutlass::arch::warpgroup_reg_alloc<232>();
        const int l_warp = cutlass::canonical_warp_idx_sync();

        const float scale_log2 = params.sm_scale * LOG2_E;
        const float2 vscale = {scale_log2, scale_log2};
        const float attn_sink =
            (params.sink_ptr == nullptr)
                ? -CUDART_INF_F
                : (__ldg(params.sink_ptr + (local_tid & 63)) * LOG2_E);

        Tensor sO = make_tensor(make_smem_ptr(smem.u.o_epi.o_buf),
                                SmemLayoutOBuf{});
        bf16* sO_c_bases[8];
        bf16* sO_z_bases[8];
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
            sO_c_bases[j] = &sO(local_tid & 63, (local_tid >> 6) * 128 + j * 8);
            sO_z_bases[j] =
                &sO(local_tid & 63, 512 + (local_tid >> 6) * 64 + j * 8);
        }
        bf16* sS_base = smem.sS + lane_idx * 8 + (l_warp & 1) * 32 * 8 +
                        (l_warp >> 1) * 64 * 16;

        Ring3 r;
        int prev_st = 0;
        bool prev_bp = 0;

        for_each_tok([&](const TokJob& job) {
            cute::tma_store_wait<0>();
            smem.bar_last_store_done.arrive();

            float mi = MAX_INIT_VAL;
            float li = 0.0f;
            float real_mi = -CUDART_INF_F;
            const int num_b = job.end_b - job.start_b;

            CUTE_NO_UNROLL
            for (int b = 0; b < num_b; ++b) {
                const int st = r.idx;
                const bool bp = r.phase;

                smem.bar_coord_ready[st].wait(bp);
                const uint32_t vmask32 = smem.valid_mask[st];
                smem.bar_coord_free[st].arrive();
                const uint16_t vmask16 = (l_warp >= 2)
                                             ? uint16_t(vmask32 >> 16)
                                             : uint16_t(vmask32 & 0xffffu);

                smem.bar_qk_done[st].wait(bp);
                halops::mla::tcgen05_after_thread_sync();

                float p[16];
                retrieve_mask_and_reduce_p16(TmemCols::P, vmask16, l_warp,
                                             lane_idx, smem.bar_p_free,
                                             smem.p_exchange_buf, p);

                float max0 = -CUDART_INF_F, max1 = -CUDART_INF_F;
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i) {
                    max0 = fmaxf(max0, p[i]);
                    max1 = fmaxf(max1, p[i + 8]);
                }
                float cur_max = fmaxf(max0, max1) * scale_log2;

                smem.rowwise_max_buf[local_tid] = cur_max;
                NamedBarrier::arrive_and_wait(128, NB_WG0_SYNC);
                cur_max = fmaxf(cur_max, smem.rowwise_max_buf[local_tid ^ 64]);
                real_mi = fmaxf(real_mi, cur_max);

                bool should_scale_o =
                    __any_sync(0xffffffffu, cur_max - mi > 6.0f);
                float new_max = mi, alpha = 1.0f;
                if (should_scale_o) {
                    new_max = fmaxf(cur_max, mi);
                    alpha = exp2f(mi - new_max);
                }
                mi = new_max;

                const float2 neg_m = {-new_max, -new_max};
                float2 sum2 = {0.0f, 0.0f};
                __nv_bfloat162 s_bf16[8];
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i) {
                    float2 d = halops::mla::fma_rn_f32x2(
                        float2{p[i * 2], p[i * 2 + 1]}, vscale, neg_m);
                    d.x = exp2f(d.x);
                    d.y = exp2f(d.y);
                    sum2 = halops::mla::add_rn_f32x2(sum2, d);
                    s_bf16[i] = __float22bfloat162_rn(d);
                }
                li = fmaf(li, alpha, sum2.x + sum2.y);

                if (b > 0) {
                    smem.bar_sv_done[prev_st].wait(prev_bp);
                    halops::mla::tcgen05_after_thread_sync();
                }

                *reinterpret_cast<__int128_t*>(sS_base + 0) =
                    *reinterpret_cast<const __int128_t*>(s_bf16 + 0);
                *reinterpret_cast<__int128_t*>(sS_base + 64 * 8) =
                    *reinterpret_cast<const __int128_t*>(s_bf16 + 4);

                if (b > 0 && should_scale_o) {
                    rescale_O_all(alpha);
                    halops::mla::tcgen05_before_thread_sync();
                }

                fence_view_async_shared();
                smem.bar_so_ready.arrive();

                prev_st = st;
                prev_bp = bp;
                r.step();
            }

            if (real_mi == -CUDART_INF_F) {
                li = 0.0f;
                mi = -CUDART_INF_F;
            }
            smem.rowwise_max_buf[local_tid] = li;
            NamedBarrier::arrive_and_wait(128, NB_WG0_SYNC);
            li += smem.rowwise_max_buf[local_tid ^ 64];

            if (!job.is_no_split && local_tid < B_H) {
                float lse = (li > 0.0f) ? (mi + log2f(li)) : -CUDART_INF_F;
                params.lse_accum_ptr[(int64_t)job.accum_slot * B_H + local_tid] =
                    lse;
            }

            smem.bar_sv_done[prev_st].wait(prev_bp);
            halops::mla::tcgen05_after_thread_sync();

            if (job.is_last_tok) {
                halops::pdl_trigger();
            }

            float o_scale = 0.0f;
            if (li > 0.0f) {
                if (job.is_no_split && attn_sink > -CUDART_INF_F) {
                    float ms = fmaxf(mi, attn_sink);
                    float d = li * exp2f(mi - ms) + exp2f(attn_sink - ms);
                    o_scale = exp2f(mi - ms) / d;
                } else {
                    o_scale = __fdividef(1.0f, li);
                }
            }
            const float2 sf = {o_scale, o_scale};
            float2 o[32];
            __nv_bfloat162 ob[32];

            const CUtensorMap* tmap_dst =
                job.is_no_split ? &params.tmap_o : &params.tmap_o_accum;
            const int dst_tok_idx = job.is_no_split ? job.tok : job.accum_slot;

            CUTE_UNROLL
            for (int ch = 0; ch < 5; ++ch) {
                halops::mla::tmem_ld_32dp32bNx<64>(ch * 64, o);
                cutlass::arch::fence_view_async_tmem_load();
                CUTE_UNROLL
                for (int j = 0; j < 32; ++j) {
                    o[j] = halops::mla::mul_rn_f32x2(o[j], sf);
                    ob[j] = __float22bfloat162_rn(o[j]);
                }
                if (ch < 4) {
                    const int col_base = (ch >= 2 ? 256 : 0) + (ch & 1) * 64;
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        *reinterpret_cast<__int128_t*>(
                            sO_c_bases[j] + col_base * B_H) =
                            *reinterpret_cast<const __int128_t*>(&ob[j * 4]);
                    }
                } else {
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        *reinterpret_cast<__int128_t*>(sO_z_bases[j]) =
                            *reinterpret_cast<const __int128_t*>(&ob[j * 4]);
                    }
                }
                fence_view_async_shared();
                NamedBarrier::arrive_and_wait(128, NB_WG0_SYNC);
                if (l_warp < 2 && cute::elect_one_sync()) {
                    const int tile_col =
                        (ch < 4) ? ((ch >= 2 ? 256 : 0) + (ch & 1) * 64 +
                                    l_warp * 128)
                                 : (512 + l_warp * 64);
                    cute::SM90_TMA_STORE_3D::copy(
                        tmap_dst, smem.u.o_epi.o_buf + tile_col * B_H, tile_col,
                        0, dst_tok_idx);
                }
            }
            cute::tma_store_arrive();
        });

        if (l_warp == 0) {
            cute::TMEM::Allocator1Sm().free(smem.tmem_start_addr, 512);
        }

    } else if (wg_idx == 1) {
        // WG1 (Warps 4..7): UMMA + 3-Stage TMA + Indices/Scales
        cutlass::arch::warpgroup_reg_dealloc<80>();
        const int w = cutlass::canonical_warp_idx_sync();

        if (w == 4 && cute::elect_one_sync()) {
            TiledMMA_QK_CZ mma_qk_cz;
            TiledMMA_QK_Rope mma_qk_rope;
            TiledMMA_PV_C mma_pv_c;
            TiledMMA_PV_Z mma_pv_z;

            Tensor tP = partition_fragment_C(mma_qk_cz,
                                             Shape<Int<B_H>, Int<B_TOPK * 2>>{});
            Tensor tO_c =
                partition_fragment_C(mma_pv_c, Shape<Int<B_H>, Int<D_C>>{});
            Tensor tO_z =
                partition_fragment_C(mma_pv_z, Shape<Int<B_H>, Int<D_R>>{});
            tP.data().get() = TmemCols::P;
            tO_c.data().get() = TmemCols::O_C;
            tO_z.data().get() = TmemCols::O_Z;

            Tensor tQ_c = mma_qk_cz.get_slice(_0{}).make_fragment_A(
                partition_shape_A(mma_qk_cz, Shape<Int<B_H>, Int<D_C / 2>>{}));
            Tensor tQ_z = mma_qk_cz.get_slice(_0{}).make_fragment_A(
                partition_shape_A(mma_qk_cz, Shape<Int<B_H>, Int<D_R / 2>>{}));
            tQ_c.data().get() = TmemCols::Q_C;
            tQ_z.data().get() = TmemCols::Q_Z;

            Tensor sQ_rope =
                make_tensor(make_smem_ptr(smem.sQ_rope), SmemLayoutQ_Rope{});
            Tensor sS_t = make_tensor(make_smem_ptr(smem.sS), SmemLayoutS{});

            UMMA::SmemDescriptor sQ_cz_desc =
                UMMA::make_umma_desc<UMMA::Major::K>(make_tensor(
                    make_smem_ptr(smem.u.q_init.q_cz),
                    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                                  Shape<Int<B_H * 2>, Int<64>>{})));

            Ring3 r_qk, r_pv;
            int so_step = 0;

            auto issue_qk = [&]() {
                const int st = r_qk.idx;
                const bool bp = r_qk.phase;
                if (r_qk.count >= 1) {
                    smem.bar_p_free.wait((r_qk.count - 1) & 1);
                }
                smem.bar_zr_ready[st].wait(bp);
                halops::mla::tcgen05_after_thread_sync();
                Tensor sK_rp = make_tensor(make_smem_ptr(smem.k_rope_pad[st]),
                                           SmemLayoutK_RopePad{});
                Tensor sK_z = make_tensor(make_smem_ptr(smem.u.kv.v[st].k_z),
                                          SmemLayoutKTiles_DualGemm<1>{});
                halops::mla::umma_ss(mma_qk_rope, sQ_rope, sK_rp, tP, true);
                halops::mla::umma_arrive_noelect(smem.bar_rope_free[st]);
                halops::mla::umma_ts(mma_qk_cz, tQ_z, sK_z, tP, false);

                smem.bar_deq_ready[st].wait(bp);
                halops::mla::tcgen05_after_thread_sync();
                Tensor sK_c = make_tensor(make_smem_ptr(smem.u.kv.v[st].k_c),
                                          SmemLayoutKTiles_DualGemm<4>{});
                halops::mla::umma_ts(mma_qk_cz, tQ_c, sK_c, tP, false);
                halops::mla::umma_arrive_noelect(smem.bar_qk_done[st]);
                r_qk.step();
            };

            for_each_tok([&](const TokJob& job) {
                smem.bar_last_store_done.wait(job.tok_phase);

                smem.bar_q_tma.arrive_and_expect_tx(B_H * D_QK * sizeof(bf16));
                CUTE_UNROLL
                for (int t = 0; t < 10; ++t) {
                    cute::SM90_TMA_LOAD_3D::copy(
                        &params.tmap_q_cz,
                        reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
                        (uint64_t)TMA::CacheHintSm90::EVICT_FIRST,
                        smem.u.q_init.q_cz + t * B_H * 64, t * 64, 0, job.tok);
                }
                cute::SM90_TMA_LOAD_3D::copy(
                    &params.tmap_q_rope,
                    reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
                    (uint64_t)TMA::CacheHintSm90::EVICT_FIRST, smem.sQ_rope, 0,
                    0, job.tok);

                smem.bar_q_tma.wait(job.tok_phase);
                halops::mla::tcgen05_after_thread_sync();

                CUTE_UNROLL
                for (int tile_idx = 0; tile_idx < 5; ++tile_idx) {
                    CUTE_UNROLL
                    for (int sub = 0; sub < 4; ++sub) {
                        SM100_UTCCP_128dp256bit_1cta::copy(
                            sQ_cz_desc +
                                (tile_idx * (B_H * 128) + sub * 16) * 2 / 16,
                            TmemCols::Q_C + tile_idx * 32 + sub * 8);
                    }
                }
                halops::mla::umma_arrive_noelect(smem.bar_q_utccp);
                smem.bar_q_utccp.wait(job.tok_phase);
                halops::mla::tcgen05_after_thread_sync();

                const int num_b = job.end_b - job.start_b;
                issue_qk();

                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    if (b + 1 < num_b) {
                        issue_qk();
                    }

                    smem.bar_so_ready.wait(so_step & 1);
                    halops::mla::tcgen05_after_thread_sync();
                    so_step++;

                    const int st = r_pv.idx;
                    Tensor sV_c = make_tensor(
                        make_smem_ptr(smem.u.kv.v[st].k_c), SmemLayoutVTiles<8>{});
                    Tensor sV_z = make_tensor(
                        make_smem_ptr(smem.u.kv.v[st].k_z), SmemLayoutVTiles<2>{});
                    halops::mla::umma_ss(mma_pv_c, sS_t, sV_c, tO_c, b == 0);
                    halops::mla::umma_ss(mma_pv_z, sS_t, sV_z, tO_z, b == 0);
                    halops::mla::umma_arrive_noelect(smem.bar_sv_done[st]);
                    r_pv.step();
                }
            });

        } else if (w == 5 && cute::elect_one_sync()) {
            // Dedicated TMA Warp 5: FP8 k_raw rows into sRaw[st]
            Ring3 r;
            for_each_tok([&](const TokJob& job) {
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx;
                    const bool bp = r.phase;
                    smem.bar_coord_ready[st].wait(bp);
                    if (r.count >= NUM_BUFS) {
                        smem.bar_raw_free[st].wait(bp ^ 1);
                    }
                    uint8_t* raw_dst = smem.sRaw[st];
                    int4 cur_r4 =
                        *reinterpret_cast<const int4*>(&smem.tma_coord[st][0]);
                    int4 nxt_r4;
                    CUTE_UNROLL
                    for (int row = 0; row < B_TOPK; row += 4) {
                        if (row + 4 < B_TOPK) {
                            nxt_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][row + 4]);
                        }
                        halops::mla::tma_gather4(&params.tmap_k_raw,
                                                 smem.bar_raw_ready[st],
                                                 raw_dst + row * D_C, 0, cur_r4,
                                                 KV_HINT);
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_raw_ready[st].arrive_and_expect_tx(B_TOPK * D_C);
                    smem.bar_coord_free[st].arrive();
                    r.step();
                }
            });

        } else if (w == 6) {
            if constexpr (!FP8_Z) {
                if (cute::elect_one_sync()) {
                    // TMA Warp 6 (BF16 lowrank): k_z (8 KB) + k_rope (4 KB)
                    Ring3 r;
                    for_each_tok([&](const TokJob& job) {
                        smem.bar_q_utccp.wait(job.tok_phase);
                        const int num_b = job.end_b - job.start_b;
                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int st = r.idx;
                            const bool bp = r.phase;
                            smem.bar_coord_ready[st].wait(bp);
                            if (r.count >= NUM_BUFS) {
                                smem.bar_sv_done[st].wait(bp ^ 1);
                                smem.bar_rope_free[st].wait(bp ^ 1);
                            }
                            bf16* kz_dst = smem.u.kv.v[st].k_z;
                            bf16* kr_dst = smem.k_rope_pad[st];
                            int4 cur_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][0]);
                            int4 nxt_r4;
                            CUTE_UNROLL
                            for (int row = 0; row < B_TOPK; row += 4) {
                                if (row + 4 < B_TOPK) {
                                    nxt_r4 = *reinterpret_cast<const int4*>(
                                        &smem.tma_coord[st][row + 4]);
                                }
                                halops::mla::tma_gather4(
                                    &params.tmap_z, smem.bar_zr_ready[st],
                                    kz_dst + 0 * B_TOPK * 64 + row * 64, 0,
                                    cur_r4, KV_HINT);
                                halops::mla::tma_gather4(
                                    &params.tmap_z, smem.bar_zr_ready[st],
                                    kz_dst + 1 * B_TOPK * 64 + row * 64, 64,
                                    cur_r4, KV_HINT);
                                halops::mla::tma_gather4(
                                    &params.tmap_k_rope, smem.bar_zr_ready[st],
                                    kr_dst + row * 64, 0, cur_r4, KV_HINT);
                                cur_r4 = nxt_r4;
                            }
                            smem.bar_zr_ready[st].arrive_and_expect_tx(
                                B_TOPK * (D_R + D_ROPE) * sizeof(bf16));
                            smem.bar_coord_free[st].arrive();
                            r.step();
                        }
                    });
                }
            } else {
                // Warp 6 (FP8 lowrank): Lane 0 TMA Gather4 k_rope (4 KB) +
                // all 32 lanes coalesced FP8 z -> SW128 SMEM.
                const int tile = lane_idx >> 4;
                const int idx_in_tile = (lane_idx >> 1) & 7;
                const int sub8 = (lane_idx & 1) * 8;
                const uint32_t lane_tile_off = tile * (B_TOPK * 128) + sub8;
                const uint8_t* z_base = params.z_fp8_ptr;
                const int64_t z_stride = params.z_stride_bytes;

                Ring3 r;
                for_each_tok([&](const TokJob& job) {
                    smem.bar_q_utccp.wait(job.tok_phase);
                    const int num_b = job.end_b - job.start_b;
                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int st = r.idx;
                        const bool bp = r.phase;
                        smem.bar_coord_ready[st].wait(bp);
                        const int my_c = smem.tma_coord[st][lane_idx];
                        const float my_sc =
                            (my_c >= 0)
                                ? __ldg(reinterpret_cast<const float*>(
                                      z_base + (int64_t)my_c * z_stride + D_R))
                                : 0.0f;
                        const __nv_bfloat16 my_sc_bf =
                            __float2bfloat16_rn(my_sc);
                        const uint16_t my_sc_u16 =
                            *reinterpret_cast<const uint16_t*>(&my_sc_bf);

                        if (r.count >= NUM_BUFS) {
                            smem.bar_sv_done[st].wait(bp ^ 1);
                            smem.bar_rope_free[st].wait(bp ^ 1);
                        }
                        if (cute::elect_one_sync()) {
                            bf16* kr_dst = smem.k_rope_pad[st];
                            int4 cur_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][0]);
                            int4 nxt_r4;
                            CUTE_UNROLL
                            for (int row = 0; row < B_TOPK; row += 4) {
                                if (row + 4 < B_TOPK) {
                                    nxt_r4 = *reinterpret_cast<const int4*>(
                                        &smem.tma_coord[st][row + 4]);
                                }
                                halops::mla::tma_gather4(
                                    &params.tmap_k_rope, smem.bar_zr_ready[st],
                                    kr_dst + row * 64, 0, cur_r4, KV_HINT);
                                cur_r4 = nxt_r4;
                            }
                        }
                        __syncwarp();
                        if (cute::elect_one_sync()) {
                            smem.bar_coord_free[st].arrive();
                        }

                        const uint32_t kz_base =
                            cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_z) +
                            lane_tile_off;
                        CUTE_UNROLL
                        for (int r0 = 0; r0 < B_TOPK; r0 += 4) {
                            int c0 = __shfl_sync(0xffffffffu, my_c, r0 + 0);
                            int c1 = __shfl_sync(0xffffffffu, my_c, r0 + 1);
                            int c2 = __shfl_sync(0xffffffffu, my_c, r0 + 2);
                            int c3 = __shfl_sync(0xffffffffu, my_c, r0 + 3);
                            uint32_t raw0 =
                                (c0 >= 0)
                                    ? __ldg(reinterpret_cast<const uint32_t*>(
                                                z_base + (int64_t)c0 * z_stride) +
                                            lane_idx)
                                    : 0u;
                            uint32_t raw1 =
                                (c1 >= 0)
                                    ? __ldg(reinterpret_cast<const uint32_t*>(
                                                z_base + (int64_t)c1 * z_stride) +
                                            lane_idx)
                                    : 0u;
                            uint32_t raw2 =
                                (c2 >= 0)
                                    ? __ldg(reinterpret_cast<const uint32_t*>(
                                                z_base + (int64_t)c2 * z_stride) +
                                            lane_idx)
                                    : 0u;
                            uint32_t raw3 =
                                (c3 >= 0)
                                    ? __ldg(reinterpret_cast<const uint32_t*>(
                                                z_base + (int64_t)c3 * z_stride) +
                                            lane_idx)
                                    : 0u;

                            uint16_t s0 =
                                __shfl_sync(0xffffffffu, my_sc_u16, r0 + 0);
                            uint16_t s1 =
                                __shfl_sync(0xffffffffu, my_sc_u16, r0 + 1);
                            uint16_t s2 =
                                __shfl_sync(0xffffffffu, my_sc_u16, r0 + 2);
                            uint16_t s3 =
                                __shfl_sync(0xffffffffu, my_sc_u16, r0 + 3);

                            auto deq_store = [&](int rr, uint32_t raw4,
                                                 uint16_t sc_u16) {
                                __nv_bfloat16 sc_bf =
                                    *reinterpret_cast<const __nv_bfloat16*>(
                                        &sc_u16);
                                __nv_bfloat162 sc2 = __bfloat162bfloat162(sc_bf);
                                __nv_bfloat162 out2[2];
                                out2[0] = __hmul2(
                                    fp8x2_to_bf16x2(uint16_t(raw4)), sc2);
                                out2[1] = __hmul2(
                                    fp8x2_to_bf16x2(uint16_t(raw4 >> 16)), sc2);
                                uint32_t dst_addr =
                                    kz_base + rr * 128 +
                                    ((idx_in_tile ^ (rr & 7)) * 16);
                                asm volatile(
                                    "st.weak.shared::cta.b64 [%0], %1;\n"
                                    :
                                    : "r"(dst_addr),
                                      "l"(*reinterpret_cast<const uint64_t*>(
                                          out2)));
                            };
                            deq_store(r0 + 0, raw0, s0);
                            deq_store(r0 + 1, raw1, s1);
                            deq_store(r0 + 2, raw2, s2);
                            deq_store(r0 + 3, raw3, s3);
                        }
                        fence_view_async_shared();
                        if (lane_idx == 0) {
                            smem.bar_zr_ready[st].arrive_and_expect_tx(
                                B_TOPK * D_ROPE * sizeof(bf16));
                        } else {
                            smem.bar_zr_ready[st].arrive();
                        }
                        r.step();
                    }
                });
            }

        } else if (w == 7) {
            Ring3 r;
            const uint8_t* kv_base = params.kv_fp8_ptr;
            for_each_tok([&](const TokJob& job) {
                const int* g_idx_row =
                    params.indices_ptr + (int64_t)job.tok * params.K;
                const int num_b = job.end_b - job.start_b;

                auto load_idx1 = [&](int blk) -> int {
                    const int col = blk * B_TOPK + lane_idx;
                    return (col < params.K) ? __ldg(g_idx_row + col) : -1;
                };

                int cur_idx = load_idx1(job.start_b);
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int blk = job.start_b + b;
                    const int st = r.idx;
                    const bool bp = r.phase;

                    int next_idx = (b + 1 < num_b) ? load_idx1(blk + 1) : -1;

                    const int abs_pos = blk * B_TOPK + lane_idx;
                    const bool ok = (abs_pos < job.topk_len) && (cur_idx >= 0) &&
                                    (cur_idx < params.N_pool);
                    const int c0 = ok ? cur_idx : -1;
                    const uint32_t vmask = __ballot_sync(0xffffffffu, ok);

                    if (r.count >= NUM_BUFS) {
                        smem.bar_coord_free[st].wait(bp ^ 1);
                    }
                    smem.tma_coord[st][lane_idx] = c0;
                    if (lane_idx == 0) smem.valid_mask[st] = vmask;
                    smem.bar_coord_ready[st].arrive();

                    float4 s0 =
                        ok ? __ldg(reinterpret_cast<const float4*>(
                                 kv_base + (int64_t)c0 * FP8_ROW_BYTES + D_C))
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    __nv_bfloat162 sc_a = __floats2bfloat162_rn(s0.x, s0.y);
                    __nv_bfloat162 sc_b = __floats2bfloat162_rn(s0.z, s0.w);
                    uint64_t sc_packed =
                        uint64_t(*reinterpret_cast<uint32_t*>(&sc_a)) |
                        (uint64_t(*reinterpret_cast<uint32_t*>(&sc_b)) << 32);

                    if (r.count >= NUM_BUFS) {
                        smem.bar_scale_free[st].wait(bp ^ 1);
                    }
                    *reinterpret_cast<uint64_t*>(&smem.scales[st][lane_idx][0]) =
                        sc_packed;
                    smem.bar_scale_ready[st].arrive();

                    cur_idx = next_idx;
                    r.step();
                }
            });
        }

    } else {
        // WG2 (Warps 8..11): Zero-barrier FP8 -> BF16 dequantizer
        cutlass::arch::warpgroup_reg_dealloc<88>();

        const int l_warp = local_tid >> 5;
        const int w_row_base = l_warp * 8;
        const int t_in_half = lane_idx >> 3;
        const int idx_in_tile = lane_idx & 7;
        const int sc_grp_lo = t_in_half >> 1;
        const int sc_grp_hi = 2 + (t_in_half >> 1);

        Ring3 r;
        for_each_tok([&](const TokJob& job) {
            smem.bar_q_utccp.wait(job.tok_phase);
            const int num_b = job.end_b - job.start_b;
            CUTE_NO_UNROLL
            for (int b = 0; b < num_b; ++b) {
                const int st = r.idx;
                const bool bp = r.phase;

                smem.bar_scale_ready[st].wait(bp);
                __nv_bfloat16 sc_lo[8], sc_hi[8];
                CUTE_UNROLL
                for (int lr = 0; lr < 8; ++lr) {
                    sc_lo[lr] = smem.scales[st][w_row_base + lr][sc_grp_lo];
                    sc_hi[lr] = smem.scales[st][w_row_base + lr][sc_grp_hi];
                }
                smem.bar_scale_free[st].arrive();

                smem.bar_raw_ready[st].wait(bp);

                const uint8_t* raw_base = smem.sRaw[st];
                const uint32_t kc_base =
                    cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_c);
                const uint32_t dst_lo_tile = kc_base + t_in_half * (B_TOPK * 128);
                const uint32_t dst_hi_tile =
                    kc_base + (4 + t_in_half) * (B_TOPK * 128);

                CUTE_UNROLL
                for (int lr = 0; lr < 8; ++lr) {
                    const int r_idx = w_row_base + lr;
                    const uint32_t row_swiz_off =
                        r_idx * 128 + ((idx_in_tile ^ lr) * 16);

                    uint64_t w_lo = *reinterpret_cast<const uint64_t*>(
                        raw_base + r_idx * D_C + lane_idx * 8);
                    uint64_t w_hi = *reinterpret_cast<const uint64_t*>(
                        raw_base + r_idx * D_C + 256 + lane_idx * 8);

                    __nv_bfloat162 sc2_lo = __bfloat162bfloat162(sc_lo[lr]);
                    __nv_bfloat162 out_lo[4];
                    out_lo[0] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_lo)), sc2_lo);
                    out_lo[1] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_lo >> 16)), sc2_lo);
                    out_lo[2] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_lo >> 32)), sc2_lo);
                    out_lo[3] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_lo >> 48)), sc2_lo);

                    __nv_bfloat162 sc2_hi = __bfloat162bfloat162(sc_hi[lr]);
                    __nv_bfloat162 out_hi[4];
                    out_hi[0] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_hi)), sc2_hi);
                    out_hi[1] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_hi >> 16)), sc2_hi);
                    out_hi[2] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_hi >> 32)), sc2_hi);
                    out_hi[3] =
                        __hmul2(fp8x2_to_bf16x2(uint16_t(w_hi >> 48)), sc2_hi);

                    if (lr == 0 && r.count >= NUM_BUFS) {
                        smem.bar_sv_done[st].wait(bp ^ 1);
                    }

                    halops::mla::smem_st_128b(
                        dst_lo_tile + row_swiz_off,
                        *reinterpret_cast<const __int128_t*>(out_lo));
                    halops::mla::smem_st_128b(
                        dst_hi_tile + row_swiz_off,
                        *reinterpret_cast<const __int128_t*>(out_hi));
                }

                fence_view_async_shared();
                smem.bar_raw_free[st].arrive();
                smem.bar_deq_ready[st].arrive();
                r.step();
            }
        });
    }
}

template <int HEADS_PER_BLOCK, bool EXACT_SPLIT>
__global__ void __launch_bounds__(HEADS_PER_BLOCK * 32)
wide_sparse_mla_decode_combine_kernel(
    const bf16* __restrict__ o_accum, const float* __restrict__ lse_accum,
    const float* __restrict__ sink_ptr, bf16* __restrict__ out, int T,
    int blocks_per_tok, int num_ctas, int total_blocks, int swizzle_P) {
    int ltok, p_first, p_last;
    if constexpr (EXACT_SPLIT) {
        ltok = blockIdx.x;
        const int sp = num_ctas / T;
        p_first = ltok * sp;
        p_last = p_first + sp - 1;
    } else {
        p_last = blockIdx.x;
        const int g_start = cta_g_start(p_last, total_blocks, num_ctas);
        const int g_end = cta_g_end(p_last, total_blocks, num_ctas);
        if (g_start >= g_end) return;
        ltok = g_start / blocks_per_tok;
        const int tok_g0 = ltok * blocks_per_tok;
        p_first = cta_of_gblock(tok_g0, total_blocks, num_ctas);
        const int p_last_check = cta_of_gblock(
            tok_g0 + blocks_per_tok - 1, total_blocks, num_ctas);
        if (p_first == p_last_check || p_last != p_last_check) return;
    }

    const int phys_tok = map_logical_to_phys_tok(ltok, T, swizzle_P);
    const int num_splits = p_last - p_first + 1;
    const int warp_idx = threadIdx.x >> 5;
    const int lane_idx = threadIdx.x & 31;
    const int h = blockIdx.y * HEADS_PER_BLOCK + warp_idx;

    halops::pdl_wait();

    __shared__ float smem_w[HEADS_PER_BLOCK][64];
    __shared__ int smem_slot[64];

    if (warp_idx == 0) {
        for (int s = lane_idx; s < num_splits; s += 32) {
            const int q = p_first + s;
            if constexpr (EXACT_SPLIT) {
                smem_slot[s] = 2 * q;
            } else {
                const int q_first_ltok =
                    cta_g_start(q, total_blocks, num_ctas) / blocks_per_tok;
                smem_slot[s] = 2 * q + (ltok == q_first_ltok ? 0 : 1);
            }
        }
    }
    if constexpr (HEADS_PER_BLOCK > 1) {
        __syncthreads();
    } else {
        __syncwarp();
    }

    float max_lse = -CUDART_INF_F;
    float lse_0 = -CUDART_INF_F, lse_1 = -CUDART_INF_F;
    if (lane_idx < num_splits) {
        lse_0 = lse_accum[(int64_t)smem_slot[lane_idx] * B_H + h];
        max_lse = fmaxf(max_lse, lse_0);
    }
    if (lane_idx + 32 < num_splits) {
        lse_1 = lse_accum[(int64_t)smem_slot[lane_idx + 32] * B_H + h];
        max_lse = fmaxf(max_lse, lse_1);
    }
    CUTE_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, off));
    }

    const float m_safe = (max_lse == -CUDART_INF_F) ? 0.0f : max_lse;
    float w0 = (lane_idx < num_splits && lse_0 > -CUDART_INF_F)
                   ? exp2f(lse_0 - m_safe)
                   : 0.0f;
    float w1 = (lane_idx + 32 < num_splits && lse_1 > -CUDART_INF_F)
                   ? exp2f(lse_1 - m_safe)
                   : 0.0f;
    float sum_w = w0 + w1;
    CUTE_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        sum_w += __shfl_xor_sync(0xffffffffu, sum_w, off);
    }

    float norm = 0.0f;
    if (max_lse > -CUDART_INF_F && sum_w > 0.0f) {
        if (sink_ptr != nullptr) {
            float sink_l2 = __ldg(sink_ptr + h) * LOG2_E;
            float m_tot = fmaxf(m_safe, sink_l2);
            float s_scale = exp2f(m_safe - m_tot);
            float denom = sum_w * s_scale + exp2f(sink_l2 - m_tot);
            norm = (denom > 0.0f) ? (s_scale / denom) : 0.0f;
        } else {
            norm = 1.0f / sum_w;
        }
    }
    if (lane_idx < num_splits) smem_w[warp_idx][lane_idx] = w0 * norm;
    if (lane_idx + 32 < num_splits) smem_w[warp_idx][lane_idx + 32] = w1 * norm;
    __syncwarp();

    float4 acc[5] = {{0, 0, 0, 0},
                     {0, 0, 0, 0},
                     {0, 0, 0, 0},
                     {0, 0, 0, 0},
                     {0, 0, 0, 0}};
    auto accum_vec4 = [&](const uint32_t* p32, float ws, float4& a0,
                          float4& a1) {
        float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[0]));
        float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[1]));
        float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[2]));
        float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[3]));
        a0.x = fmaf(ws, f0.x, a0.x);
        a0.y = fmaf(ws, f0.y, a0.y);
        a0.z = fmaf(ws, f1.x, a0.z);
        a0.w = fmaf(ws, f1.y, a0.w);
        a1.x = fmaf(ws, f2.x, a1.x);
        a1.y = fmaf(ws, f2.y, a1.y);
        a1.z = fmaf(ws, f3.x, a1.z);
        a1.w = fmaf(ws, f3.y, a1.w);
    };

#pragma unroll 1
    for (int s = 0; s < num_splits; ++s) {
        float ws = smem_w[warp_idx][s];
        if (ws != 0.0f) {
            const bf16* row_src =
                o_accum + ((int64_t)smem_slot[s] * B_H + h) * D_V;
            uint4 v0 = *reinterpret_cast<const uint4*>(row_src + lane_idx * 8);
            uint4 v1 =
                *reinterpret_cast<const uint4*>(row_src + 256 + lane_idx * 8);
            uint64_t v2 = *reinterpret_cast<const uint64_t*>(
                row_src + 512 + lane_idx * 4);
            accum_vec4(reinterpret_cast<const uint32_t*>(&v0), ws, acc[0],
                       acc[1]);
            accum_vec4(reinterpret_cast<const uint32_t*>(&v1), ws, acc[2],
                       acc[3]);
            uint32_t lo = uint32_t(v2), hi = uint32_t(v2 >> 32);
            float2 f0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&lo));
            float2 f1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hi));
            acc[4].x = fmaf(ws, f0.x, acc[4].x);
            acc[4].y = fmaf(ws, f0.y, acc[4].y);
            acc[4].z = fmaf(ws, f1.x, acc[4].z);
            acc[4].w = fmaf(ws, f1.y, acc[4].w);
        }
    }

    bf16* row_dst = out + ((int64_t)phys_tok * B_H + h) * D_V;
    auto store_vec4 = [&](bf16* dst, const float4& a0, const float4& a1) {
        uint4 outv;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(a0.z, a0.w);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a1.x, a1.y);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(a1.z, a1.w);
        outv.x = *reinterpret_cast<uint32_t*>(&b0);
        outv.y = *reinterpret_cast<uint32_t*>(&b1);
        outv.z = *reinterpret_cast<uint32_t*>(&b2);
        outv.w = *reinterpret_cast<uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(dst) = outv;
    };
    store_vec4(row_dst + lane_idx * 8, acc[0], acc[1]);
    store_vec4(row_dst + 256 + lane_idx * 8, acc[2], acc[3]);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[4].x, acc[4].y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[4].z, acc[4].w);
    uint64_t p2 = uint64_t(*reinterpret_cast<uint32_t*>(&b0)) |
                  (uint64_t(*reinterpret_cast<uint32_t*>(&b1)) << 32);
    *reinterpret_cast<uint64_t*>(row_dst + 512 + lane_idx * 4) = p2;
}

struct WideSplitWorkspace {
    torch::Tensor o_accum;
    torch::Tensor lse_accum;
    int64_t slots = 0;
};

WideSplitWorkspace& get_workspace(const torch::Tensor& q, int64_t min_slots) {
    static std::mutex mu;
    static std::unordered_map<int, WideSplitWorkspace> cache;
    const std::lock_guard<std::mutex> lock(mu);
    WideSplitWorkspace& ws = cache[q.get_device()];
    if (!ws.o_accum.defined() || ws.slots < min_slots) {
        ws.o_accum =
            torch::empty({min_slots, B_H, D_V}, q.options().dtype(torch::kBFloat16));
        ws.lse_accum =
            torch::empty({min_slots, B_H}, q.options().dtype(torch::kFloat32));
        ws.slots = min_slots;
    }
    return ws;
}

}  // namespace halops::mla::wide_decode

namespace halops {

torch::Tensor WideSparseMlaDecode(
    const torch::Tensor& q, const torch::Tensor& kv_cache,
    const torch::Tensor& lowrank_cache, const torch::Tensor& indices,
    const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const bool use_pdl,
    const std::optional<bool>& evict_first_opt, const bool l2_swizzle,
    const int64_t max_ctas) {
    using namespace halops::mla::wide_decode;

    TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "q must be bfloat16");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == B_H,
                "q must have shape [T, 64, 704] (or [T, 64, 640] with q_rope)");
    if (q_rope.has_value()) {
        TORCH_CHECK(q.size(2) >= D_V,
                    "q last dim must be >= 640 when q_rope is provided");
        TORCH_CHECK(q_rope->is_cuda() && q_rope->device() == q.device() &&
                        q_rope->scalar_type() == torch::kBFloat16 &&
                        q_rope->dim() == 3 && q_rope->size(0) == q.size(0) &&
                        q_rope->size(1) == B_H && q_rope->size(2) == D_ROPE &&
                        q_rope->stride(2) == 1,
                    "q_rope must be bfloat16 [T, 64, 64] on the same device "
                    "with contiguous last dim");
    } else {
        TORCH_CHECK(q.size(2) == D_QK,
                    "q must have shape [T, 64, 704] when q_rope is omitted");
    }
    TORCH_CHECK(q.stride(2) == 1 && (q.stride(1) * 2) % 16 == 0 &&
                    (q.stride(0) * 2) % 16 == 0,
                "q must have contiguous last dim and 16-byte aligned strides");
    TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0,
                "softmax_scale must be finite and positive");
    TORCH_CHECK(max_ctas >= 0, "max_ctas must be >= 0");

    TORCH_CHECK(kv_cache.is_cuda() && kv_cache.device() == q.device() &&
                    kv_cache.scalar_type() == torch::kByte &&
                    kv_cache.is_contiguous() && kv_cache.dim() >= 2 &&
                    kv_cache.size(-1) == FP8_ROW_BYTES,
                "kv_cache must be contiguous uint8 with last dim 656");
    const int64_t N_pool = kv_cache.numel() / FP8_ROW_BYTES;
    TORCH_CHECK(N_pool > 0, "kv_cache must have at least 1 row");

    const bool fp8_z =
        (lowrank_cache.scalar_type() == torch::kByte ||
         lowrank_cache.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(lowrank_cache.is_cuda() && lowrank_cache.device() == q.device() &&
                    lowrank_cache.dim() >= 2 && lowrank_cache.stride(-1) == 1,
                "lowrank_cache must be on the same CUDA device with contiguous "
                "last dim");
    const int64_t z_row_elems = lowrank_cache.size(-1);
    const int64_t z_rows = lowrank_cache.numel() / std::max<int64_t>(1, z_row_elems);
    TORCH_CHECK(z_rows == N_pool,
                "lowrank_cache row count must match kv_cache row count");
    const torch::Tensor z_2d = lowrank_cache.reshape({N_pool, z_row_elems});
    if (fp8_z) {
        TORCH_CHECK(z_row_elems >= D_R + 4,
                    "FP8 lowrank_cache must have >= 132 bytes per row");
    } else {
        TORCH_CHECK(lowrank_cache.scalar_type() == torch::kBFloat16 &&
                        z_row_elems == D_R && (z_2d.stride(0) * 2) % 16 == 0,
                    "BF16 lowrank_cache must be bfloat16 with last dim 128 and "
                    "16-byte aligned row stride");
    }

    const int64_t T = q.size(0);
    TORCH_CHECK(indices.is_cuda() && indices.device() == q.device() &&
                    indices.scalar_type() == torch::kInt32 &&
                    indices.is_contiguous() && indices.dim() == 2 &&
                    indices.size(0) == T,
                "indices must be contiguous int32 [T, K] on the same device");
    const int64_t K = indices.size(1);

    if (topk_lengths.has_value()) {
        TORCH_CHECK(topk_lengths->is_cuda() &&
                        topk_lengths->device() == q.device() &&
                        topk_lengths->scalar_type() == torch::kInt32 &&
                        topk_lengths->is_contiguous() &&
                        topk_lengths->dim() == 1 && topk_lengths->size(0) == T,
                    "topk_lengths must be contiguous int32 [T]");
    }
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->device() == q.device() &&
                        attn_sink->scalar_type() == torch::kFloat32 &&
                        attn_sink->is_contiguous() && attn_sink->dim() == 1 &&
                        attn_sink->size(0) == B_H,
                    "attn_sink must be contiguous float32 [64]");
    }

    torch::Tensor out;
    if (out_opt.has_value()) {
        out = *out_opt;
        TORCH_CHECK(out.is_cuda() && out.device() == q.device() &&
                        out.scalar_type() == torch::kBFloat16 &&
                        out.is_contiguous() && out.dim() == 3 &&
                        out.size(0) == T && out.size(1) == B_H &&
                        out.size(2) == D_V,
                    "out must be contiguous bfloat16 [T, 64, 640]");
    } else {
        out = torch::empty({T, B_H, D_V}, q.options().dtype(torch::kBFloat16));
    }

    if (T == 0) {
        return out;
    }
    if (K == 0) {
        out.zero_();
        return out;
    }

    CudaDeviceGuard device_guard(q.device());
    const int dev = q.get_device();
    static std::atomic<uint64_t> attr_mask{0};
    static int cached_num_sms[64] = {};
    constexpr size_t smem_bytes = sizeof(SharedStorage);
    const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : 0;
    if (bit == 0 || (attr_mask.load(std::memory_order_acquire) & bit) == 0) {
        HALOPS_CUDA_CHECK(cudaDeviceGetAttribute(
            &cached_num_sms[dev], cudaDevAttrMultiProcessorCount, dev));
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            wide_sparse_mla_decode_kernel<true, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            wide_sparse_mla_decode_kernel<false, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            wide_sparse_mla_decode_kernel<true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            wide_sparse_mla_decode_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        if (bit != 0) attr_mask.fetch_or(bit, std::memory_order_release);
    }
    const int num_sms = cached_num_sms[dev];

    const int blocks_per_tok = std::max(1, int((K + B_TOPK - 1) / B_TOPK));
    const int total_blocks = int(T) * blocks_per_tok;

    int num_ctas;
    if (max_ctas > 0) {
        num_ctas = std::min(int(max_ctas), total_blocks);
    } else if (T <= num_sms / 2) {
        const int max_sp = (T <= 4) ? 17 : ((T <= 8) ? 14 : 16);
        int sp = std::min(num_sms / int(T), std::min(blocks_per_tok, max_sp));
        if (sp < 1) sp = 1;
        num_ctas = int(T) * sp;
    } else {
        const int waves = (int(T) + num_sms - 1) / num_sms;
        const float wave_eff = float(T) / float(waves * num_sms);
        if ((T <= num_sms && T >= 112) || (T >= 1024 && wave_eff >= 0.90f)) {
            num_ctas = int(T);
        } else {
            num_ctas = std::min(num_sms, total_blocks);
        }
    }
    num_ctas = std::max(1, num_ctas);
    if (num_ctas > int(T) * 64) {
        num_ctas = std::min(int(T) * 64, total_blocks);
    }

    const bool exact_split = (num_ctas > T) && (num_ctas % int(T) == 0);
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (int(T) % num_ctas != 0);
    const int swizzle_P =
        (l2_swizzle && T > num_ctas && num_ctas <= num_sms) ? num_ctas : 0;
    const bool evict_first = evict_first_opt.value_or(T <= 128);

    const int64_t ws_slots =
        std::max<int64_t>(2 * std::max(num_sms, num_ctas), 2);
    WideSplitWorkspace& ws = get_workspace(q, ws_slots);

    KernelParams params{};
    params.q_ptr = reinterpret_cast<const bf16*>(q.data_ptr());
    params.q_rope_ptr =
        q_rope.has_value() ? reinterpret_cast<const bf16*>(q_rope->data_ptr())
                           : nullptr;
    params.kv_fp8_ptr = kv_cache.data_ptr<uint8_t>();
    params.z_buf_ptr =
        fp8_z ? nullptr : reinterpret_cast<const bf16*>(z_2d.data_ptr());
    params.z_fp8_ptr =
        fp8_z ? reinterpret_cast<const uint8_t*>(z_2d.data_ptr()) : nullptr;
    params.z_stride_bytes =
        fp8_z ? int(z_2d.stride(0) * z_2d.element_size()) : 0;
    params.indices_ptr = indices.data_ptr<int>();
    params.topk_len_ptr =
        topk_lengths.has_value() ? topk_lengths->data_ptr<int>() : nullptr;
    params.sink_ptr =
        attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
    params.out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
    params.o_accum_ptr = reinterpret_cast<bf16*>(ws.o_accum.data_ptr());
    params.lse_accum_ptr = ws.lse_accum.data_ptr<float>();
    params.T = int(T);
    params.K = int(K);
    params.N_pool = int(N_pool);
    params.blocks_per_tok = blocks_per_tok;
    params.num_ctas = num_ctas;
    params.total_blocks = total_blocks;
    params.swizzle_P = swizzle_P;
    params.sm_scale = static_cast<float>(softmax_scale);

    params.tmap_k_raw = CreateTmaDesc<2, uint32_t>(
        "wide_decode.k_raw",
        reinterpret_cast<const uint32_t*>(params.kv_fp8_ptr),
        {uint64_t(D_C / 4), uint64_t(N_pool)}, {uint64_t(FP8_ROW_BYTES)},
        {uint32_t(D_C / 4), 1u}, /*use_swizzle=*/false,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    params.tmap_k_rope = CreateTmaDesc<2, __nv_bfloat16>(
        "wide_decode.k_rope",
        reinterpret_cast<const __nv_bfloat16*>(params.kv_fp8_ptr + 528),
        {uint64_t(D_ROPE), uint64_t(N_pool)}, {uint64_t(FP8_ROW_BYTES)},
        {64u, 1u}, /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    if (!fp8_z) {
        params.tmap_z = CreateTmaDesc<2, __nv_bfloat16>(
            "wide_decode.z",
            reinterpret_cast<const __nv_bfloat16*>(params.z_buf_ptr),
            {uint64_t(D_R), uint64_t(N_pool)},
            {uint64_t(z_2d.stride(0) * sizeof(bf16))}, {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    }

    params.tmap_o = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_decode.o", reinterpret_cast<const __nv_bfloat16*>(params.out_ptr),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(T)},
        {uint64_t(D_V * sizeof(bf16)), uint64_t(B_H * D_V * sizeof(bf16))},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);

    params.tmap_o_accum = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_decode.o_accum",
        reinterpret_cast<const __nv_bfloat16*>(params.o_accum_ptr),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(ws.slots)},
        {uint64_t(D_V * sizeof(bf16)), uint64_t(B_H * D_V * sizeof(bf16))},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);

    const uint64_t q_row_bytes = uint64_t(q.stride(1)) * sizeof(bf16);
    const uint64_t q_tok_bytes = uint64_t(q.stride(0)) * sizeof(bf16);

    params.tmap_q_cz = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_decode.q_cz", reinterpret_cast<const __nv_bfloat16*>(params.q_ptr),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(T)}, {q_row_bytes, q_tok_bytes},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    if (q_rope.has_value()) {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            "wide_decode.q_rope",
            reinterpret_cast<const __nv_bfloat16*>(params.q_rope_ptr),
            {uint64_t(D_ROPE), uint64_t(B_H), uint64_t(T)},
            {uint64_t(q_rope->stride(1)) * sizeof(bf16),
             uint64_t(q_rope->stride(0)) * sizeof(bf16)},
            {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    } else {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            "wide_decode.q_rope",
            reinterpret_cast<const __nv_bfloat16*>(params.q_ptr + D_V),
            {uint64_t(D_ROPE), uint64_t(B_H), uint64_t(T)},
            {q_row_bytes, q_tok_bytes}, {64u, uint32_t(B_H), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    }

    cudaStream_t stream = GetCurrentCUDAStream(q);
    auto launch_main = [&](auto kernel_fn) {
        HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
            kernel_fn, dim3(num_ctas, 1, 1), dim3(NUM_THREADS, 1, 1), kNoCluster,
            smem_bytes, stream, use_pdl, params));
    };
    if (fp8_z) {
        if (evict_first) {
            launch_main(wide_sparse_mla_decode_kernel<true, true>);
        } else {
            launch_main(wide_sparse_mla_decode_kernel<false, true>);
        }
    } else {
        if (evict_first) {
            launch_main(wide_sparse_mla_decode_kernel<true, false>);
        } else {
            launch_main(wide_sparse_mla_decode_kernel<false, false>);
        }
    }

    if (has_split) {
        if (exact_split) {
            if (T <= 4) {
                HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                    wide_sparse_mla_decode_combine_kernel<1, true>,
                    dim3(int(T), B_H, 1), dim3(32, 1, 1), kNoCluster, 0, stream,
                    use_pdl, params.o_accum_ptr, params.lse_accum_ptr,
                    params.sink_ptr, params.out_ptr, int(T), blocks_per_tok,
                    num_ctas, total_blocks, swizzle_P));
            } else if (T <= 24) {
                HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                    wide_sparse_mla_decode_combine_kernel<4, true>,
                    dim3(int(T), B_H / 4, 1), dim3(128, 1, 1), kNoCluster, 0,
                    stream, use_pdl, params.o_accum_ptr, params.lse_accum_ptr,
                    params.sink_ptr, params.out_ptr, int(T), blocks_per_tok,
                    num_ctas, total_blocks, swizzle_P));
            } else {
                HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                    wide_sparse_mla_decode_combine_kernel<8, true>,
                    dim3(int(T), B_H / 8, 1), dim3(256, 1, 1), kNoCluster, 0,
                    stream, use_pdl, params.o_accum_ptr, params.lse_accum_ptr,
                    params.sink_ptr, params.out_ptr, int(T), blocks_per_tok,
                    num_ctas, total_blocks, swizzle_P));
            }
        } else {
            HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                wide_sparse_mla_decode_combine_kernel<8, false>,
                dim3(num_ctas, B_H / 8, 1), dim3(256, 1, 1), kNoCluster, 0,
                stream, use_pdl, params.o_accum_ptr, params.lse_accum_ptr,
                params.sink_ptr, params.out_ptr, int(T), blocks_per_tok,
                num_ctas, total_blocks, swizzle_P));
        }
    }

    return out;
}

}  // namespace halops
