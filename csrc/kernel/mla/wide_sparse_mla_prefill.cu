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

// Wide Sparse MLA Native BF16 Prefill kernel (h_q=64, d_qk=704, d_v=640) and
// fused 128-dim FP8/BF16 low-rank row gather-unpack kernel for Blackwell
// (sm_100f / sm_103).
//
// Directly consumes separate strided BF16 (k_c [N, 512], k_lowrank [N, 128],
// k_rope [N, 64]) without materializing a wide [N, 704] copy:
//   - 2 Warpgroups (256 threads): WG0 (256 regs, 0 spill) + WG1 (128 regs, 0 spill)
//   - 4 pipeline stages (213.6 KB <= 227 KB SMEM) + 3 parallel TMA Gather4 warps
//   - Zero-handshake 100% `.ws` UMMA with full 3-way QK/Softmax/PV overlap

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

namespace halops::mla::wide_prefill {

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

static constexpr int B_TOPK = 32;
static constexpr int NUM_BUFS = 4;
static constexpr int NUM_THREADS = 256;
static constexpr float LOG2_E = 1.4426950408889634f;
static constexpr float MAX_INIT_VAL = -1e30f;

enum NamedBarIds : int {
    NB_WG0_SYNC = 1,
    NB_WG0_W02 = 2,
    NB_WG0_W13 = 3,
};

struct TmemCols {
    static constexpr uint32_t O_C = 0;     // 256 cols
    static constexpr uint32_t O_Z = 256;   //  64 cols
    static constexpr uint32_t Q_C0 = 320;  //  64 cols (c[0:256])
    static constexpr uint32_t Q_C1 = 384;  //  64 cols (c[256:512])
    static constexpr uint32_t Q_Z = 448;   //  32 cols (z[0:128])
    static constexpr uint32_t P = 480;     //  32 cols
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
            } v[NUM_BUFS];                             // 4 x 40 KB = 160 KB
        } kv;
    } u;

    alignas(1024) bf16 k_rope_pad[NUM_BUFS][B_TOPK * 2 * D_ROPE];  // 32 KB
    alignas(1024) bf16 sQ_rope[B_H * D_ROPE];                      //  8 KB
    alignas(128) float p_exchange_buf[4][32 * (B_TOPK / 2)];       //  8 KB
    alignas(128) bf16 sS[B_H * B_TOPK];                            //  4 KB

    alignas(16) float rowwise_max_buf[128];        // 512 B
    alignas(16) int tma_coord[NUM_BUFS][B_TOPK];   // 512 B
    alignas(16) uint32_t valid_mask[NUM_BUFS];     //  16 B
    uint32_t tmem_start_addr;

    transac_bar_t bar_last_store_done;
    transac_bar_t bar_q_tma;
    transac_bar_t bar_q_utccp;

    transac_bar_t bar_coord_ready[NUM_BUFS];
    transac_bar_t bar_coord_free[NUM_BUFS];
    transac_bar_t bar_kc0_ready[NUM_BUFS];
    transac_bar_t bar_kc1_ready[NUM_BUFS];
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
    const int* indices_ptr;
    const int* topk_len_ptr;
    const float* sink_ptr;
    bf16* out_ptr;
    bf16* o_accum_ptr;
    float* lse_accum_ptr;
    int T;
    int K;
    int N_kv;
    int blocks_per_tok;
    int num_ctas;
    int total_blocks;
    float sm_scale;
    CUtensorMap tmap_k_c;
    CUtensorMap tmap_k_z;
    CUtensorMap tmap_k_rope;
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

__global__ void __launch_bounds__(NUM_THREADS, 1, 1)
wide_sparse_mla_prefill_kernel(__grid_constant__ const KernelParams params) {
    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int local_tid = tid & 127;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = tid & 31;
    const int cta_id = blockIdx.x;

    const int g_start = cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    const int first_tok = g_start / params.blocks_per_tok;
    const int last_tok = (g_end - 1) / params.blocks_per_tok;

    extern __shared__ char smem_raw[];
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_raw);

    // Zero the permanent upper 32 rows (4 KB x 4) of k_rope_pad once per CTA.
    {
        const uint4 zero4{0, 0, 0, 0};
        CUTE_UNROLL
        for (int s = 0; s < NUM_BUFS; ++s) {
            reinterpret_cast<uint4*>(smem.k_rope_pad[s] + B_TOPK * D_ROPE)[tid] =
                zero4;
        }
    }

    if (warp_idx == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_c);
            cute::prefetch_tma_descriptor(&params.tmap_k_z);
            cute::prefetch_tma_descriptor(&params.tmap_k_rope);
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
                smem.bar_kc0_ready[s].init(1);
                smem.bar_kc1_ready[s].init(1);
                smem.bar_zr_ready[s].init(1);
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
        for (int tok = first_tok; tok <= last_tok; ++tok, tok_phase ^= 1) {
            const int tok_g0 = tok * params.blocks_per_tok;
            const int start_b = max(0, g_start - tok_g0);
            const int end_b = min(params.blocks_per_tok, g_end - tok_g0);
            const int topk_len =
                params.topk_len_ptr
                    ? min(__ldg(params.topk_len_ptr + tok), params.K)
                    : params.K;
            const int p_first =
                cta_of_gblock(tok_g0, params.total_blocks, params.num_ctas);
            const int p_last = cta_of_gblock(
                tok_g0 + params.blocks_per_tok - 1, params.total_blocks,
                params.num_ctas);
            const bool is_no_split = (p_first == p_last);
            const int accum_slot = 2 * cta_id + (tok == first_tok ? 0 : 1);
            TokJob job{tok,         start_b,    end_b,     topk_len,
                       is_no_split, accum_slot, tok_phase, tok == last_tok};
            fn(job);
        }
    };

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

        bf16* sS_base = smem.sS + lane_idx * 8 + (l_warp & 1) * 32 * 8 +
                        (l_warp >> 1) * 64 * 16;

        int g_step = 0;

        for_each_tok([&](const TokJob& job) {
            cute::tma_store_wait<0>();
            smem.bar_last_store_done.arrive();

            float mi = MAX_INIT_VAL;
            float li = 0.0f;
            float real_mi = -CUDART_INF_F;
            const int num_b = job.end_b - job.start_b;

            CUTE_NO_UNROLL
            for (int b = 0; b < num_b; ++b) {
                const int st = g_step & 3;
                const bool bp = (g_step >> 2) & 1;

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
                    const int prev = g_step - 1;
                    smem.bar_sv_done[prev & 3].wait((prev >> 2) & 1);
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
                g_step++;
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

            const int last_s = g_step - 1;
            smem.bar_sv_done[last_s & 3].wait((last_s >> 2) & 1);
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

            const CUtensorMap* tmap_dst =
                job.is_no_split ? &params.tmap_o : &params.tmap_o_accum;
            const int dst_tok_idx = job.is_no_split ? job.tok : job.accum_slot;

            Tensor sO = make_tensor(make_smem_ptr(smem.u.o_epi.o_buf),
                                    SmemLayoutOBuf{});
            uint32_t sO_c_addr[8];
            uint32_t sO_z_addr[8];
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                sO_c_addr[j] = cute::cast_smem_ptr_to_uint(
                    &sO(local_tid & 63, (local_tid >> 6) * 128 + j * 8));
                sO_z_addr[j] = cute::cast_smem_ptr_to_uint(
                    &sO(local_tid & 63, 512 + (local_tid >> 6) * 64 + j * 8));
            }

            CUTE_NO_UNROLL
            for (int ch = 0; ch < 5; ++ch) {
                halops::mla::tmem_ld_32dp32bNx<64>(ch * 64, o);
                cutlass::arch::fence_view_async_tmem_load();
                if (ch < 4) {
                    const uint32_t col_byte_off =
                        uint32_t(((ch >= 2 ? 256 : 0) + (ch & 1) * 64) * B_H *
                                 sizeof(bf16));
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        __nv_bfloat162 ob4[4];
                        CUTE_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            ob4[k] = __float22bfloat162_rn(
                                halops::mla::mul_rn_f32x2(o[j * 4 + k], sf));
                        }
                        halops::mla::smem_st_128b(
                            sO_c_addr[j] + col_byte_off,
                            *reinterpret_cast<const __int128_t*>(ob4));
                    }
                } else {
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        __nv_bfloat162 ob4[4];
                        CUTE_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            ob4[k] = __float22bfloat162_rn(
                                halops::mla::mul_rn_f32x2(o[j * 4 + k], sf));
                        }
                        halops::mla::smem_st_128b(
                            sO_z_addr[j],
                            *reinterpret_cast<const __int128_t*>(ob4));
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

    } else {
        // WG1 (Warps 4..7): UMMA + 3 Parallel TMA Gather4 Warps (160 regs, 0 spill)
        cutlass::arch::warpgroup_reg_dealloc<160>();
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

            Tensor tQ_c0 = mma_qk_cz.get_slice(_0{}).make_fragment_A(
                partition_shape_A(mma_qk_cz, Shape<Int<B_H>, Int<128>>{}));
            Tensor tQ_c1 = mma_qk_cz.get_slice(_0{}).make_fragment_A(
                partition_shape_A(mma_qk_cz, Shape<Int<B_H>, Int<128>>{}));
            Tensor tQ_z = mma_qk_cz.get_slice(_0{}).make_fragment_A(
                partition_shape_A(mma_qk_cz, Shape<Int<B_H>, Int<64>>{}));
            tQ_c0.data().get() = TmemCols::Q_C0;
            tQ_c1.data().get() = TmemCols::Q_C1;
            tQ_z.data().get() = TmemCols::Q_Z;

            Tensor sQ_rope =
                make_tensor(make_smem_ptr(smem.sQ_rope), SmemLayoutQ_Rope{});
            Tensor sS_t = make_tensor(make_smem_ptr(smem.sS), SmemLayoutS{});

            UMMA::SmemDescriptor sQ_cz_desc =
                UMMA::make_umma_desc<UMMA::Major::K>(make_tensor(
                    make_smem_ptr(smem.u.q_init.q_cz),
                    tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                                  Shape<Int<B_H * 2>, Int<64>>{})));

            int qk_step = 0;
            int pv_step = 0;

            auto issue_qk = [&]() {
                const int st = qk_step & 3;
                const bool bp = (qk_step >> 2) & 1;
                if (qk_step >= 1) {
                    smem.bar_p_free.wait((qk_step - 1) & 1);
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

                smem.bar_kc0_ready[st].wait(bp);
                halops::mla::tcgen05_after_thread_sync();
                Tensor sK_c0 = make_tensor(make_smem_ptr(smem.u.kv.v[st].k_c),
                                           SmemLayoutKTiles_DualGemm<2>{});
                halops::mla::umma_ts(mma_qk_cz, tQ_c0, sK_c0, tP, false);

                smem.bar_kc1_ready[st].wait(bp);
                halops::mla::tcgen05_after_thread_sync();
                Tensor sK_c1 = make_tensor(
                    make_smem_ptr(smem.u.kv.v[st].k_c + B_TOPK * 256),
                    SmemLayoutKTiles_DualGemm<2>{});
                halops::mla::umma_ts(mma_qk_cz, tQ_c1, sK_c1, tP, false);

                halops::mla::umma_arrive_noelect(smem.bar_qk_done[st]);
                qk_step++;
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
                            TmemCols::Q_C0 + tile_idx * 32 + sub * 8);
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

                    smem.bar_so_ready.wait(pv_step & 1);
                    halops::mla::tcgen05_after_thread_sync();

                    const int st = pv_step & 3;
                    Tensor sV_c = make_tensor(
                        make_smem_ptr(smem.u.kv.v[st].k_c), SmemLayoutVTiles<8>{});
                    Tensor sV_z = make_tensor(
                        make_smem_ptr(smem.u.kv.v[st].k_z), SmemLayoutVTiles<2>{});
                    halops::mla::umma_ss(mma_pv_c, sS_t, sV_c, tO_c, b == 0);
                    halops::mla::umma_ss(mma_pv_z, sS_t, sV_z, tO_z, b == 0);
                    halops::mla::umma_arrive_noelect(smem.bar_sv_done[st]);
                    pv_step++;
                }
            });

        } else if (w == 5 && cute::elect_one_sync()) {
            // Warp 5: TMA Gather4 BF16 k_c[0..255]
            int g_step = 0;
            for_each_tok([&](const TokJob& job) {
                smem.bar_q_utccp.wait(job.tok_phase);
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = g_step & 3;
                    const bool bp = (g_step >> 2) & 1;
                    smem.bar_coord_ready[st].wait(bp);
                    if (g_step >= NUM_BUFS) {
                        smem.bar_sv_done[st].wait(bp ^ 1);
                    }
                    bf16* dst = smem.u.kv.v[st].k_c;
                    int4 cur_r4 =
                        *reinterpret_cast<const int4*>(&smem.tma_coord[st][0]);
                    int4 nxt_r4;
                    CUTE_UNROLL
                    for (int row = 0; row < B_TOPK; row += 4) {
                        if (row + 4 < B_TOPK) {
                            nxt_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][row + 4]);
                        }
                        CUTE_UNROLL
                        for (int t = 0; t < 4; ++t) {
                            halops::mla::tma_gather4(
                                &params.tmap_k_c, smem.bar_kc0_ready[st],
                                dst + t * B_TOPK * 64 + row * 64, t * 64,
                                cur_r4, (int64_t)TMA::CacheHintSm90::EVICT_NORMAL);
                        }
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_kc0_ready[st].arrive_and_expect_tx(B_TOPK * 256 *
                                                                sizeof(bf16));
                    smem.bar_coord_free[st].arrive();
                    g_step++;
                }
            });

        } else if (w == 6 && cute::elect_one_sync()) {
            // Warp 6: TMA Gather4 BF16 k_c[256..511]
            int g_step = 0;
            for_each_tok([&](const TokJob& job) {
                smem.bar_q_utccp.wait(job.tok_phase);
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = g_step & 3;
                    const bool bp = (g_step >> 2) & 1;
                    smem.bar_coord_ready[st].wait(bp);
                    if (g_step >= NUM_BUFS) {
                        smem.bar_sv_done[st].wait(bp ^ 1);
                    }
                    bf16* dst = smem.u.kv.v[st].k_c + B_TOPK * 256;
                    int4 cur_r4 =
                        *reinterpret_cast<const int4*>(&smem.tma_coord[st][0]);
                    int4 nxt_r4;
                    CUTE_UNROLL
                    for (int row = 0; row < B_TOPK; row += 4) {
                        if (row + 4 < B_TOPK) {
                            nxt_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][row + 4]);
                        }
                        CUTE_UNROLL
                        for (int t = 0; t < 4; ++t) {
                            halops::mla::tma_gather4(
                                &params.tmap_k_c, smem.bar_kc1_ready[st],
                                dst + t * B_TOPK * 64 + row * 64, (4 + t) * 64,
                                cur_r4, (int64_t)TMA::CacheHintSm90::EVICT_NORMAL);
                        }
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_kc1_ready[st].arrive_and_expect_tx(B_TOPK * 256 *
                                                                sizeof(bf16));
                    smem.bar_coord_free[st].arrive();
                    g_step++;
                }
            });

        } else if (w == 7) {
            // Warp 7: Indices/ValidMask (32 lanes) + TMA Gather4 k_z + k_rope
            int g_step = 0;
            for_each_tok([&](const TokJob& job) {
                smem.bar_q_utccp.wait(job.tok_phase);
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
                    const int st = g_step & 3;
                    const bool bp = (g_step >> 2) & 1;

                    int next_idx = (b + 1 < num_b) ? load_idx1(blk + 1) : -1;

                    const int abs_pos = blk * B_TOPK + lane_idx;
                    const bool ok = (abs_pos < job.topk_len) && (cur_idx >= 0) &&
                                    (cur_idx < params.N_kv);
                    const int c0 = ok ? cur_idx : -1;
                    const uint32_t vmask = __ballot_sync(0xffffffffu, ok);

                    if (g_step >= NUM_BUFS) {
                        smem.bar_coord_free[st].wait(bp ^ 1);
                    }
                    smem.tma_coord[st][lane_idx] = c0;
                    if (lane_idx == 0) smem.valid_mask[st] = vmask;
                    smem.bar_coord_ready[st].arrive();

                    if (cute::elect_one_sync()) {
                        if (g_step >= NUM_BUFS) {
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
                                &params.tmap_k_z, smem.bar_zr_ready[st],
                                kz_dst + 0 * B_TOPK * 64 + row * 64, 0, cur_r4,
                                (int64_t)TMA::CacheHintSm90::EVICT_NORMAL);
                            halops::mla::tma_gather4(
                                &params.tmap_k_z, smem.bar_zr_ready[st],
                                kz_dst + 1 * B_TOPK * 64 + row * 64, 64, cur_r4,
                                (int64_t)TMA::CacheHintSm90::EVICT_NORMAL);
                            halops::mla::tma_gather4(
                                &params.tmap_k_rope, smem.bar_zr_ready[st],
                                kr_dst + row * 64, 0, cur_r4,
                                (int64_t)TMA::CacheHintSm90::EVICT_NORMAL);
                            cur_r4 = nxt_r4;
                        }
                        smem.bar_zr_ready[st].arrive_and_expect_tx(
                            B_TOPK * (D_R + D_ROPE) * sizeof(bf16));
                    }
                    __syncwarp();
                    cur_idx = next_idx;
                    g_step++;
                }
            });
        }
    }
}

__global__ void __launch_bounds__(256)
wide_sparse_mla_prefill_combine_kernel(
    const bf16* __restrict__ o_accum, const float* __restrict__ lse_accum,
    const float* __restrict__ sink_ptr, bf16* __restrict__ out, int T,
    int blocks_per_tok, int num_ctas, int total_blocks) {
    const int p_last = blockIdx.x;
    const int g_start = cta_g_start(p_last, total_blocks, num_ctas);
    const int g_end = cta_g_end(p_last, total_blocks, num_ctas);
    if (g_start >= g_end) return;
    const int tok = g_start / blocks_per_tok;
    const int tok_g0 = tok * blocks_per_tok;
    const int p_first = cta_of_gblock(tok_g0, total_blocks, num_ctas);
    const int p_last_check =
        cta_of_gblock(tok_g0 + blocks_per_tok - 1, total_blocks, num_ctas);
    if (p_first == p_last_check || p_last != p_last_check) return;

    const int num_splits = p_last - p_first + 1;
    const int warp_idx = threadIdx.x >> 5;
    const int lane_idx = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + warp_idx;

    halops::pdl_wait();

    __shared__ float smem_w[8][64];
    __shared__ int smem_slot[64];
    if (warp_idx == 0) {
        for (int s = lane_idx; s < num_splits; s += 32) {
            const int q = p_first + s;
            const int q_first_tok =
                cta_g_start(q, total_blocks, num_ctas) / blocks_per_tok;
            smem_slot[s] = 2 * q + (tok == q_first_tok ? 0 : 1);
        }
    }
    __syncthreads();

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
    bf16* row_dst = out + ((int64_t)tok * B_H + h) * D_V;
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
    *reinterpret_cast<uint64_t*>(row_dst + 512 + lane_idx * 4) =
        uint64_t(*reinterpret_cast<uint32_t*>(&b0)) |
        (uint64_t(*reinterpret_cast<uint32_t*>(&b1)) << 32);
}

template <bool FP8_SRC>
__global__ void __launch_bounds__(256)
gather_unpack_lowrank_kernel(const uint8_t* __restrict__ src_buf,
                             const int* __restrict__ row_map,
                             bf16* __restrict__ out_bf16, int n,
                             int64_t src_stride_bytes, int N_src) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_blk;
    if (row >= n) return;
    const int slot = (row_map != nullptr) ? __ldg(row_map + row) : row;
    uint64_t* dst64 = reinterpret_cast<uint64_t*>(out_bf16 + (int64_t)row * D_R);
    if (slot < 0 || slot >= N_src) {
        dst64[lane] = 0ull;
        return;
    }
    if constexpr (FP8_SRC) {
        const uint8_t* srow = src_buf + (int64_t)slot * src_stride_bytes;
        uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(srow) + lane);
        float sc = __ldg(reinterpret_cast<const float*>(srow + D_R));
        __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
        __nv_bfloat162 o[2];
        o[0] = __hmul2(fp8x2_to_bf16x2(uint16_t(raw4)), sc2);
        o[1] = __hmul2(fp8x2_to_bf16x2(uint16_t(raw4 >> 16)), sc2);
        dst64[lane] = *reinterpret_cast<const uint64_t*>(o);
    } else {
        const uint64_t* s64 = reinterpret_cast<const uint64_t*>(
            src_buf + (int64_t)slot * src_stride_bytes);
        dst64[lane] = __ldg(s64 + lane);
    }
}

struct PrefillSplitWorkspace {
    torch::Tensor o_accum;
    torch::Tensor lse_accum;
    int64_t slots = 0;
};

PrefillSplitWorkspace& get_workspace(const torch::Tensor& q, int64_t min_slots) {
    static std::mutex mu;
    static std::unordered_map<int, PrefillSplitWorkspace> cache;
    const std::lock_guard<std::mutex> lock(mu);
    PrefillSplitWorkspace& ws = cache[q.get_device()];
    if (!ws.o_accum.defined() || ws.slots < min_slots) {
        ws.o_accum = torch::empty({min_slots, B_H, D_V},
                                  q.options().dtype(torch::kBFloat16));
        ws.lse_accum =
            torch::empty({min_slots, B_H}, q.options().dtype(torch::kFloat32));
        ws.slots = min_slots;
    }
    return ws;
}

}  // namespace halops::mla::wide_prefill

namespace halops {

torch::Tensor GatherUnpackLowrank128(
    const torch::Tensor& lowrank_buf,
    const std::optional<torch::Tensor>& row_map) {
    using namespace halops::mla::wide_prefill;

    TORCH_CHECK(lowrank_buf.is_cuda(), "lowrank_buf must be a CUDA tensor");
    TORCH_CHECK(lowrank_buf.dim() >= 2 && lowrank_buf.stride(-1) == 1,
                "lowrank_buf must be >= 2D with contiguous last dim");
    const bool fp8_src = (lowrank_buf.scalar_type() == torch::kByte ||
                          lowrank_buf.scalar_type() == torch::kFloat8_e4m3fn);
    const int64_t row_elems = lowrank_buf.size(-1);
    if (fp8_src) {
        TORCH_CHECK(row_elems >= D_R + 4,
                    "FP8 lowrank_buf must have >= 132 bytes per row");
    } else {
        TORCH_CHECK(lowrank_buf.scalar_type() == torch::kBFloat16 &&
                        row_elems == D_R,
                    "BF16 lowrank_buf must be bfloat16 with last dim 128");
    }

    const int64_t N_src = lowrank_buf.numel() / row_elems;
    const torch::Tensor src_2d = lowrank_buf.reshape({N_src, row_elems});
    int64_t n = N_src;
    if (row_map.has_value()) {
        TORCH_CHECK(row_map->is_cuda() &&
                        row_map->device() == lowrank_buf.device() &&
                        row_map->scalar_type() == torch::kInt32 &&
                        row_map->is_contiguous(),
                    "row_map must be contiguous int32 on the same device");
        n = row_map->numel();
    }

    auto out =
        torch::empty({n, D_R}, lowrank_buf.options().dtype(torch::kBFloat16));
    if (n == 0) {
        return out;
    }

    CudaDeviceGuard device_guard(lowrank_buf.device());
    const int64_t src_stride_bytes = src_2d.stride(0) * src_2d.element_size();
    const int* map_ptr = row_map.has_value() ? row_map->data_ptr<int>() : nullptr;
    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(src_2d.data_ptr());
    const int grid = int((n + 7) / 8);
    cudaStream_t stream = GetCurrentCUDAStream(lowrank_buf);
    if (fp8_src) {
        gather_unpack_lowrank_kernel<true><<<grid, 256, 0, stream>>>(
            src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()), int(n),
            src_stride_bytes, int(N_src));
    } else {
        gather_unpack_lowrank_kernel<false><<<grid, 256, 0, stream>>>(
            src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()), int(n),
            src_stride_bytes, int(N_src));
    }
    HALOPS_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor WideSparseMlaPrefill(
    const torch::Tensor& q, const torch::Tensor& k_c,
    const torch::Tensor& k_lowrank, const torch::Tensor& k_rope,
    const torch::Tensor& indices, const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const bool use_pdl,
    const int64_t max_ctas) {
    using namespace halops::mla::wide_prefill;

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
                    "q_rope must be bfloat16 [T, 64, 64] with contiguous last "
                    "dim");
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

    auto check_kv_mat = [&](const torch::Tensor& t, int64_t cols,
                            const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == q.device() &&
                        t.scalar_type() == torch::kBFloat16 && t.dim() == 2 &&
                        t.size(1) == cols && t.stride(1) == 1 &&
                        (t.stride(0) * 2) % 16 == 0,
                    name, " must be bfloat16 [N_kv, ", cols,
                    "] with contiguous last dim and 16-byte aligned row stride");
    };
    check_kv_mat(k_c, D_C, "k_c");
    check_kv_mat(k_lowrank, D_R, "k_lowrank");
    check_kv_mat(k_rope, D_ROPE, "k_rope");
    const int64_t N_kv = k_c.size(0);
    TORCH_CHECK(N_kv > 0 && k_lowrank.size(0) == N_kv && k_rope.size(0) == N_kv,
                "k_c, k_lowrank, and k_rope must have matching N_kv > 0");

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
            wide_sparse_mla_prefill_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        if (bit != 0) attr_mask.fetch_or(bit, std::memory_order_release);
    }
    const int num_sms = cached_num_sms[dev];

    const int blocks_per_tok = std::max(1, int((K + B_TOPK - 1) / B_TOPK));
    const int total_blocks = int(T) * blocks_per_tok;

    int num_ctas;
    if (max_ctas > 0) {
        num_ctas = std::min(int(max_ctas), total_blocks);
    } else {
        const int waves = (int(T) + num_sms - 1) / num_sms;
        const float wave_eff = float(T) / float(waves * num_sms);
        num_ctas =
            (T >= 1024 && wave_eff >= 0.90f) ? int(T) : std::min(num_sms, total_blocks);
    }
    num_ctas = std::max(1, num_ctas);
    if (num_ctas > int(T) * 64) {
        num_ctas = std::min(int(T) * 64, total_blocks);
    }
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (int(T) % num_ctas != 0);

    const int64_t ws_slots =
        std::max<int64_t>(2 * std::max(num_sms, num_ctas), 2);
    PrefillSplitWorkspace& ws = get_workspace(q, ws_slots);

    KernelParams params{};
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
    params.N_kv = int(N_kv);
    params.blocks_per_tok = blocks_per_tok;
    params.num_ctas = num_ctas;
    params.total_blocks = total_blocks;
    params.sm_scale = static_cast<float>(softmax_scale);

    params.tmap_k_c = CreateTmaDesc<2, __nv_bfloat16>(
        "wide_prefill.k_c",
        reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr()),
        {uint64_t(D_C), uint64_t(N_kv)},
        {uint64_t(k_c.stride(0)) * sizeof(bf16)}, {64u, 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    params.tmap_k_z = CreateTmaDesc<2, __nv_bfloat16>(
        "wide_prefill.k_lowrank",
        reinterpret_cast<const __nv_bfloat16*>(k_lowrank.data_ptr()),
        {uint64_t(D_R), uint64_t(N_kv)},
        {uint64_t(k_lowrank.stride(0)) * sizeof(bf16)}, {64u, 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    params.tmap_k_rope = CreateTmaDesc<2, __nv_bfloat16>(
        "wide_prefill.k_rope",
        reinterpret_cast<const __nv_bfloat16*>(k_rope.data_ptr()),
        {uint64_t(D_ROPE), uint64_t(N_kv)},
        {uint64_t(k_rope.stride(0)) * sizeof(bf16)}, {64u, 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    params.tmap_o = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_prefill.o",
        reinterpret_cast<const __nv_bfloat16*>(params.out_ptr),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(T)},
        {uint64_t(D_V * sizeof(bf16)), uint64_t(B_H * D_V * sizeof(bf16))},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);

    params.tmap_o_accum = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_prefill.o_accum",
        reinterpret_cast<const __nv_bfloat16*>(params.o_accum_ptr),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(ws.slots)},
        {uint64_t(D_V * sizeof(bf16)), uint64_t(B_H * D_V * sizeof(bf16))},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);

    const uint64_t q_row_bytes = uint64_t(q.stride(1)) * sizeof(bf16);
    const uint64_t q_tok_bytes = uint64_t(q.stride(0)) * sizeof(bf16);

    params.tmap_q_cz = CreateTmaDesc<3, __nv_bfloat16>(
        "wide_prefill.q_cz",
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        {uint64_t(D_V), uint64_t(B_H), uint64_t(T)}, {q_row_bytes, q_tok_bytes},
        {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    if (q_rope.has_value()) {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            "wide_prefill.q_rope",
            reinterpret_cast<const __nv_bfloat16*>(q_rope->data_ptr()),
            {uint64_t(D_ROPE), uint64_t(B_H), uint64_t(T)},
            {uint64_t(q_rope->stride(1)) * sizeof(bf16),
             uint64_t(q_rope->stride(0)) * sizeof(bf16)},
            {64u, uint32_t(B_H), 1u}, /*use_swizzle=*/true,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    } else {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            "wide_prefill.q_rope",
            reinterpret_cast<const __nv_bfloat16*>(
                reinterpret_cast<const bf16*>(q.data_ptr()) + D_V),
            {uint64_t(D_ROPE), uint64_t(B_H), uint64_t(T)},
            {q_row_bytes, q_tok_bytes}, {64u, uint32_t(B_H), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    }

    cudaStream_t stream = GetCurrentCUDAStream(q);
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        wide_sparse_mla_prefill_kernel, dim3(num_ctas, 1, 1),
        dim3(NUM_THREADS, 1, 1), kNoCluster, smem_bytes, stream, use_pdl,
        params));

    if (has_split) {
        HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
            wide_sparse_mla_prefill_combine_kernel, dim3(num_ctas, B_H / 8, 1),
            dim3(256, 1, 1), kNoCluster, 0, stream, use_pdl, params.o_accum_ptr,
            params.lse_accum_ptr, params.sink_ptr, params.out_ptr, int(T),
            blocks_per_tok, num_ctas, total_blocks));
    }

    return out;
}

}  // namespace halops
