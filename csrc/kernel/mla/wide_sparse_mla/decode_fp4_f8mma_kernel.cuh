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

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cutlass.h>
#include <math_constants.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/decode_fp4_kernel.cuh"
#include "kernel/mla/wide_sparse_mla/epilogue.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla {

template <class a_type, class b_type, class c_type, int M, int N,
          cute::UMMA::Major a_major, cute::UMMA::Major b_major,
          int kFoldDegreeA = 1,
          cute::UMMA::ScaleIn a_neg = cute::UMMA::ScaleIn::One,
          cute::UMMA::ScaleIn b_neg = cute::UMMA::ScaleIn::One>
struct SM100_MMA_F8F6F4_WS_TS_NOELECT {
    static_assert(M == 32 || M == 64 || M == 128,
                  "SM100_MMA_F8F6F4_WS_TS_NOELECT M must be 32, 64, or 128");
    static_assert(N == 64 || N == 128 || N == 256,
                  "SM100_MMA_F8F6F4_WS_TS_NOELECT N must be 64, 128, or 256");
    static_assert(a_major == cute::UMMA::Major::K,
                  "SM100_MMA_F8F6F4_WS_TS_NOELECT A from TMEM must be K-major");

    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];

    CUTE_HOST_DEVICE static void fma(uint32_t const& tmem_a,
                                     uint64_t const& desc_b,
                                     uint32_t const& tmem_c,
                                     uint32_t const& scaleC,
                                     uint64_t const& idescE) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p, "
            "0;\n\t"
            "}\n"
            :
            : "r"(tmem_c), "r"(tmem_a), "l"(desc_b),
              "r"(uint32_t(idescE >> 32)), "r"(scaleC));
    }
};

template <class a_type, class b_type, class c_type, int M, int N,
          cute::UMMA::Major a_major, cute::UMMA::Major b_major,
          cute::UMMA::ScaleIn a_neg = cute::UMMA::ScaleIn::One,
          cute::UMMA::ScaleIn b_neg = cute::UMMA::ScaleIn::One>
struct SM100_MMA_F8F6F4_WS_SS_NOELECT {
    static_assert(M == 32 || M == 64 || M == 128,
                  "SM100_MMA_F8F6F4_WS_SS_NOELECT M must be 32, 64, or 128");
    static_assert(N == 64 || N == 128 || N == 256,
                  "SM100_MMA_F8F6F4_WS_SS_NOELECT N must be 64, 128, or 256");

    using DRegisters = void;
    using ARegisters = uint64_t[1];
    using BRegisters = uint64_t[1];
    using CRegisters = uint32_t[1];

    CUTE_HOST_DEVICE static void fma(uint64_t const& desc_a,
                                     uint64_t const& desc_b,
                                     uint32_t const& tmem_c,
                                     uint32_t const& scaleC,
                                     uint64_t const& idescE) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p, "
            "0;\n\t"
            "}\n"
            :
            : "r"(tmem_c), "l"(desc_a), "l"(desc_b),
              "r"(uint32_t(idescE >> 32)), "r"(scaleC));
    }
};

}  // namespace halops::mla

namespace cute {
namespace UMMA {

template <class ValueType, class StorageType, int kFoldDegree>
struct wide_tmem_frg_elastic : tmem_frg_base {
    static_assert(sizeof_bits_v<ValueType> <= sizeof_bits_v<StorageType>,
                  "TMEM MMA allocations require StorageType >= ValueType.");

    template <class TmemShape>
    CUTE_HOST_DEVICE constexpr static auto make(TmemShape const& tmem_shape) {
        CUTE_STATIC_ASSERT_V(
            size(tmem_shape) * Int<int(sizeof_bits_v<StorageType>)>{} <=
                TMEM::MAX_CAPACITY_BITS{},
            "Requesting more TMEM than is available.");
        CUTE_STATIC_ASSERT_V(
            rank<0>(tmem_shape) == Int<2>{},
            "Expected post-partitioned shape ((M_MMA,N_MMA),...).");
        constexpr int R = decltype(rank(tmem_shape))::value;
        constexpr int M_MMA = decltype(size<0, 0>(tmem_shape))::value;
        constexpr int N_MMA = decltype(size<0, 1>(tmem_shape))::value;

        using COL_ADDR =
            C<sizeof_bits<StorageType>::value / sizeof_bits<ValueType>::value>;
        Layout tmem_restride =
            Layout<Shape<_128, _16384>, Stride<TMEM::DP<ValueType>, COL_ADDR>>{};
        Layout tmem_atom =
            Layout<Shape<Int<M_MMA>,
                         Shape<Int<N_MMA / kFoldDegree>, Int<kFoldDegree>>>,
                   Stride<_1, Stride<_128, Int<128 / kFoldDegree>>>>{};
        constexpr int tile_stride = (128 / M_MMA) / kFoldDegree;
        Layout tmem_logical_layout = tiled_product(
            tmem_atom,
            make_layout(take<1, R>(tmem_shape),
                        compact_col_major(take<1, R>(tmem_shape),
                                          Int<tile_stride>{})));

        return make_tensor(make_tmem_ptr<ValueType>(),
                           composition(tmem_restride, tmem_logical_layout));
    }
};

}  // namespace UMMA

template <class ValueType, class StorageType, int kFoldDegree>
struct MakeTensor<
    UMMA::wide_tmem_frg_elastic<ValueType, StorageType, kFoldDegree>> {
    template <class ShapeT>
    CUTE_HOST_DEVICE constexpr auto operator()(ShapeT const& tmem_shape) {
        return UMMA::wide_tmem_frg_elastic<ValueType, StorageType,
                                           kFoldDegree>::make(shape(tmem_shape));
    }
};

template <class ValueType, int kFoldDegree>
struct MakeTensor<
    UMMA::wide_tmem_frg_elastic<ValueType, uint32_t, kFoldDegree>> {
    template <class ShapeT>
    CUTE_HOST_DEVICE constexpr auto operator()(ShapeT const& tmem_shape) {
        return UMMA::wide_tmem_frg_elastic<ValueType, uint32_t,
                                           kFoldDegree>::make(shape(tmem_shape));
    }
};

template <class a_type, class b_type, class c_type, int M, int N,
          UMMA::Major a_major, UMMA::Major b_major, int kFoldDegreeA,
          UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg>
struct MMA_Traits<halops::mla::SM100_MMA_F8F6F4_WS_TS_NOELECT<
    a_type, b_type, c_type, M, N, a_major, b_major, kFoldDegreeA, a_neg,
    b_neg>> {
    using ValTypeD = c_type;
    using ValTypeA = a_type;
    using ValTypeB = b_type;
    using ValTypeC = c_type;
    static_assert(sizeof_bits_v<a_type> == 8 && sizeof_bits_v<b_type> == 8,
                  "SM100_MMA_F8F6F4_WS_TS_NOELECT requires 8-bit A and B");

    using FrgTypeA =
        UMMA::wide_tmem_frg_elastic<a_type, a_type, kFoldDegreeA>;
    using FrgTypeB = UMMA::smem_desc<b_major>;
    using FrgTypeC = UMMA::wide_tmem_frg_elastic<c_type, uint32_t, 128 / M>;

    static constexpr int K = 256 / sizeof_bits<ValTypeA>::value;

    using Shape_MNK = Shape<Int<M>, Int<N>, Int<K>>;
    using ThrID = Layout<_1>;
    using ALayout =
        Layout<Shape<_1, Shape<Int<M>, Int<K>>>,
               Stride<_0, Stride<_1, Int<M>>>>;
    using BLayout =
        Layout<Shape<_1, Shape<Int<N>, Int<K>>>,
               Stride<_0, Stride<_1, Int<N>>>>;
    using CLayout =
        Layout<Shape<_1, Shape<Int<M>, Int<N>>>,
               Stride<_0, Stride<_1, Int<M>>>>;

    UMMA::ScaleOut accumulate_ = UMMA::ScaleOut::One;
    UMMA::InstrDescriptor idesc_ =
        UMMA::make_instr_desc<a_type, b_type, c_type, M, N, a_major, b_major,
                              a_neg, b_neg>();

    template <class TD, class DLayout, class TA, class ALayout_, class TB,
              class BLayout_, class TC, class CLayout_>
    CUTE_HOST_DEVICE constexpr friend void mma_unpack(
        MMA_Traits const& traits, Tensor<TD, DLayout>& D,
        Tensor<TA, ALayout_> const& A, Tensor<TB, BLayout_> const& B,
        Tensor<TC, CLayout_> const& C) {
        uint32_t tmem_a = raw_pointer_cast(A.data());
        uint64_t desc_b = B[0];
        uint32_t tmem_c = raw_pointer_cast(D.data());
        uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);
        halops::mla::SM100_MMA_F8F6F4_WS_TS_NOELECT<
            a_type, b_type, c_type, M, N, a_major, b_major, kFoldDegreeA, a_neg,
            b_neg>::fma(tmem_a, desc_b, tmem_c, uint32_t(traits.accumulate_),
                        idesc);
    }
};

template <class a_type, class b_type, class c_type, int M, int N,
          UMMA::Major a_major, UMMA::Major b_major, UMMA::ScaleIn a_neg,
          UMMA::ScaleIn b_neg>
struct MMA_Traits<halops::mla::SM100_MMA_F8F6F4_WS_SS_NOELECT<
    a_type, b_type, c_type, M, N, a_major, b_major, a_neg, b_neg>> {
    using ValTypeD = c_type;
    using ValTypeA = a_type;
    using ValTypeB = b_type;
    using ValTypeC = c_type;
    static_assert(sizeof_bits_v<a_type> == 8 && sizeof_bits_v<b_type> == 8,
                  "SM100_MMA_F8F6F4_WS_SS_NOELECT requires 8-bit A and B");

    using FrgTypeA = UMMA::smem_desc<a_major>;
    using FrgTypeB = UMMA::smem_desc<b_major>;
    using FrgTypeC = UMMA::wide_tmem_frg_elastic<c_type, uint32_t, 128 / M>;

    static constexpr int K = 256 / sizeof_bits<ValTypeA>::value;

    using Shape_MNK = Shape<Int<M>, Int<N>, Int<K>>;
    using ThrID = Layout<_1>;
    using ALayout =
        Layout<Shape<_1, Shape<Int<M>, Int<K>>>,
               Stride<_0, Stride<_1, Int<M>>>>;
    using BLayout =
        Layout<Shape<_1, Shape<Int<N>, Int<K>>>,
               Stride<_0, Stride<_1, Int<N>>>>;
    using CLayout =
        Layout<Shape<_1, Shape<Int<M>, Int<N>>>,
               Stride<_0, Stride<_1, Int<M>>>>;

    UMMA::ScaleOut accumulate_ = UMMA::ScaleOut::One;
    UMMA::InstrDescriptor idesc_ =
        UMMA::make_instr_desc<a_type, b_type, c_type, M, N, a_major, b_major,
                              a_neg, b_neg>();

    template <class TD, class DLayout, class TA, class ALayout_, class TB,
              class BLayout_, class TC, class CLayout_>
    CUTE_HOST_DEVICE constexpr friend void mma_unpack(
        MMA_Traits const& traits, Tensor<TD, DLayout>& D,
        Tensor<TA, ALayout_> const& A, Tensor<TB, BLayout_> const& B,
        Tensor<TC, CLayout_> const& C) {
        uint64_t desc_a = A[0];
        uint64_t desc_b = B[0];
        uint32_t tmem_c = raw_pointer_cast(D.data());
        uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);
        halops::mla::SM100_MMA_F8F6F4_WS_SS_NOELECT<
            a_type, b_type, c_type, M, N, a_major, b_major, a_neg,
            b_neg>::fma(desc_a, desc_b, tmem_c, uint32_t(traits.accumulate_),
                        idesc);
    }
};

}  // namespace cute

namespace halops::mla::wide_sparse {

using e4m3 = cutlass::float_e4m3_t;

struct WideF8Config {
    static constexpr int kHeads = WideMlaDims::kHeads;          // 64
    static constexpr int kDimC = WideMlaDims::kDimC;            // 512
    static constexpr int kDimR = WideMlaDims::kDimLowrank;      // 128
    static constexpr int kDimRope = WideMlaDims::kDimRope;      // 64
    static constexpr int kDimV = WideMlaDims::kDimV;            // 640
    static constexpr int kDimQk = WideMlaDims::kDimQk;          // 704
    static constexpr int kQ8RowBytes = kDimQk;                  // 704 (44 * 16B)

    static constexpr int kBlockTopk = 64;
    static constexpr int kTileW = 128;
    static constexpr int kNumCTiles = kDimC / kTileW;           // 4

    static constexpr int kNumBufs = 3;
    static constexpr int kNumRawBufs = 2;
    static constexpr int kNumIndexBufs = 3;
    static constexpr int kNumThreads = 3 * KernelBase::ThreadsPerWarpGroup;

    static constexpr int kRawCodeStride = WideMlaDims::kFp4CodeBytes;      // 256
    static constexpr int kRopeCodeBytes = WideMlaDims::kFp4RopeCodeBytes;  // 32
    static constexpr int kRawZRowBytes = WideMlaDims::kRawZRowBytes;       // 144
    static constexpr int kRawZGroupStride =
        WideMlaDims::kRawZGroupSmemStride;                                 // 640

    static constexpr int kPExpOffset = 2;
    static constexpr float kLazyThreshold = 6.0f;
    static constexpr int kEMin = -15;
    static constexpr int kEMax = 24;

    static constexpr int kSoftmaxRegs = 224;
    static constexpr int kAuxRegs = 80;
    static constexpr int kDequantRegs = 200;
};

struct TmemColsF8 {
    static constexpr uint32_t kOC = 0;        //   0..256: O_c (512 fp32, fold 2)
    static constexpr uint32_t kOZ = 256;      // 256..320: O_z (128 fp32, fold 2)
    static constexpr uint32_t kQC = 320;      // 320..448: Q_c (512 e4m3, repl)
    static constexpr uint32_t kP = 448;       // 448..512: 2 x 32-col P ring
    static constexpr uint32_t kPStride = 32;  // 64 tokens / fold 2
    static constexpr uint32_t kTotal = Sm100::TmemColumns;
    static_assert(kP + 2 * kPStride == kTotal, "F8 TMEM column map mismatch");
};

using SmemLayoutQTileF8 = decltype(cute::tile_to_shape(
    cute::UMMA::Layout_K_SW128_Atom<e4m3>{},
    cute::Shape<cute::Int<WideF8Config::kHeads>,
                cute::Int<WideF8Config::kTileW>>{}));

using SmemLayoutQZF8 = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<e4m3>{},
                        cute::Shape<cute::Int<WideF8Config::kHeads>,
                                    cute::Int<WideF8Config::kDimR>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutQRopeF8 = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW64_Atom<e4m3>{},
                        cute::Shape<cute::Int<WideF8Config::kHeads>,
                                    cute::Int<WideF8Config::kDimRope>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutKCF8 = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<e4m3>{},
                        cute::Shape<cute::Int<WideF8Config::kBlockTopk>,
                                    cute::Int<WideF8Config::kDimC>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutKZF8 = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<e4m3>{},
                        cute::Shape<cute::Int<WideF8Config::kBlockTopk>,
                                    cute::Int<WideF8Config::kDimR>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutKRopeF8 = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW64_Atom<e4m3>{},
                        cute::Shape<cute::Int<WideF8Config::kBlockTopk>,
                                    cute::Int<WideF8Config::kDimRope>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutVCF8 = decltype(cute::composition(
    SmemLayoutKCF8{},
    cute::Layout<cute::Shape<cute::Int<WideF8Config::kDimC>,
                             cute::Int<WideF8Config::kBlockTopk>>,
                 cute::Stride<cute::Int<WideF8Config::kBlockTopk>,
                              cute::_1>>{}));

using SmemLayoutVZF8 = decltype(cute::composition(
    SmemLayoutKZF8{},
    cute::Layout<cute::Shape<cute::Int<WideF8Config::kDimR>,
                             cute::Int<WideF8Config::kBlockTopk>>,
                 cute::Stride<cute::Int<WideF8Config::kBlockTopk>,
                              cute::_1>>{}));

using SmemLayoutSF8 = decltype(cute::tile_to_shape(
    cute::UMMA::Layout_K_INTER_Atom<e4m3>{},
    cute::Shape<cute::Int<WideF8Config::kHeads>,
                cute::Int<WideF8Config::kBlockTopk>>{},
    cute::Step<cute::_1, cute::_2>{}));

using TiledMMA_QK_C_F8 = decltype(cute::make_tiled_mma(
    SM100_MMA_F8F6F4_WS_TS_NOELECT<
        e4m3, e4m3, float, WideF8Config::kHeads, WideF8Config::kBlockTopk,
        cute::UMMA::Major::K, cute::UMMA::Major::K>{}));

using TiledMMA_QK_SS_F8 = decltype(cute::make_tiled_mma(
    SM100_MMA_F8F6F4_WS_SS_NOELECT<
        e4m3, e4m3, float, WideF8Config::kHeads, WideF8Config::kBlockTopk,
        cute::UMMA::Major::K, cute::UMMA::Major::K>{}));

using TiledMMA_PV_C_F8 = decltype(cute::make_tiled_mma(
    SM100_MMA_F8F6F4_WS_SS_NOELECT<
        e4m3, e4m3, float, WideF8Config::kHeads, 256,
        cute::UMMA::Major::K, cute::UMMA::Major::MN>{}));

using TiledMMA_PV_Z_F8 = decltype(cute::make_tiled_mma(
    SM100_MMA_F8F6F4_WS_SS_NOELECT<
        e4m3, e4m3, float, WideF8Config::kHeads, 128,
        cute::UMMA::Major::K, cute::UMMA::Major::MN>{}));

struct alignas(16) WideFp4ScaleRawF8 {
    alignas(16) uint32_t s[WideF8Config::kBlockTopk][8];
    float g[WideF8Config::kBlockTopk];
    uint32_t rope_s[WideF8Config::kBlockTopk];
};

template <Fp4LowrankMode kMode>
struct WideRawZStorageF8 {
    static constexpr int kStages = 2;
    static constexpr int kStageBytes =
        (WideF8Config::kBlockTopk / Sm100::Gather4Rows) *
        WideF8Config::kRawZGroupStride;  // 10240 B
    alignas(128) uint8_t buf[kStages][kStageBytes];
};

template <>
struct WideRawZStorageF8<Fp4LowrankMode::kBf16> {
    static constexpr int kStages = 1;
    static constexpr int kStageBytes =
        WideF8Config::kBlockTopk * WideF8Config::kDimR * sizeof(bf16);  // 16 KB
    alignas(128) uint8_t buf[kStages][kStageBytes];
};

template <Fp4LowrankMode kMode>
struct alignas(1024) DecodeFp4F8SharedStorage {
    static constexpr int kNumBufs = WideF8Config::kNumBufs;
    static constexpr int kNumRawBufs = WideF8Config::kNumRawBufs;
    static constexpr int kNumZRawBufs = WideRawZStorageF8<kMode>::kStages;
    static constexpr int kNumIndexBufs = WideF8Config::kNumIndexBufs;

    union {
        struct {
            alignas(1024) e4m3 tile_c[kNumBufs]
                                     [WideF8Config::kBlockTopk *
                                      WideF8Config::kDimC];
            alignas(1024) e4m3 tile_z[kNumBufs]
                                     [WideF8Config::kBlockTopk *
                                      WideF8Config::kDimR];
            alignas(1024) e4m3 tile_rope[kNumBufs]
                                        [WideF8Config::kBlockTopk *
                                         WideF8Config::kDimRope];
        } kv;
        struct {
            alignas(1024) e4m3 pad[2 * WideF8Config::kBlockTopk *
                                   WideF8Config::kDimC];
            alignas(1024) e4m3 q_c[WideF8Config::kHeads * WideF8Config::kDimC];
        } q_init;
        struct {
            alignas(1024) bf16 o_buf[WideF8Config::kHeads *
                                     WideF8Config::kDimV];
        } o_epi;
    } u;

    alignas(128) uint8_t raw_codes[kNumRawBufs]
                                  [WideF8Config::kBlockTopk *
                                   WideF8Config::kRawCodeStride];
    alignas(128) uint32_t raw_rope[kNumRawBufs][WideF8Config::kBlockTopk]
                                  [WideF8Config::kRopeCodeBytes / 4];
    WideRawZStorageF8<kMode> raw_z;

    alignas(1024) e4m3 sQ_z[WideF8Config::kHeads * WideF8Config::kDimR];
    alignas(1024) e4m3 sQ_rope[WideF8Config::kHeads * WideF8Config::kDimRope];
    alignas(128) e4m3 sS[kNumBufs]
                        [WideF8Config::kHeads * WideF8Config::kBlockTopk];

    WideFp4ScaleRawF8 fp4_sc[kNumIndexBufs];
    alignas(16) int tma_coord[kNumIndexBufs][WideF8Config::kBlockTopk];
    alignas(16) uint32_t valid_mask[kNumIndexBufs][2];
    alignas(16) float rowwise_max_buf[2][KernelBase::ThreadsPerWarpGroup];
    alignas(16) int blk_exp[kNumBufs];
    alignas(16) float wg2_zmax[4];
    uint32_t tmem_start_addr;

    TransacBar bar_last_store_done;
    TransacBar bar_q_tma;
    TransacBar bar_q_utccp;

    TransacBar bar_coord_ready[kNumIndexBufs];
    TransacBar bar_scale_ready[kNumIndexBufs];
    TransacBar bar_coord_free[kNumIndexBufs];

    TransacBar bar_raw_ready[kNumRawBufs];
    TransacBar bar_raw_free[kNumRawBufs];
    TransacBar bar_z_raw_ready[kNumZRawBufs];
    TransacBar bar_z_raw_free[kNumZRawBufs];

    TransacBar bar_deq_ready[kNumBufs];
    TransacBar bar_qk_done[kNumBufs];
    TransacBar bar_so_ready[kNumBufs];
    TransacBar bar_sv_done[kNumBufs];
};

static_assert(sizeof(DecodeFp4F8SharedStorage<Fp4LowrankMode::kBf16>) <=
                  Sm100::SmemPerCtaMax,
              "DecodeFp4F8SharedStorage<kBf16> exceeds SM100 227 KB limit");
static_assert(sizeof(DecodeFp4F8SharedStorage<Fp4LowrankMode::kFp8Tma>) <=
                  Sm100::SmemPerCtaMax,
              "DecodeFp4F8SharedStorage<kFp8Tma> exceeds SM100 227 KB limit");
static_assert(sizeof(DecodeFp4F8SharedStorage<Fp4LowrankMode::kFp8Ldg>) <=
                  Sm100::SmemPerCtaMax,
              "DecodeFp4F8SharedStorage<kFp8Ldg> exceeds SM100 227 KB limit");

// ---------------------------------------------------------------------------
// Q prequant kernel: [T, 64, 704] (or q_cz [T, 64, 640] + q_rope [T, 64, 64])
// -> q8 [T * 64, 704] e4m3 (with H64 applied to q_rope) + q_scale [T * 64] f32.
// ---------------------------------------------------------------------------

struct WideQPrequantParams {
    const bf16* q_ptr;
    const bf16* q_rope_ptr;
    uint8_t* q8_ptr;
    float* q_scale_ptr;
    int64_t q_stride_t;
    int64_t q_stride_h;
    int64_t qr_stride_t;
    int64_t qr_stride_h;
    float sm_scale_log2;
    int T;
};

__global__ void __launch_bounds__(256, 1)
    wide_q_prequant_kernel(const __grid_constant__ WideQPrequantParams p) {
    halops::pdl_wait();
    const int tok = blockIdx.x;
    const int head = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (tok >= p.T || head >= WideF8Config::kHeads) return;

    const bf16* q_row = p.q_ptr + tok * p.q_stride_t + head * p.q_stride_h;
    const bf16* qr_row =
        (p.q_rope_ptr != nullptr)
            ? (p.q_rope_ptr + tok * p.qr_stride_t + head * p.qr_stride_h)
            : (q_row + WideF8Config::kDimV);

    const uint4 vc0 = __ldg(reinterpret_cast<const uint4*>(q_row + lane * 8));
    const uint4 vc1 =
        __ldg(reinterpret_cast<const uint4*>(q_row + 256 + lane * 8));
    const uint2 vz =
        __ldg(reinterpret_cast<const uint2*>(q_row + 512 + lane * 4));
    const __nv_bfloat162 r_in =
        __ldg(reinterpret_cast<const __nv_bfloat162*>(qr_row) + lane);

    const float2 r_rot = fp4_hadamard64(__bfloat1622float2(r_in), lane);
    const __nv_bfloat162 r_bf2 = __float22bfloat162_rn(r_rot);
    const uint32_t rope_pair = *reinterpret_cast<const uint32_t*>(&r_bf2);

    uint32_t mx2 = rope_pair & 0x7fff7fffu;
    mx2 = __vmaxu2(mx2, vc0.x & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc0.y & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc0.z & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc0.w & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc1.x & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc1.y & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc1.z & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vc1.w & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vz.x & 0x7fff7fffu);
    mx2 = __vmaxu2(mx2, vz.y & 0x7fff7fffu);

    const uint32_t mx =
        __reduce_max_sync(0xffffffffu, max(mx2 & 0xffffu, mx2 >> 16));
    const float amax = __uint_as_float(mx << 16);
    const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;

    const int64_t out_row =
        static_cast<int64_t>(tok) * WideF8Config::kHeads + head;
    if (lane == 0) {
        p.q_scale_ptr[out_row] =
            __fmul_rn((amax > 0.0f) ? __fdiv_rn(amax, 448.0f) : 1.0f,
                      p.sm_scale_log2);
    }

    auto pack_bf16x4_to_e4m3x4 = [&](uint32_t w0, uint32_t w1) -> uint32_t {
        const float2 f0{__fmul_rn(__uint_as_float(w0 << 16), inv),
                        __fmul_rn(__uint_as_float(w0 & 0xffff0000u), inv)};
        const float2 f1{__fmul_rn(__uint_as_float(w1 << 16), inv),
                        __fmul_rn(__uint_as_float(w1 & 0xffff0000u), inv)};
        const __nv_fp8x2_storage_t e0 =
            __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t e1 =
            __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    };

    uint8_t* out = p.q8_ptr + out_row * WideF8Config::kQ8RowBytes;
    *reinterpret_cast<uint2*>(out + lane * 8) =
        uint2{pack_bf16x4_to_e4m3x4(vc0.x, vc0.y),
              pack_bf16x4_to_e4m3x4(vc0.z, vc0.w)};
    *reinterpret_cast<uint2*>(out + 256 + lane * 8) =
        uint2{pack_bf16x4_to_e4m3x4(vc1.x, vc1.y),
              pack_bf16x4_to_e4m3x4(vc1.z, vc1.w)};
    *reinterpret_cast<uint32_t*>(out + 512 + lane * 4) =
        pack_bf16x4_to_e4m3x4(vz.x, vz.y);

    const float2 r_scaled{
        __fmul_rn(__uint_as_float(rope_pair << 16), inv),
        __fmul_rn(__uint_as_float(rope_pair & 0xffff0000u), inv)};
    reinterpret_cast<uint16_t*>(out + 640)[lane] =
        __nv_cvt_float2_to_fp8x2(r_scaled, __NV_SATFINITE, __NV_E4M3);
    halops::pdl_trigger();
}

// ---------------------------------------------------------------------------
// Device helpers for FP4/FP8/BF16 -> unified block-scaled e4m3 tiles
// ---------------------------------------------------------------------------

CUTE_DEVICE float f8_e4m3_byte_to_f32(uint32_t s) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
        : "=r"(h2)
        : "h"(static_cast<uint16_t>(s & 0xffu)));
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xffffu)));
}

CUTE_DEVICE void f8_tma_load_2d(const CUtensorMap* desc, TransacBar& bar,
                                void* smem_ptr, int x, int y) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::"
        "complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
        :
        : "r"(cute::cast_smem_ptr_to_uint(smem_ptr)), "l"(desc),
          "r"(cute::cast_smem_ptr_to_uint(&bar)), "r"(x), "r"(y)
        : "memory");
}

// 8x e2m1 packed in 32b * f16x2 scale -> 8x e4m3 (two 32b words).
CUTE_DEVICE void f8_cvt_fp4x8_to_e4m3x8(uint32_t raw, uint32_t scale_f16x2,
                                        uint32_t& o0, uint32_t& o1) {
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 h0, h1, h2, h3;\n\t"
        ".reg .b16 e0, e1, e2, e3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
        "mul.rn.f16x2 h0, h0, %3;\n\t"
        "mul.rn.f16x2 h1, h1, %3;\n\t"
        "mul.rn.f16x2 h2, h2, %3;\n\t"
        "mul.rn.f16x2 h3, h3, %3;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;\n\t"
        "mov.b32 %0, {e0, e1};\n\t"
        "mov.b32 %1, {e2, e3};\n\t"
        "}\n"
        : "=r"(o0), "=r"(o1)
        : "r"(raw), "r"(scale_f16x2));
}

// 4x e4m3 packed in 32b * fp32 scale -> 4x e4m3 packed in 32b.
CUTE_DEVICE uint32_t f8_rescale_e4m3x4(uint32_t raw4, float scale_f32) {
    uint32_t h0, h1;
    asm("{\n\t"
        ".reg .b16 s0, s1;\n\t"
        "mov.b32 {s0, s1}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, s0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, s1;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1)
        : "r"(raw4));
    const float2 sc2{scale_f32, scale_f32};
    const float2 f0 =
        mul_rn_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h0)), sc2);
    const float2 f1 =
        mul_rn_f32x2(__half22float2(*reinterpret_cast<const __half2*>(&h1)), sc2);
    const __nv_fp8x2_storage_t e0 =
        __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t e1 =
        __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

// 4x bf16 (two 32b words) * fp32 scale -> 4x e4m3 packed in 32b.
CUTE_DEVICE uint32_t f8_cvt_bf16x4_to_e4m3x4(uint32_t w0, uint32_t w1,
                                             float scale_f32) {
    const float2 f0{__fmul_rn(__uint_as_float(w0 << 16), scale_f32),
                    __fmul_rn(__uint_as_float(w0 & 0xffff0000u), scale_f32)};
    const float2 f1{__fmul_rn(__uint_as_float(w1 << 16), scale_f32),
                    __fmul_rn(__uint_as_float(w1 & 0xffff0000u), scale_f32)};
    const __nv_fp8x2_storage_t e0 =
        __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t e1 =
        __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

// ---------------------------------------------------------------------------
// Main SM100 FP8 TensorCore MMA Wide Sparse MLA FP4 Decode Kernel
// ---------------------------------------------------------------------------

template <bool kEvictFirst = false,
          Fp4LowrankMode kMode = Fp4LowrankMode::kFp8Tma>
__global__ void __launch_bounds__(WideF8Config::kNumThreads, 1, 1)
    decode_wide_sparse_mla_fp4_f8mma_kernel(
        const __grid_constant__ DecodeFp4F8Params params) {
    static constexpr int kNumBufs = WideF8Config::kNumBufs;
    static constexpr int kNumRawBufs = WideF8Config::kNumRawBufs;
    static constexpr int kNumZRawBufs = WideRawZStorageF8<kMode>::kStages;
    static constexpr int kNumIndexBufs = WideF8Config::kNumIndexBufs;
    static constexpr int kHeads = WideF8Config::kHeads;
    static constexpr int kDimC = WideF8Config::kDimC;
    static constexpr int kDimR = WideF8Config::kDimR;
    static constexpr int kBlockTopk = WideF8Config::kBlockTopk;
    static constexpr int kRawCodeStride = WideF8Config::kRawCodeStride;
    static constexpr int kRopeCodeBytes = WideF8Config::kRopeCodeBytes;
    static constexpr int kRawZRowBytes = WideF8Config::kRawZRowBytes;
    static constexpr int kRawZGroupStride = WideF8Config::kRawZGroupStride;
    static constexpr bool kIsFp8Tma = (kMode == Fp4LowrankMode::kFp8Tma);
    static constexpr bool kIsFp8Ldg = (kMode == Fp4LowrankMode::kFp8Ldg);
    static constexpr bool kIsBf16 = (kMode == Fp4LowrankMode::kBf16);
    static constexpr int64_t kKvHint =
        kEvictFirst
            ? static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST)
            : static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_id = blockIdx.x;

    const int g_start =
        cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    extern __shared__ char smem_raw[];
    auto& smem = *reinterpret_cast<DecodeFp4F8SharedStorage<kMode>*>(smem_raw);

    if (warp_idx == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_codes);
            cute::prefetch_tma_descriptor(&params.tmap_k_rope_codes);
            if constexpr (kIsBf16 || kIsFp8Tma) {
                cute::prefetch_tma_descriptor(&params.tmap_z);
            }
            cute::prefetch_tma_descriptor(&params.tmap_o);
            if (params.o_accum_ptr != nullptr) {
                cute::prefetch_tma_descriptor(&params.tmap_o_accum);
            }
            cute::prefetch_tma_descriptor(&params.tmap_q_cz);
            cute::prefetch_tma_descriptor(&params.tmap_q_rope);

            smem.bar_last_store_done.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_q_tma.init(1);
            smem.bar_q_utccp.init(1);
            for (int s = 0; s < kNumIndexBufs; ++s) {
                smem.bar_coord_ready[s].init(KernelBase::WarpSize);
                smem.bar_scale_ready[s].init(KernelBase::WarpSize);
                // Consumers: Warp 5 (1) + Warp 6 (1) + WG0 (128) + WG2 (128).
                smem.bar_coord_free[s].init(
                    2 + 2 * KernelBase::ThreadsPerWarpGroup);
            }
            for (int s = 0; s < kNumRawBufs; ++s) {
                smem.bar_raw_ready[s].init(1);
                smem.bar_raw_free[s].init(KernelBase::ThreadsPerWarpGroup);
            }
            for (int s = 0; s < kNumZRawBufs; ++s) {
                smem.bar_z_raw_ready[s].init(
                    kIsFp8Ldg ? KernelBase::WarpSize : 1);
                smem.bar_z_raw_free[s].init(KernelBase::ThreadsPerWarpGroup);
            }
            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_deq_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_qk_done[s].init(1);
                smem.bar_so_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_sv_done[s].init(1);
            }
            cutlass::arch::fence_barrier_init();
        }
        cute::TMEM::Allocator1Sm().allocate(TmemColsF8::kTotal,
                                            &smem.tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
    }
    halops::pdl_wait();
    __syncthreads();

    if (wg_idx == 0) {
        // WG0 (Warps 0..3): Single-rail shifted online softmax + O rescale +
        // shared BF16 / split-KV TMA epilogue.
        cutlass::arch::warpgroup_reg_alloc<WideF8Config::kSoftmaxRegs>();
        const int local_tid = threadIdx.x & 127;
        const int l_warp = cutlass::canonical_warp_idx_sync();
        const int my_head = local_tid & 63;
        const int sS_offset =
            my_head * 16 + (l_warp >> 1) * 2 * (kHeads * 16);
        const float attn_sink =
            (params.sink_ptr == nullptr)
                ? -CUDART_INF_F
                : (__ldg(params.sink_ptr + my_head) * CUDART_L2E_F);

        RingState<kNumBufs> r_buf;
        RingState<kNumIndexBufs> r_idx;
        int tok_iter = 0;

        for_each_tok<true, kBlockTopk>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                const float q_mult = params.q_scale_ptr
                    [static_cast<int64_t>(job.tok) * kHeads + my_head];
                if (tok_iter > 0) {
                    cute::tma_store_wait<0>();
                }
                ++tok_iter;
                smem.bar_last_store_done.arrive();

                float mi = WideMlaDims::kMaxInitVal;
                float li = 0.0f;
                float real_mi = -CUDART_INF_F;
                int xpar = 0;

                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r_buf.idx();
                    const bool bp = r_buf.phase();
                    const int ist = r_idx.idx();
                    const bool ibp = r_idx.phase();

                    smem.bar_coord_ready[ist].wait(ibp);
                    const uint32_t vmask32 = smem.valid_mask[ist][l_warp >> 1];
                    smem.bar_coord_free[ist].arrive();
                    r_idx.step();

                    smem.bar_qk_done[st].wait(bp);
                    smem.bar_deq_ready[st].wait(bp);
                    tcgen05_after_thread_sync();

                    float p[32];
                    tmem_ld_32dp32bNx<32>(
                        TmemColsF8::kP + (b & 1) * TmemColsF8::kPStride, p);
                    cutlass::arch::fence_view_async_tmem_load();
                    tcgen05_before_thread_sync();

                    float max0 = -CUDART_INF_F;
                    float max1 = -CUDART_INF_F;
                    CUTE_UNROLL
                    for (int i = 0; i < 16; ++i) {
                        if (!((vmask32 >> i) & 1u)) p[i] = -CUDART_INF_F;
                        if (!((vmask32 >> (i + 16)) & 1u))
                            p[i + 16] = -CUDART_INF_F;
                        max0 = fmaxf(max0, p[i]);
                        max1 = fmaxf(max1, p[i + 16]);
                    }
                    const float raw_max = fmaxf(max0, max1);

                    const int blk_e = smem.blk_exp[st];
                    const float mult =
                        q_mult * __int_as_float((127 + blk_e) << 23);
                    float cur_max =
                        (raw_max == -CUDART_INF_F)
                            ? -CUDART_INF_F
                            : fma_rn_f32(raw_max, mult,
                                         static_cast<float>(blk_e));

                    smem.rowwise_max_buf[xpar][local_tid] = cur_max;
                    NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                              NamedBarIds::kWg0Sync);
                    cur_max =
                        fmaxf(cur_max, smem.rowwise_max_buf[xpar][local_tid ^ 64]);
                    xpar ^= 1;
                    real_mi = fmaxf(real_mi, cur_max);

                    const bool should_scale_o = __any_sync(
                        0xffffffffu,
                        cur_max - mi > WideF8Config::kLazyThreshold);
                    float new_max = mi;
                    float alpha = 1.0f;
                    if (should_scale_o) {
                        new_max = fmaxf(cur_max, mi);
                        alpha = exp2f(mi - new_max);
                    }
                    mi = new_max;

                    const float bias =
                        static_cast<float>(blk_e + WideF8Config::kPExpOffset) -
                        new_max;
                    const float2 mult2{mult, mult};
                    const float2 bias2{bias, bias};
                    float2 sum2{0.0f, 0.0f};
                    uint32_t pw[8];
                    CUTE_UNROLL
                    for (int i = 0; i < 16; i += 2) {
                        float2 d0 = fma_rn_f32x2(
                            float2{p[i * 2 + 0], p[i * 2 + 1]}, mult2, bias2);
                        float2 d1 = fma_rn_f32x2(
                            float2{p[i * 2 + 2], p[i * 2 + 3]}, mult2, bias2);
                        d0.x = exp2f(d0.x);
                        d0.y = exp2f(d0.y);
                        d1.x = exp2f(d1.x);
                        d1.y = exp2f(d1.y);
                        sum2 = add_rn_f32x2(sum2, d0);
                        sum2 = add_rn_f32x2(sum2, d1);
                        const __nv_fp8x2_storage_t e0 =
                            __nv_cvt_float2_to_fp8x2(d0, __NV_SATFINITE,
                                                     __NV_E4M3);
                        const __nv_fp8x2_storage_t e1 =
                            __nv_cvt_float2_to_fp8x2(d1, __NV_SATFINITE,
                                                     __NV_E4M3);
                        pw[i >> 1] = static_cast<uint32_t>(e0) |
                                     (static_cast<uint32_t>(e1) << 16);
                    }
                    li = fmaf(
                        li, alpha,
                        (sum2.x + sum2.y) *
                            __int_as_float(
                                (127 - blk_e - WideF8Config::kPExpOffset)
                                << 23));

                    e4m3* sS_base = &smem.sS[st][0] + sS_offset;
                    *reinterpret_cast<uint4*>(sS_base) =
                        *reinterpret_cast<const uint4*>(pw + 0);
                    *reinterpret_cast<uint4*>(sS_base + kHeads * 16) =
                        *reinterpret_cast<const uint4*>(pw + 4);

                    if (b > 0 && should_scale_o) {
                        smem.bar_sv_done[r_buf.prev_idx()].wait(
                            r_buf.prev_phase());
                        tcgen05_after_thread_sync();
                        rescale_o_all(alpha);
                        tcgen05_before_thread_sync();
                    }

                    cutlass::arch::fence_view_async_shared();
                    smem.bar_so_ready[st].arrive();
                    r_buf.step();
                }

                if (real_mi == -CUDART_INF_F) {
                    li = 0.0f;
                    mi = -CUDART_INF_F;
                }
                smem.rowwise_max_buf[xpar][local_tid] = li;
                NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                          NamedBarIds::kWg0Sync);
                li += smem.rowwise_max_buf[xpar][local_tid ^ 64];

                if (!job.is_no_split && local_tid < kHeads) {
                    const float lse =
                        (li > 0.0f) ? (mi + log2f(li)) : -CUDART_INF_F;
                    params.lse_accum_ptr[static_cast<int64_t>(job.accum_slot) *
                                             kHeads +
                                         local_tid] = lse;
                }

                smem.bar_sv_done[r_buf.prev_idx()].wait(r_buf.prev_phase());
                tcgen05_after_thread_sync();

                if (job.is_last_tok) {
                    halops::pdl_trigger();
                }

                constexpr float kOUnscale =
                    1.0f / static_cast<float>(1 << WideF8Config::kPExpOffset);
                float o_scale = 0.0f;
                if (li > 0.0f) {
                    if (job.is_no_split && attn_sink > -CUDART_INF_F) {
                        const float ms = fmaxf(mi, attn_sink);
                        const float d =
                            li * exp2f(mi - ms) + exp2f(attn_sink - ms);
                        o_scale = (kOUnscale * exp2f(mi - ms)) / d;
                    } else {
                        o_scale = __fdividef(kOUnscale, li);
                    }
                }
                const float2 sf{o_scale, o_scale};
                float2 o[32];

                const CUtensorMap* tmap_dst =
                    job.is_no_split ? &params.tmap_o : &params.tmap_o_accum;
                const int dst_tok_idx =
                    job.is_no_split ? job.tok : job.accum_slot;

                auto sO = cute::make_tensor(
                    cute::make_smem_ptr(smem.u.o_epi.o_buf), SmemLayoutOBuf{});
                uint32_t sO_c_addr[8];
                uint32_t sO_z_addr[8];
                CUTE_UNROLL
                for (int j = 0; j < 8; ++j) {
                    sO_c_addr[j] = cute::cast_smem_ptr_to_uint(
                        &sO(my_head, (local_tid >> 6) * 128 + j * 8));
                    sO_z_addr[j] = cute::cast_smem_ptr_to_uint(
                        &sO(my_head, 512 + (local_tid >> 6) * 64 + j * 8));
                }

                CUTE_NO_UNROLL
                for (int ch = 0; ch < 5; ++ch) {
                    tmem_ld_32dp32bNx<64>(ch * 64, o);
                    cutlass::arch::fence_view_async_tmem_load();
                    if (ch == 4) {
                        tcgen05_before_thread_sync();
                    }
                    if (ch < 4) {
                        const uint32_t col_byte_off = static_cast<uint32_t>(
                            ((ch >= 2 ? 256 : 0) + (ch & 1) * 64) * kHeads *
                            sizeof(bf16));
                        CUTE_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            __nv_bfloat162 ob4[4];
                            CUTE_UNROLL
                            for (int k = 0; k < 4; ++k) {
                                ob4[k] = __float22bfloat162_rn(
                                    mul_rn_f32x2(o[j * 4 + k], sf));
                            }
                            smem_st_128b(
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
                                    mul_rn_f32x2(o[j * 4 + k], sf));
                            }
                            smem_st_128b(
                                sO_z_addr[j],
                                *reinterpret_cast<const __int128_t*>(ob4));
                        }
                    }
                    cutlass::arch::fence_view_async_shared();
                    NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                              NamedBarIds::kWg0Sync);
                    if (l_warp < 2 && cute::elect_one_sync()) {
                        const int tile_col =
                            (ch < 4) ? ((ch >= 2 ? 256 : 0) + (ch & 1) * 64 +
                                        l_warp * 128)
                                     : (512 + l_warp * 64);
                        cute::SM90_TMA_STORE_3D::copy(
                            tmap_dst,
                            smem.u.o_epi.o_buf + tile_col * kHeads, tile_col, 0,
                            dst_tok_idx);
                    }
                }
                cute::tma_store_arrive();
            });

        if (tok_iter > 0) {
            bulk_wait_all();
        }
        NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                  NamedBarIds::kWg0Sync);
        if (l_warp == 0) {
            cute::TMEM::Allocator1Sm().free(smem.tmem_start_addr,
                                            TmemColsF8::kTotal);
        }

    } else if (wg_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<WideF8Config::kAuxRegs>();
        const int w = cutlass::canonical_warp_idx_sync();
        const int lane_idx = threadIdx.x & 31;

        if (w == 4 && cute::elect_one_sync()) {
            // Warp 4: Prequantized Q TMA + UTCCP (Q_c -> TMEM) + overlapped
            // QK(n+1) / PV(n) FP8 TensorCore UMMA pipeline.
            TiledMMA_QK_C_F8 mma_qk_c;
            TiledMMA_QK_SS_F8 mma_qk_ss;
            TiledMMA_PV_C_F8 mma_pv_c;
            TiledMMA_PV_Z_F8 mma_pv_z;

            auto tP = cute::partition_fragment_C(
                mma_qk_c,
                cute::Shape<cute::Int<kHeads>, cute::Int<kBlockTopk>>{});
            auto tO_c = cute::partition_fragment_C(
                mma_pv_c, cute::Shape<cute::Int<kHeads>, cute::Int<kDimC>>{});
            auto tO_z = cute::partition_fragment_C(
                mma_pv_z, cute::Shape<cute::Int<kHeads>, cute::Int<kDimR>>{});
            tO_c.data().get() = TmemColsF8::kOC;
            tO_z.data().get() = TmemColsF8::kOZ;

            auto tQ_c = mma_qk_c.get_slice(cute::_0{})
                            .make_fragment_A(cute::partition_shape_A(
                                mma_qk_c, cute::Shape<cute::Int<kHeads>,
                                                      cute::Int<kDimC>>{}));
            tQ_c.data().get() = TmemColsF8::kQC;

            auto sQ_z = cute::make_tensor(cute::make_smem_ptr(smem.sQ_z),
                                          SmemLayoutQZF8{});
            auto sQ_rope = cute::make_tensor(cute::make_smem_ptr(smem.sQ_rope),
                                             SmemLayoutQRopeF8{});
            cute::UMMA::SmemDescriptor sQ_c_desc =
                cute::UMMA::make_umma_desc<cute::UMMA::Major::K>(
                    cute::make_tensor(cute::make_smem_ptr(smem.u.q_init.q_c),
                                      SmemLayoutQTileF8{}));

            RingState<kNumBufs> r_qk;
            RingState<kNumBufs> r_pv;

            auto issue_qk = [&](int local_b) {
                const int st = r_qk.idx();
                const bool bp = r_qk.phase();
                smem.bar_deq_ready[st].wait(bp);
                tcgen05_after_thread_sync();

                tP.data().get() =
                    TmemColsF8::kP + (local_b & 1) * TmemColsF8::kPStride;
                auto sK_c = cute::make_tensor(
                    cute::make_smem_ptr(smem.u.kv.tile_c[st]),
                    SmemLayoutKCF8{});
                auto sK_z = cute::make_tensor(
                    cute::make_smem_ptr(smem.u.kv.tile_z[st]),
                    SmemLayoutKZF8{});
                auto sK_rp = cute::make_tensor(
                    cute::make_smem_ptr(smem.u.kv.tile_rope[st]),
                    SmemLayoutKRopeF8{});

                umma_ts(mma_qk_c, tQ_c, sK_c, tP, true);
                umma_ss(mma_qk_ss, sQ_z, sK_z, tP, false);
                umma_ss(mma_qk_ss, sQ_rope, sK_rp, tP, false);
                umma_arrive_noelect(smem.bar_qk_done[st]);
                r_qk.step();
            };

            for_each_tok<true, kBlockTopk>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    smem.bar_last_store_done.wait(job.tok_phase);

                    const int row0 = job.tok * kHeads;
                    CUTE_UNROLL
                    for (int t = 0; t < WideF8Config::kNumCTiles; ++t) {
                        f8_tma_load_2d(
                            &params.tmap_q_cz, smem.bar_q_tma,
                            smem.u.q_init.q_c + t * (kHeads * WideF8Config::kTileW),
                            t * WideF8Config::kTileW, row0);
                    }
                    f8_tma_load_2d(&params.tmap_q_cz, smem.bar_q_tma,
                                   smem.sQ_z, kDimC, row0);
                    f8_tma_load_2d(&params.tmap_q_rope, smem.bar_q_tma,
                                   smem.sQ_rope, kDimC + kDimR, row0);
                    smem.bar_q_tma.arrive_and_expect_tx(
                        kHeads * WideF8Config::kDimQk);

                    smem.bar_q_tma.wait(job.tok_phase);
                    tcgen05_after_thread_sync();

                    CUTE_UNROLL
                    for (int t = 0; t < WideF8Config::kNumCTiles; ++t) {
                        CUTE_UNROLL
                        for (int sub = 0; sub < 8; ++sub) {
                            cute::SM100_UTCCP_2x64dp128bitlw0213_1cta::copy(
                                sQ_c_desc +
                                    (t * (kHeads * WideF8Config::kTileW) +
                                     sub * 16) /
                                        16,
                                TmemColsF8::kQC + t * 32 + sub * 4);
                        }
                    }
                    umma_arrive_noelect(smem.bar_q_utccp);
                    smem.bar_q_utccp.wait(job.tok_phase);
                    tcgen05_after_thread_sync();

                    const int num_b = job.end_b - job.start_b;
                    issue_qk(0);
                    if (1 < num_b) {
                        issue_qk(1);
                    }

                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int pst = r_pv.idx();
                        const bool pbp = r_pv.phase();
                        smem.bar_so_ready[pst].wait(pbp);
                        tcgen05_after_thread_sync();

                        auto sS_t = cute::make_tensor(
                            cute::make_smem_ptr(smem.sS[pst]),
                            SmemLayoutSF8{});
                        auto sV_c = cute::make_tensor(
                            cute::make_smem_ptr(smem.u.kv.tile_c[pst]),
                            SmemLayoutVCF8{});
                        auto sV_z = cute::make_tensor(
                            cute::make_smem_ptr(smem.u.kv.tile_z[pst]),
                            SmemLayoutVZF8{});

                        umma_ss(mma_pv_c, sS_t, sV_c, tO_c, b == 0);
                        umma_ss(mma_pv_z, sS_t, sV_z, tO_z, b == 0);
                        umma_arrive_noelect(smem.bar_sv_done[pst]);

                        if (b + 2 < num_b) {
                            issue_qk(b + 2);
                        }
                        r_pv.step();
                    }
                });

        } else if (w == 5 && cute::elect_one_sync()) {
            // Warp 5: TMA gather4 of k_codes (256 B/row) + k_rope_codes (32 B).
            RingState<kNumRawBufs> r_raw;
            RingState<kNumIndexBufs> r_idx;
            for_each_tok<true, kBlockTopk>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int num_b = job.end_b - job.start_b;
                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int rst = r_raw.idx();
                        const bool rbp = r_raw.phase();
                        const int ist = r_idx.idx();
                        const bool ibp = r_idx.phase();

                        smem.bar_coord_ready[ist].wait(ibp);
                        if (r_raw.count >= kNumRawBufs) {
                            smem.bar_raw_free[rst].wait(!rbp);
                        }

                        uint8_t* codes_dst = smem.raw_codes[rst];
                        uint8_t* rope_dst =
                            reinterpret_cast<uint8_t*>(smem.raw_rope[rst]);
                        int4 cur_r4 = *reinterpret_cast<const int4*>(
                            &smem.tma_coord[ist][0]);
                        int4 nxt_r4{};
                        CUTE_UNROLL
                        for (int row = 0; row < kBlockTopk;
                             row += Sm100::Gather4Rows) {
                            if (row + Sm100::Gather4Rows < kBlockTopk) {
                                nxt_r4 = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord
                                         [ist][row + Sm100::Gather4Rows]);
                            }
                            tma_gather4(&params.tmap_k_codes,
                                        smem.bar_raw_ready[rst],
                                        codes_dst + row * kRawCodeStride, 0,
                                        cur_r4, kKvHint);
                            tma_gather4(&params.tmap_k_rope_codes,
                                        smem.bar_raw_ready[rst],
                                        rope_dst + row * kRopeCodeBytes, 0,
                                        cur_r4, kKvHint);
                            cur_r4 = nxt_r4;
                        }
                        smem.bar_raw_ready[rst].arrive_and_expect_tx(
                            kBlockTopk * (kRawCodeStride + kRopeCodeBytes));
                        smem.bar_coord_free[ist].arrive();
                        r_raw.step();
                        r_idx.step();
                    }
                });

        } else if (w == 6) {
            // Warp 6: Dedicated lowrank k_z producer into smem.raw_z.
            RingState<kNumZRawBufs> r_z;
            RingState<kNumIndexBufs> r_idx;
            if constexpr (kIsFp8Tma || kIsBf16) {
                if (cute::elect_one_sync()) {
                    for_each_tok<true, kBlockTopk>(
                        params, cta_id, g_start, g_end, [&](const TokJob& job) {
                            const int num_b = job.end_b - job.start_b;
                            CUTE_NO_UNROLL
                            for (int b = 0; b < num_b; ++b) {
                                const int zst = r_z.idx();
                                const bool zbp = r_z.phase();
                                const int ist = r_idx.idx();
                                const bool ibp = r_idx.phase();

                                smem.bar_coord_ready[ist].wait(ibp);
                                if (r_z.count >= kNumZRawBufs) {
                                    smem.bar_z_raw_free[zst].wait(!zbp);
                                }

                                uint8_t* zr_dst = smem.raw_z.buf[zst];
                                int4 cur_r4 = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord[ist][0]);
                                int4 nxt_r4{};
                                CUTE_UNROLL
                                for (int row = 0; row < kBlockTopk;
                                     row += Sm100::Gather4Rows) {
                                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                                        nxt_r4 = *reinterpret_cast<const int4*>(
                                            &smem.tma_coord
                                                 [ist]
                                                 [row + Sm100::Gather4Rows]);
                                    }
                                    if constexpr (kIsFp8Tma) {
                                        tma_gather4(
                                            &params.tmap_z,
                                            smem.bar_z_raw_ready[zst],
                                            zr_dst +
                                                (row / Sm100::Gather4Rows) *
                                                    kRawZGroupStride,
                                            0, cur_r4, kKvHint);
                                    } else {
                                        tma_gather4(
                                            &params.tmap_z,
                                            smem.bar_z_raw_ready[zst],
                                            zr_dst + row * (kDimR * 2), 0,
                                            cur_r4, kKvHint);
                                    }
                                    cur_r4 = nxt_r4;
                                }
                                smem.bar_z_raw_ready[zst].arrive_and_expect_tx(
                                    kIsFp8Tma ? (kBlockTopk * kRawZRowBytes)
                                              : (kBlockTopk * kDimR * 2));
                                smem.bar_coord_free[ist].arrive();
                                r_z.step();
                                r_idx.step();
                            }
                        });
                }
            } else {
                // kFp8Ldg: 32 lanes perform coalesced 128B warp LDG + 4B scale.
                const uint8_t* z_base = params.z_fp8_ptr;
                const int64_t z_stride = params.z_stride_bytes;
                for_each_tok<true, kBlockTopk>(
                    params, cta_id, g_start, g_end, [&](const TokJob& job) {
                        const int num_b = job.end_b - job.start_b;
                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int zst = r_z.idx();
                            const bool zbp = r_z.phase();
                            const int ist = r_idx.idx();
                            const bool ibp = r_idx.phase();

                            smem.bar_coord_ready[ist].wait(ibp);
                            if (r_z.count >= kNumZRawBufs) {
                                smem.bar_z_raw_free[zst].wait(!zbp);
                            }

                            uint8_t* zr_dst = smem.raw_z.buf[zst];
                            CUTE_UNROLL
                            for (int grp = 0; grp < kBlockTopk; grp += 4) {
                                const int c0 = smem.tma_coord[ist][grp + 0];
                                const int c1 = smem.tma_coord[ist][grp + 1];
                                const int c2 = smem.tma_coord[ist][grp + 2];
                                const int c3 = smem.tma_coord[ist][grp + 3];
                                const uint32_t w0 =
                                    (c0 >= 0)
                                        ? __ldg(reinterpret_cast<
                                                    const uint32_t*>(
                                                    z_base +
                                                    c0 * z_stride) +
                                                lane_idx)
                                        : 0u;
                                const uint32_t w1 =
                                    (c1 >= 0)
                                        ? __ldg(reinterpret_cast<
                                                    const uint32_t*>(
                                                    z_base +
                                                    c1 * z_stride) +
                                                lane_idx)
                                        : 0u;
                                const uint32_t w2 =
                                    (c2 >= 0)
                                        ? __ldg(reinterpret_cast<
                                                    const uint32_t*>(
                                                    z_base +
                                                    c2 * z_stride) +
                                                lane_idx)
                                        : 0u;
                                const uint32_t w3 =
                                    (c3 >= 0)
                                        ? __ldg(reinterpret_cast<
                                                    const uint32_t*>(
                                                    z_base +
                                                    c3 * z_stride) +
                                                lane_idx)
                                        : 0u;
                                uint8_t* g_dst =
                                    zr_dst + (grp >> 2) * kRawZGroupStride;
                                reinterpret_cast<uint32_t*>(
                                    g_dst + 0 * kRawZRowBytes)[lane_idx] = w0;
                                reinterpret_cast<uint32_t*>(
                                    g_dst + 1 * kRawZRowBytes)[lane_idx] = w1;
                                reinterpret_cast<uint32_t*>(
                                    g_dst + 2 * kRawZRowBytes)[lane_idx] = w2;
                                reinterpret_cast<uint32_t*>(
                                    g_dst + 3 * kRawZRowBytes)[lane_idx] = w3;
                                if (lane_idx < 4) {
                                    const int cs =
                                        smem.tma_coord[ist][grp + lane_idx];
                                    const uint32_t sc =
                                        (cs >= 0)
                                            ? __ldg(reinterpret_cast<
                                                  const uint32_t*>(
                                                  z_base + cs * z_stride +
                                                  kDimR))
                                            : 0u;
                                    *reinterpret_cast<uint32_t*>(
                                        g_dst + lane_idx * kRawZRowBytes +
                                        kDimR) = sc;
                                }
                            }
                            cutlass::arch::fence_view_async_shared();
                            smem.bar_z_raw_ready[zst].arrive();
                            if (cute::elect_one_sync()) {
                                smem.bar_coord_free[ist].arrive();
                            }
                            r_z.step();
                            r_idx.step();
                        }
                    });
            }

        } else if (w == 7) {
            // Warp 7: 64-token index producer + async cp.async scale loader.
            RingState<kNumIndexBufs> r_idx;
            const auto* rope_scales_u32 =
                reinterpret_cast<const uint32_t*>(params.kv_rope_scales_ptr);

            for_each_tok<true, kBlockTopk>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int* g_idx_row =
                        params.indices_ptr +
                        static_cast<int64_t>(job.tok) * params.K;
                    const int num_b = job.end_b - job.start_b;

                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int blk = job.start_b + b;
                        const int ist = r_idx.idx();
                        const bool ibp = r_idx.phase();

                        const int col0 = blk * kBlockTopk + lane_idx * 2;
                        const int col1 = col0 + 1;
                        const int raw0 =
                            (col0 < params.K) ? __ldg(g_idx_row + col0) : -1;
                        const int raw1 =
                            (col1 < params.K) ? __ldg(g_idx_row + col1) : -1;
                        const bool ok0 = (col0 < job.topk_len) && (raw0 >= 0) &&
                                         (raw0 < params.num_kv_rows);
                        const bool ok1 = (col1 < job.topk_len) && (raw1 >= 0) &&
                                         (raw1 < params.num_kv_rows);
                        const int c0 = ok0 ? raw0 : -1;
                        const int c1 = ok1 ? raw1 : -1;

                        const uint32_t even_bits =
                            __ballot_sync(0xffffffffu, ok0);
                        const uint32_t odd_bits =
                            __ballot_sync(0xffffffffu, ok1);
                        uint32_t mask_lo = 0u;
                        uint32_t mask_hi = 0u;
                        if (lane_idx < 16) {
                            const uint32_t b0 = (even_bits >> lane_idx) & 1u;
                            const uint32_t b1 = (odd_bits >> lane_idx) & 1u;
                            mask_lo = (b0 << (2 * lane_idx)) |
                                      (b1 << (2 * lane_idx + 1));
                        } else {
                            const int k = lane_idx - 16;
                            const uint32_t b0 = (even_bits >> lane_idx) & 1u;
                            const uint32_t b1 = (odd_bits >> lane_idx) & 1u;
                            mask_hi = (b0 << (2 * k)) | (b1 << (2 * k + 1));
                        }
                        mask_lo = __reduce_or_sync(0xffffffffu, mask_lo);
                        mask_hi = __reduce_or_sync(0xffffffffu, mask_hi);

                        if (r_idx.count >= kNumIndexBufs) {
                            smem.bar_coord_free[ist].wait(!ibp);
                        }
                        *reinterpret_cast<int2*>(
                            &smem.tma_coord[ist][lane_idx * 2]) = int2{c0, c1};
                        if (lane_idx == 0) {
                            smem.valid_mask[ist][0] = mask_lo;
                            smem.valid_mask[ist][1] = mask_hi;
                        }
                        __syncwarp();
                        smem.bar_coord_ready[ist].arrive();

                        auto& dst_sc = smem.fp4_sc[ist];
                        const int coords[2] = {c0, c1};
                        CUTE_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const int slot = coords[i];
                            const bool valid = (slot >= 0);
                            const int addr = valid ? slot : 0;
                            const int row = lane_idx * 2 + i;
                            const uint8_t* s_ptr =
                                params.kv_s16_ptr +
                                static_cast<int64_t>(addr) * 32;
                            const uint32_t sd =
                                cute::cast_smem_ptr_to_uint(dst_sc.s[row]);
                            CUTE_UNROLL
                            for (int h = 0; h < 2; ++h) {
                                asm volatile(
                                    "cp.async.cg.shared.global [%0], [%1], 16, "
                                    "%2;"
                                    :
                                    : "r"(sd + h * 16), "l"(s_ptr + h * 16),
                                      "r"(valid ? 16 : 0)
                                    : "memory");
                            }
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4, %2;"
                                :
                                : "r"(cute::cast_smem_ptr_to_uint(dst_sc.g +
                                                                  row)),
                                  "l"(params.kv_ts_ptr + addr),
                                  "r"(valid ? 4 : 0)
                                : "memory");
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4, %2;"
                                :
                                : "r"(cute::cast_smem_ptr_to_uint(
                                      dst_sc.rope_s + row)),
                                  "l"(rope_scales_u32 + addr),
                                  "r"(valid ? 4 : 0)
                                : "memory");
                        }
                        asm volatile(
                            "cp.async.mbarrier.arrive.noinc.shared::cta.b64 "
                            "[%0];"
                            :
                            : "r"(cute::cast_smem_ptr_to_uint(
                                  &smem.bar_scale_ready[ist]))
                            : "memory");
                        r_idx.step();
                    }
                });
        }

    } else {
        // WG2 (Warps 8..11): Unified block-exponent computation & simultaneous
        // dequantization of tile_c (64x512 SW128 e4m3), tile_z (64x128 SW128
        // e4m3), and tile_rope (64x64 SW64 e4m3) scaled by 2^(-blk_e).
        cutlass::arch::warpgroup_reg_alloc<WideF8Config::kDequantRegs>();
        const int idx_in_wg = threadIdx.x & 127;
        const int lane_idx = threadIdx.x & 31;
        const int l_warp = idx_in_wg >> 5;
        const int group_idx = idx_in_wg >> 3;  // 0..15
        const int chunk = idx_in_wg & 7;       // 0..7
        const int row_in_atom = group_idx & 7;

        const uint32_t raw_c_off =
            static_cast<uint32_t>(group_idx * kRawCodeStride + chunk * 8);
        const uint32_t sw128_dst_off = static_cast<uint32_t>(
            (group_idx >> 3) * 1024 + row_in_atom * 128 +
            ((chunk ^ row_in_atom) * 16));
        const uint32_t sw64_rope_off = static_cast<uint32_t>(
            group_idx * 64 + ((chunk ^ (group_idx & 6)) * 8));

        RingState<kNumBufs> r_buf;
        RingState<kNumRawBufs> r_raw;
        RingState<kNumZRawBufs> r_z;
        RingState<kNumIndexBufs> r_idx;

        for_each_tok<true, kBlockTopk>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                bool waited_last_store = false;
                bool waited_q_utccp = false;
                const int num_b = job.end_b - job.start_b;

                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r_buf.idx();
                    const bool bp = r_buf.phase();
                    const int rst = r_raw.idx();
                    const bool rbp = r_raw.phase();
                    const int zst = r_z.idx();
                    const bool zbp = r_z.phase();
                    const int ist = r_idx.idx();
                    const bool ibp = r_idx.phase();

                    const auto& nsc = smem.fp4_sc[ist];
                    smem.bar_scale_ready[ist].wait(ibp);
                    smem.bar_raw_ready[rst].wait(rbp);
                    smem.bar_z_raw_ready[zst].wait(zbp);

                    const float gm =
                        fmaxf(fabsf(nsc.g[lane_idx]),
                              fabsf(nsc.g[lane_idx + 32]));
                    const uint32_t rs0 = nsc.rope_s[lane_idx];
                    const uint32_t rs1 = nsc.rope_s[lane_idx + 32];
                    const uint32_t r0 =
                        __vmaxu2(rs0 & 0x007f007fu, (rs0 >> 8) & 0x007f007fu);
                    const uint32_t r1 =
                        __vmaxu2(rs1 & 0x007f007fu, (rs1 >> 8) & 0x007f007fu);
                    const uint32_t rm = __vmaxu2(r0, r1);
                    const float rr =
                        f8_e4m3_byte_to_f32(max(rm & 0xffffu, rm >> 16));

                    uint2 raw_c[4][4];
                    uint32_t rope_code[4];
                    uint32_t rope_sc[4];
                    uint32_t ns[4];
                    float token_ts[4];
                    const uint8_t* raw_c_base = smem.raw_codes[rst] + raw_c_off;
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const int r = i * 16 + group_idx;
                        const uint8_t* r_ptr =
                            raw_c_base + i * (16 * kRawCodeStride);
                        CUTE_UNROLL
                        for (int t = 0; t < 4; ++t) {
                            raw_c[i][t] = *reinterpret_cast<const uint2*>(
                                r_ptr + t * 64);
                        }
                        rope_code[i] = smem.raw_rope[rst][r][chunk];
                        token_ts[i] = nsc.g[r];
                        rope_sc[i] = nsc.rope_s[r];
                        const auto* sp =
                            reinterpret_cast<const uint8_t*>(nsc.s[r]) + chunk;
                        ns[i] = static_cast<uint32_t>(sp[0]) |
                                (static_cast<uint32_t>(sp[8]) << 8) |
                                (static_cast<uint32_t>(sp[16]) << 16) |
                                (static_cast<uint32_t>(sp[24]) << 24);
                    }

                    uint4 z_fp8_q[4];
                    float z_fp8_sc[4];
                    uint4 z_bf16_lo[4];
                    uint4 z_bf16_hi[4];
                    float z_max_lane = 0.0f;

                    if constexpr (!kIsBf16) {
                        const uint8_t* z_buf = smem.raw_z.buf[zst];
                        const float zs_a = *reinterpret_cast<const float*>(
                            z_buf + (lane_idx >> 2) * kRawZGroupStride +
                            (lane_idx & 3) * kRawZRowBytes + kDimR);
                        const float zs_b = *reinterpret_cast<const float*>(
                            z_buf + ((lane_idx + 32) >> 2) * kRawZGroupStride +
                            ((lane_idx + 32) & 3) * kRawZRowBytes + kDimR);
                        z_max_lane = 448.0f * fmaxf(fabsf(zs_a), fabsf(zs_b));
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            const int r = i * 16 + group_idx;
                            const uint8_t* zr =
                                z_buf + (r >> 2) * kRawZGroupStride +
                                (r & 3) * kRawZRowBytes;
                            z_fp8_q[i] =
                                *reinterpret_cast<const uint4*>(zr + chunk * 16);
                            const float raw_z_sc =
                                *reinterpret_cast<const float*>(zr + kDimR);
                            z_fp8_sc[i] = __bfloat162float(
                                __float2bfloat16_rn(raw_z_sc));
                        }
                    } else {
                        const uint8_t* z_buf = smem.raw_z.buf[zst];
                        uint32_t z_mx2 = 0u;
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            const int r = i * 16 + group_idx;
                            const uint8_t* zr = z_buf + r * (kDimR * 2) +
                                                chunk * 32;
                            z_bf16_lo[i] =
                                *reinterpret_cast<const uint4*>(zr + 0);
                            z_bf16_hi[i] =
                                *reinterpret_cast<const uint4*>(zr + 16);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_lo[i].x & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_lo[i].y & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_lo[i].z & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_lo[i].w & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_hi[i].x & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_hi[i].y & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_hi[i].z & 0x7fff7fffu);
                            z_mx2 = __vmaxu2(z_mx2, z_bf16_hi[i].w & 0x7fff7fffu);
                        }
                        const uint32_t w_mx = __reduce_max_sync(
                            0xffffffffu, max(z_mx2 & 0xffffu, z_mx2 >> 16));
                        if (lane_idx == 0) {
                            smem.wg2_zmax[l_warp] = __uint_as_float(w_mx << 16);
                        }
                        NamedBar::arrive_and_wait(
                            KernelBase::ThreadsPerWarpGroup,
                            NamedBarIds::kWg2Sync);
                        z_max_lane =
                            fmaxf(fmaxf(smem.wg2_zmax[0], smem.wg2_zmax[1]),
                                  fmaxf(smem.wg2_zmax[2], smem.wg2_zmax[3]));
                    }

                    const float m_lane =
                        fmaxf(fmaxf(2688.0f * gm, 6.0f * rr), z_max_lane);
                    const uint32_t m_bits = __reduce_max_sync(
                        0xffffffffu, __float_as_uint(m_lane));
                    const int blk_e =
                        m_bits
                            ? min(max(int((m_bits + 0x7fffffu) >> 23) - 135,
                                      WideF8Config::kEMin),
                                  WideF8Config::kEMax)
                            : 0;

                    smem.bar_raw_free[rst].arrive();
                    smem.bar_z_raw_free[zst].arrive();
                    smem.bar_coord_free[ist].arrive();

                    if (!waited_last_store) {
                        smem.bar_last_store_done.wait(job.tok_phase);
                        waited_last_store = true;
                    }
                    if (st == 2 && !waited_q_utccp) {
                        smem.bar_q_utccp.wait(job.tok_phase);
                        waited_q_utccp = true;
                    }
                    if (r_buf.count >= kNumBufs) {
                        smem.bar_sv_done[st].wait(!bp);
                    }

                    if (idx_in_wg == 0) {
                        smem.blk_exp[st] = blk_e;
                    }

                    const float p2f = __int_as_float((127 - blk_e) << 23);

                    const uint32_t dst_c =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.tile_c[st]);
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t ns_i = ns[i];
                        const float g = token_ts[i] * p2f;
                        uint32_t sc_f16x2[4];
                        CUTE_UNROLL
                        for (int h = 0; h < 2; ++h) {
                            uint32_t h2;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
                                : "=r"(h2)
                                : "h"(static_cast<uint16_t>(ns_i >>
                                                            (16 * h))));
                            const float2 f = mul_rn_f32x2(
                                __half22float2(
                                    *reinterpret_cast<const __half2*>(&h2)),
                                float2{g, g});
                            const __half2 hh = __floats2half2_rn(f.x, f.y);
                            const uint32_t hb =
                                *reinterpret_cast<const uint32_t*>(&hh);
                            sc_f16x2[h * 2 + 0] = __byte_perm(hb, 0, 0x1010);
                            sc_f16x2[h * 2 + 1] = __byte_perm(hb, 0, 0x3232);
                        }
                        CUTE_UNROLL
                        for (int t = 0; t < 4; ++t) {
                            uint4 out_c;
                            f8_cvt_fp4x8_to_e4m3x8(raw_c[i][t].x, sc_f16x2[t],
                                                   out_c.x, out_c.y);
                            f8_cvt_fp4x8_to_e4m3x8(raw_c[i][t].y, sc_f16x2[t],
                                                   out_c.z, out_c.w);
                            fp4_smem_st_v4_u32(
                                dst_c + t * (kBlockTopk * 128) + sw128_dst_off +
                                    i * 2048,
                                out_c.x, out_c.y, out_c.z, out_c.w);
                        }
                    }

                    const uint32_t dst_z =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.tile_z[st]);
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        uint4 out_z;
                        if constexpr (!kIsBf16) {
                            const float z_eff = z_fp8_sc[i] * p2f;
                            out_z.x = f8_rescale_e4m3x4(z_fp8_q[i].x, z_eff);
                            out_z.y = f8_rescale_e4m3x4(z_fp8_q[i].y, z_eff);
                            out_z.z = f8_rescale_e4m3x4(z_fp8_q[i].z, z_eff);
                            out_z.w = f8_rescale_e4m3x4(z_fp8_q[i].w, z_eff);
                        } else {
                            out_z.x = f8_cvt_bf16x4_to_e4m3x4(
                                z_bf16_lo[i].x, z_bf16_lo[i].y, p2f);
                            out_z.y = f8_cvt_bf16x4_to_e4m3x4(
                                z_bf16_lo[i].z, z_bf16_lo[i].w, p2f);
                            out_z.z = f8_cvt_bf16x4_to_e4m3x4(
                                z_bf16_hi[i].x, z_bf16_hi[i].y, p2f);
                            out_z.w = f8_cvt_bf16x4_to_e4m3x4(
                                z_bf16_hi[i].z, z_bf16_hi[i].w, p2f);
                        }
                        fp4_smem_st_v4_u32(dst_z + sw128_dst_off + i * 2048,
                                           out_z.x, out_z.y, out_z.z, out_z.w);
                    }

                    const uint32_t dst_rp =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.tile_rope[st]);
                    const uint32_t p2_f16x2 =
                        static_cast<uint32_t>(
                            __half_as_ushort(__float2half_rn(p2f))) *
                        0x10001u;
                    CUTE_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t s = static_cast<uint8_t>(
                            rope_sc[i] >> ((chunk >> 1) * 8));
                        uint32_t sc;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
                            : "=r"(sc)
                            : "h"(static_cast<uint16_t>(s * 0x0101u)));
                        asm("mul.rn.f16x2 %0, %0, %1;"
                            : "+r"(sc)
                            : "r"(p2_f16x2));
                        uint32_t lo, hi;
                        f8_cvt_fp4x8_to_e4m3x8(rope_code[i], sc, lo, hi);
                        fp4_smem_st_v2_u32(dst_rp + sw64_rope_off + i * 1024,
                                           lo, hi);
                    }

                    cutlass::arch::fence_view_async_shared();
                    smem.bar_deq_ready[st].arrive();
                    r_buf.step();
                    r_raw.step();
                    r_z.step();
                    r_idx.step();
                }

                if (!waited_last_store) {
                    smem.bar_last_store_done.wait(job.tok_phase);
                }
                if (!waited_q_utccp) {
                    smem.bar_q_utccp.wait(job.tok_phase);
                }
            });
    }
}

}  // namespace halops::mla::wide_sparse
