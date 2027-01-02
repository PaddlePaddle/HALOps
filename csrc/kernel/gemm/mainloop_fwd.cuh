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
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_traits.cuh"
#include "kernel/gemm/tile_scheduler.cuh"

namespace halops {

template <typename KernelTraits>
struct CollectiveMainloop {
    // A direct grid has just one MMA atom per cluster, so neither
    // operand needs to be sent to another atom.
    using GmemTiledLoad = cute::conditional_t<
        KernelTraits::KNumCTA == 1, cute::SM90_TMA_LOAD,
        cute::conditional_t<KernelTraits::KDirectGrid, cute::SM100_TMA_2SM_LOAD,
                            cute::SM100_TMA_2SM_LOAD_MULTICAST>>;

    using TiledMma = typename KernelTraits::TiledMma;
    using TiledMma_SF = typename KernelTraits::TiledMma_SF;
    using TiledMmaForSF = typename KernelTraits::TiledMmaForSF;
    static constexpr bool KIsBF16 = KernelTraits::KIsBF16;
    static constexpr bool KDualM = KernelTraits::KDualM;
    static constexpr bool KDirect112 = KernelTraits::KDirect112;
    static constexpr bool KSmallDirect = KernelTraits::KSmallDirect;
    static constexpr bool KRowTma =
        KDirect112 || KSmallDirect || KernelTraits::KRowTma96;
    static constexpr int KMTiles = KernelTraits::KMTiles;
    static constexpr int KRowsA =
        KernelTraits::KScheduledM / KernelTraits::KNumCTA;
    using AtomThrID = typename TiledMma::AtomThrID;
    using UtccpOp = cute::conditional_t<KernelTraits::KNumCTA == 1,
                                        cute::SM100_UTCCP_4x32dp128bit_1cta,
                                        cute::SM100_UTCCP_4x32dp128bit_2cta>;

    using TileShape = typename KernelTraits::TileShape;
    using TileShape_SF = typename KernelTraits::TileShape_SF;
    using SFTileShape = typename KernelTraits::SFTileShape;
    using ClusterShape_MNK = typename KernelTraits::ClusterShape_MNK;
    using EpilogueTile = typename KernelTraits::EpilogueTile;
    using AtomThrShapeMNK =
        cute::Shape<decltype(cute::shape<0>(
                        typename TiledMma::ThrLayoutVMNK{})),
                    cute::_1, cute::_1>;

    using TypeA = typename KernelTraits::TypeA;
    using TypeB = typename KernelTraits::TypeB;
    using TypeSF = typename KernelTraits::TypeSF;

    using SmemLayoutAtomA = typename KernelTraits::SmemLayoutAtomA;
    using SmemLayoutAtomB = typename KernelTraits::SmemLayoutAtomB;
    using SmemLayoutA = typename KernelTraits::SmemLayoutA;
    using SmemLayoutB = typename KernelTraits::SmemLayoutB;
    using SmemLayoutAtomSFA = typename KernelTraits::SmemLayoutAtomSFA;
    using SmemLayoutAtomSFB = typename KernelTraits::SmemLayoutAtomSFB;
    using SmemLayoutSFA = typename KernelTraits::SmemLayoutSFA;
    using SmemLayoutSFB = typename KernelTraits::SmemLayoutSFB;

    using ShapeA = cute::Shape<int32_t, int32_t, int32_t>;
    using StrideA = cute::Shape<int32_t, cute::_1, int32_t>;
    using LayoutA = cute::Layout<ShapeA, StrideA>;

    using ShapeB = cute::Shape<int32_t, int32_t, int32_t>;
    using StrideB = cute::Shape<int32_t, cute::_1, int32_t>;
    using LayoutB = cute::Layout<ShapeB, StrideB>;

    using LayoutSFA = typename KernelTraits::LayoutSFA;
    using LayoutSFB = typename KernelTraits::LayoutSFB;

    using ClusterLayout_VMNK = decltype(cute::tiled_divide(
        cute::make_layout(ClusterShape_MNK{}),
        cute::make_tile(typename TiledMma::AtomThrID{})));

    static constexpr bool IsSfbUnaligned = KernelTraits::IsSfbUnaligned;
    static constexpr int KSfbAtoms = KernelTraits::KSfbAtoms;
    // Bytes of one SfAtom: 128 MN rows x four scale values.
    static constexpr int kSfbAtomBytes = 512;
    // 224-column tiles: half of them start on an odd TMEM column, so a warp in
    // every CTA rewrites the stage (a 32-row rotation) before UTCCP reads it.
    static constexpr bool IsSfbRowShift = KernelTraits::IsSfbRowShift;
    using GmemTiledLoadSfb =
        cute::conditional_t<KernelTraits::IsSfbUnaligned &&
                                KernelTraits::KNumCTA == 2,
                            cute::SM100_TMA_2SM_LOAD, GmemTiledLoad>;
    using ClusterShapeSfb =
        cute::conditional_t<KernelTraits::IsSfbUnaligned,
                            cute::Shape<cute::_1, cute::_1, cute::_1>,
                            ClusterShape_MNK>;
    using ClusterLayoutSfb_VMNK = decltype(cute::tiled_divide(
        cute::make_layout(ClusterShapeSfb{}),
        cute::make_tile(typename TiledMma_SF::AtomThrID{})));
    using TMALoad_A = decltype(cute::make_tma_atom_A_sm100(
        GmemTiledLoad{},
        cute::make_tensor(
            cute::make_gmem_ptr(
                static_cast<typename TiledMma::ValTypeA const*>(nullptr)),
            cute::repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutA{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, ClusterLayout_VMNK{}));
    // Select the three box modes directly. Slicing the stage through
    // the swizzle requires a whole number of swizzle groups (56 rows
    // in a 256x112 pair do not satisfy that constraint).
    using TMALoad_B = decltype(cute::make_tma_atom_B_sm100(
        GmemTiledLoad{},
        cute::make_tensor(
            cute::make_gmem_ptr(
                static_cast<typename TiledMma::ValTypeB const*>(nullptr)),
            cute::repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        cute::take<0, 3>(SmemLayoutB{}), TileShape{}, TiledMma{},
        ClusterLayout_VMNK{}));
    using TMALoad_SFA = decltype(cute::make_tma_atom_A_sm100<uint16_t>(
        GmemTiledLoad{},
        cute::make_tensor(static_cast<TypeSF const*>(nullptr), LayoutSFA{}),
        SmemLayoutSFA{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
        SFTileShape{}, TiledMmaForSF{}, ClusterLayout_VMNK{}));

    // Unaligned-N SFB loads through `sfb_run_desc`.
    struct NoSfbTma {};
    static auto make_sfb_tma_atom() {
        if constexpr (IsSfbUnaligned) {
            return NoSfbTma{};
        } else {
            return cute::make_tma_atom_B_sm100<uint16_t>(
                GmemTiledLoadSfb{},
                cute::make_tensor(static_cast<TypeSF const*>(nullptr),
                                  LayoutSFB{}),
                SmemLayoutSFB{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
                TileShape_SF{}, TiledMma_SF{}, ClusterLayoutSfb_VMNK{});
        }
    }
    using TMALoad_SFB = decltype(make_sfb_tma_atom());

    static constexpr bool SwapAB = KernelTraits::SwapAB;

    static constexpr bool IsCtaNSmall = KernelTraits::IsCtaNSmall;
    static constexpr int IsCtaN64 = KernelTraits::IsCtaN64;
    static constexpr int VSPerCtaN = IsCtaN64 ? 2 : 1;

    using SharedStorage = typename KernelTraits::SharedStorage;
    using MainloopPipeline = typename KernelTraits::MainloopPipeline;
    using MainloopPipelineState = typename KernelTraits::MainloopPipelineState;
    using AccumulatorPipeline = typename KernelTraits::AccumulatorPipeline;
    using AccumulatorPipelineState =
        typename KernelTraits::AccumulatorPipelineState;

    // With a narrow A box the pipeline must expect the bytes the TMA actually
    // delivers, not the full stage.
    static constexpr uint32_t TmaTransactionBytesAFull =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutA{})) *
            cute::sizeof_bits_v<TypeA> * cute::size(AtomThrShapeMNK{})));
    static constexpr uint32_t TmaTransactionBytesA =
        KMTiles * TmaTransactionBytesAFull;
    CUTLASS_HOST_DEVICE static int NarrowARows(int m, int num_experts) {
        if constexpr (KernelTraits::KNarrowA) {
            const int rows = KernelTraits::KernelType == KernelMode::Batch
                                 ? m / num_experts
                                 : m;
            if (rows > 0 && rows < static_cast<int>(KernelTraits::KBlockM) &&
                (KernelTraits::KernelType != KernelMode::Batch ||
                 rows % 8 == 0)) {
                return rows;
            }
        }
        return 0;
    }
    // Bytes the A/B/SF TMA actually delivers for this launch.
    CUTLASS_DEVICE static uint32_t TmaTransactionBytesABFor(int m,
                                                            int num_experts) {
        if constexpr (KernelTraits::KNarrowA) {
            const int rows = NarrowARows(m, num_experts);
            if (rows > 0) {
                return TmaTransactionBytesAB - TmaTransactionBytesAFull +
                       static_cast<uint32_t>(rows) * KernelTraits::KBlockK *
                           sizeof(TypeA);
            }
        }
        return TmaTransactionBytesAB;
    }
    static constexpr uint32_t TmaTransactionBytesB =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutB{})) *
            cute::sizeof_bits_v<TypeB> * cute::size(AtomThrShapeMNK{})));
    static constexpr uint32_t TmaTransactionBytesSFA =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutSFA{})) *
            cute::sizeof_bits_v<TypeSF> * cute::size(AtomThrShapeMNK{})));
    // Bytes one stage's SFB contributes to this CTA's own SMEM.
    static constexpr uint32_t TmaTransactionBytesSfbStage =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutSFB{})) *
            cute::sizeof_bits_v<TypeSF>));

    static constexpr uint32_t TmaTransactionBytesSFB =
        TmaTransactionBytesSfbStage * cute::size(AtomThrShapeMNK{});
    // 224-column tiles: each CTA's rewriter signals its own copy (and rewrite)
    // with 16 transaction bytes, so the barrier's arrival count is unchanged.
    static constexpr uint32_t KSfbReadyTx = 16;
    static constexpr uint32_t TmaTransactionBytesAB =
        KIsBF16 ? (TmaTransactionBytesA + TmaTransactionBytesB)
                : (TmaTransactionBytesA + TmaTransactionBytesB +
                   TmaTransactionBytesSFA +
                   (IsSfbRowShift ? KSfbReadyTx * KernelTraits::KNumCTA
                                  : TmaTransactionBytesSFB));

    struct Arguments {
        TypeA const* ptr_a;
        TypeB const* ptr_b;
        TypeSF const* ptr_sfa;
        TypeSF const* ptr_sfb;

        LayoutA layout_A;
        LayoutB layout_B;
        LayoutSFA layout_SFA;
        LayoutSFB layout_SFB;
        int k;
        int m;
        int num_experts = 1;
    };

    struct Params {
        LayoutA layout_A;
        LayoutB layout_B;
        LayoutSFA layout_SFA;
        LayoutSFB layout_SFB;
        TMALoad_A tma_load_A;
        TMALoad_B tma_load_B;
        TMALoad_SFA tma_load_SFA;
        TMALoad_SFB tma_load_SFB;
        // IsSfbUnaligned only: SFB as (512-byte atom, k-block, n-atom), boxed
        // to a run of KSfbAtoms atoms.  Unused otherwise.
        cute::TmaDescriptor sfb_run_desc;
        // Custom A box for narrow rows or two contiguous M tiles per CTA.
        cute::TmaDescriptor a_run_desc;
        cute::TmaDescriptor act_row_desc;
        int m;
        int k;
        int num_experts;
    };

    CUTLASS_DEVICE static auto init_tmem_tensors() {
        TiledMma tiled_mma;
        auto acc_shape =
            cute::partition_shape_C(TiledMma{}, cute::take<0, 2>(TileShape{}));

        static constexpr int OverlapCols = KernelTraits::KTmemOverlapCols;
        static constexpr bool UseCustomOverlap =
            (OverlapCols > 0 && KernelTraits::KEpilogueStages > 1);
        static constexpr bool IsOverlappingAccum = UseCustomOverlap;

        // When using custom overlap, substitute N with KTmemOverlapCols.
        using OverlapTile = cute::conditional_t<
            UseCustomOverlap,
            cute::Shape<decltype(cute::size<0>(EpilogueTile{})),
                        cute::Int<OverlapCols>>,
            EpilogueTile>;

        cute::Tensor tmem_accumulators =
            cutlass::detail::make_sm100_accumulator<
                KernelTraits::KEpilogueStages, IsOverlappingAccum>(
                tiled_mma, acc_shape, OverlapTile{});

        cute::Tensor tmem_SFA =
            cute::make_tensor<typename KernelTraits::FrgTypeSFA>(
                cute::shape(SmemLayoutAtomSFA{}));
        cute::Tensor tmem_SFB =
            cute::make_tensor<typename KernelTraits::FrgTypeSFB>(
                cute::shape(SmemLayoutAtomSFB{}));

        TmemStorage<decltype(tmem_accumulators), decltype(tmem_SFA),
                    decltype(tmem_SFB)>
            tmem_storage;
        tmem_storage.tmem_accumulators = tmem_accumulators;
        tmem_storage.tmem_SFA = tmem_SFA;
        tmem_storage.tmem_SFB = tmem_SFB;
        return tmem_storage;
    }

    template <class TmemStorage>
    CUTLASS_DEVICE static void set_tmem_offsets(TmemStorage& tmem_storage,
                                                uint32_t tmem_base_addr) {
        tmem_storage.tmem_accumulators.data() = tmem_base_addr;
        tmem_storage.tmem_SFA.data() =
            tmem_storage.tmem_accumulators.data().get() +
            cutlass::detail::find_tmem_tensor_col_offset(
                tmem_storage.tmem_accumulators);
        tmem_storage.tmem_SFB.data() =
            tmem_storage.tmem_SFA.data().get() +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_storage.tmem_SFA);
    }

    static Params to_underlying_arguments(Arguments const& args) {
        int k = args.k;
        cute::Layout cluster_layout_vmnk =
            cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                               cute::make_tile(typename TiledMma::AtomThrID{}));
        cute::Layout cluster_layout_sfb_vmnk = cute::tiled_divide(
            cute::make_layout(ClusterShapeSfb{}),
            cute::make_tile(typename TiledMma_SF::AtomThrID{}));

        cute::Tensor tensor_a = cute::make_tensor(
            cute::make_gmem_ptr(
                reinterpret_cast<typename TiledMma::ValTypeA const*>(
                    args.ptr_a)),
            args.layout_A);

        cute::Tensor tensor_b = cute::make_tensor(
            cute::make_gmem_ptr(
                reinterpret_cast<typename TiledMma::ValTypeB const*>(
                    args.ptr_b)),
            args.layout_B);

        TMALoad_A tma_load_A = [&]() {
            if constexpr (KDualM || KRowTma) {
                return TMALoad_A{};
            } else {
                return cute::make_tma_atom_A_sm100(
                    GmemTiledLoad{}, tensor_a,
                    SmemLayoutA{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
                    TileShape{}, TiledMma{}, cluster_layout_vmnk);
            }
        }();

        TMALoad_B tma_load_B = [&]() {
            if constexpr (KernelTraits::KMixedN || KRowTma) {
                return TMALoad_B{};
            } else {
                return cute::make_tma_atom_B_sm100(
                    GmemTiledLoad{}, tensor_b, cute::take<0, 3>(SmemLayoutB{}),
                    TileShape{}, TiledMma{}, cluster_layout_vmnk);
            }
        }();

        // BF16: SF pointers are null, so return default-constructed atoms.
        if constexpr (KIsBF16) {
            cute::TmaDescriptor a_run_desc{};
            // Direct row loads use 256-byte L2 promotion for both operands.
            if constexpr (KDualM || KRowTma) {
                EncodeTmaDesc<2>(&a_run_desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                 args.ptr_a,
                                 {cuuint64_t(k), cuuint64_t(args.m)},
                                 {cuuint64_t(k) * sizeof(TypeA)},
                                 {KernelTraits::KBlockK, KRowsA},
                                 CU_TENSOR_MAP_SWIZZLE_128B, "BF16 A");
            }
            // Reuse the two unused BF16 descriptors (sfb_run_desc,
            // act_row_desc) for the full and narrow B boxes respectively.
            cute::TmaDescriptor full_b{}, tail_b{};
            if constexpr (KernelTraits::KMixedN || KRowTma) {
                const auto encode_b = [&](cute::TmaDescriptor& desc,
                                          unsigned rows) {
                    EncodeTmaDesc<2>(&desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                     args.ptr_b,
                                     {cuuint64_t(k),
                                      cuuint64_t(cute::size<0>(args.layout_B))},
                                     {cuuint64_t(k) * sizeof(TypeB)},
                                     {KernelTraits::KBlockK, rows},
                                     CU_TENSOR_MAP_SWIZZLE_128B, "BF16 B");
                };
                encode_b(full_b, KernelTraits::KBlockN / KernelTraits::KNumCTA);
                if constexpr (KernelTraits::KMixedN) {
                    encode_b(tail_b, KernelTraits::KLastWaveN / 2);
                }
            }
            return {args.layout_A,
                    args.layout_B,
                    args.layout_SFA,
                    args.layout_SFB,
                    tma_load_A,
                    tma_load_B,
                    TMALoad_SFA{},
                    TMALoad_SFB{},
                    full_b,
                    a_run_desc,
                    tail_b,
                    args.m,
                    k,
                    args.num_experts};
        } else {
            cute::Tensor tensor_sfa =
                cute::make_tensor(args.ptr_sfa, args.layout_SFA);
            cute::Tensor tensor_sfb =
                cute::make_tensor(args.ptr_sfb, args.layout_SFB);

            TMALoad_SFA tma_load_sfa = cute::make_tma_atom_A_sm100<uint16_t>(
                GmemTiledLoad{}, tensor_sfa,
                SmemLayoutSFA{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
                TileShape{}, TiledMmaForSF{}, cluster_layout_vmnk);

            TMALoad_SFB tma_load_sfb{};
            if constexpr (!IsSfbUnaligned) {
                tma_load_sfb = cute::make_tma_atom_B_sm100<uint16_t>(
                    GmemTiledLoadSfb{}, tensor_sfb,
                    SmemLayoutSFB{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
                    TileShape_SF{}, TiledMma_SF{}, cluster_layout_sfb_vmnk);
            }

            const auto row_box_desc = [&](cute::TmaDescriptor& desc,
                                          const void* ptr, auto layout,
                                          int box_rows, const char* what) {
                EncodeTmaDesc<2>(
                    &desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr,
                    {static_cast<cuuint64_t>(k),
                     static_cast<cuuint64_t>(cute::size<0>(layout))},
                    {static_cast<cuuint64_t>(cute::stride<0>(layout))},
                    {static_cast<cuuint32_t>(KernelTraits::KBlockK),
                     static_cast<cuuint32_t>(box_rows)},
                    CU_TENSOR_MAP_SWIZZLE_128B, what);
            };
            cute::TmaDescriptor a_run_desc{};
            if constexpr (KernelTraits::KNarrowA) {
                const int rows = NarrowARows(args.m, args.num_experts);
                row_box_desc(a_run_desc, args.ptr_a, args.layout_A,
                             rows > 0
                                 ? rows
                                 : std::min<int>(cute::size<0>(args.layout_A),
                                                 KernelTraits::KBlockM),
                             "narrow A");
            }
            cute::TmaDescriptor act_row_desc{};
            if constexpr (KernelTraits::KActRowTma) {
                row_box_desc(act_row_desc, args.ptr_b, args.layout_B,
                             KernelTraits::KBlockN / KernelTraits::KNumCTA,
                             "activation rows");
            }
            cute::TmaDescriptor sfb_run_desc{};
            if constexpr (IsSfbUnaligned) {
                // tile_atom_to_shape_SFB orders atoms K-block first, then N.
                const uint64_t k_blks = cute::size<1, 1>(args.layout_SFB);
                // Grouped modes lay the experts out after the N atoms, so they
                // fold into the same run dimension (one stride per atom).
                const uint64_t n_atoms = static_cast<uint64_t>(
                    cute::ceil_div(cute::size<0>(args.layout_B), 128));
                EncodeTmaDesc<3>(
                    &sfb_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT16, args.ptr_sfb,
                    {kSfbAtomBytes / 2, k_blks,
                     n_atoms *
                         static_cast<uint64_t>(SwapAB ? 1 : args.num_experts)},
                    {kSfbAtomBytes, k_blks * kSfbAtomBytes},
                    {kSfbAtomBytes / 2, 1, KSfbAtoms},
                    CU_TENSOR_MAP_SWIZZLE_NONE, "SFB atom run");
            }

            return {args.layout_A,
                    args.layout_B,
                    args.layout_SFA,
                    args.layout_SFB,
                    tma_load_A,
                    tma_load_B,
                    tma_load_sfa,
                    tma_load_sfb,
                    sfb_run_desc,
                    a_run_desc,
                    act_row_desc,
                    args.m,
                    k,
                    args.num_experts};
        }
    }

    CUTLASS_DEVICE void tma_loadAB(Params const& mainloop_params,
                                   MainloopPipeline& mainloop_pipeline,
                                   SharedStorage& shared_storage,
                                   TiledMma& tiled_mma,
                                   TileScheduler<KernelTraits>& scheduler) {
        tma_loadAB_impl(mainloop_params, mainloop_pipeline, mainloop_pipeline,
                        shared_storage, tiled_mma, scheduler);
    }

  private:
    template <typename ABPipeline>
    CUTLASS_DEVICE void tma_loadAB_impl(
        Params const& mainloop_params, ABPipeline& ab_pipeline, ABPipeline&,
        SharedStorage& shared_storage, TiledMma& tiled_mma,
        TileScheduler<KernelTraits>& scheduler) {
        bool select_thr = cute::elect_one_sync();

        [[maybe_unused]] uint32_t tile_num_k =
            cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));

        int block_rank_in_cluster = cute::block_rank_in_cluster();

        cute::Layout cluster_layout_vmnk =
            cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                               cute::make_tile(typename TiledMma::AtomThrID{}));
        auto cta_coord_vmnk =
            cluster_layout_vmnk.get_flat_coord(block_rank_in_cluster);

        cute::Layout cluster_layout_sfb_vmnk = cute::tiled_divide(
            cute::make_layout(ClusterShapeSfb{}),
            cute::make_tile(typename TiledMma_SF::AtomThrID{}));
        auto cta_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            IsSfbUnaligned ? 0 : block_rank_in_cluster);

        // Each warp only computes its own multicast mask
        const int narrow_rows =
            NarrowARows(mainloop_params.m, mainloop_params.num_experts);
        const bool narrow_a = KernelTraits::KNarrowA && narrow_rows > 0;
        uint16_t mcast_mask_a = cute::create_tma_multicast_mask<2>(
            cluster_layout_vmnk, cta_coord_vmnk);
        uint16_t mcast_mask_b = cute::create_tma_multicast_mask<1>(
            cluster_layout_vmnk, cta_coord_vmnk);
        uint16_t mcast_mask_sfa = cute::create_tma_multicast_mask<2>(
            cluster_layout_vmnk, cta_coord_vmnk);
        uint16_t mcast_mask_sfb = cute::create_tma_multicast_mask<1>(
            cluster_layout_sfb_vmnk, cta_coord_sfb_vmnk);

        // --- AB tensors ---
        cute::Tensor A = [&]() {
            if constexpr (SwapAB) {
                return mainloop_params.tma_load_A.get_tma_tensor(
                    mainloop_params.layout_A.shape());
            } else {
                return mainloop_params.tma_load_A.get_tma_tensor(
                    mainloop_params.layout_A.shape())(cute::_, cute::_,
                                                      cute::Int<0>{});
            }
        }();
        cute::Tensor B = [&]() {
            if constexpr (SwapAB) {
                return mainloop_params.tma_load_B.get_tma_tensor(
                    mainloop_params.layout_B.shape())(cute::_, cute::_,
                                                      cute::Int<0>{});
            } else {
                return mainloop_params.tma_load_B.get_tma_tensor(
                    mainloop_params.layout_B.shape());
            }
        }();
        cute::Tensor cta_sA = shared_storage.tensor_sA();
        cute::Tensor cta_sB = shared_storage.tensor_sB();
        // Use atom-local CTA rank, not flat cluster rank.
        cute::ThrMMA cta_mma = tiled_mma.get_slice(
            block_rank_in_cluster % cute::size(typename TiledMma::AtomThrID{}));

        cute::Tensor gA = cute::local_tile(
            A, TileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
            cute::Step<cute::_1, cute::X, cute::_1>{});
        cute::Tensor gB = cute::local_tile(
            B, TileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
            cute::Step<cute::X, cute::_1, cute::_1>{});

        cute::Tensor cta_gA = cta_mma.partition_A(gA);
        cute::Tensor cta_gB = cta_mma.partition_B(gB);

        auto [tma_gA, tma_sA] = cute::tma_partition(
            mainloop_params.tma_load_A, cute::get<2>(cta_coord_vmnk),
            cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
            cute::group_modes<0, 3>(cta_sA), cute::group_modes<0, 3>(cta_gA));
        auto [tma_gB, tma_sB] = cute::tma_partition(
            mainloop_params.tma_load_B, cute::get<1>(cta_coord_vmnk),
            cute::make_layout(cute::size<1>(cluster_layout_vmnk)),
            cute::group_modes<0, 3>(cta_sB), cute::group_modes<0, 3>(cta_gB));

        // --- SF tensors ---
        cute::Tensor SFA = [&]() {
            if constexpr (SwapAB) {
                return mainloop_params.tma_load_SFA.get_tma_tensor(
                    mainloop_params.layout_SFA.shape());
            } else {
                return mainloop_params.tma_load_SFA.get_tma_tensor(
                    mainloop_params.layout_SFA.shape())(cute::_, cute::_,
                                                        cute::Int<0>{});
            }
        }();
        // Unaligned-N SFB never goes through the CuTe atom.
        auto SFB = [&]() {
            if constexpr (IsSfbUnaligned) {
                return 0;
            } else if constexpr (SwapAB) {
                if constexpr (IsCtaN64) {
                    cute::Tensor mSFB_tmp =
                        mainloop_params.tma_load_SFB.get_tma_tensor(
                            mainloop_params.layout_SFB.shape())(
                            cute::_, cute::_, cute::Int<0>{});
                    auto new_shape = cute::make_shape(
                        cute::make_shape(
                            cute::shape<0, 0>(mSFB_tmp),
                            cute::make_shape(cute::Int<VSPerCtaN>{},
                                             cute::shape<0, 1>(mSFB_tmp))),
                        cute::shape<1>(mSFB_tmp));
                    auto new_stride = cute::make_stride(
                        cute::make_stride(
                            cute::stride<0, 0>(mSFB_tmp),
                            cute::make_stride(cute::_0{},
                                              cute::stride<0, 1>(mSFB_tmp))),
                        cute::stride<1>(mSFB_tmp));
                    return cute::make_tensor(
                        mSFB_tmp.data(),
                        cute::make_layout(new_shape, new_stride));
                } else {
                    return mainloop_params.tma_load_SFB.get_tma_tensor(
                        mainloop_params.layout_SFB.shape())(cute::_, cute::_,
                                                            cute::Int<0>{});
                }
            } else {
                if constexpr (IsCtaN64) {
                    cute::Tensor mSFB_tmp =
                        mainloop_params.tma_load_SFB.get_tma_tensor(
                            mainloop_params.layout_SFB.shape());
                    auto new_shape = cute::make_shape(
                        cute::make_shape(
                            cute::shape<0, 0>(mSFB_tmp),
                            cute::make_shape(cute::Int<VSPerCtaN>{},
                                             cute::shape<0, 1>(mSFB_tmp))),
                        cute::shape<1>(mSFB_tmp), cute::shape<2>(mSFB_tmp));
                    auto new_stride = cute::make_stride(
                        cute::make_stride(
                            cute::stride<0, 0>(mSFB_tmp),
                            cute::make_stride(cute::_0{},
                                              cute::stride<0, 1>(mSFB_tmp))),
                        cute::stride<1>(mSFB_tmp), cute::stride<2>(mSFB_tmp));
                    return cute::make_tensor(
                        mSFB_tmp.data(),
                        cute::make_layout(new_shape, new_stride));
                } else {
                    return mainloop_params.tma_load_SFB.get_tma_tensor(
                        mainloop_params.layout_SFB.shape());
                }
            }
        }();
        cute::Tensor cta_sSFA = shared_storage.tensor_sSFA();
        cute::Tensor cta_sSFB = shared_storage.tensor_sSFB();
        cute::ThrMMA cta_mma_sfb = TiledMma_SF{}.get_slice(
            block_rank_in_cluster %
            cute::size(typename TiledMma_SF::AtomThrID{}));

        // SF partitioning requires the matching dummy BF16 shape and MMA.
        cute::ThrMMA cta_mma_sfa = TiledMmaForSF{}.get_slice(
            block_rank_in_cluster %
            cute::size(typename TiledMmaForSF::AtomThrID{}));
        cute::Tensor gSFA = cute::local_tile(
            SFA, SFTileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
            cute::Step<cute::_1, cute::X, cute::_1>{});
        cute::Tensor cta_gSFA = cta_mma_sfa.partition_A(gSFA);

        auto [tma_gSFA, tma_sSFA] = cute::tma_partition(
            mainloop_params.tma_load_SFA, cute::get<2>(cta_coord_vmnk),
            cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
            cute::group_modes<0, 3>(cta_sSFA),
            cute::group_modes<0, 3>(cta_gSFA));
        // Unaligned-N SFB is loaded through sfb_run_desc; the CuTe atom serves
        // the aligned SfAtom path only.
        auto [tma_gSFB, tma_sSFB] = [&]() {
            if constexpr (IsSfbUnaligned) {
                return cute::make_tuple(0, 0);
            } else {
                cute::Tensor gSFB = cute::local_tile(
                    SFB, TileShape_SF{},
                    cute::make_coord(cute::_, cute::_, cute::_),
                    cute::Step<cute::X, cute::_1, cute::_1>{});
                cute::Tensor cta_gSFB = cta_mma_sfb.partition_B(gSFB);
                return cute::tma_partition(
                    mainloop_params.tma_load_SFB,
                    cute::get<1>(cta_coord_sfb_vmnk),
                    cute::make_layout(cute::size<1>(cluster_layout_sfb_vmnk)),
                    cute::group_modes<0, 3>(cta_sSFB),
                    cute::group_modes<0, 3>(cta_gSFB));
            }
        }();

        // --- Pipeline state ---
        using BarrierType = typename ABPipeline::ProducerBarrierType;

        using ActivePipeline = ABPipeline;
        using ActiveState = typename ABPipeline::PipelineState;
        ActiveState mainloop_pipe_producer_state =
            cutlass::make_producer_start_state<ABPipeline>();

        uint32_t prologue_stage_idx = 0;

        [[maybe_unused]] constexpr int kSfbStageElems =
            IsSfbUnaligned ? cute::size(cute::filter_zeros(SmemLayoutAtomSFB{}))
                           : 0;
        [[maybe_unused]] auto issue_sfb_run = [&](uint64_t* bar, uint32_t stage,
                                                  uint32_t k_tile_id,
                                                  uint32_t b_row0,
                                                  uint32_t expert_idx) {
            using SfbLoad3D =
                cute::conditional_t<IsSfbRowShift || KernelTraits::KNumCTA == 1,
                                    cute::SM90_TMA_LOAD_3D,
                                    cute::SM100_TMA_2SM_LOAD_3D>;
            const int32_t expert_atoms =
                SwapAB ? 0
                       : static_cast<int32_t>(
                             expert_idx *
                             cute::ceil_div(
                                 cute::size<0>(mainloop_params.layout_B), 128));
            SfbLoad3D::copy(
                &mainloop_params.sfb_run_desc, bar,
                static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                shared_storage.SFB.begin() + stage * kSfbStageElems, 0,
                static_cast<int32_t>(k_tile_id),
                expert_atoms + static_cast<int32_t>(b_row0 / 128));
        };

        const auto a_tile = [](auto& t, uint32_t m, uint32_t k, uint32_t e) {
            if constexpr (SwapAB) {
                return t(cute::_, m, k, e);
            } else {
                return t(cute::_, m, k);
            }
        };
        const auto b_tile = [](auto& t, uint32_t n, uint32_t k, uint32_t e) {
            if constexpr (SwapAB) {
                return t(cute::_, n, k);
            } else {
                return t(cute::_, n, k, e);
            }
        };
        [[maybe_unused]] constexpr int kBStageRows =
            cute::cosize(cute::take<0, 3>(SmemLayoutB{})) /
            KernelTraits::KBlockK;
        [[maybe_unused]] const auto load_rows =
            [&](const cute::TmaDescriptor* desc, BarrierType* bar,
                auto* smem_base, int smem_row, uint32_t k, int32_t row,
                cute::TMA::CacheHintSm90 hint =
                    cute::TMA::CacheHintSm90::EVICT_NORMAL) {
                using RowLoad =
                    cute::conditional_t<KernelTraits::KNumCTA == 1,
                                        cute::SM90_TMA_LOAD_2D,
                                        cute::SM100_TMA_2SM_LOAD_2D>;
                RowLoad::copy(desc, reinterpret_cast<uint64_t*>(bar),
                              static_cast<uint64_t>(hint),
                              smem_base + smem_row * KernelTraits::KBlockK,
                              static_cast<int32_t>(k * KernelTraits::KBlockK),
                              row);
            };

        if constexpr (KernelTraits::KRowTma96) {
            // Each CTA supplies half of both panels to the pair. Keep A
            // resident preferentially since it feeds more output tiles.
            constexpr int stages = KernelTraits::KPrologueStages;
            static_assert(KRowsA == 64 && kBStageRows == 48 &&
                          stages == KernelTraits::KBStages);
            const int a_row = scheduler.m_idx() * KernelTraits::KBlockM +
                              scheduler.cta_v() * KRowsA;
            const int b_row = scheduler.n_idx() * KernelTraits::KBlockN +
                              scheduler.cta_v() * kBStageRows;
            auto& state = mainloop_pipe_producer_state;
            const uint32_t count = scheduler.k_end();
            const auto step = [&](uint32_t k) {
                ab_pipeline.producer_acquire(
                    state, ab_pipeline.producer_try_acquire(state, k < stages));
                if (select_thr) {
                    auto* bar = ab_pipeline.producer_get_barrier(state);
                    load_rows(&mainloop_params.sfb_run_desc, bar,
                              shared_storage.B.begin(),
                              state.index() * kBStageRows, k, b_row,
                              cute::TMA::CacheHintSm90::EVICT_FIRST);
                    load_rows(&mainloop_params.a_run_desc, bar,
                              shared_storage.A.begin(), state.index() * KRowsA,
                              k, a_row);
                }
                ++state;
            };
            // FitsRowTma96 guarantees a full first pass through empty slots.
#pragma unroll
            for (uint32_t k = 0; k < stages; ++k) step(k);
#pragma unroll 2
            for (uint32_t k = stages; k < count; ++k) step(k);
            ab_pipeline.producer_tail(state);
            return;
        }

        if constexpr (KSmallDirect) {
            // One CTA per output tile. A and B share a transaction barrier
            // for each K step, but their shared memory rings can differ.
            constexpr int lead =
                KernelTraits::KBStages - KernelTraits::KPrologueStages;
            static_assert(KRowsA == KernelTraits::KBlockM &&
                          kBStageRows == KernelTraits::KBlockN);
            auto& state = mainloop_pipe_producer_state;
            auto a_bar = state;
            cutlass::PipelineState<KernelTraits::KPrologueStages> a_state;
            const uint32_t count = scheduler.k_end();
            const auto load_a = [&](uint32_t k) {
                load_rows(&mainloop_params.a_run_desc,
                          ab_pipeline.producer_get_barrier(a_bar),
                          shared_storage.A.begin(), a_state.index() * KRowsA, k,
                          scheduler.m_idx() * KRowsA);
                ++a_bar;
                ++a_state;
            };

            // B[k] and A[k-lead] both replace data from k-KBStages.
            // Only the first pass through the empty slots can skip waits.
#pragma unroll 2
            for (uint32_t k = 0; k < count; ++k) {
                ab_pipeline.producer_acquire(
                    state, ab_pipeline.producer_try_acquire(
                               state, k < KernelTraits::KBStages));
                if (select_thr) {
                    load_rows(&mainloop_params.sfb_run_desc,
                              ab_pipeline.producer_get_barrier(state),
                              shared_storage.B.begin(),
                              state.index() * kBStageRows, k,
                              scheduler.n_idx() * kBStageRows,
                              cute::TMA::CacheHintSm90::EVICT_FIRST);
                    if (k >= lead) load_a(k - lead);
                }
                ++state;
            }

            // Drain the remaining A panels. Wait for their previous owners
            // without arming a nonexistent B transfer or advancing the tail.
            auto reuse = state;
#pragma unroll
            for (uint32_t j = 0; j < lead; ++j) {
                if (count + j < lead) continue;
                if (count + j >= KernelTraits::KBStages) {
                    shared_storage.mainloop.empty_barrier_[reuse.index()].wait(
                        reuse.phase());
                }
                if (select_thr) load_a(count + j - lead);
                ++reuse;
            }
            ab_pipeline.producer_tail(state);
            return;
        }

        if constexpr (KDirect112) {
            // The direct grid covers one full K range per CTA pair.
            constexpr int stride = cute::stride<3>(SmemLayoutB{}.layout_b()) /
                                   KernelTraits::KBlockK;
            static_assert(kBStageRows == 56 && stride == 64);
            const int a_row = scheduler.m_idx() * KernelTraits::KBlockM +
                              scheduler.cta_v() * KRowsA;
            const int b_row = scheduler.n_idx() * KernelTraits::KBlockN +
                              scheduler.cta_v() * kBStageRows;
            auto& state = mainloop_pipe_producer_state;
            cutlass::PipelineState<KernelTraits::KPrologueStages> a_state;
            const auto load_b = [&](BarrierType* bar, uint32_t k) {
                load_rows(&mainloop_params.sfb_run_desc, bar,
                          shared_storage.B.begin(), state.index() * stride, k,
                          b_row, cute::TMA::CacheHintSm90::EVICT_FIRST);
            };
            const auto load_a = [&](BarrierType* bar, uint32_t k) {
                load_rows(&mainloop_params.a_run_desc, bar,
                          shared_storage.A.begin(), a_state.index() * KRowsA, k,
                          a_row);
            };

            // Acquiring B[k] also proves that A[k-1] can reuse its slot:
            // the previous owner of both slots was K step k-10.
            const uint32_t count = scheduler.k_end();
            // All slots start empty. Skip the initial waits but still arm
            // each transaction barrier before issuing its first B load.
            ab_pipeline.producer_acquire(
                state, ab_pipeline.producer_try_acquire(state, true));
            auto* prev = ab_pipeline.producer_get_barrier(state);
            if (select_thr) load_b(prev, 0);
            ++state;
#pragma unroll 2
            for (uint32_t k = 1; k < count; ++k) {
                ab_pipeline.producer_acquire(
                    state, ab_pipeline.producer_try_acquire(
                               state, k < KernelTraits::KBStages));
                if (select_thr) {
                    auto* bar = ab_pipeline.producer_get_barrier(state);
                    load_b(bar, k);
                    load_a(prev, k - 1);
                    ++a_state;
                    prev = bar;
                }
                ++state;
            }
            // The final A load has no following B acquire. Its slot last
            // held step count - KBStages. Wait for that MMA release without
            // arming another full barrier (there is no B[count]).
            if (count >= KernelTraits::KBStages) {
                shared_storage.mainloop.empty_barrier_[state.index()].wait(
                    state.phase());
            }
            if (select_thr) load_a(prev, count - 1);
            ab_pipeline.producer_tail(state);
            return;
        }

        unsigned load_tile = 0;
        while (scheduler.is_valid()) {
            uint32_t m_idx = scheduler.m_idx();
            uint32_t n_idx = scheduler.n_idx();
            uint32_t expert_idx = scheduler.expert_idx();
            const uint32_t b_row0 = sfb_row0(scheduler);
            int32_t narrow_row = 0;
            int32_t narrow_smem_row = 0;
            if constexpr (KernelTraits::KNarrowA) {
                const int32_t lo =
                    static_cast<int32_t>(m_idx) * KernelTraits::KBlockM;
                narrow_row = cute::min(
                    cute::max(static_cast<int32_t>(expert_idx) * narrow_rows,
                              lo),
                    lo + KernelTraits::KBlockM - narrow_rows);
                narrow_smem_row = narrow_row - lo;
            }
            // Producer and consumer must use the same scheduler K slice.
            const uint32_t k_lo = scheduler.k_begin();
            const uint32_t k_hi = scheduler.k_end();
#pragma unroll(KernelTraits::KDirectGrid ? 2 : 0)
            for (uint32_t k_tile_id = k_lo; k_tile_id < k_hi; ++k_tile_id) {
                if constexpr (KernelTraits::KMixedN) {
                    // PipelineTmaAsync::producer_acquire assumes a fixed byte
                    // count. Keep its phase and leader rules, but account for
                    // both CTAs' actual TMA boxes on this wave.
                    const auto& state = mainloop_pipe_producer_state;
                    auto& pipe = shared_storage.mainloop;
                    pipe.empty_barrier_[state.index()].wait(state.phase());
                    if (blockIdx.x == 0 && (threadIdx.x & 31) == 0) {
                        const uint32_t cols = scheduler.mixed_tail()
                                                  ? KernelTraits::KLastWaveN
                                                  : KernelTraits::KBlockN;
                        pipe.full_barrier_[state.index()].arrive_and_expect_tx(
                            TmaTransactionBytesA +
                            cols * KernelTraits::KBlockK * sizeof(TypeB));
                    }
                } else {
                    ab_pipeline.producer_acquire(mainloop_pipe_producer_state);
                }
                BarrierType* tma_barrier = ab_pipeline.producer_get_barrier(
                    mainloop_pipe_producer_state);
                prologue_stage_idx = mainloop_pipe_producer_state.index();

                if (select_thr) {
                    if constexpr (IsSfbRowShift) {
                        cutlass::arch::ClusterTransactionBarrier::
                            arrive_and_expect_tx(
                                &shared_storage.sf_full[prologue_stage_idx],
                                TmaTransactionBytesSfbStage);
                        issue_sfb_run(
                            reinterpret_cast<uint64_t*>(
                                &shared_storage.sf_full[prologue_stage_idx]),
                            prologue_stage_idx, k_tile_id, b_row0, expert_idx);
                    }
                    auto issue_b = [&]() {
                        auto load_b = [&]() {
                            if constexpr (KernelTraits::KEvictBFirst) {
                                return mainloop_params.tma_load_B.with(
                                    *tma_barrier, mcast_mask_b,
                                    cute::TMA::CacheHintSm100::EVICT_FIRST);
                            } else {
                                return mainloop_params.tma_load_B.with(
                                    *tma_barrier, mcast_mask_b);
                            }
                        }();
                        cute::copy(load_b,
                                   b_tile(tma_gB, n_idx, k_tile_id, expert_idx),
                                   tma_sB(cute::_, (cute::Int<0>{},
                                                    prologue_stage_idx)));
                    };
                    constexpr bool load_b_first =
                        KernelTraits::KStaggerStores || KernelTraits::KLongK224;
                    if constexpr (KernelTraits::KMixedN) {
                        // Keep the full shared-memory stage stride. Only
                        // the last wave uses a smaller B box per CTA.
                        static_assert(kBStageRows == 112);
                        const bool tail = scheduler.mixed_tail();
                        constexpr int tail_rows = KernelTraits::KLastWaveN / 2;
                        constexpr auto hint =
                            KernelTraits::KEvictBFirst
                                ? cute::TMA::CacheHintSm100::EVICT_FIRST
                                : cute::TMA::CacheHintSm100::EVICT_NORMAL;
                        cute::SM100_TMA_2SM_LOAD_2D::copy(
                            tail ? &mainloop_params.act_row_desc
                                 : &mainloop_params.sfb_run_desc,
                            reinterpret_cast<uint64_t*>(tma_barrier),
                            static_cast<uint64_t>(hint),
                            shared_storage.B.begin() +
                                prologue_stage_idx * kBStageRows *
                                    KernelTraits::KBlockK,
                            k_tile_id * KernelTraits::KBlockK,
                            scheduler.column_begin() +
                                blockIdx.x * (tail ? tail_rows : kBStageRows));
                    } else if constexpr (load_b_first) {
                        issue_b();
                    }
                    bool a_issued = false;
                    if constexpr (KDualM) {
                        load_rows(&mainloop_params.a_run_desc, tma_barrier,
                                  shared_storage.A.begin(),
                                  prologue_stage_idx * KRowsA, k_tile_id,
                                  m_idx * KernelTraits::KScheduledM +
                                      scheduler.cta_v() * KRowsA);
                        a_issued = true;
                    } else if constexpr (KernelTraits::KNarrowA) {
                        if (narrow_a) {
                            load_rows(
                                &mainloop_params.a_run_desc, tma_barrier,
                                shared_storage.A.begin(),
                                prologue_stage_idx * KernelTraits::KBlockM +
                                    narrow_smem_row,
                                k_tile_id, narrow_row);
                            a_issued = true;
                        }
                    }
                    if (!a_issued) {
                        auto load_a = [&]() {
                            if constexpr (KernelTraits::KEvictAFirst) {
                                return mainloop_params.tma_load_A.with(
                                    *tma_barrier, mcast_mask_a,
                                    cute::TMA::CacheHintSm90::EVICT_FIRST);
                            } else {
                                return mainloop_params.tma_load_A.with(
                                    *tma_barrier, mcast_mask_a);
                            }
                        }();
                        cute::copy(load_a,
                                   a_tile(tma_gA, m_idx, k_tile_id, expert_idx),
                                   tma_sA(cute::_, (cute::Int<0>{},
                                                    prologue_stage_idx)));
                    }
                    if constexpr (KernelTraits::KActRowTma) {
                        load_rows(&mainloop_params.act_row_desc, tma_barrier,
                                  shared_storage.B.begin(),
                                  prologue_stage_idx * kBStageRows, k_tile_id,
                                  b_row0 + scheduler.cta_v() *
                                               (KernelTraits::KBlockN /
                                                KernelTraits::KNumCTA));
                    } else if constexpr (!load_b_first) {
                        issue_b();
                    }
                    if constexpr (!KIsBF16) {
                        cute::copy(
                            mainloop_params.tma_load_SFA.with(*tma_barrier,
                                                              mcast_mask_sfa),
                            a_tile(tma_gSFA, m_idx, k_tile_id, expert_idx),
                            tma_sSFA(cute::_,
                                     (cute::Int<0>{}, prologue_stage_idx)));
                    }
                    if constexpr (KIsBF16) {
                    } else if constexpr (!IsSfbUnaligned) {
                        cute::copy(
                            mainloop_params.tma_load_SFB.with(*tma_barrier,
                                                              mcast_mask_sfb),
                            b_tile(tma_gSFB, n_idx, k_tile_id, expert_idx),
                            tma_sSFB(cute::_,
                                     (cute::Int<0>{}, prologue_stage_idx)));
                    } else if constexpr (!IsSfbRowShift) {
                        issue_sfb_run(tma_barrier, prologue_stage_idx,
                                      k_tile_id, b_row0, expert_idx);
                    }
                }
                if constexpr (KernelTraits::KStaggerStores) {
                    // Let group 0 store immediately. Signal the other groups
                    // after submitting steps 8, 12 and 16 of the next tile.
                    const unsigned group = blockIdx.y & 3;
                    const unsigned mark = 3u + 4u * group;
                    if (select_thr && group && load_tile > 0 &&
                        load_tile <= KernelTraits::KStoreTransitions &&
                        k_tile_id == cute::min(mark, k_hi - 1)) {
                        cutlass::arch::ClusterBarrier::arrive(
                            &shared_storage.store_ready[load_tile - 1]);
                    }
                }
                ++mainloop_pipe_producer_state;
            }
            if constexpr (KernelTraits::KStaggerStores) ++load_tile;
            scheduler.advance();
        }
        ab_pipeline.producer_tail(mainloop_pipe_producer_state);
    }

  public:
    CUTLASS_DEVICE static uint32_t sfb_row0(
        TileScheduler<KernelTraits> const& scheduler) {
        if constexpr (KernelTraits::KActRowTma) {
            return scheduler.act_row0();
        } else {
            return scheduler.n_idx() * cute::size<1>(TileShape{});
        }
    }

    // Shift one SFB stage up by 32 rows (odd in-atom offset -> even): rotate
    // the atom's four 32-row words, the tail one coming from the next atom.
    CUTLASS_DEVICE static void sfb_shift_rows_stage(SharedStorage& storage,
                                                    uint32_t stage_idx) {
        const int lane = cutlass::canonical_lane_idx();
        char* base = reinterpret_cast<char*>(storage.SFB.begin()) +
                     stage_idx * (KSfbAtoms * kSfbAtomBytes);
        // Read every atom before writing any: one warp sync for the stage.
        uint4 v[KSfbAtoms];
        CUTLASS_PRAGMA_UNROLL
        for (int atom = 0; atom < KSfbAtoms; ++atom) {
            v[atom] = *reinterpret_cast<uint4 const*>(
                base + atom * kSfbAtomBytes + lane * 16);
        }
        __syncwarp();
        CUTLASS_PRAGMA_UNROLL
        for (int atom = 0; atom < KSfbAtoms; ++atom) {
            uint4 w;
            w.x = v[atom].y;
            w.y = v[atom].z;
            w.z = v[atom].w;
            w.w = (atom + 1 < KSfbAtoms) ? v[atom + 1].x : 0u;
            *reinterpret_cast<uint4*>(base + atom * kSfbAtomBytes + lane * 16) =
                w;
        }
    }

    // Rewriter warps split the stages: wait each owned one on `sf_full`, then
    // shift it on an odd starting column and complete `KSfbReadyTx`.
    CUTLASS_DEVICE void sfb_shift_rows(Params const& mainloop_params,
                                       SharedStorage& shared_storage,
                                       TileScheduler<KernelTraits>& scheduler,
                                       uint32_t xpose) {
        static_assert(IsSfbRowShift,
                      "only the 224-column tiles rewrite their SFB stage");
        constexpr uint32_t kWarps = KernelTraits::KSfbTransposeWarps;
        const uint32_t tile_num_k =
            cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));
        const uint32_t leader_rank =
            cute::block_rank_in_cluster() - scheduler.cta_v();
        MainloopPipelineState stage;
        for (auto walk = scheduler; walk.is_valid(); walk.advance()) {
            // The tile's start column inside the window, in 32-row columns.
            const bool odd = ((sfb_row0(walk) % 128) / 32) & 1;
            for (uint32_t k_tile_id = 0; k_tile_id < tile_num_k; ++k_tile_id) {
                const uint32_t s = stage.index();
                if (s % kWarps == xpose) {
                    cutlass::arch::ClusterTransactionBarrier::wait(
                        &shared_storage.sf_full[s], stage.phase());
                    if (odd) {
                        sfb_shift_rows_stage(shared_storage, s);
                        __syncwarp();
                        cutlass::arch::fence_view_async_shared();
                    }
                    if (cute::elect_one_sync()) {
                        cutlass::arch::ClusterTransactionBarrier::
                            complete_transaction(
                                reinterpret_cast<uint64_t const*>(
                                    &shared_storage.mainloop.full_barrier_[s]),
                                leader_rank, KSfbReadyTx);
                    }
                    __syncwarp();
                }
                ++stage;
            }
        }
    }

    template <class TmemStorage, bool KStreamK = false>
    CUTLASS_DEVICE void mma(Params const& mainloop_params,
                            MainloopPipeline& mainloop_pipeline,
                            AccumulatorPipeline& accumulator_pipeline,
                            SharedStorage& shared_storage,
                            TmemStorage& tmem_storage, TiledMma& tiled_mma,
                            TileScheduler<KernelTraits>& scheduler) {
        bool select_thr = cute::elect_one_sync();

        [[maybe_unused]] uint32_t tile_num_k =
            cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));
        uint32_t iter_k = KernelTraits::kItersK;

        int block_rank_in_cluster = cute::block_rank_in_cluster();
        int cta_atom_rank =
            block_rank_in_cluster % cute::size(typename TiledMma::AtomThrID{});

        cute::ThrMMA cta_mma = tiled_mma.get_slice(cta_atom_rank);

        uint32_t prologue_stage_idx = 0;
        uint32_t epilogue_stage_idx = 0;
        // Phase parity for the cluster-scope overlap barrier (pair-UMMA only).
        // mbarrier.try_wait.parity uses this to detect phase completion.
        [[maybe_unused]] int overlap_phase = 0;
        cute::Tensor cta_sA = shared_storage.tensor_sA();
        cute::Tensor cta_sB = shared_storage.tensor_sB();

        cute::Tensor tile_rA = cta_mma.make_fragment_A(cta_sA);
        cute::Tensor tile_rB = cta_mma.make_fragment_B(cta_sB);

        cute::Tensor smem_SFA = shared_storage.tensor_sSFA();
        cute::Tensor smem_SFB = shared_storage.tensor_sSFB();
        auto smem_SFA_compact = cute::make_tensor(
            smem_SFA.data(), cute::filter_zeros(smem_SFA.layout()));
        auto smem_SFB_compact = cute::make_tensor(
            smem_SFB.data(), cute::filter_zeros(smem_SFB.layout()));

        cute::Tensor tmem_accumulators = tmem_storage.tmem_accumulators;
        cute::Tensor tmem_SFA = tmem_storage.tmem_SFA;
        cute::Tensor tmem_SFB = tmem_storage.tmem_SFB;
        auto tmem_SFA_compact = cute::make_tensor(
            tmem_SFA.data(), cute::filter_zeros(tmem_SFA.layout()));
        auto tmem_SFB_compact = cute::make_tensor(
            tmem_SFB.data(), cute::filter_zeros(tmem_SFB.layout()));
        using AtomThrID = typename TiledMma::AtomThrID;

        auto tiled_copy_s2t_SFA =
            cute::make_utccp_copy(UtccpOp{}, tmem_SFA_compact);
        auto tiled_copy_s2t_SFB =
            cute::make_utccp_copy(UtccpOp{}, tmem_SFB_compact);

        auto thr_copy_s2t_SFA = tiled_copy_s2t_SFA.get_slice(0);
        auto thr_sSFA_s2t_ = thr_copy_s2t_SFA.partition_S(smem_SFA_compact);
        auto thr_sSFA_s2t =
            cute::get_utccp_smem_desc_tensor<UtccpOp>(thr_sSFA_s2t_);
        auto thr_tSFA_s2t = thr_copy_s2t_SFA.partition_D(tmem_SFA_compact);

        auto thr_copy_s2t_SFB = tiled_copy_s2t_SFB.get_slice(0);
        auto thr_sSFB_s2t_ = thr_copy_s2t_SFB.partition_S(smem_SFB_compact);
        auto thr_sSFB_s2t =
            cute::get_utccp_smem_desc_tensor<UtccpOp>(thr_sSFB_s2t_);
        auto thr_tSFB_s2t = thr_copy_s2t_SFB.partition_D(tmem_SFB_compact);

        MainloopPipelineState mainloop_pipe_consumer_state;
        [[maybe_unused]] cutlass::PipelineState<KernelTraits::KPrologueStages>
            a_state;
        AccumulatorPipelineState accumulator_pipe_producer_state =
            cutlass::make_producer_start_state<AccumulatorPipeline>();

        // Stream-K disables next-tile prefetch because K ranges vary.
        [[maybe_unused]] bool next_tile_ready = false;

        while (scheduler.is_valid()) {
            if constexpr (KStreamK) {
                accumulator_pipeline.producer_acquire(
                    accumulator_pipe_producer_state);
            } else {
                if (!next_tile_ready) {
                    accumulator_pipeline.producer_acquire(
                        accumulator_pipe_producer_state);
                }
            }
            epilogue_stage_idx = accumulator_pipe_producer_state.index();
            if constexpr (KDualM) {
                // Both accumulators are live throughout the same K loop.
                auto second = accumulator_pipe_producer_state;
                ++second;
                accumulator_pipeline.producer_acquire(second);
            }

            int n_idx = scheduler.n_idx();
            [[maybe_unused]] uint32_t sfb_mma_col = 0;
            if constexpr (IsSfbUnaligned) {
                // The window lands from column 0 and the MMA starts at the
                // tile's own column (already moved to the even one by 224).
                const uint32_t sfb_row_col = (sfb_row0(scheduler) % 128) / 32;
                sfb_mma_col = sfb_row_col & ~1u;
            }
            auto thr_tSFB_s2t_tile = thr_tSFB_s2t;
            auto tmem_SFB_mma = [&]() {
                // A 64-column SfAtom tile is half of a 128-column atom, so the
                // TMEM column depends on which half it is.
                if constexpr (IsCtaN64) {
                    auto tmem_SFB_tmp = tmem_SFB;
                    tmem_SFB_tmp.data() =
                        tmem_SFB_tmp.data().get() + (n_idx % VSPerCtaN) * 2;
                    return tmem_SFB_tmp;
                } else if constexpr (IsSfbUnaligned) {
                    auto tmem_SFB_tmp = tmem_SFB;
                    tmem_SFB_tmp.data() =
                        tmem_SFB_tmp.data().get() + sfb_mma_col;
                    return tmem_SFB_tmp;
                } else {
                    return tmem_SFB;
                }
            }();

            if constexpr (KernelTraits::KMixedN) {
                // Only the N field changes. The K-major descriptors and
                // the two full-size TMEM accumulator slots stay in place.
                const int cols = scheduler.mixed_tail()
                                     ? KernelTraits::KLastWaveN
                                     : KernelTraits::KBlockN;
                tiled_mma.idesc_.n_dim_ = cols >> 3;
            }
            tiled_mma.accumulate_ = cute::UMMA::ScaleOut::Zero;

            const uint32_t k_lo = scheduler.k_begin();
            const uint32_t k_hi = scheduler.k_end();
#pragma unroll(KernelTraits::KDirectGrid ? 2 : 0)
            for (uint32_t k_tile_id = k_lo; k_tile_id < k_hi; ++k_tile_id) {
                prologue_stage_idx = mainloop_pipe_consumer_state.index();
                if constexpr (KStreamK) {
                    mainloop_pipeline.consumer_wait(
                        mainloop_pipe_consumer_state);
                } else {
                    if (k_tile_id != k_lo || !next_tile_ready) {
                        mainloop_pipeline.consumer_wait(
                            mainloop_pipe_consumer_state);
                    }
                }
                if constexpr (!KIsBF16) {
                    if (select_thr) {
                        copy(tiled_copy_s2t_SFA,
                             thr_sSFA_s2t(cute::_, cute::_, cute::_, cute::_,
                                          prologue_stage_idx),
                             thr_tSFA_s2t(cute::_, cute::_, cute::_, cute::_));
                        copy(tiled_copy_s2t_SFB,
                             thr_sSFB_s2t(cute::_, cute::_, cute::_, cute::_,
                                          prologue_stage_idx),
                             thr_tSFB_s2t_tile(cute::_, cute::_, cute::_,
                                               cute::_));
                    }
                }

                if constexpr (KIsBF16) {
                    const int a_stage =
                        KRowTma ? a_state.index() : prologue_stage_idx;
                    CUTLASS_PRAGMA_UNROLL
                    for (int tile = 0; tile < KMTiles; ++tile) {
                        if constexpr (KDualM) {
                            tiled_mma.accumulate_ =
                                k_tile_id == k_lo ? cute::UMMA::ScaleOut::Zero
                                                  : cute::UMMA::ScaleOut::One;
                        }
                        CUTLASS_PRAGMA_UNROLL
                        for (uint32_t k_block_id = 0; k_block_id < iter_k;
                             ++k_block_id) {
                            gemm(tiled_mma,
                                 tile_rA(cute::_, cute::_, k_block_id,
                                         a_stage * KMTiles + tile),
                                 tile_rB(cute::_, cute::_, k_block_id,
                                         prologue_stage_idx),
                                 tmem_accumulators(
                                     cute::_, cute::_, cute::_,
                                     KDualM ? tile : epilogue_stage_idx));
                            tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
                        }
                    }
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (uint32_t k_block_id = 0; k_block_id < iter_k;
                         ++k_block_id) {
                        gemm(tiled_mma.with(
                                 tiled_mma.accumulate_,
                                 tmem_SFA(cute::_, cute::_, k_block_id),
                                 tmem_SFB_mma(cute::_, cute::_, k_block_id)),
                             tile_rA(cute::_, cute::_, k_block_id,
                                     prologue_stage_idx),
                             tile_rB(cute::_, cute::_, k_block_id,
                                     prologue_stage_idx),
                             tmem_accumulators(cute::_, cute::_, cute::_,
                                               epilogue_stage_idx));
                        tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
                    }
                }

                mainloop_pipeline.consumer_release(
                    mainloop_pipe_consumer_state);

                if constexpr (KRowTma) ++a_state;
                ++mainloop_pipe_consumer_state;
            }

            accumulator_pipeline.producer_commit(
                accumulator_pipe_producer_state);
            ++accumulator_pipe_producer_state;
            if constexpr (KDualM) {
                accumulator_pipeline.producer_commit(
                    accumulator_pipe_producer_state);
                ++accumulator_pipe_producer_state;
            }
            scheduler.advance();

            if constexpr (!KStreamK) {
                next_tile_ready = scheduler.is_valid();
                if (next_tile_ready) {
                    accumulator_pipeline.producer_acquire(
                        accumulator_pipe_producer_state);
                    mainloop_pipeline.consumer_wait(
                        mainloop_pipe_consumer_state);
                }
            }

            // TMEM overlap sync: wait for the overlap warp-group to finish
            // reading the shared TMEM columns before MMA zeroes the next stage.
            //
            // CTA-local part: 1 wg (128 thr) + MMA warp (32 thr) = 160 threads.
            // The overlap wg does bar.arrive (non-blocking) in the epilogue;
            // MMA does bar.sync here (blocking, released once the wg arrives).
            //
            // Cluster part (pair-UMMA only): additionally wait on the cluster-
            // scope mbarrier so the non-leader CTA's overlap wg is also done.
            if constexpr (KernelTraits::KTmemOverlapCols > 0) {
                constexpr int overlap_bar_threads = 4 * 32 + 32;
                cutlass::arch::NamedBarrier overlap_barrier(
                    overlap_bar_threads, 0 /*user barrier id*/);
                overlap_barrier.arrive_and_wait();

                if constexpr (KernelTraits::KNumCTA > 1) {
                    // Wait for all CTAs' overlap wgs to arrive.
                    // Phase parity alternates each tile iteration.
                    cutlass::arch::ClusterBarrier::wait(
                        &shared_storage.overlap_cluster_bar, overlap_phase);
                    overlap_phase ^= 1;
                }
            }
        }

        accumulator_pipeline.producer_tail(accumulator_pipe_producer_state);
    }
};

}  // namespace halops
