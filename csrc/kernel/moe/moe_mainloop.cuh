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

#include <cutlass/arch/barrier.h>
#include <cutlass/fast_math.h>

#include <cute/arch/copy_sm90_desc.hpp>

#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_cta_comm.cuh"
#include "kernel/moe/moe_mainloop_latent_down.cuh"
#include "kernel/moe/moe_mainloop_routed_down.cuh"
#include "kernel/moe/moe_mainloop_routed_up.cuh"
#include "kernel/moe/moe_mainloop_router.cuh"
#include "kernel/moe/moe_mainloop_shared.cuh"
#include "kernel/moe/moe_mainloop_tail.cuh"
#include "kernel/moe/moe_scheduler.cuh"
#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_tail.cuh"
#include "kernel/moe/moe_tma.cuh"
#include "kernel/moe/moe_traits.cuh"
#include "kernel/moe/moe_workspace.cuh"
#include "kernel/moe/quant_utils.cuh"

namespace halops::moe {

template <typename KernelTraits>
struct CollectiveMainloopMoE {
    using Traits = KernelTraits;
    using Dims = typename Traits::MoEDims;
    using SharedStorage = MoESharedStorage<Dims>;
    using Workspace = MoEWorkspace<Dims>;
    using Router = RouterProjection<KernelTraits, Traits::RouterGemm::kUseUmma>;
    using Latent = LatentDownProjection<KernelTraits>;
    using Tail = TailPhase<KernelTraits>;
    using TailGeometry = TailGeometryT<Dims>;
    using TailRuntimeParams = TailRuntime<TailGeometry>;

    // Routing tables are copied as 4-byte words.
    static constexpr std::uint32_t kRoutingTableWords =
        static_cast<std::uint32_t>(sizeof(MoERoutingTables<Dims>) /
                                   sizeof(std::uint32_t));
    static_assert(sizeof(MoERoutingTables<Dims>) % sizeof(std::uint32_t) == 0u,
                  "the routing tables travel as whole 4-B words");
    static_assert(Workspace::CtaComm::kRouterTableSlices ==
                      WarpRole::kThreadsPerWarp,
                  "one table slice per lane of the copying warp");

    // Runtime tensors and launch scalars.
    struct Arguments {
        MoEProblemSize problem_size;
        const DataType::ElementA* input;
        const typename Traits::RouterGemm::MmaElement* router_weight;
        const typename Traits::RoutedUpGemm::MmaElement* expert_up_weights;
        const typename Traits::RoutedUpGemm::ElementScale*
            expert_up_weights_scale;
        const typename Traits::RoutedDownGemm::MmaElement* expert_down_weights;
        const typename Traits::RoutedDownGemm::ElementScale*
            expert_down_weights_scale;
        const typename Traits::SharedUpGemm::MmaElement* shared_up_weight;
        const typename Traits::SharedUpGemm::ElementScale*
            shared_up_weight_scale;
        const typename Traits::SharedDownGemm::MmaElement* shared_down_weight;
        const typename Traits::SharedDownGemm::ElementScale*
            shared_down_weight_scale;
        const typename Traits::LatentDownGemm::MmaElement* latent_down_weight;
        const typename Traits::LatentDownGemm::ElementScale*
            latent_down_weight_scale;
        const typename TailGeometry::ElementWeight* tail_fc2_w8;
        const typename TailGeometry::ElementScale* tail_fc2_scale;
        const DataType::ElementA* tail_norm_weight;
        std::uint8_t* tail_uc_base[TailGeometryT<Dims>::kTpSize];
        std::uint8_t* tail_mc_base;
        std::uint32_t* tail_epochs;
        DataType::ElementOut* tail_out;
        Workspace workspace;
        std::uint32_t top_k;
        std::uint32_t tail_rank;
        ScoringFunc scoring_func;
        bool renormalize;
        const float* correction_bias;
        const float* per_expert_scale;
        Activation activation;
        float situ_beta;
        float situ_linear_beta;
        MoELayouts layouts;
        MoERuntime runtime;
        float tail_eps;
    };

    // Device-side launch parameters.
    struct Params {
        MoEProblemSize problem_size;
        MoERuntime runtime;
        const DataType::ElementA* __restrict__ input;
        const typename Traits::RoutedUpGemm::
            MmaElement* __restrict__ expert_weights_up;
        const typename Traits::RoutedUpGemm::
            ElementScale* __restrict__ expert_scales_up;
        const typename Traits::RoutedDownGemm::
            MmaElement* __restrict__ expert_weights_down;
        const typename Traits::RoutedDownGemm::
            ElementScale* __restrict__ expert_scales_down;
        const typename Traits::LatentDownGemm::
            MmaElement* __restrict__ latent_down_weight;
        const typename Traits::LatentDownGemm::
            ElementScale* __restrict__ latent_down_weight_scale;
        const typename Traits::SharedUpGemm::
            MmaElement* __restrict__ shared_up_weight;
        const typename Traits::SharedUpGemm::
            ElementScale* __restrict__ shared_up_scale;
        const typename Traits::SharedDownGemm::
            MmaElement* __restrict__ shared_down_weight;
        const typename Traits::SharedDownGemm::
            ElementScale* __restrict__ shared_down_scale;
        const typename TailGeometry::ElementWeight* tail_fc2_w8;
        const typename TailGeometry::ElementScale* tail_fc2_scale;
        const DataType::ElementA* tail_norm_weight;
        std::uint8_t* tail_uc_base[TailGeometryT<Dims>::kTpSize];
        std::uint8_t* tail_publish_base;
        std::uint32_t* tail_epochs;
        DataType::ElementOut* tail_out;
        Workspace workspace;
        std::uint32_t top_k;
        ScoringFunc scoring_func;
        bool renormalize;
        const float* correction_bias;
        const float* per_expert_scale;
        Activation activation;
        float situ_beta;
        float situ_linear_beta;
        MoELayouts layouts;
        float tail_eps;
        std::uint32_t tail_shared_ctas;
        std::uint32_t tail_rank;
        TailRuntimeParams tail_runtime;
        alignas(128) CUtensorMap tma_up_weights_desc;
        alignas(128) CUtensorMap tma_input_desc;
        alignas(128) CUtensorMap tma_router_input_desc;
        alignas(128) CUtensorMap tma_router_weights_desc;
        alignas(128) CUtensorMap tma_down_weights_desc;
        alignas(128) CUtensorMap tma_down_scale_desc;
        alignas(128) CUtensorMap tma_down_activations_desc;
        alignas(128) CUtensorMap tma_latent_down_weight_desc;
        alignas(128) CUtensorMap tma_shared_up_desc;
        alignas(128) CUtensorMap tma_shared_down_desc;
        alignas(128) CUtensorMap tma_shared_down_scale_desc;
    };

    // Builds the device parameters, including the TMA descriptors.
    static Params to_underlying_arguments(Arguments const& args) {
        Params params{};
        auto const& problem = args.problem_size;
        params.problem_size = problem;
        params.input = args.input;
        params.expert_weights_up = args.expert_up_weights;
        params.expert_scales_up = args.expert_up_weights_scale;
        params.expert_weights_down = args.expert_down_weights;
        params.expert_scales_down = args.expert_down_weights_scale;
        params.latent_down_weight = args.latent_down_weight;
        params.latent_down_weight_scale = args.latent_down_weight_scale;
        params.shared_up_weight = args.shared_up_weight;
        params.shared_up_scale = args.shared_up_weight_scale;
        params.shared_down_weight = args.shared_down_weight;
        params.shared_down_scale = args.shared_down_weight_scale;
        params.tail_fc2_w8 = args.tail_fc2_w8;
        params.tail_fc2_scale = args.tail_fc2_scale;
        params.tail_norm_weight = args.tail_norm_weight;
        params.workspace = args.workspace;
        params.tail_out = args.tail_out;
        for (int r = 0; r < TailGeometryT<Dims>::kTpSize; ++r) {
            params.tail_uc_base[r] = args.tail_uc_base[r];
        }
        params.tail_epochs = args.tail_epochs;
        params.top_k = args.top_k;
        params.scoring_func = args.scoring_func;
        params.renormalize = args.renormalize;
        params.correction_bias = args.correction_bias;
        params.per_expert_scale = args.per_expert_scale;
        params.activation = args.activation;
        params.situ_beta = args.situ_beta;
        params.situ_linear_beta = args.situ_linear_beta;
        params.tail_eps = args.tail_eps;
        params.layouts = args.layouts;
        params.runtime = args.runtime;
        params.tail_shared_ctas = args.runtime.num_shared_ctas;
        params.tail_rank = args.tail_rank;
        params.tail_runtime = TailRuntimeParams(
            problem.hidden_size, problem.latent_size, args.tail_rank,
            args.tail_uc_base[args.tail_rank]);
        params.tail_publish_base =
            args.tail_mc_base +
            static_cast<std::int64_t>(args.tail_rank) *
                params.tail_runtime.mailbox_rank_stride_bytes;

        const std::uint64_t expert_width = problem.input_size();

        constexpr std::uint64_t kInputBytes = sizeof(DataType::ElementA);
        constexpr std::uint32_t kChunkElems =
            128u / static_cast<std::uint32_t>(kInputBytes);
        constexpr std::uint32_t kInputTileChunks =
            Traits::LatentDownGemm::kTileShapeK / kChunkElems;
        static_assert(
            kInputTileChunks * kChunkElems == Traits::SharedUpGemm::kTileShapeK,
            "the latent and shared up loads share one input box");
        std::uint64_t input_shape[3] = {kChunkElems, problem.num_tokens,
                                        problem.hidden_size / kChunkElems};
        std::uint64_t input_strides[2] = {problem.hidden_size * kInputBytes,
                                          128u};
        params.tma_input_desc = CreateTmaDesc<3>(
            "input", args.input, input_shape, input_strides,
            {kChunkElems, Traits::SharedUpGemm::kTileShapeN, kInputTileChunks});
        params.tma_router_input_desc = CreateTmaDesc<3>(
            "router input", args.input, input_shape, input_strides,
            {kChunkElems, Traits::RouterGemm::kTileShapeN,
             Traits::RouterGemm::MmaCore::kNumSwizzleBoxKs});

        std::uint64_t router_w_shape[3] = {
            kChunkElems,
            static_cast<std::uint64_t>(problem.num_router_gates) *
                problem.num_experts,
            problem.hidden_size / kChunkElems};
        std::uint64_t router_w_strides[2] = {problem.hidden_size * kInputBytes,
                                             128u};
        std::uint32_t router_w_box[3] = {
            kChunkElems, Traits::RouterGemm::kTileShapeM,
            Traits::RouterGemm::MmaCore::kNumSwizzleBoxKs};
        params.tma_router_weights_desc =
            CreateTmaDesc<3>("router weights", args.router_weight,
                             router_w_shape, router_w_strides, router_w_box);

        {
            // Packed rows: [128-value swizzle box][row][K half] so one box
            // covers a whole 128-row K tile. The caller interleaves the
            // gate/up rows of every expert with transform_weights_for_moe.
            using UpGemm = typename Traits::RoutedUpGemm;
            constexpr std::uint64_t kUpBits =
                cute::sizeof_bits_v<typename UpGemm::MmaElement>;
            constexpr std::uint32_t kSwizzleBoxK =
                UpGemm::MmaCore::kSwizzleBoxK;
            std::uint64_t up_w_shape[3] = {kSwizzleBoxK,
                                           std::uint64_t{problem.num_experts} *
                                               2u * problem.intermediate_size,
                                           expert_width / kSwizzleBoxK};
            std::uint64_t up_w_strides[2] = {expert_width * kUpBits / 8u,
                                             kSwizzleBoxK * kUpBits / 8u};
            std::uint32_t up_w_box[3] = {kSwizzleBoxK, UpGemm::kTileShapeM,
                                         UpGemm::MmaCore::kNumSwizzleBoxKs};
            constexpr auto promotion = kUpBits == 4u
                                           ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                           : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
            params.tma_up_weights_desc = CreateTmaDesc<3>(
                "routed_up weights", args.expert_up_weights, up_w_shape,
                up_w_strides, up_w_box, /*use_swizzle=*/true, promotion);
        }

        const std::uint64_t kDownBytes =
            std::uint64_t{problem.intermediate_size} *
            cute::sizeof_bits_v<typename Traits::RoutedDownGemm::MmaElement> /
            8u;
        std::uint64_t down_w_shape[2] = {
            problem.intermediate_size,
            std::uint64_t{problem.num_experts} * expert_width};
        using Down = typename Traits::RoutedDownGemm;
        const auto tiles_per_load =
            Down::tiles_per_load(args.runtime.down_m_tiles_per_task);
        params.tma_down_weights_desc =
            CreateTmaDesc<2>("routed_down weights", args.expert_down_weights,
                             down_w_shape, {kDownBytes},
                             {Traits::RoutedDownGemm::kTileShapeK,
                              Down::kTileShapeM * tiles_per_load});
        if constexpr (Traits::RoutedDownGemm::MmaCore::kUseBlockscaled) {
            if (args.layouts.routed_down_scale != ScaleLayout::kPlain) {
                // One box carries every row atom of a K tile: [16-byte words][K
                // slab][row atom].
                const std::uint64_t kSfKBlocksPerRow =
                    std::uint64_t{problem.intermediate_size} / 128u;
                const std::uint64_t kAtomRows =
                    std::uint64_t{problem.num_experts} * (expert_width / 128u);
                std::uint64_t down_scale_shape[3] = {128u, kSfKBlocksPerRow,
                                                     kAtomRows};
                std::uint64_t down_scale_strides[2] = {512u,
                                                       kSfKBlocksPerRow * 512u};
                params.tma_down_scale_desc = CreateTmaDesc<3>(
                    "routed_down weight_scales",
                    reinterpret_cast<const std::uint32_t*>(
                        args.expert_down_weights_scale),
                    down_scale_shape, down_scale_strides,
                    {128u, 1u,
                     Down::ScaleTraits::kNumSfaAtoms * tiles_per_load},
                    false);
            }
        }
        const auto& routed_up_out = args.workspace.routed_up_out.values;
        params.tma_down_activations_desc =
            CreateTmaDesc<2>("routed_down input", routed_up_out.data,
                             {routed_up_out.shape[1], routed_up_out.shape[0]},
                             {std::uint64_t{routed_up_out.shape[1]} *
                              sizeof(*routed_up_out.data)},
                             {128u, problem.num_tokens});

        using SharedUp = typename Traits::SharedUpGemm;
        constexpr std::uint64_t kSharedUpElemBytes =
            sizeof(typename SharedUp::MmaElement);
        {
            // As above: [128-value swizzle box][row][K half].
            constexpr std::uint32_t kSwizzleBoxK =
                SharedUp::MmaCore::kSwizzleBoxK;
            std::uint64_t shared_up_w_shape[3] = {
                kSwizzleBoxK, std::uint64_t{problem.intermediate_size} * 2u,
                std::uint64_t{problem.hidden_size} / kSwizzleBoxK};
            std::uint64_t shared_up_w_strides[2] = {
                std::uint64_t{problem.hidden_size} * kSharedUpElemBytes,
                std::uint64_t{kSwizzleBoxK} * kSharedUpElemBytes};
            params.tma_shared_up_desc =
                CreateTmaDesc<3>("shared_up weights", args.shared_up_weight,
                                 shared_up_w_shape, shared_up_w_strides,
                                 /*box=*/
                                 {kSwizzleBoxK, SharedUp::kTileShapeM,
                                  SharedUp::MmaCore::kNumSwizzleBoxKs});
        }
        params.tma_shared_down_desc =
            CreateTmaDesc<2>("shared_down weights", args.shared_down_weight,
                             {problem.intermediate_size, problem.hidden_size},
                             {std::uint64_t{problem.intermediate_size}},
                             {128u, Traits::SharedDownGemm::kTileShapeM});
        if constexpr (Traits::SharedDownGemm::MmaCore::kUseBlockscaled) {
            const std::uint64_t kSharedDownSlabs =
                problem.intermediate_size / 128u;
            const std::uint64_t kSharedDownAtomRows =
                problem.hidden_size / 128u;
            if (args.layouts.shared_down_scale == ScaleLayout::kSfAtom) {
                std::uint64_t shared_down_scale_shape[3] = {
                    128u, kSharedDownSlabs, kSharedDownAtomRows};
                std::uint64_t shared_down_scale_strides[2] = {
                    512u, kSharedDownSlabs * 512u};
                using DownScaleTraits =
                    typename Traits::SharedDownGemm::ScaleTraits;
                params.tma_shared_down_scale_desc = CreateTmaDesc<3>(
                    "shared_down weight_scales",
                    reinterpret_cast<const std::uint32_t*>(
                        args.shared_down_weight_scale),
                    shared_down_scale_shape, shared_down_scale_strides,
                    {128u, 1u, DownScaleTraits::kNumSfaAtoms}, false);
            }
        }

        if (args.latent_down_weight != nullptr) {
            using LatentGemm = typename Traits::LatentDownGemm;
            constexpr std::uint64_t kLatentElemBits =
                cute::sizeof_bits_v<typename LatentGemm::MmaElement>;
            const std::uint64_t kLatentBytes =
                std::uint64_t{problem.hidden_size} * kLatentElemBits / 8u;
            constexpr std::uint32_t kLatentChunkK =
                LatentGemm::MmaCore::kSwizzleBoxK;
            std::uint64_t latent_down_w_shape[3] = {
                kLatentChunkK, problem.latent_size,
                std::uint64_t{problem.hidden_size} / kLatentChunkK};
            std::uint64_t latent_down_w_strides[2] = {
                kLatentBytes,
                std::uint64_t{kLatentChunkK} * kLatentElemBits / 8u};
            std::uint32_t latent_down_w_box[3] = {
                kLatentChunkK, LatentGemm::kTileShapeM,
                LatentGemm::MmaCore::kNumSwizzleBoxKs};
            params.tma_latent_down_weight_desc = CreateTmaDesc<3>(
                "latent_down weights", args.latent_down_weight,
                latent_down_w_shape, latent_down_w_strides, latent_down_w_box);
        }
        return params;
    }

    // Run latent down projection on its assigned CTAs.
    __device__ void run_latent_down(Params const& params,
                                    SharedStorage* __restrict__ smem) {
        if (params.problem_size.use_latent) {
            Latent::run(params.tma_latent_down_weight_desc,
                        params.tma_input_desc, params.latent_down_weight_scale,
                        &params.workspace, smem,
                        params.layouts.latent_down_scale, params.problem_size,
                        params.runtime);
        }
    }

    // Run the shared expert on its assigned CTAs.
    __device__ void run_shared(Params const& params,
                               SharedStorage* __restrict__ smem) {
        using Shared = SharedUpProjectionBase<Traits>;
        using Up = SharedUpProjection<Traits>;
        using Down = SharedDownProjection<Traits>;

        if (!params.runtime.is_shared_cta()) return;

        auto* workspace = &params.workspace;
        Up::run(params.tma_shared_up_desc, params.tma_input_desc,
                params.shared_up_scale, workspace, smem, params.problem_size,
                params.activation, params.situ_beta, params.situ_linear_beta,
                params.runtime);
        Down::run(params.tma_shared_down_desc,
                  params.tma_shared_down_scale_desc, params.shared_down_scale,
                  workspace, smem, params.layouts.shared_down_scale,
                  params.problem_size, params.runtime);
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            workspace->cta_comm->publish_shared_down_tasks(smem->launch_parity,
                                                           1u);
        }
    }

    // Compute router logits and build routing tables.
    __device__ static void run_router_topk(
        Params const& params, Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t lane_idx) {
        constexpr std::uint32_t kExpertsPerThread = Dims::kNumExperts / 32u;

        // Use one warp per token; cluster pairs divide wider token batches.
        const bool coop_topk =
            params.runtime.cluster_size >= 2u &&
            params.problem_size.num_tokens > WarpRole::kCalcWarpCount;
        const auto correction_bias =
            load_correction_bias<kExpertsPerThread>(params.correction_bias);
        if (threadIdx.x == 0u) {
            workspace->cta_comm->wait_router_tasks(
                smem->launch_parity, params.runtime.num_router_ctas *
                                         params.runtime.num_router_gates);
        }
        WarpRole::sync_calc_threads();
        const std::uint32_t calc_warp_idx = WarpRole::get_calc_warp_idx();
        // Cluster pairs select one token half per CTA.
        constexpr std::uint32_t kTokensPerCta = (Dims::kNumTokens + 1u) / 2u;
        static_assert(kTokensPerCta <= WarpRole::kCalcWarpCount,
                      "one warp per token must cover a split block");
        const std::uint32_t tok_base =
            coop_topk ? (blockIdx.x % 2u) * kTokensPerCta : 0u;
        const std::uint32_t tok_end =
            coop_topk
                ? min(tok_base + kTokensPerCta, params.problem_size.num_tokens)
                : params.problem_size.num_tokens;
        // One call site keeps a single copy of the selection code.
#pragma unroll 1
        for (std::uint32_t tok = tok_base + calc_warp_idx; tok < tok_end;
             tok += WarpRole::kCalcWarpCount) {
            topk_one_token<Dims, kExpertsPerThread>(
                tok, params.top_k, params.scoring_func, params.renormalize,
                params.runtime.num_router_gates, correction_bias,
                params.per_expert_scale, workspace, smem);
        }
        WarpRole::sync_calc_threads();
        if (coop_topk) {
            // Exchange token halves through cluster shared memory.
            if (calc_warp_idx == 0u) {
                using Coop = decltype(smem->barriers.router_coop);
                const std::uint32_t peer_rank =
                    cute::block_rank_in_cluster() ^ 1u;
                if (lane_idx == 0u) {
                    smem->barriers.router_coop.arrive();
                    Coop::arrive_remote(
                        smem->barriers.router_coop.partner(peer_rank));
                }
                smem->barriers.router_coop.wait();
                // Copy the partner IDs and weights as 16-byte words.
                constexpr std::uint32_t kPairs = kTokensPerCta * Dims::kMaxTopk;
                static_assert(
                    kPairs * sizeof(std::uint16_t) % sizeof(uint4) == 0u,
                    "a half's ids and weights must be whole words");
                constexpr std::uint32_t kIdWords =
                    kPairs * sizeof(std::uint16_t) / sizeof(uint4);
                constexpr std::uint32_t kWords =
                    kIdWords + kPairs * sizeof(float) / sizeof(uint4);
                static_assert(kWords <= WarpRole::kThreadsPerWarp,
                              "one word per lane");
                const std::uint32_t peer_base =
                    (tok_base + kTokensPerCta) % (kTokensPerCta * 2u);
                const std::uint32_t at = peer_base * Dims::kMaxTopk;
                auto* ids = reinterpret_cast<uint4*>(
                    &smem->routing_scratch.topk_ids[at]);
                auto* weights = reinterpret_cast<uint4*>(
                    &smem->routing_scratch.topk_weights[at]);
                if (lane_idx < kWords) {
                    uint4* word = lane_idx < kIdWords
                                      ? ids + lane_idx
                                      : weights + (lane_idx - kIdWords);
                    *word = cluster_load_v4(
                        cluster_map_shared_rank(word, peer_rank));
                }
                __syncwarp();
            }
            // The other calc warps read the swapped half too.
            WarpRole::sync_calc_threads();
        }
    }

    __device__ void run_router(Params const& params,
                               SharedStorage* __restrict__ smem) {
        Workspace const* __restrict__ workspace = &params.workspace;
        if (params.runtime.is_router_cta()) {
            Router::run(params.tma_router_weights_desc,
                        params.tma_router_input_desc, workspace, smem,
                        params.scoring_func, params.problem_size);
        }

        // Router CTAs build their tables; other CTAs copy the tables published
        // by CTA 0.
        const bool reads_published_tables = !params.runtime.is_router_cta();
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        if (!reads_published_tables) {
            if (WarpRole::is_calc_warp(WarpRole::get_warp_idx())) {
                run_router_topk(params, workspace, smem, lane_idx);
                prepare_routing_tables<Dims>(params.problem_size.num_tokens,
                                             params.top_k, smem);
                // Block 0 hands its finished tables to the other blocks.
                if (blockIdx.x == 0u && WarpRole::get_calc_warp_idx() == 0u) {
                    publish_routing_tables(workspace, smem, lane_idx);
                }
            }
        } else if (WarpRole::is_calc_warp(WarpRole::get_warp_idx()) &&
                   WarpRole::get_calc_warp_idx() == 0u) {
            load_routing_tables(workspace, smem, lane_idx);
        }
    }

    // CTA 0 publishes routing tables in lane-strided word slices.
    __device__ static __forceinline__ void publish_routing_tables(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t lane_idx) {
        constexpr std::uint32_t kPerLane =
            (kRoutingTableWords + WarpRole::kThreadsPerWarp - 1u) /
            WarpRole::kThreadsPerWarp;
        const std::uint32_t* src =
            reinterpret_cast<const std::uint32_t*>(&smem->routing);
        std::uint32_t* dst =
            reinterpret_cast<std::uint32_t*>(workspace->router_tables);
        // Every lane's build stores land before the copy reads them.
        __syncwarp();
        std::uint32_t words[kPerLane];
#pragma unroll
        for (std::uint32_t j = 0; j < kPerLane; ++j) {
            const std::uint32_t i = lane_idx + j * WarpRole::kThreadsPerWarp;
            if (i < kRoutingTableWords) words[j] = src[i];
        }
#pragma unroll
        for (std::uint32_t j = 0; j < kPerLane; ++j) {
            const std::uint32_t i = lane_idx + j * WarpRole::kThreadsPerWarp;
            if (i < kRoutingTableWords) dst[i] = words[j];
        }
        workspace->cta_comm->publish_router_table_slice(smem->launch_parity,
                                                        lane_idx);
    }

    // Each lane acquires and copies its routing-table slice before storing it.
    __device__ static __forceinline__ void load_routing_tables(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t lane_idx) {
        constexpr std::uint32_t kPerLane =
            (kRoutingTableWords + WarpRole::kThreadsPerWarp - 1u) /
            WarpRole::kThreadsPerWarp;
        workspace->cta_comm->wait_router_table_slice(smem->launch_parity,
                                                     lane_idx);
        const std::uint32_t* src =
            reinterpret_cast<const std::uint32_t*>(workspace->router_tables);
        std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&smem->routing);
        std::uint32_t words[kPerLane];
#pragma unroll
        for (std::uint32_t j = 0; j < kPerLane; ++j) {
            const std::uint32_t i = lane_idx + j * WarpRole::kThreadsPerWarp;
            if (i < kRoutingTableWords) words[j] = src[i];
        }
#pragma unroll
        for (std::uint32_t j = 0; j < kPerLane; ++j) {
            const std::uint32_t i = lane_idx + j * WarpRole::kThreadsPerWarp;
            if (i < kRoutingTableWords) dst[i] = words[j];
        }
        __syncwarp();
    }

    // Phase 2: up-projection over this block's tasks, as enumerated by `sched`.
    __device__ void run_up(Params const& params,
                           SharedStorage* __restrict__ smem,
                           TaskScheduler<KernelTraits>& sched) {
        Workspace const* __restrict__ workspace = &params.workspace;
        if (WarpRole::is_other_loader_thread()) {
            if (params.problem_size.use_latent) {
                std::uint32_t num_latent_tasks =
                    params.problem_size.latent_size /
                    Traits::LatentDownGemm::kTileShapeM;
                workspace->cta_comm->wait_latent_tasks(smem->launch_parity,
                                                       num_latent_tasks);
                // Order cross-CTA stores before TMA reads.
                fence_proxy_async_global();
            }
        }
        RoutedUpProjection<KernelTraits>::run(
            params.expert_scales_up, params.activation, params.situ_beta,
            params.situ_linear_beta, workspace, smem,
            params.tma_up_weights_desc, sched, params.problem_size,
            get_tma_cache_hint(true));
    }

    // Run scheduled down-projection tasks and combine their outputs.
    template <typename MTilesPerTask>
    __device__ __forceinline__ void run_down_and_combine(
        Params const& params, SharedStorage* __restrict__ smem,
        TaskScheduler<KernelTraits>& sched, MTilesPerTask m_tiles_per_task) {
        const auto num_k_tiles = params.problem_size.intermediate_size /
                                 Traits::RoutedDownGemm::kTileShapeK;
        RoutedDownProjection<KernelTraits>::run(
            params.expert_scales_down, &params.workspace, smem,
            params.layouts.routed_down_scale, params.tma_down_weights_desc,
            params.tma_down_scale_desc, params.tma_down_activations_desc, sched,
            params.problem_size, m_tiles_per_task, num_k_tiles,
            get_tma_cache_hint(true));
        prefetch_tail_weights(params);
        combine(params, smem, sched.cta_group(), m_tiles_per_task);
    }

    // Prefetch the TMA descriptors.
    __device__ static void prefetch_tma_descriptors(Params const& params) {
        cute::prefetch_tma_descriptor(&params.tma_up_weights_desc);
        cute::prefetch_tma_descriptor(&params.tma_input_desc);
        cute::prefetch_tma_descriptor(&params.tma_router_input_desc);
        cute::prefetch_tma_descriptor(&params.tma_router_weights_desc);
        cute::prefetch_tma_descriptor(&params.tma_down_weights_desc);
        if constexpr (Traits::RoutedDownGemm::MmaCore::kUseBlockscaled) {
            if (params.layouts.routed_down_scale != ScaleLayout::kPlain) {
                cute::prefetch_tma_descriptor(&params.tma_down_scale_desc);
            }
        }
        cute::prefetch_tma_descriptor(&params.tma_down_activations_desc);
    }

    // Initialize barriers, TMEM, descriptor cache and launch parity.
    __device__ void initialize(Params const& params,
                               SharedStorage* __restrict__ smem) {
        Workspace const* __restrict__ workspace = &params.workspace;
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();

        // Block-local setup (barriers, TMEM, descriptors) touches nothing the
        // previous kernel writes, so it overlaps that kernel under PDL.
        if (WarpRole::is_tmem_warp(warp_idx)) {
            // TMEM allocation issued by ONE fully-active warp.
            tmem_alloc(MoETmemPlan<Dims>::kTmemColumns, &smem->tmem_ptr);
        } else if (warp_idx == 1 && lane_idx == 0) {
            // Only this block's prologue role's barriers; a router block's
            // loader warp initializes the router ring itself.
            if (params.runtime.is_latent_cta()) {
                smem->barriers.latent_down.init(
                    static_cast<int>(WarpRole::kCalcWarpCount));
            } else if (params.runtime.is_shared_cta()) {
                smem->barriers.init_shared_ring();
            }
            cutlass::arch::fence_barrier_init();
        } else if (warp_idx == 2 && lane_idx == 0) {
            prefetch_tma_descriptors(params);
            // Every block runs the expert phases.
            smem->barriers.routed.init();
            cutlass::arch::fence_barrier_init();
        } else if (WarpRole::is_weight_loader_warp(warp_idx) &&
                   params.runtime.is_router_cta()) {
            Router::prefetch_first_weight_tiles(params.tma_router_weights_desc,
                                                smem, params.problem_size);
        } else if (warp_idx == 3 && params.runtime.is_router_cta()) {
            prefetch_routing_vectors<Dims>(params.correction_bias,
                                           params.per_expert_scale);
        }

        pdl_wait();
        if (WarpRole::is_weight_loader_warp(warp_idx) &&
            params.runtime.is_router_cta()) {
            Router::prefetch_first_input_tiles(params.tma_router_input_desc,
                                               smem, params.problem_size);
        }
        if (warp_idx == 3 && lane_idx == 0) {
            smem->launch_parity = workspace->cta_comm->claim_parity();
            smem->down_tasks_claimed = 0u;
            smem->down_task_stores = 0u;
        }
        __syncthreads();

        // CTA 0 clears the next launch's readiness state.
        if (blockIdx.x == 0u && WarpRole::is_publish_warp(warp_idx)) {
            const std::uint32_t launch_parity = smem->launch_parity;
            for (std::uint32_t rank = lane_idx;
                 rank < Workspace::kMaxRoutedRows;
                 rank += WarpRole::kThreadsPerWarp) {
                workspace->cta_comm->reset_inactive(launch_parity, rank);
            }
        }
    }

    // Wait for completed m-blocks and combine their partial outputs.
    template <typename MTilesPerTask>
    __device__ __forceinline__ void combine(Params const& params,
                                            SharedStorage* __restrict__ smem,
                                            CtaGroup const& cta_group,
                                            MTilesPerTask m_tiles_per_task) {
        Workspace const* __restrict__ workspace = &params.workspace;
        const std::uint32_t batch_size = params.problem_size.num_tokens;
        // Groups partition the cells of m-block cta_idx_in_group.
        constexpr std::uint32_t calc_threads =
            WarpRole::kCalcWarpCount * WarpRole::kThreadsPerWarp;
        constexpr std::uint32_t combine_threads =
            Traits::kThreads - calc_threads;
        static_assert(combine_threads > 0 &&
                      combine_threads % WarpRole::kThreadsPerWarp == 0);
        if (!cta_group.in_whole_group() || threadIdx.x < calc_threads) return;
        const std::uint32_t m_block = cta_group.cta_idx_in_group;
        constexpr auto tile_m = Traits::RoutedDownGemm::kTileShapeM;
        const auto cols_per_cta = tile_m * m_tiles_per_task;
        const std::uint32_t base_col = m_block * cols_per_cta;
        const std::uint32_t first_cell =
            cta_group.group_idx * combine_threads + threadIdx.x - calc_threads;
        const std::uint32_t cell_stride =
            cta_group.num_groups * combine_threads;
        const std::uint32_t num_cells = batch_size * cols_per_cta;
        const std::uint32_t top_k = params.top_k;

        // Every lane acquires readiness before pushing its output to the tail.
        static_assert(tile_m % WarpRole::kThreadsPerWarp == 0u,
                      "a warp's combine cells must share one token");
        __syncwarp();
        for (std::uint32_t flat = first_cell; flat < num_cells;
             flat += cell_stride) {
            const auto tok = flat / cols_per_cta;
            const auto col = flat % cols_per_cta;
            workspace->cta_comm->wait_down_out_field(
                smem->launch_parity, m_block,
                tok * PackedTokenCounts<Dims>::kBits,
                PackedTokenCounts<Dims>::kMask, top_k);
            emit_cell(params, workspace, tok, base_col + col, top_k,
                      smem->tail_parity);
        }
    }

    __device__ __forceinline__ void prefetch_tail_weights(
        Params const& params) {
        Tail::prefetch_weights(params);
    }

    __device__ void run_tail(Params const& params,
                             SharedStorage* __restrict__ smem,
                             CtaGroup const& cta_group) {
        Tail::run(params, &params.workspace, smem, cta_group);
    }

    // Sum a token's top-k output slots in rank order using FP32.
    __device__ static __forceinline__ float gather_value(
        Workspace const* __restrict__ workspace, std::uint32_t tok,
        std::uint32_t col, std::uint32_t top_k) {
        DataType::ElementOut slot_v[Dims::kMaxTopk];
        const std::uint32_t row_stride = workspace->routed_down_out.shape[1];
        const DataType::ElementOut* slot_pointer =
            workspace->routed_down_out.data +
            static_cast<std::uint64_t>(tok * Dims::kMaxTopk) * row_stride + col;
#pragma unroll
        for (std::uint32_t slot_idx = 0; slot_idx < Dims::kMaxTopk;
             ++slot_idx) {
            slot_v[slot_idx] = *slot_pointer;
            slot_pointer += row_stride;
        }
        float v = 0.f;
#pragma unroll
        for (std::uint32_t k = 0; k < Dims::kMaxTopk; ++k) {
            if (k < top_k) v += static_cast<float>(slot_v[k]);
        }
        return v;
    }

    __device__ __forceinline__ void emit_cell(
        Params const& params, Workspace const* __restrict__ workspace,
        std::uint32_t tok, std::uint32_t col, std::uint32_t top_k,
        std::uint32_t tail_parity) {
        const DataType::ElementOut b = static_cast<DataType::ElementOut>(
            gather_value(workspace, tok, col, top_k));
        Tail::push_cell(params, tok, col, b, tail_parity);
    }
};

}  // namespace halops::moe
