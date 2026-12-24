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

#include <cstdint>

#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_traits.cuh"
#include "kernel/moe/moe_workspace.cuh"

namespace halops::moe {

// Which projection the scheduler is enumerating.
enum class BlockPhase : std::uint32_t { kNone = 0u, kUp = 1u, kDown = 2u };

// No further expert for this block.
inline constexpr std::uint32_t kNoExpert = 0xffffffffu;

// One scheduled (expert, m-block) task.
struct TaskInfo {
    std::uint32_t local_expert_idx;
    std::uint32_t m_block_idx;
    std::uint32_t next_expert_idx;
    std::uint32_t task_id;
};

// Blocks that share one routed-expert task; the width is a runtime value.
struct CtaGroup {
    std::uint32_t group_idx;
    std::uint32_t cta_idx_in_group;
    std::uint32_t num_groups;

    __device__ explicit CtaGroup(MoERuntime const& runtime) {
        int quotient = 0;
        int remainder = 0;
        runtime.ctas_per_expert_divmod.fast_divmod(
            quotient, remainder, static_cast<int>(blockIdx.x));
        group_idx = static_cast<std::uint32_t>(quotient);
        cta_idx_in_group = static_cast<std::uint32_t>(remainder);
        num_groups = static_cast<std::uint32_t>(
            runtime.ctas_per_expert_divmod.div(static_cast<int>(gridDim.x)));
    }

    __device__ bool in_whole_group() const { return group_idx < num_groups; }
};

template <typename KernelTraits>
class TaskScheduler {
  public:
    using Traits = KernelTraits;
    using Dims = typename Traits::MoEDims;
    using SharedStorage = MoESharedStorage<Dims>;
    using Workspace = MoEWorkspace<Dims>;

    using Group = CtaGroup;
    // `down_grid_task` entry that ends a block's down task sequence.
    static constexpr std::uint32_t kNoTask = SharedStorage::kNoDownTask;

    __device__ TaskScheduler(SharedStorage* smem, Workspace const* workspace,
                             MoERuntime const& runtime)
        : cta_group_(runtime),
          num_ctas_per_expert_(runtime.num_ctas_per_expert),
          ctas_per_expert_divmod_(runtime.ctas_per_expert_divmod),
          smem_(smem),
          workspace_(workspace) {}

    // Open the sequence for `phase`; `expert_count` is a runtime upper bound.
    __device__ void begin_phase(BlockPhase phase, std::uint32_t expert_count) {
        // All warps walked the same up sequence. Reuse its length to
        // continue the weight and accumulator rings in the down phase.
        if (phase == BlockPhase::kDown) up_tasks_ = task_count_;
        phase_ = phase;
        expert_count_ = expert_count;
        task_count_ = 0u;
        if (phase == BlockPhase::kUp) next_ = first_up_expert();
    }

    // The down TMA thread claims and publishes the next task before
    // consumption.
    __device__ void claim_next_task() {
        // claim_first_down_task may have published this task during up.
        if (smem_->down_tasks_claimed > task_count_) return;
        const std::uint32_t num_tasks = expert_count_ * num_ctas_per_expert_;
        const std::uint32_t num_static_tasks =
            cta_group_.num_groups * num_ctas_per_expert_;
        std::uint32_t grid_task = kNoTask;
        if (task_count_ == 0u && cta_group_.in_whole_group()) {
            grid_task = static_down_task();
        } else if (num_tasks > num_static_tasks) {
            const std::uint32_t claimed =
                workspace_->cta_comm->claim_down_task(smem_->launch_parity);
            if (claimed < num_tasks - num_static_tasks)
                grid_task = num_static_tasks + claimed;
        }
        store_claim(task_count_, grid_task);
    }

    // A whole group's first down task is static, so the down TMA thread can
    // publish it while up runs and the down loaders start on it early.
    __device__ void claim_first_down_task() {
        if (cta_group_.in_whole_group()) store_claim(0u, static_down_task());
    }

    // The next task of this block, or false once its sequence is exhausted.
    __device__ bool get_next_task(TaskInfo& task) {
        if (phase_ == BlockPhase::kDown) return get_next_down_task(task);
        if (next_ >= expert_count_) return false;
        const std::uint32_t after = next_ + cta_group_.num_groups;
        task.local_expert_idx = next_;
        task.m_block_idx = cta_group_.cta_idx_in_group;
        task.next_expert_idx = after < expert_count_ ? after : kNoExpert;
        task.task_id = task_count_++;
        next_ = after;
        return true;
    }

    // The id the next `get_next_task` will hand out.
    __device__ std::uint32_t next_task_id() const { return task_count_; }

    // Prime the first up expert before entering the task loop.
    __device__ bool is_active() const { return next_ < expert_count_; }
    __device__ std::uint32_t first_expert_idx() const { return next_; }
    __device__ Group const& cta_group() const { return cta_group_; }

    // This block's up task count.
    __device__ std::uint32_t up_task_count() const { return up_tasks_; }

  private:
    // Group g owns up experts g, g + num_groups, ...; others get nothing.
    __device__ std::uint32_t first_up_expert() const {
        return cta_group_.in_whole_group() ? cta_group_.group_idx
                                           : expert_count_;
    }

    // Block m of group g starts down on m-block m of the group's first expert.
    __device__ std::uint32_t static_down_task() const {
        const std::uint32_t task = cta_group_.group_idx * num_ctas_per_expert_ +
                                   cta_group_.cta_idx_in_group;
        return task < expert_count_ * num_ctas_per_expert_ ? task : kNoTask;
    }

    __device__ void store_claim(std::uint32_t idx, std::uint32_t grid_task) {
        smem_->down_grid_task[idx] = static_cast<std::uint16_t>(grid_task);
        shared_store_release_u32(&smem_->down_tasks_claimed, idx + 1u);
    }

    __device__ bool get_next_down_task(TaskInfo& task) {
        while (shared_load_acquire_u32(&smem_->down_tasks_claimed) <=
               task_count_) {
        }
        const std::uint32_t grid_task = smem_->down_grid_task[task_count_];
        if (grid_task == kNoTask) return false;
        int quotient = 0;
        int remainder = 0;
        ctas_per_expert_divmod_.fast_divmod(quotient, remainder,
                                            static_cast<int>(grid_task));
        task.local_expert_idx = static_cast<std::uint32_t>(quotient);
        task.m_block_idx = static_cast<std::uint32_t>(remainder);
        task.next_expert_idx = kNoExpert;
        task.task_id = task_count_++;
        return true;
    }

    Group cta_group_;
    std::uint32_t num_ctas_per_expert_ = 1u;
    cutlass::FastDivmod ctas_per_expert_divmod_{};
    SharedStorage* smem_ = nullptr;
    Workspace const* workspace_ = nullptr;
    BlockPhase phase_ = BlockPhase::kNone;
    std::uint32_t next_ = 0u;
    std::uint32_t expert_count_ = 0u;
    std::uint32_t up_tasks_ = 0u;
    std::uint32_t task_count_ = 0u;
};

}  // namespace halops::moe
