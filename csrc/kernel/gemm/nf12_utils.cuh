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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cutlass/arch/barrier.h>

#include <cstdint>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>

namespace halops::nf12 {

using Barrier = cutlass::arch::ClusterTransactionBarrier;

__device__ __forceinline__ void tcgen05_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tmem_load_wait() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_store_wait() {
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

/// \brief K-major SWIZZLE_128B UMMA operand descriptor of a tile whose rows are
/// 128 B (64 BF16) apart and whose 8-row swizzle atoms are 1024 B apart.
///
/// The tile must be 1024 B aligned; adding 2 to the result advances K by 16
/// elements.
__device__ __forceinline__ uint64_t make_sw128_desc(const void *smem) {
    cute::UMMA::SmemDescriptor desc;
    desc.start_address_ = cute::cast_smem_ptr_to_uint(smem) >> 4;
    desc.leading_byte_offset_ = 1;
    desc.stride_byte_offset_ = 1024 >> 4;
    desc.version_ = 1;
    desc.base_offset_ = 0;
    desc.lbo_mode_ = 0;
    desc.layout_type_ =
        static_cast<uint8_t>(cute::UMMA::LayoutType::SWIZZLE_128B);
    return desc.desc_;
}

/// \brief D[tmem] (+)= A[tmem] * B[smem]^T, BF16 in, FP32 accumulate: A is 128
/// lanes x 8 columns (2 BF16 per column) per K = 16, B is K-major.
__device__ __forceinline__ void umma_bf16_ts(uint32_t tmem_d, uint32_t tmem_a,
                                             uint64_t desc_b, uint32_t idesc,
                                             uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
        "}\n" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}

/// \brief cta_group::2 form, issued by the leader CTA of a pair: A and D are
/// split by lanes over the two CTAs' TMEM, B by rows over their SMEM (same
/// addresses).
__device__ __forceinline__ void umma_bf16_ts_2sm(uint32_t tmem_d,
                                                 uint32_t tmem_a,
                                                 uint64_t desc_b,
                                                 uint32_t idesc,
                                                 uint32_t accumulate) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
        "}\n" ::"r"(tmem_d),
        "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}

/// \brief Arrive on `bar` once every previously issued tcgen05.mma of this
/// thread is complete.
__device__ __forceinline__ void umma_commit(const Barrier &bar) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
        "[%0];" ::"r"(cute::cast_smem_ptr_to_uint(&bar))
        : "memory");
}

/// \brief cta_group::2 form: arrives on `bar` in every CTA of `mask` (cluster
/// ranks).
__device__ __forceinline__ void umma_commit_2sm(const Barrier &bar,
                                                uint16_t mask) {
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
        "multicast::cluster.b64 [%0], %1;" ::"r"(
            cute::cast_smem_ptr_to_uint(&bar)),
        "h"(mask)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(const CUtensorMap *desc,
                                            Barrier &bar, void *smem,
                                            int32_t crd0, int32_t crd1,
                                            uint64_t cache_hint) {
    cute::SM90_TMA_LOAD_2D::copy(desc, reinterpret_cast<uint64_t *>(&bar),
                                 cache_hint, smem, crd0, crd1);
}

// Bit 24 selects the peer CTA. Both loads must notify the pair leader.
__device__ __forceinline__ uint32_t leader_barrier_addr(Barrier &bar) {
    return cute::cast_smem_ptr_to_uint(&bar) & ~(1u << 24);
}

/// \brief 2D TMA into this CTA's SMEM whose bytes complete on the barrier at
/// the same offset in the leader CTA of the pair.
__device__ __forceinline__ void tma_load_2d_2sm(const CUtensorMap *desc,
                                                Barrier &bar, void *smem,
                                                int32_t crd0, int32_t crd1,
                                                uint64_t cache_hint) {
    const uint64_t tensor_map = reinterpret_cast<uint64_t>(desc);
    const uint32_t barrier = leader_barrier_addr(bar);
    const uint32_t dst = cute::cast_smem_ptr_to_uint(smem);
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%3, %4}], [%2], %5;"
        :
        : "r"(dst), "l"(tensor_map), "r"(barrier), "r"(crd0), "r"(crd1),
          "l"(cache_hint)
        : "memory");
}

/// \brief tma_load_2d_2sm multicast to the CTAs of `mask` (same SMEM offset),
/// whose bytes complete on the barrier of their pair leaders.
__device__ __forceinline__ void tma_load_2d_2sm_mc(const CUtensorMap *desc,
                                                   Barrier &bar, void *smem,
                                                   uint16_t mask, int32_t crd0,
                                                   int32_t crd1,
                                                   uint64_t cache_hint) {
    const uint64_t tensor_map = reinterpret_cast<uint64_t>(desc);
    const uint32_t barrier = leader_barrier_addr(bar);
    const uint32_t dst = cute::cast_smem_ptr_to_uint(smem);
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
        "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%4, %5}], [%2], %3, %6;"
        :
        : "r"(dst), "l"(tensor_map), "r"(barrier), "h"(mask), "r"(crd0),
          "r"(crd1), "l"(cache_hint)
        : "memory");
}

/// \brief Contiguous GMEM -> SMEM bulk copy, completion counted on `bar`.
__device__ __forceinline__ void bulk_load(void *smem, const void *gmem,
                                          uint32_t bytes, Barrier &bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];" ::"r"(cute::cast_smem_ptr_to_uint(smem)),
        "l"(gmem), "r"(bytes), "r"(cute::cast_smem_ptr_to_uint(&bar))
        : "memory");
}

/// \brief 32 lanes x 32 columns: thread i writes lane `(addr >> 16) + i`.
__device__ __forceinline__ void tmem_store_32(uint32_t addr,
                                              const uint32_t (&v)[32]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
        "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
        :
        : "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]),
          "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]),
          "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]),
          "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]),
          "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]),
          "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]), "r"(v[30]),
          "r"(v[31]));
}

/// \brief 16 lanes x 16 columns of 32-bit TMEM words in the MMA fragment
/// layout: thread t gets lanes (addr >> 16) + t / 4 (v[0..1], v[4..5]) and + 8
/// (v[2..3], v[6..7]), columns 2 (t % 4) + {0, 1} and + 8 (v[4..7]).
__device__ __forceinline__ void tmem_load_16x256b_x2(uint32_t addr,
                                                     uint32_t *v) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x2.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(addr));
}

/// \brief Four 8 x 8 BF16 matrices stored transposed; thread 8 i + j gives the
/// address of row j of matrix i.
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t smem, uint32_t r0,
                                                  uint32_t r1, uint32_t r2,
                                                  uint32_t r3) {
    asm volatile(
        "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1, %2, "
        "%3, %4};" ::"r"(smem),
        "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&v);
}

constexpr uint64_t kEvictLast =
    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_LAST);

constexpr uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace halops::nf12
