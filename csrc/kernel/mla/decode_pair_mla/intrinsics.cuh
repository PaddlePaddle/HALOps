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
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/barrier.h>

#include <cstdint>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/config.hpp>

#include "common/ptx.cuh"
#include "kernel/mla/mla_intrinsics.cuh"

namespace halops::mla::detail {

using Bar = cutlass::arch::ClusterBarrier;
using NamedBar = cutlass::arch::NamedBarrier;

// Converts a generic shared-memory pointer to its 32-bit CTA address.
CUTE_DEVICE uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Builds a 128-byte swizzled SM100 UMMA shared-memory operand descriptor.
template <class C>
CUTE_DEVICE uint64_t sw128_desc(const void* p, uint32_t lbo) {
    cute::UMMA::SmemDescriptor d;
    d.version_ = 1;
    d.layout_type_ = uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B);
    d.start_address_ = smem_u32(p) >> C::kUmmaAddrShift;
    d.leading_byte_offset_ = lbo >> C::kUmmaAddrShift;
    d.stride_byte_offset_ = C::kAtomBytes >> C::kUmmaAddrShift;
    return d;
}

// Builds the 32-bit SM100 2-CTA UMMA instruction descriptor for bf16 inputs.
template <class C, int N, cute::UMMA::Major BMajor>
CUTE_DEVICE uint32_t instr_desc() {
    return static_cast<uint32_t>(
        cute::UMMA::make_runtime_instr_desc<
            cutlass::bfloat16_t, cutlass::bfloat16_t, float, 2 * C::kHeads, N,
            cute::UMMA::Major::K, BMajor>() >>
        C::kInstrDescShift);
}

// Issues a 2-CTA SM100 UMMA with both operands in shared memory.
CUTE_DEVICE void umma_ss_2cta(uint32_t d, uint64_t a, uint64_t b,
                              uint32_t idesc, bool accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(uint32_t(accumulate)));
}

// Issues a 2-CTA SM100 UMMA with operand A in TMEM and operand B in SMEM.
CUTE_DEVICE void umma_ts_2cta(uint32_t d, uint32_t a, uint64_t b,
                              uint32_t idesc, bool accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n}\n" ::"r"(
            d),
        "r"(a), "l"(b), "r"(idesc), "r"(uint32_t(accumulate)));
}

// Gathers four 2D rows into cluster shared memory without an L2 cache hint.
CUTE_DEVICE void tma_gather4_no_hint(const CUtensorMap* map, uint64_t* bar,
                                     void* dst, int col, int r0, int r1, int r2,
                                     int r3) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier:"
        ":complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(
            smem_u32(dst)),
        "l"(map), "r"(col), "r"(r0), "r"(r1), "r"(r2), "r"(r3),
        "r"(smem_u32(bar))
        : "memory");
}

// Computes the byte offset of row r in a SW128 tile of 8-row atoms.
template <class C>
CUTE_DEVICE int row_offset(int r) {
    return (r / C::kAtomRows) * C::kAtomBytes +
           (r % C::kAtomRows) * C::kRowPitch;
}

// Computes the byte offset of swizzled 16-byte chunk c in row r.
template <class C>
CUTE_DEVICE int sw128_offset(int r, int c) {
    return row_offset<C>(r) + (c ^ (r % C::kAtomRows)) * C::kChunk;
}

// Precomputes the swizzle-tagged base address of row r inside a SW128 box.
template <class C>
CUTE_DEVICE uint32_t swizzled_row(const void* box, int row) {
    return (smem_u32(box) + row * C::kRowPitch) |
           (row % C::kAtomRows) * C::kChunk;
}

// Dequantizes 8 fp8 elements using an UE8M0 exponent scale.
template <class C>
CUTE_DEVICE uint4 dequant8(uint32_t lo, uint32_t hi, uint8_t e8) {
    const uint32_t raw[2] = {lo, hi};
    const auto* f8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(raw);
    const nv_bfloat16 scale =
        __ushort_as_bfloat16(uint16_t(e8) << C::kBf16Mant);
    uint4 out;
    auto* o = reinterpret_cast<nv_bfloat162*>(&out);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < C::kElemsPerChunk / 2; ++i) {
        o[i] = fp8x2_to_bf16x2_with_scale(f8[i], scale);
    }
    return out;
}

// Dequantizes 8 fp8 elements using an inline fp32 multiplier (DSA).
template <class C>
CUTE_DEVICE uint4 dequant8_f32(uint32_t lo, uint32_t hi, float scale) {
    const uint32_t raw[2] = {lo, hi};
    const auto* f8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(raw);
    const nv_bfloat16 s = __float2bfloat16(scale);
    uint4 out;
    auto* o = reinterpret_cast<nv_bfloat162*>(&out);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < C::kElemsPerChunk / 2; ++i) {
        o[i] = fp8x2_to_bf16x2_with_scale(f8[i], s);
    }
    return out;
}

CUTE_DEVICE void cp_async4(int* dst, const int* src) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(dst)),
        "l"(src)
        : "memory");
}

CUTE_DEVICE void cp_async8(void* dst, const void* src) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_u32(dst)),
        "l"(src)
        : "memory");
}

CUTE_DEVICE void cp_async16(void* dst, const void* src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)),
        "l"(src)
        : "memory");
}

CUTE_DEVICE void cp_async_arrive_noinc(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(
                     smem_u32(bar))
                 : "memory");
}

CUTE_DEVICE void tma_store_2d(const CUtensorMap* map, const void* src, int col,
                              int row) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], "
        "[%1];" ::"l"(map),
        "r"(smem_u32(src)), "r"(col), "r"(row)
        : "memory");
}

CUTE_DEVICE void bulk_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

CUTE_DEVICE void bulk_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

CUTE_DEVICE void bulk_load(void* dst, const void* src, uint32_t bytes,
                           uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
        "l"(src), "r"(bytes), "r"(smem_u32(bar))
        : "memory");
}

CUTE_DEVICE void red_release_add(int* ptr, int v) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(v)
                 : "memory");
}

CUTE_DEVICE uint32_t xor_words(const uint4* v, int n) {
    uint32_t x = 0;
    for (int i = 0; i < n; ++i) x ^= v[i].x ^ v[i].w;
    return x;
}

template <class C>
CUTE_DEVICE void pair_sync(int t) {
    NamedBar::sync(2 * C::kWarp, C::kPairBar + t / C::kWarp % 2);
}

template <class C>
CUTE_DEVICE void qo_wait(uint64_t* bar, int phase, int t) {
    if (t < C::kWarp) Bar::wait(bar, phase);
    NamedBar::sync(C::kWarpGroup, C::kQoBar);
}

template <class C>
CUTE_DEVICE void merge_sync() {
    NamedBar::sync(C::kMergeThreads, C::kMergeBar);
}

}  // namespace halops::mla::detail
