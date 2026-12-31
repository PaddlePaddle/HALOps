"""
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""

from dataclasses import dataclass
from typing import Optional

import torch

__all__ = ["Nf12Weight", "nf12_pack", "nf12_unpack"]

BLOCK_N = 128
BLOCK_K = 64
TILE_ESCAPES = 8
TILE_BYTES = BLOCK_N * BLOCK_K * 3 // 2 + TILE_ESCAPES * 16
WINDOW_LO, WINDOW_HI = 112, 127
PAD_BITS = 0x3B80  # BF16 2^-8 never escapes.
_CHUNK_ELEMENTS = 4 * 1024 * 1024


@dataclass(frozen=True, eq=False)
class Nf12Weight:
    """Packed NF12 weight of an [n, k] BF16 matrix."""

    tiles: torch.Tensor  # uint8 [ceil(n / 128) * ceil(k / 64), TILE_BYTES]
    escapes: torch.Tensor  # int32 [max(1, overflow escapes), 4]
    scale: int  # weights are stored times 2^scale
    n: int
    k: int
    num_escaped_groups: int

    @property
    def bits_per_weight(self) -> float:
        nbytes = self.tiles.numel() + self.escapes.numel() * 4
        return nbytes * 8 / (self.n * self.k)

    @property
    def escape_rate(self) -> float:
        return self.num_escaped_groups / (self.n * self.k // 8)


def _bits(w: torch.Tensor) -> torch.Tensor:
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _choose_scale(weight: torch.Tensor, rows_per_chunk: int) -> int:
    """Power-of-two shift with the fewest escaped groups (then the smallest
    |s|) that keeps every value exactly representable."""
    hist = torch.zeros(256 * 256, dtype=torch.int64, device=weight.device)
    positive = torch.zeros_like(hist)
    exp_max, exp_min_nz = 0, 255
    for r0 in range(0, weight.shape[0], rows_per_chunk):
        bits = _bits(weight[r0 : r0 + rows_per_chunk])
        e = (bits >> 7) & 0xFF
        g = e.view(e.shape[0], -1, 8)
        gmin, gmax = g.amin(-1), g.amax(-1)
        bins = gmin * 256 + gmax
        hist += torch.bincount(bins.flatten(), minlength=256 * 256)
        unsigned = (bits.view_as(g) < 0x8000).all(-1)
        positive += torch.bincount(bins[unsigned], minlength=256 * 256)
        exp_max = max(exp_max, int(gmax.max()))
        # Keep subnormal values intact even when a shift would underflow.
        if ((e == 0) & ((bits & 127) != 0)).any():
            return 0
        nz = e[e > 0]
        if nz.numel():
            exp_min_nz = min(exp_min_nz, int(nz.min()))
    hist = hist.view(256, 256).cpu()
    positive = positive.view(256, 256).cpu()
    best = None
    for s in range(-64, 65):
        if exp_max + s > 254 or exp_min_nz + s < 1:
            continue
        window = slice(WINDOW_LO - s, WINDOW_HI + 1 - s)
        # Nonnegative groups with shifted exponents 112/113 encode the escape marker.
        zero = slice(WINDOW_LO - s, WINDOW_LO - s + 2)
        hits = hist[window, window].sum() - positive[zero, zero].sum()
        key = (-int(hits), abs(s), s)
        if best is None or key < best:
            best = key
    if best is None:
        raise ValueError("nf12_pack: no exact power-of-two scale")
    return best[2]


def _pack_rows(sb: torch.Tensor, k_blocks: int, overflow: list, num_overflow: int):
    rows = sb.shape[0]
    n_blocks = rows // BLOCK_N
    b = sb.view(rows, k_blocks * 8, 8).to(torch.int64)
    exps = (b >> 7) & 0xFF
    nib = (((b >> 15) & 1) << 3) | ((b >> 8) & 7)
    meta = torch.zeros(b.shape[:2], dtype=torch.int64, device=b.device)
    for j in range(4):
        mb = (
            ((nib[..., j] >> 3) << 7)
            | ((nib[..., 4 + (j + 1) % 4] & 7) << 4)
            | ((nib[..., 4 + j] >> 3) << 3)
            | (nib[..., j] & 7)
        )
        meta |= mb << (8 * j)
    low = b & 0xFF
    l0 = low[..., 0] | (low[..., 1] << 8) | (low[..., 2] << 16) | (low[..., 3] << 24)
    l1 = low[..., 4] | (low[..., 5] << 8) | (low[..., 6] << 16) | (low[..., 7] << 24)
    esc = ~((exps.amin(-1) >= WINDOW_LO) & (exps.amax(-1) <= WINDOW_HI) & (meta != 0))

    num_tiles = n_blocks * k_blocks
    tile_esc = torch.zeros(
        num_tiles, TILE_ESCAPES, 4, dtype=torch.int64, device=b.device
    )
    rr, gg = torch.nonzero(esc, as_tuple=True)
    if rr.numel():
        words = b[rr, gg].view(-1, 4, 2)
        words = words[..., 0] | (words[..., 1] << 16)
        tid = (rr // BLOCK_N) * k_blocks + gg // 8
        order = torch.sort(tid, stable=True).indices
        rr, gg, tid, words = rr[order], gg[order], tid[order], words[order]
        counts = torch.bincount(tid, minlength=num_tiles)
        start = torch.cumsum(counts, 0) - counts
        local = torch.arange(tid.numel(), device=b.device) - start[tid]
        inl = local < TILE_ESCAPES
        tile_esc[tid[inl], local[inl]] = words[inl]
        over = words[~inl]
        slots = num_overflow + torch.arange(over.shape[0], device=b.device)
        if num_overflow + over.shape[0] > 2**31:
            raise ValueError("NF12 overflow indices exceed 31 bits")
        overflow.append(over.to(torch.int32))
        l0v = torch.zeros_like(local)
        l0v[inl] = local[inl]
        l0v[~inl] = slots | (1 << 31)
        meta[rr, gg] = 0
        l0[rr, gg] = l0v
        l1[rr, gg] = 0
        num_overflow += over.shape[0]

    def to_i32(v):
        return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)

    metas = to_i32(meta).view(n_blocks, BLOCK_N, k_blocks, 2, 4)
    metas = metas.permute(0, 2, 3, 1, 4).reshape(num_tiles, -1).view(torch.uint8)
    lows = torch.stack([to_i32(l0), to_i32(l1)], -1).view(
        n_blocks, BLOCK_N, k_blocks, 4, 4
    )
    lows = lows.permute(0, 2, 3, 1, 4).reshape(num_tiles, -1).view(torch.uint8)
    tail = to_i32(tile_esc).view(num_tiles, -1).view(torch.uint8)
    tiles = torch.cat([metas, lows, tail], dim=1)
    return tiles, rr.numel(), num_overflow


@torch.no_grad()
def nf12_pack(weight: torch.Tensor, scale: Optional[int] = None) -> Nf12Weight:
    """Pack a BF16 [N, K] weight once, before inference or CUDA graph capture.

    N and K must be positive multiples of eight. Each 128 x 64 tile stores
    eight exceptional groups inline and indexes any others in an overflow
    buffer. The optional exponent shift must preserve the weight bit for bit.
    Repack after modifying the weight. The returned buffers are read-only.
    """
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("nf12_pack expects a BF16 matrix [N, K]")
    n, k = weight.shape
    if not n or not k or n % 8 or k % 8:
        raise ValueError("N and K must be positive multiples of 8")
    if weight.is_cuda:
        with torch.cuda.device(weight.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Call nf12_pack before CUDA graph capture")
    if not torch.isfinite(weight).all():
        raise ValueError("nf12_pack requires finite weights")
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // (k * BLOCK_N)) * BLOCK_N
    s = _choose_scale(weight, rows_per_chunk) if scale is None else scale
    if not isinstance(s, int) or not -126 <= s <= 126:
        raise ValueError("NF12 scale must be an integer exponent in [-126, 126]")
    k_blocks = -(-k // BLOCK_K)
    tiles = []
    overflow = []
    num_overflow = num_escaped = 0
    for r0 in range(0, n, rows_per_chunk):
        w = weight[r0 : r0 + rows_per_chunk]
        scaled = (w.float() * 2.0**s).to(torch.bfloat16) if s else w
        if s and not torch.equal(
            (scaled.float() * 2.0**-s).to(torch.bfloat16).view(torch.int16),
            w.contiguous().view(torch.int16),
        ):
            raise ValueError(f"nf12_pack: scale 2^{s} is not exact")
        rows = -(-w.shape[0] // BLOCK_N) * BLOCK_N
        sb = torch.full(
            (rows, k_blocks * BLOCK_K),
            PAD_BITS,
            dtype=torch.int32,
            device=weight.device,
        )
        sb[: w.shape[0], :k] = _bits(scaled)
        t, e, num_overflow = _pack_rows(sb, k_blocks, overflow, num_overflow)
        tiles.append(t)
        num_escaped += e
    escapes = (
        torch.cat(overflow)
        if num_overflow
        else torch.zeros(1, 4, dtype=torch.int32, device=weight.device)
    )
    return Nf12Weight(
        torch.cat(tiles).contiguous(), escapes.contiguous(), s, n, k, num_escaped
    )


def nf12_unpack(packed: Nf12Weight) -> torch.Tensor:
    """Recover the original BF16 [N, K] weight from the packed buffers."""
    if not isinstance(packed, Nf12Weight):
        raise TypeError("nf12_unpack requires a packed weight from nf12_pack")
    tiles, escapes = packed.tiles, packed.escapes
    scale, n, k = packed.scale, packed.n, packed.k
    k_blocks = -(-k // BLOCK_K)
    n_blocks = -(-n // BLOCK_N)
    t = tiles.view(n_blocks, k_blocks, TILE_BYTES)
    meta_bytes = BLOCK_N * BLOCK_K // 2
    metas = t[..., :meta_bytes].contiguous().view(torch.int32)
    metas = metas.view(n_blocks, k_blocks, 2, BLOCK_N, 4).permute(0, 3, 1, 2, 4)
    metas = metas.reshape(n_blocks * BLOCK_N, k_blocks * 8).to(torch.int64) & 0xFFFFFFFF
    lows = t[..., meta_bytes : meta_bytes * 3].contiguous().view(torch.int32)
    lows = lows.view(n_blocks, k_blocks, 4, BLOCK_N, 2, 2).permute(0, 3, 1, 2, 4, 5)
    lows = (
        lows.reshape(n_blocks * BLOCK_N, k_blocks * 8, 2).to(torch.int64) & 0xFFFFFFFF
    )
    tail = (
        t[..., meta_bytes * 3 :]
        .contiguous()
        .view(torch.int32)
        .view(n_blocks, k_blocks, TILE_ESCAPES, 4)
    )

    rot = ((metas << 4) | (metas >> 28)) & 0xFFFFFFFF
    out = torch.empty(*metas.shape, 8, dtype=torch.int64, device=metas.device)
    for j in range(4):
        ha = ((metas >> (8 * j)) & 0x87) | 0x38
        hb = ((rot >> (8 * j)) & 0x87) | 0x38
        out[..., j] = (ha << 8) | ((lows[..., 0] >> (8 * j)) & 0xFF)
        out[..., 4 + j] = (hb << 8) | ((lows[..., 1] >> (8 * j)) & 0xFF)
    rr, gg = torch.nonzero(metas == 0, as_tuple=True)
    if rr.numel():
        l0 = lows[rr, gg, 0]
        local = tail[rr // BLOCK_N, gg // 8, (l0 & 7)].to(torch.int64)
        glob = escapes.to(torch.int64)[
            (l0 & 0x7FFFFFFF).clamp(max=escapes.shape[0] - 1)
        ]
        words = torch.where((l0 >> 31).bool().unsqueeze(-1), glob, local) & 0xFFFFFFFF
        out[rr, gg, 0::2] = words & 0xFFFF
        out[rr, gg, 1::2] = words >> 16
    bits = out.view(metas.shape[0], -1)[:n, :k]
    scaled = (
        torch.where(bits >= 2**15, bits - 2**16, bits)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    if not scale:
        return scaled
    return (scaled.float() * 2.0**-scale).to(torch.bfloat16)
