"""Static schedules and warp-level transfers for PPU MMA fragments."""

from dataclasses import dataclass
from typing import NamedTuple

import tilelang.ppu.language as T


class FragmentStep(NamedTuple):
    op: int
    bank: int
    refill: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class FragmentPipeline:
    """A fully unrolled register pipeline for one load per MMA.

    The prologue and each post-consume refill contain (op, bank) pairs.
    Emit them at the indicated points, before any dependent exchange.
    All indices are Python integers, so the plan needs no device storage.
    """

    banks: int
    prologue: tuple[tuple[int, int], ...]
    steps: tuple[FragmentStep, ...]


def mma_pipeline(count: int, banks: int, *, order=None, depth=None) -> FragmentPipeline:
    """Lower a static consumption order and live fragment counts to a ring.

    depth[i] is the requested number of prefetched fragments immediately
    before consuming step i, including that step. The tail drains automatically.
    The caller is responsible for preserving each accumulator's reduction order
    and keeping the load source stable throughout the pipeline.
    """
    if count <= 0 or banks <= 0:
        raise ValueError("count and banks must be positive")
    order = tuple(range(count)) if order is None else tuple(order)
    if any(not isinstance(op, int) for op in order) or sorted(order) != list(range(count)):
        raise ValueError("order must be a permutation of the operation indices")
    depth = (banks,) * count if depth is None else tuple(depth)
    if len(depth) != count or any(not isinstance(d, int) or not 1 <= d <= banks for d in depth):
        raise ValueError("expected one depth in [1, banks] per operation")
    frontier = [min(count, i + d) for i, d in enumerate(depth)] + [count]
    if any(a > b for a, b in zip(frontier, frontier[1:])):
        raise ValueError("prefetch frontier cannot move backwards")
    loads = tuple((op, i % banks) for i, op in enumerate(order))
    steps = tuple(FragmentStep(op, bank, loads[frontier[i] : frontier[i + 1]]) for i, (op, bank) in enumerate(loads))
    return FragmentPipeline(banks, loads[: frontier[0]], steps)


@T.macro
def warp_pair_exchange(packed, scratch, warp, barrier_base):
    """Swap local uint32x4 vectors between adjacent warps, lane for lane.

    Provide 128 aligned shared 32-bit words per vector per warp and one
    barrier per pair. Synchronize before reusing the scratch space.
    """
    for i in T.unroll(packed.shape[0], explicit=True):
        dst = (warp ^ 1) * (packed.shape[0] * 128) + i * 128
        T.ppu_shared_store_bulk_b32x4(T.access_ptr(scratch[dst], "w", extent=128), packed[i])
    T.sync_threads(barrier_base + warp // 2, 64)
    for i in T.unroll(packed.shape[0], explicit=True):
        src = warp * (packed.shape[0] * 128) + i * 128
        packed[i] = T.ppu_shared_load_bulk_b32x4(T.access_ptr(scratch[src], "r", extent=128))


def make_swizzled_gather(rows, columns, *, lanes, stride, zero_fill):
    """Build an async gather of 32 rows of contiguous 16-bit elements.

    256 threads write two slabs of XOR-swizzled 16x64 tiles. 'stride' is
    the padded slab size in elements. With 16 lanes per row each thread
    supplies a second row index. Invalid rows are clamped unless zero_fill
    is set. Each call commits a single async group. The caller owns waits.
    """
    if lanes not in (8, 16) or rows < 1 or columns <= 0 or columns % (lanes * 8):
        raise ValueError("expected 8 or 16 lanes and complete tiles per lane group")
    if stride < 16 * columns or stride % 8:
        raise ValueError("slab stride must fit all tiles and be 16-byte aligned")
    tiles = columns // (lanes * 8)
    # Rotate and permute independent transfers without repeating any tile.
    step = tiles // 2 + 1 if tiles in (4, 8) else 1
    size = 2 * stride

    @T.macro
    def gather(buf, slot, source, idx0, idx1, x):
        for z in T.unroll(lanes // 8, explicit=True):
            row = x // lanes + z * 16
            idx = idx0 if z == 0 else idx1
            valid = T.min(T.max(idx, 0), rows - 1)
            src = T.cast(valid, "int64") if rows * columns >= 2**31 else valid
            dst = slot * size + row // 16 * stride + row % 16 * 64 + (x % 8 ^ row % 8) * 8
            for j in T.unroll(tiles, explicit=True):
                col = (j * step + 2) % tiles + x % lanes // 8 * tiles
                if zero_fill:
                    T.ptx_cp_async(
                        T.access_ptr(buf[dst + col * 1024], "w", extent=8),
                        T.access_ptr(source[src, col * 64 + x % 8 * 8], "r", extent=8),
                        8,
                        valid == idx,
                    )
                else:
                    T.ptx_cp_async(
                        T.access_ptr(buf[dst + col * 1024], "w", extent=8),
                        T.access_ptr(source[src, col * 64 + x % 8 * 8], "r", extent=8),
                        8,
                    )
        T.ptx_commit_group()

    return gather
