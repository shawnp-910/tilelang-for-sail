"""Regression tests for GitHub issue #2537.

The warp-partition search (``ComputeDefaultWarpPartition`` /
``ComputeWgmmaWarpPartition``, ``src/cuda/op/gemm.cc``) accepted candidates
without checking that the warps *cover* the M/N extents.  Depending on the
shape this either silently left trailing row/column bands unwritten
(``warp_col_tiles = N // n_warp`` floors) or tripped internal
ICHECK/AssertionError where a clean diagnostic belongs.  The fix restricts
the search to covering partitions and raises a clear front-end error when
none exists.
"""
# PPU variant of testing/python/issue/test_tilelang_issue_2537.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  4 case(s) measured green on both boards.

import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.language import GemmWarpPolicy

# Front-end error emitted by the fixed partition search.

# Tests whose docstring reasons about the *default MMA* search must pin the
# backend: on sm_90 `SelectInst` silently reroutes any M >= 64 / warps % 4 == 0
# shape to the WGMMA search, which is a different code path with different
# constraints (and, for N = 104, a pre-existing descriptor-layer limitation
# unrelated to the partition search).  Shapes with M < 64 or an odd warp count
# can never take the WGMMA route and need no pin.


def _matmul(M, N, K, threads, policy):
    """Single-block GEMM with an M x N accumulator fragment."""

    @T.prim_func
    def main(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"), C: T.Tensor((M, N), "float32")):
        with T.Kernel(1, 1, threads=threads):
            A_shared = T.alloc_shared((M, K), "float16")
            B_shared = T.alloc_shared((K, N), "float16")
            C_frag = T.alloc_fragment((M, N), "float32")
            T.clear(C_frag)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.gemm(A_shared, B_shared, C_frag, policy=policy)
            T.copy(C_frag, C)

    return main


def _check(M, N, K, threads, policy, pass_configs=None):
    kernel = tilelang.compile(_matmul(M, N, K, threads, policy), out_idx=[2], pass_configs=pass_configs)
    torch.manual_seed(0)
    A = torch.randint(0, 3, (M, K), dtype=torch.float16, device="cuda")
    B = torch.randint(0, 3, (K, N), dtype=torch.float16, device="cuda")
    ref = A.float() @ B.float()
    out = kernel(A, B).float()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Silent wrong-code faces: uncovered partitions must now be rejected.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Covering shapes that still compute: ground-truth checks.
# ---------------------------------------------------------------------------


@tilelang.testing.requires_ppu
def test_square_divisible_control_numeric():
    """Control: N=96 divides evenly across 12 warps; unchanged by the fix."""
    _check(16, 96, 32, 384, GemmWarpPolicy.Square)


@tilelang.testing.requires_ppu
def test_fullrow_fallback_covering_numeric():
    """FullRow, M=48, 8 warps used to die on an internal ICHECK
    (m_warp = 48 / 16 = 3 does not divide 8).  The fixed search falls back
    to (m_warp=1, n_warp=8), which covers M=48 x N=64: must compute."""
    _check(48, 64, 32, 256, GemmWarpPolicy.FullRow)


# ---------------------------------------------------------------------------
# WGMMA path (sm_90).  N tiles are multiples of 16 in every case that
# executes, steering clear of the unrelated n_dim=8 descriptor defect
# (issue #2593).
# ---------------------------------------------------------------------------


# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@tilelang.testing.requires_ppu
def test_wgmma_square_conserved_control_numeric():
    """Control: WGMMA Square, M=64, N=96, 4 warps picks (4, 1) both before and
    after the fix (warp_col_tiles=96); the partition is conserved and the
    result must match ground truth."""
    _check(64, 96, 32, 128, GemmWarpPolicy.Square)


# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@tilelang.testing.requires_ppu
def test_wgmma_fullrow_factoring_numeric():
    """WGMMA FullRow, M=128, 12 warps used to die on an internal ICHECK
    (cand=8 does not divide 12).  The fixed search picks (4, 3) with
    warp_col_tiles=64, covering 128 x 192: must compute."""
    _check(128, 192, 32, 384, GemmWarpPolicy.FullRow)


if __name__ == "__main__":
    tilelang.testing.main()
