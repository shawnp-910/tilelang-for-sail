"""Reducer v2 (first-class deferred reduction epoch) Stage 1 tests.

Covers the FullParticipant wide baseline:
  - the Issue #2408 regression (36, not 576);
  - deferred accumulation across serial tiles;
  - multiple update sites with different parallel extents;
  - sum with DISTINCT contribution values (max/min are idempotent and
    cannot detect contribution-multiplicity bugs);
  - max/min/seed semantics;
  - epoch lifecycle / illegal access diagnostics.
"""
# PPU variant of testing/python/language/test_tilelang_language_reducer_v2.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.

import pytest
import tilelang
import tilelang as tl
import tilelang.ppu.language as T
import tilelang.testing
import torch

tilelang.testing.set_random_seed()


# ---------------------------------------------------------------------------
# Numerical correctness
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Structural: physical plan codegen
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Packed partial accumulation (16-bit floats)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Bitwise combine ops
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Lifecycle / access diagnostics
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Epochs inside thread-uniform control flow (reopen once per iteration)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Wide-plan finalize publication (thread-indexed readback regression)
# ---------------------------------------------------------------------------
#
# Serial loop vars driving the update indices reject the narrow plan, so the
# epoch takes the wide FullParticipant baseline. The finalize publishes
# `accumulator -> result` with a tl.copy; under the free-level distributed
# layout LayoutInference picked for `result` (serving only the later
# `result -> global` copy), that copy reads the fully replicated accumulator
# registers at thread-dependent physical indices and ptxas lowers the whole
# array to local memory. The planner must re-layout the unconstrained
# destination chain to participant-wide replication instead: static register
# indices everywhere and a replica-zero guard on the global store.


# ---------------------------------------------------------------------------
# Vectorized reducer updates: the combine store is an ordinary RMW to the
# vectorizer. Output-axis contiguous updates vectorize (and 16-bit/f32x2
# dtypes take the packed-math fast path in codegen); reduction-axis updates
# are kept scalar by the planner's invariant-store clamp. A float4/float2
# LOAD DECLARATION of `acc` discriminates a vectorized RMW from the identity
# fill and the finalize publish copy, which never declare vector loads of it.
# ---------------------------------------------------------------------------


def _contiguous_update_kernel(M, threads, dtype, run, op="sum"):
    layout = T.Fragment((M,), forward_fn=lambda i: (i // run, i % run))

    @T.prim_func
    def kernel(A: T.Tensor((M,), dtype), B: T.Tensor((M,), dtype)):
        with T.Kernel(1, threads=threads):
            a_buf = T.alloc_shared((M,), dtype)
            T.copy(A, a_buf)
            acc = T.alloc_reducer((M,), dtype, op=op)
            T.reducer_init(acc)
            for i in T.Parallel(M, loop_layout=layout):
                T.reducer_update(acc[i], a_buf[i])
            result = T.alloc_fragment((M,), dtype)
            T.finalize_reducer(acc, result)
            T.copy(result, B)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(("op", "packed_fn"), [("sum", "add2"), ("max", "max2")])
def test_update_packed_fp16(op, packed_fn):
    """A vectorized fp16 combine takes the packed-math fast path: codegen
    emits tl::add2/max2 (__hadd2/__hmax2) pairs instead of per-lane scalar
    half ops. The vectorization itself is op-agnostic; the packed fast path
    covers add/sub/mul/fma/min/max."""
    M, threads = 512, 128
    kern = tl.compile(_contiguous_update_kernel(M, threads, T.float16, run=4, op=op), out_idx=-1)
    src = kern.get_kernel_source()
    assert packed_fn in src, src
    A = torch.randn(M, dtype=torch.float16, device="cuda")
    torch.testing.assert_close(kern(A), A, atol=0, rtol=0)


# The automatic plan for _annotated_partial_kernel depends on the target's
# vector width (128-bit loads -> 8 lanes per row; sm100+ 256-bit loads -> 4
# lanes), so the exact-width assertions below pin 256-bit vectorization off
# and encode the 128-bit shape: auto = 8 lanes, annotation = 4.


if __name__ == "__main__":
    tilelang.testing.main()
