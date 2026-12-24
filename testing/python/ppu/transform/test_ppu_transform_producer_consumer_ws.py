"""Tests for the warp-specialized producer/consumer pass."""
# PPU variant of testing/python/transform/test_tilelang_transform_producer_consumer_ws.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  5 case(s) measured green on both boards.

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm as tvm
from tilelang.backend.target import determine_target


def matmul_pipelined(M, N, K, block_M, block_K, block_N, num_stages, dtype="float16", threads=128):
    """A simple pipelined GEMM using T.copy + T.gemm tile ops."""

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def dual_gemm_shared_accumulator(
    M,
    N,
    K0,
    K1,
    block_M,
    block_N,
    block_K,
    num_stages,
    dtype="float16",
    threads=128,
):
    """A prelude GEMM and a pipelined-loop GEMM accumulating into the same
    fragment, mirroring the #2547 `example_mamba_chunk_scan.py` pattern:
    `T.gemm(A0, B0, acc)` runs once before the loop, then
    `T.gemm(A1_k, B1_k, acc)` accumulates into the same `acc` inside a
    `T.Pipelined` loop. Under warp specialization, the prelude GEMM must be
    classified consumer-only so both GEMMs share one thread_range for `acc`.
    """

    @T.prim_func
    def main(
        A0: T.Tensor((M, K0), dtype),
        B0: T.Tensor((K0, N), dtype),
        A1: T.Tensor((M, K1), dtype),
        B1: T.Tensor((K1, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            acc = T.alloc_fragment((block_M, block_N), "float32")
            A0_shared = T.alloc_shared((block_M, K0), dtype)
            B0_shared = T.alloc_shared((K0, block_N), dtype)
            A1_shared = T.alloc_shared((block_M, block_K), dtype)
            B1_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), dtype)

            T.clear(acc)
            T.copy(A0[by * block_M, 0], A0_shared)
            T.copy(B0[0, bx * block_N], B0_shared)
            T.gemm(A0_shared, B0_shared, acc)  # prelude GEMM -> acc

            for ko in T.Pipelined(T.ceildiv(K1, block_K), num_stages=num_stages):
                T.copy(A1[by * block_M, ko * block_K], A1_shared)
                T.copy(B1[ko * block_K, bx * block_N], B1_shared)
                T.gemm(A1_shared, B1_shared, acc)  # loop GEMM -> same acc

            T.copy(acc, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_tiled_ws_correctness():
    """End-to-end correctness test: pipelined GEMM via tiled WS."""
    import torch

    M, N, K = 256, 256, 256
    func = matmul_pipelined(M, N, K, 64, 32, 64, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[2])

    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)

    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_tiled_ws_stage3():
    """Pipelined GEMM with 3 stages."""
    import torch

    M, N, K = 512, 512, 512
    func = matmul_pipelined(M, N, K, 128, 64, 128, num_stages=3)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[2])

    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)

    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_tiled_ws_dual_gemm_shared_accumulator_correctness():
    """Regression test for #2547.

    A prelude GEMM and a pipelined-loop GEMM accumulate into the same
    fragment. Before the fix, `LocalAccessCollector` never recorded the
    prelude GEMM's write to `acc`, so it was misclassified as
    `kKeepSharedPrelude` and stayed in the shared `[0, 2*threads)` prelude,
    while the loop GEMM ran consumer-only in `[threads, 2*threads)`.
    `LayoutInference` then aborted with "Get different layout for acc"
    because the two GEMMs disagreed on `acc`'s thread_range.
    """
    import torch

    M, N, K0, K1 = 64, 64, 64, 128
    block_M, block_N, block_K = 64, 64, 64
    func = dual_gemm_shared_accumulator(M, N, K0, K1, block_M, block_N, block_K, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[4])

    A0 = torch.randn(M, K0, dtype=torch.float16, device="cuda")
    B0 = torch.randn(K0, N, dtype=torch.float16, device="cuda")
    A1 = torch.randn(M, K1, dtype=torch.float16, device="cuda")
    B1 = torch.randn(K1, N, dtype=torch.float16, device="cuda")
    C = kernel(A0, B0, A1, B1)

    ref = A0.float() @ B0.float() + A1.float() @ B1.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_tiled_ws_dual_gemm_shared_accumulator_disable_wgmma():
    """Same dual-GEMM-into-one-accumulator pattern, with WGMMA disabled.

    #2547 showed the crash was gated purely by warp specialization, not by
    WGMMA instruction selection: `tl.disable_wgmma=True` (WS still on) hit
    the identical thread_range conflict on an MMA-shaped fragment, so this
    is not an "accumulator unsupported" guard but a thread-range bookkeeping
    defect in the WS pass itself.
    """
    import torch

    M, N, K0, K1 = 64, 64, 64, 128
    block_M, block_N, block_K = 64, 64, 64
    func = dual_gemm_shared_accumulator(M, N, K0, K1, block_M, block_N, block_K, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(
        func,
        target=target,
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WGMMA: True},
    )

    A0 = torch.randn(M, K0, dtype=torch.float16, device="cuda")
    B0 = torch.randn(K0, N, dtype=torch.float16, device="cuda")
    A1 = torch.randn(M, K1, dtype=torch.float16, device="cuda")
    B1 = torch.randn(K1, N, dtype=torch.float16, device="cuda")
    C = kernel(A0, B0, A1, B1)

    ref = A0.float() @ B0.float() + A1.float() @ B1.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


def _compile_tvm_ffi(func, pass_configs=None, **kwargs):
    with tilelang.testing.without_kernel_cache():
        return tilelang.compile(
            func,
            target="ppu",
            execution_backend="tvm_ffi",
            pass_configs=pass_configs or {},
            **kwargs,
        )


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_tiled_ws_incompatible_layout_blocks_ws():
    """A non-swizzle, non-linear layout on ALL TMA copy targets should block WS.

    If every copy that could be a TMA producer has an incompatible layout,
    there are no real TMA candidates and WS should not apply.
    """
    from tilelang.layout import Layout

    M, K = 16, 128
    block_m, block_k = 16, 128

    # A padded layout: (i, j) -> i * (block_k + 8) + j
    # This is neither a swizzle layout nor a linear layout (output shape != input shape).
    padded_continuous = block_k + 8
    padded_layout = Layout([block_m, block_k], lambda i, j: i * padded_continuous + j)

    @T.prim_func
    def copy_with_padded_layout(
        x: T.Tensor((M, K), "float16"),
        y: T.Tensor((M, K), "float16"),
    ):
        with T.Kernel(T.ceildiv(M, block_m), threads=128) as pid_m:
            x_shared = T.alloc_shared((block_m, block_k), "float16")

            T.annotate_layout({x_shared: padded_layout})

            for _ in T.Pipelined(1, num_stages=1):
                T.copy(x[pid_m * block_m, 0], x_shared)
                T.copy(x_shared, y[pid_m * block_m, 0])

    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    kernel = _compile_tvm_ffi(copy_with_padded_layout, pass_configs, out_idx=[1])
    src = kernel.get_kernel_source()

    # WS should NOT be applied: no producer/consumer split
    assert "__launch_bounds__(256, 1)" not in src


if __name__ == "__main__":
    tilelang.testing.main()
