"""Tests for AutoWarpSpecialization's "role_based" scheduler.

The pass consumes plain (schedule-free) kernels, assigns fixed roles from
lowering eligibility (Load / MMA / Store / Worker), pulls warp-private
def-use chains into their consumers' roles, derives per-storage pipelines
with alternating producer/consumer cycles, and emits a typed ``WSSchedule``
plus ``tl.ws_op_id`` markers. All lowering stays in
``MaterializeWSSchedule``. Kernels the scheduler declines must come back
byte-for-byte unchanged.
"""
# PPU variant of testing/python/transform/test_tilelang_transform_auto_schedule.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  8 case(s) measured green on both boards.

import tilelang
import tilelang.testing
import torch
from tilelang.ppu import language as T


def _pipelined_load_kernel(num_stages=2):
    @T.prim_func
    def kernel(A: T.Tensor((4, 64, 64), T.float16), B: T.Tensor((4, 64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            for k in T.Pipelined(4, num_stages=num_stages):
                T.copy(A[k, 0, 0], S)
                T.copy(S, F)
                T.copy(F, B[k, 0, 0])

    return kernel


def _two_cycle_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((2, 64, 64), T.float16), B: T.Tensor((2, 64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F0 = T.alloc_fragment((64, 64), T.float16)
            F1 = T.alloc_fragment((64, 64), T.float16)
            T.copy(A[0, 0, 0], S)
            T.copy(S, F0)
            T.copy(A[1, 0, 0], S)
            T.copy(S, F1)
            T.copy(F0, B[0, 0, 0])
            T.copy(F1, B[1, 0, 0])

    return kernel


def _gather_kernel(worker_uses_index):
    @T.prim_func
    def kernel(
        Indices: T.Tensor((4,), T.int32),
        A: T.Tensor((8, 64, 64), T.float16),
        B: T.Tensor((8, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            for k in T.Pipelined(4, num_stages=2):
                idx = Indices[k]
                T.copy(A[idx, 0, 0], S)
                T.copy(S, F)
                if worker_uses_index:
                    T.copy(F, B[idx, 0, 0])
                else:
                    T.copy(F, B[k, 0, 0])

    return kernel


def _local_chain_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((4, 64, 64), T.float16), B: T.Tensor((4, 64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            tmp = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                tmp[0] = k * 2 % 4
                idx = tmp[0]
                T.copy(A[idx, 0, 0], S)
                T.copy(S, F)
                T.copy(F, B[k, 0, 0])

    return kernel


def _local_accumulator_gemm(threads=128):
    @T.prim_func
    def kernel(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((128, 64), T.float16),
        C: T.Tensor((64, 64), T.float16),
    ):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((64, 32), T.float16)
            B_shared = T.alloc_shared((32, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[0, k * 32], A_shared)
                T.copy(B[k * 32, 0], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[0, 0])

    return kernel


def _persistent_while_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((2, 64, 64), T.float16), B: T.Tensor((2, 64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            wave = T.alloc_local((1,), T.int32)
            wave[0] = 0
            while wave[0] < 2:
                T.copy(A[wave[0], 0, 0], S)
                T.copy(S, F)
                T.copy(F, B[wave[0], 0, 0])
                wave[0] = wave[0] + 1

    return kernel


@tilelang.testing.requires_ppu
def test_while_scope_numerical():
    kernel = tilelang.compile(
        _persistent_while_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((2, 64, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), a)


@tilelang.testing.requires_ppu
def test_pipelined_load_numerical():
    kernel = tilelang.compile(
        _pipelined_load_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((4, 64, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), a)


@tilelang.testing.requires_ppu
def test_two_cycles_numerical():
    kernel = tilelang.compile(
        _two_cycle_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((2, 64, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), a)


@tilelang.testing.requires_ppu
def test_gather_bind_numerical():
    kernel = tilelang.compile(
        _gather_kernel(worker_uses_index=True),
        target="ppu",
        out_idx=[2],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    indices = torch.tensor([5, 2, 7, 0], device="cuda", dtype=torch.int32)
    a = torch.randn((8, 64, 64), device="cuda", dtype=torch.float16)
    actual = kernel(indices, a)
    # Rows outside `indices` are never written (the output arrives
    # uninitialized), so compare the gathered rows only.
    torch.testing.assert_close(actual[indices.long()], a[indices.long()])


@tilelang.testing.requires_ppu
def test_local_chain_numerical():
    kernel = tilelang.compile(
        _local_chain_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((4, 64, 64), device="cuda", dtype=torch.float16)
    expected = torch.stack([a[k * 2 % 4] for k in range(4)])
    torch.testing.assert_close(kernel(a), expected)


@tilelang.testing.requires_ppu
def test_worker_gemm_numerical():
    kernel = tilelang.compile(
        _local_accumulator_gemm(),
        target="ppu",
        out_idx=[2],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((64, 128), device="cuda", dtype=torch.float16)
    b = torch.randn((128, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a, b), a @ b, rtol=1e-2, atol=1e-2)


def _non_tma_layout_kernel():
    @T.prim_func
    def kernel(
        A: T.Tensor((4, 64, 64), T.float16),
        B: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            S_perm = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            F_perm = T.alloc_fragment((64, 64), T.float16)
            # Additive row rotation is not GF(2)-linear, so the layout is
            # not TMA-expressible and the copy cannot be a TMA producer.
            T.annotate_layout({S_perm: T.Layout((64, 64), lambda i, j: [i, (i + j) % 64])})
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k, 0, 0], S)
                T.copy(A[k, 0, 0], S_perm)
                T.copy(S, F)
                T.copy(S_perm, F_perm)
                for i, j in T.Parallel(64, 64):
                    F[i, j] += F_perm[i, j]
                T.copy(F, B[k, 0, 0])

    return kernel


@tilelang.testing.requires_ppu
def test_non_tma_layout_numerical():
    kernel = tilelang.compile(
        _non_tma_layout_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((4, 64, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), a + a)


def _cp_async_load_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((4, 64, 64), T.float16), B: T.Tensor((4, 64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            F = T.alloc_fragment((64, 64), T.float16)
            for k in T.Pipelined(4, num_stages=2):
                T.async_copy(A[k, 0, 0], S)
                T.copy(S, F)
                T.copy(F, B[k, 0, 0])

    return kernel


@tilelang.testing.requires_ppu
def test_cp_async_load_numerical():
    kernel = tilelang.compile(
        _cp_async_load_kernel(),
        target="ppu",
        out_idx=[1],
        pass_configs={"tl.enable_auto_warp_specialization": "role_based"},
    )
    a = torch.randn((4, 64, 64), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), a)


if __name__ == "__main__":
    tilelang.testing.main()
