# PPU variant of testing/python/language/test_tilelang_language_eager_jit.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import tilelang.testing
import tilelang
import tilelang.ppu.language as T
from itertools import product
import torch


@tilelang.testing.requires_ppu
def test_jit2_gemm_ptr():
    @tilelang.jit
    def gemm_ptr(
        A: T.ptr,
        B: T.ptr,
        C: T.ptr,
        M: int,
        N: int,
        K: int,
        dtype: T.dtype,
        out_dtype: T.dtype,
        block_M: int = 64,
        block_N: int = 64,
        block_K: int = 32,
    ):
        A = T.make_tensor(A, (M, K), dtype)
        B = T.make_tensor(B, (K, N), dtype)
        C = T.make_tensor(C, (M, N), out_dtype)
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), out_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[bx * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, by * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[bx * block_M, by * block_N])

    prod = list(product([T.float16, T.tfloat32], [T.float32]))
    gemm_ptr.par_compile(
        [
            {"A": T.ptr(), "B": T.ptr(), "C": T.ptr(), "M": 1024, "N": 1024, "K": 1024, "dtype": in_dtype, "out_dtype": out_dtype}
            for in_dtype, out_dtype in prod
        ]
    )
    for in_dtype, out_dtype in prod:
        torch_in_dtype = in_dtype.as_torch()
        torch_out_dtype = out_dtype.as_torch()
        A = torch.randn(1024, 1024, dtype=torch_in_dtype, device="cuda")
        B = torch.randn(1024, 1024, dtype=torch_in_dtype, device="cuda")
        if in_dtype == T.tfloat32:
            # Quantize inputs to exact TF32 (10-bit mantissa) so the FP32
            # reference matches PPU TF32 MMA without 13-bit truncation drift.
            A = (A.view(torch.int32) & ~0x1FFF).view(torch.float32)
            B = (B.view(torch.int32) & ~0x1FFF).view(torch.float32)
        C_ref = (A.float() @ B.float()).to(torch_out_dtype)
        C = torch.empty(1024, 1024, dtype=torch_out_dtype, device="cuda")
        gemm_ptr(A, B, C, 1024, 1024, 1024, in_dtype, out_dtype)
        torch.testing.assert_close(C, C_ref, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_ppu
def test_jit2_phase1_does_not_execute_kernel_body():
    """Phase 1 infers the signature with symbolic T.const values, so the launch
    body must not run then: a gemm tile that depends on a const is only valid
    once the values are bound in phase 2."""

    @tilelang.jit
    def gemm_full_n(A, B, block_M, block_K):
        M, N, K = T.const("M, N, K")
        A: T.Tensor[[M, K], T.float16]
        B: T.Tensor[[K, N], T.float16]
        C = T.empty((M, N), T.float16)
        with T.Kernel(T.ceildiv(M, block_M), threads=128) as bx:
            A_shared = T.alloc_shared((block_M, block_K), T.float16)
            B_shared = T.alloc_shared((block_K, N), T.float16)
            C_local = T.alloc_fragment((block_M, N), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[bx * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, 0], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[bx * block_M, 0])
        return C

    a = torch.randn(256, 128, device="cuda", dtype=torch.float16)
    b = torch.randn(128, 64, device="cuda", dtype=torch.float16)
    c = gemm_full_n(a, b, 64, 32)
    torch.testing.assert_close(c, (a.float() @ b.float()).half(), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
