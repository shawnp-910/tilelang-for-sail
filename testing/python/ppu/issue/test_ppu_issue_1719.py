# PPU variant of testing/python/issue/test_tilelang_issue_1719.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import tilelang
import torch
import tilelang.testing
import tilelang.ppu.language as T


@tilelang.testing.requires_ppu
def test_issue_1719_layout_1():
    @tilelang.jit
    def _buggy_kernel():
        with T.Kernel(threads=32):
            tmp1 = T.alloc_shared([32, 32], T.float16)
            tmp2 = T.alloc_shared([32, 32], T.float16)
            tmp3 = T.alloc_fragment([32, 32], T.float32)
            tmp4 = T.alloc_fragment([32], T.float32)
            T.gemm(tmp1, tmp2, tmp3, transpose_B=True)
            T.reduce_max(tmp3, tmp4)
            for i in T.Parallel(32):
                tmp4[i] = 1

    kernel = _buggy_kernel.compile()
    print(kernel.get_kernel_source())


@tilelang.testing.requires_ppu
def test_issue_1719_layout_3():
    @tilelang.jit
    def _buggy_kernel(A, dtype=T.float32):
        M, N = T.const("M, N")
        A: T.Tensor[(M, N), dtype]
        B = T.empty((M,), dtype)
        with T.Kernel(1, threads=32) as _:
            A_local = T.alloc_fragment((M, N), dtype)
            B_local = T.alloc_fragment((M,), dtype)

            T.copy(A, A_local)
            T.reduce_sum(A_local, B_local, dim=1)
            T.copy(B_local, B)
        return B

    M, N = 2, 128
    kernel = _buggy_kernel.compile(M=M, N=N)
    a = torch.randn(M, N, device="cuda")
    b = kernel(a)
    print(b, a.sum(dim=1))
    torch.testing.assert_close(b, a.sum(dim=1), atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
