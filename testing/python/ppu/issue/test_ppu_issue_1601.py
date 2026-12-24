# PPU variant of testing/python/issue/test_tilelang_issue_1601.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import tilelang
import tilelang.testing
import tilelang.ppu.language as T


@tilelang.testing.requires_ppu
def test_issue_1601():
    @tilelang.jit
    def qwq():
        @T.prim_func
        def main(
            A: T.Tensor((8,), T.float8_e4m3fn),
        ):
            with T.Kernel(1, threads=32):
                for i in T.vectorized(8):
                    A[i] = 0

        return main

    kernel = qwq()
    assert "fp8_e4_t broadcast_var = fp8_e4_t(0x0p+0f/*0.000000e+00*/);" in kernel.get_kernel_source()


if __name__ == "__main__":
    tilelang.testing.main()
