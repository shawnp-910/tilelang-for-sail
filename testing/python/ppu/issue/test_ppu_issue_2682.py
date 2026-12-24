"""Regression test for issue #2682.

T.vectorized with T.Select incorrectly generates scalar ternary expressions.
The CUDA and HIP code generators must lower vectorized SelectNode lane-wise;
otherwise CodeGenC emits a scalar ternary expression for a vector condition.
"""
# PPU variant of testing/python/issue/test_tilelang_issue_2682.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


NUM_ELEMENTS = 4


@tilelang.testing.requires_ppu
def test_vectorized_select():
    @T.prim_func
    def kernel(
        source: T.Tensor[(NUM_ELEMENTS,), T.float32],
        destination: T.Tensor[(NUM_ELEMENTS,), T.float32],
    ):
        with T.Kernel(1, threads=1):
            for index in T.vectorized(NUM_ELEMENTS):
                value = source[index]
                destination[index] = T.Select(value > 0.0, value, value + 1.0)

    tilelang.compile(kernel)


if __name__ == "__main__":
    tilelang.testing.main()
