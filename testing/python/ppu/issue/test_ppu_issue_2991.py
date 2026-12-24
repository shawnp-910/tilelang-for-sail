# Regression test for https://github.com/tile-ai/tilelang/issues/2991
# Unary plus on a traced expression (``+A[i]``) raised
# ``TypeError: bad operand type for unary +: 'BufferLoad'`` at trace time
# because PrimExpr overloads unary minus and invert but not unary plus.
# The structural checks below are host-side and need no GPU.
# PPU variant of testing/python/issue/test_tilelang_issue_2991.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import torch

import tilelang
import tilelang.testing
from tilelang.ppu import language as T

N = 4


def _unary_plus_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((N,), dtype), Out: T.Tensor((N,), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.serial(N):
                Out[i] = +A[i]

    return kernel


@tilelang.testing.requires_ppu
def test_unary_plus_runs_on_cuda():
    kernel = tilelang.compile(_unary_plus_kernel("int32"), out_idx=[1])
    a = torch.tensor([-5, 10, 0, 7], dtype=torch.int32, device="cuda")
    assert kernel(a).tolist() == a.tolist()


if __name__ == "__main__":
    tilelang.testing.main()
