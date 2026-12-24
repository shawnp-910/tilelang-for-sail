# PPU variant of testing/python/language/test_tilelang_language_extract_lane.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


def _make_extract_lane_kernel(dtype, vector_dtype):
    @T.prim_func
    def kernel(A: T.Tensor((2,), dtype), B: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=1):
            packed = T.alloc_var(vector_dtype)
            packed = vector_dtype(A[0], A[1])
            B[0] = T.extract_lane(packed, 0)
            B[1] = T.extract_lane(packed, 1)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "dtype,vector_dtype,scalar_type",
    [
        (T.bfloat16, T.bfloat16x2, "bfloat16_t"),
        (T.float16, T.float16x2, "half_t"),
    ],
)
def test_extract_lane_cuda(dtype, vector_dtype, scalar_type):
    kernel = tilelang.compile(_make_extract_lane_kernel(dtype, vector_dtype), out_idx=-1, target="ppu")
    source = kernel.get_kernel_source()
    assert f"B[0] = {scalar_type}(" in source
    assert f"B[1] = {scalar_type}(" in source

    input_tensor = torch.tensor([1.25, -2.5], dtype=dtype.as_torch(), device="cuda")
    output = kernel(input_tensor)
    torch.testing.assert_close(output, input_tensor)


if __name__ == "__main__":
    tilelang.testing.main()
