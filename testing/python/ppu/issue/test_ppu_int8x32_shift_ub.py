# PPU variant of testing/python/issue/test_tilelang_int8x32_shift_ub.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import re

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


def _run_non_broadcast_8bit_vector_add(lanes, dtype, torch_dtype):
    n = lanes

    @T.prim_func
    def main(
        a: T.Tensor((n,), dtype),
        b: T.Tensor((n,), dtype),
        c: T.Tensor((n,), dtype),
    ):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(n):
                c[i] = a[i] + b[i]

    kernel = tilelang.compile(main, target="ppu")
    source = kernel.get_kernel_source()

    if torch_dtype is torch.int8:
        a = torch.arange(-(lanes // 2), lanes // 2, dtype=torch_dtype, device="cuda")
    else:
        a = torch.arange(128, 128 + n, dtype=torch_dtype, device="cuda")
    b = torch.full((n,), 3, dtype=torch_dtype, device="cuda")
    c = torch.empty_like(a)
    kernel(a, b, c)
    torch.cuda.synchronize()

    expected = (a.to(torch.int16) + b.to(torch.int16)).to(torch_dtype)
    torch.testing.assert_close(c, expected, rtol=0, atol=0)
    return source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("lanes", "dtype", "torch_dtype"),
    [(lanes, dtype, torch_dtype) for lanes in [8, 16] for dtype, torch_dtype in [("int8", torch.int8), ("uint8", torch.uint8)]],
)
def test_non_broadcast_8bit_small_vector_add_is_packed(lanes, dtype, torch_dtype):
    source = _run_non_broadcast_8bit_vector_add(lanes, dtype, torch_dtype)
    packed = re.search(r"\b(?:u?int|u?char)(?:2|4)\s+(__\w+);", source)
    assert packed is not None
    vector = packed.group(1)
    for field in "xyzw"[: lanes // 4]:
        writes = [line for line in source.splitlines() if f"{vector}.{field}=" in line]
        assert writes
        assert not re.search(rf"=\s*{re.escape(vector)}\.{field}\s*&", writes[0])


if __name__ == "__main__":
    tilelang.testing.main()
