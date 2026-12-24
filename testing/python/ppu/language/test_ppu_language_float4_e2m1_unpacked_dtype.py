"""Tests for the FP4 E2M1 unpacked shared-memory dtype."""
# PPU variant of testing/python/language/test_tilelang_language_float4_e2m1_unpacked_dtype.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.

import pytest

import tilelang
import tilelang.testing
import tilelang.ppu.language as T
from tilelang import tvm as tvm


@tilelang.testing.requires_ppu
def test_float4_simt_copy_bans_packed_to_unpacked():
    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float4_e2m1fn),
    ):
        with T.Kernel(T.ceildiv(128, 64), T.ceildiv(64, 32), threads=128) as (bx, by):
            A_shared = T.alloc_shared((32, 64), T.float4_e2m1_unpacked)
            T.copy(A[by * 32, bx * 64], A_shared)

    with pytest.raises(tvm.TVMError, match="SIMT copy from packed global float4_e2m1fn"):
        tilelang.compile(main, target="ppu")


if __name__ == "__main__":
    tilelang.testing.main()
