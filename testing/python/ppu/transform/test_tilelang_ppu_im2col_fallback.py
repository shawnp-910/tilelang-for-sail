"""PPU mirror of testing/python/transform/test_tilelang_transform_im2col_fallback.py.

Covers the two target-generic cases: the pre-Hopper SIMT fallback and the deprecated
T.c2d_im2col alias.  The kernel body and negative assertions are copied verbatim; only the
dialect import, the PPU lowering target and the @requires_ppu gate differ.  The Hopper TMA
positive assertions are intentionally not mirrored because PPU has no TMA im2col equivalent.
"""

import pytest

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target


def _make_im2col_kernel(use_deprecated_alias=False, channels=32, block_K=32, block_M=16, hw=8):
    N, C, H, W, F, K = 1, channels, hw, hw, 32, 3
    S, D, P = 1, 1, 1
    block_N = 32
    KH, KW = K, K
    OH = (H + 2 * P - D * (K - 1) - 1) // S + 1
    OW = (W + 2 * P - D * (K - 1) - 1) // S + 1

    @T.prim_func
    def conv(
        data: T.Tensor((N, H, W, C), T.float16),
        weight: T.Tensor((KH, KW, C, F), T.float16),
        out: T.Tensor((N, OH, OW, F), T.float16),
    ):
        with T.Kernel(T.ceildiv(F, block_N), T.ceildiv(N * OH * OW, block_M), threads=128) as (bx, by):
            data_shared = T.alloc_shared((block_M, block_K), T.float16)
            weight_shared = T.alloc_shared((block_K, block_N), T.float16)
            out_local = T.alloc_fragment((block_M, block_N), T.float32)
            out_shared = T.alloc_shared((block_M, block_N), T.float16)

            weight_flat = T.Tensor((KH * KW * C, F), T.float16, weight.data)
            out_flat = T.Tensor((N * OH * OW, F), T.float16, out.data)

            T.clear(out_local)
            for k_iter in T.Pipelined(T.ceildiv(KH * KW * C, block_K), num_stages=3):
                if use_deprecated_alias:
                    T.c2d_im2col(data, data_shared, by, k_iter, KH, S, D, P)
                else:
                    T.im2col(data, data_shared, by, k_iter, KH, S, D, P)
                T.copy(weight_flat[k_iter * block_K, bx * block_N], weight_shared)
                T.gemm(data_shared, weight_shared, out_local)

            T.copy(out_local, out_shared)
            T.copy(out_shared, out_flat[by * block_M, bx * block_N])

    return conv


def _lower_to_ppu_source(func):
    target = determine_target("ppu", return_object=True)
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(func, target=target)
    assert artifact.kernel_source is not None
    return artifact.kernel_source


@tilelang.testing.requires_ppu
def test_im2col_uses_simt_fallback_before_hopper():
    src = _lower_to_ppu_source(_make_im2col_kernel())
    assert "tma_load_im2col" not in src
    assert "pipeline_mbar_mem" not in src


@tilelang.testing.requires_ppu
def test_c2d_im2col_alias_warns_and_uses_new_tileop():
    with pytest.warns(DeprecationWarning, match="T.c2d_im2col is deprecated"):
        func = _make_im2col_kernel(use_deprecated_alias=True)
    src = _lower_to_ppu_source(func)
    assert "tma_load_im2col" not in src


if __name__ == "__main__":
    tilelang.testing.main()
