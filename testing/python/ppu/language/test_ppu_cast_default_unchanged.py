"""PPU mirror of testing/python/language/test_tilelang_cast_rounding.py::test_cast_default_unchanged.

Backward-compatibility check: a plain T.cast (no round / rbits) from float32 to
float8_e4m3fn must still go through the packed float2 -> fp8x2 helper.  The body is
upstream's verbatim; only these differ:

* gates: @tilelang.testing.requires_cuda + @tilelang.testing.requires_cuda_compute_version_ge(8, 9)
  -> @tilelang.testing.requires_ppu (PPU has no compute-capability concept);
* dialect: tilelang.language -> tilelang.ppu.language;
* the asserted vendor symbol: __nv_cvt_float2_to_fp8x2 -> __hg_cvt_float2_to_fp8x2,
  the symbol the PPU backend emits (src/ppu/codegen/codegen_ppu.cc:1830,
  PrintVectorizedCast).  This is the approved C-class adaptation (decision 6).

The upstream docstring and the assertion's failure message are kept verbatim, so they
still quote the CUDA symbol name; the symbol actually checked is the PPU one.
"""

import tilelang
import tilelang.testing

import tilelang.ppu.language as T


@tilelang.testing.requires_ppu
def test_cast_default_unchanged():
    """Test that T.cast without rounding params still uses __nv_cvt_float2_to_fp8x2."""
    M = 256

    @tilelang.jit
    def default_cast_kernel(M_val: int):
        @T.prim_func
        def main(
            A: T.Tensor[(M_val,), "float32"],  # noqa: F821
            B: T.Tensor[(M_val,), "float8_e4m3fn"],  # noqa: F821
        ):
            with T.Kernel(1, threads=128):
                A_local = T.alloc_fragment((M_val,), "float32")
                B_local = T.alloc_fragment((M_val,), "float8_e4m3fn")
                T.copy(A, A_local)
                for i in T.Parallel(M_val):
                    B_local[i] = T.cast(A_local[i], "float8_e4m3fn")
                T.copy(B_local, B)

        return main

    kernel = default_cast_kernel(M)
    code = kernel.get_kernel_source()
    assert "__hg_cvt_float2_to_fp8x2" in code, (
        f"Default cast should use __nv_cvt_float2_to_fp8x2 for backward compatibility.\nGenerated code:\n{code}"
    )


if __name__ == "__main__":
    tilelang.testing.main()
