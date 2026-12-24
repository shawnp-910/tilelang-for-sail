# PPU copy of examples/dequantize_gemm/test_example_dequantize_gemm.py.
# Upstream keeps @requires_cuda (+ CUDA compute eq 9.0 for the hopper paths).
# These three kernels run on PPU, mirrored here behind PPU gates:
#   gemv_fp16xint4 / fp4_hopper : PPU any
#   w4a8                        : PPU ge 1.5 (97% mismatch on PPU0010)
# bf16_mxfp4_hopper is CUDA-only (not verified on PPU) and stays upstream.

import tilelang.testing

import example_dequant_gemv_fp16xint4
import example_dequant_gemm_fp4_hopper
import example_dequant_gemm_w4a8


@tilelang.testing.requires_ppu
def test_example_dequant_gemv_fp16xint4():
    example_dequant_gemv_fp16xint4.main()


@tilelang.testing.requires_ppu
def test_example_dequant_gemm_fp4_hopper():
    example_dequant_gemm_fp4_hopper.main()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_example_dequant_gemm_w4a8():
    example_dequant_gemm_w4a8.main()


if __name__ == "__main__":
    tilelang.testing.main()
