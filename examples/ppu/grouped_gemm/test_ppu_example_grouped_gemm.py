# PPU copy of examples/grouped_gemm/test_example_grouped_gemm.py (portable
# tensor-based fwd/bwd small cases). Upstream keeps @requires_cuda + CUDA
# compute ge 9.0; these run on PPU, mirrored here behind @requires_ppu.
# fwd_ptr_small (Hopper TMA) and the ROCm case stay upstream.

import tilelang.testing

import example_grouped_gemm_bwd
import example_grouped_gemm_fwd


def _run_grouped_gemm_fwd_small():
    """Run the portable tensor-based grouped GEMM forward validation."""
    example_grouped_gemm_fwd.run_tilelang_grouped_gemm(
        [5, 9, 13],
        K=64,
        M=96,
        block_M=64,
        block_N=64,
        block_K=32,
        trans_b=False,
        num_stages=2,
        threads=256,
        profile=False,
    )


def _run_grouped_gemm_bwd_small():
    """Run the portable grouped GEMM forward and weight-gradient validation."""
    example_grouped_gemm_bwd.run_tilelang_grouped_gemm(
        [5, 9, 13],
        K=64,
        M=96,
        block_M=64,
        block_N=64,
        block_K=32,
        trans_b=False,
        num_stages=2,
        threads=256,
        profile=False,
    )


@tilelang.testing.requires_ppu
def test_example_grouped_gemm_fwd_small():
    _run_grouped_gemm_fwd_small()


@tilelang.testing.requires_ppu
def test_example_grouped_gemm_bwd_small():
    _run_grouped_gemm_bwd_small()


if __name__ == "__main__":
    tilelang.testing.main()
