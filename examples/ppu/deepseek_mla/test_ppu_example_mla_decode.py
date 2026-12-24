# PPU copy of examples/deepseek_mla/test_example_mla_decode.py. The upstream
# case is gated @requires_cuda + CUDA compute ge 9.0; the decode kernel runs on
# PPU via the m16n8 layout fallback (compute version >= 1.5), so it is mirrored
# here behind a PPU compute gate. Older PPU targets without this fallback stay skipped.

import tilelang.testing

import example_mla_decode


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_example_mla_decode():
    example_mla_decode.main()


if __name__ == "__main__":
    tilelang.testing.main()
