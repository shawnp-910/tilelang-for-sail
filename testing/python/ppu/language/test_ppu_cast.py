"""Regression tests for PPU tl::cast scalar and vectorized lowering."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.jit.adapter.hgrtc import is_hgrtc_available
from tilelang.ppu import PassConfigKey

_INT64_VALUES = [
    0,
    1,
    -1,
    42,
    -42,
    # float16 ties and overflow boundary
    2048,
    2049,
    2050,
    2051,
    -2049,
    -2051,
    65504,
    65519,
    65520,
    -65519,
    -65520,
    65536,
    -65536,
    # bfloat16 ties and double-rounding witnesses beyond float32 significand
    (1 << 30) + (1 << 22) - 1,
    (1 << 30) + (1 << 22),
    (1 << 30) + (1 << 22) + 1,
    (1 << 30) + 3 * (1 << 22) - 1,
    (1 << 30) + 3 * (1 << 22),
    (1 << 30) + 3 * (1 << 22) + 1,
    -((1 << 30) + (1 << 22) - 1),
    -((1 << 30) + (1 << 22)),
    -((1 << 30) + (1 << 22) + 1),
    # bfloat16 double-rounding witnesses beyond float64 significand
    (1 << 62) + (1 << 54) + 1,
    (1 << 62) + 3 * (1 << 54) - 1,
    -((1 << 62) + (1 << 54) + 1),
    # signed 64-bit extremes
    (1 << 63) - 1,
    -(1 << 63) + 1,
    -(1 << 63),
]

_UINT64_VALUES = [
    0,
    1,
    42,
    # float16 ties and overflow boundary
    2048,
    2049,
    2051,
    65504,
    65519,
    65520,
    65536,
    # bfloat16 ties and double-rounding witnesses
    (1 << 30) + (1 << 22) - 1,
    (1 << 30) + (1 << 22),
    (1 << 30) + (1 << 22) + 1,
    (1 << 30) + 3 * (1 << 22) - 1,
    (1 << 62) + (1 << 54) + 1,
    (1 << 63),
    (1 << 63) + (1 << 55),
    (1 << 63) + (1 << 55) + 1,
    (1 << 63) + 3 * (1 << 55) - 1,
    (1 << 64) - 1,
]


def _int_to_ieee754_rn_bits(val: int, exp_bits: int, frac_bits: int) -> int:
    """Return exact IEEE-754 round-to-nearest-even encoding bits for a Python int."""
    if val == 0:
        return 0
    sign = 1 if val < 0 else 0
    mag = -val if sign else val
    msb = mag.bit_length() - 1
    sig_bits = frac_bits + 1
    if msb >= sig_bits:
        shift = msb - frac_bits
        quot, rem = divmod(mag, 1 << shift)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (quot & 1)):
            quot += 1
            if quot == (1 << sig_bits):
                quot >>= 1
                msb += 1
        mant = quot - (1 << frac_bits)
    else:
        mant = (mag << (frac_bits - msb)) - (1 << frac_bits)
    bias = (1 << (exp_bits - 1)) - 1
    max_exp = (1 << exp_bits) - 1
    exp = msb + bias
    if exp >= max_exp:
        return (sign << (exp_bits + frac_bits)) | (max_exp << frac_bits)
    return (sign << (exp_bits + frac_bits)) | (exp << frac_bits) | mant


def _expected_bits(values: list[int], dst_dtype: str) -> list[int]:
    exp_bits, frac_bits = (5, 10) if dst_dtype == "float16" else (8, 7)
    return [_int_to_ieee754_rn_bits(v, exp_bits, frac_bits) for v in values]


def _make_cast_kernel(src_dtype: str, dst_dtype: str, n: int, vectorized: bool, pass_configs: dict | None = None):
    if vectorized:

        @T.prim_func
        def main(X: T.Tensor((n,), src_dtype), O: T.Tensor((n,), dst_dtype)):
            with T.Kernel(1, threads=128):
                T.copy(X, O)

    else:

        @T.prim_func
        def main(X: T.Tensor((n,), src_dtype), O: T.Tensor((n,), dst_dtype)):
            with T.Kernel(1, threads=128):
                for i in T.Parallel(n):
                    O[i] = T.cast(X[i], dst_dtype)

    return tilelang.compile(main, target="ppu", pass_configs=pass_configs)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("src_dtype", ["int64", "uint64"])
@pytest.mark.parametrize("dst_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("vectorized", [False, True])
def test_int64_to_f16_bf16_cast(src_dtype: str, dst_dtype: str, vectorized: bool):
    if src_dtype == "uint64" and not hasattr(torch, "uint64"):
        pytest.skip("torch.uint64 is unavailable")

    values = _INT64_VALUES if src_dtype == "int64" else _UINT64_VALUES
    n = 256 if vectorized else 128
    padded = values + [0] * (n - len(values))

    x = torch.tensor(padded, dtype=getattr(torch, src_dtype), device="cuda")
    out = torch.empty(n, dtype=getattr(torch, dst_dtype), device="cuda")

    kernel = _make_cast_kernel(src_dtype, dst_dtype, n, vectorized)
    kernel(x, out)

    got = [b & 0xFFFF for b in out.view(torch.int16).cpu().tolist()[: len(values)]]
    assert got == _expected_bits(values, dst_dtype)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("src_dtype", ["int64", "uint64"])
@pytest.mark.parametrize("dst_dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("vectorized", [False, True])
def test_int64_to_fp8_cast(src_dtype: str, dst_dtype: str, vectorized: bool):
    if src_dtype == "uint64" and not hasattr(torch, "uint64"):
        pytest.skip("torch.uint64 is unavailable")
    if not hasattr(torch, dst_dtype):
        pytest.skip(f"torch.{dst_dtype} is unavailable")

    values = [0, 1, 2, 15, 16, 100, 240] if src_dtype == "uint64" else [-240, -16, -1, 0, 1, 16, 240]
    n = 256 if vectorized else 128
    padded = values + [0] * (n - len(values))

    x = torch.tensor(padded, dtype=getattr(torch, src_dtype), device="cuda")
    out = torch.empty(n, dtype=getattr(torch, dst_dtype), device="cuda")

    kernel = _make_cast_kernel(src_dtype, dst_dtype, n, vectorized)
    kernel(x, out)

    expected = torch.tensor(values, dtype=torch.float32, device="cuda").to(getattr(torch, dst_dtype))
    assert torch.equal(out[: len(values)].view(torch.uint8), expected.view(torch.uint8))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        ("float16", "bfloat16"),
        ("bfloat16", "float16"),
        ("float16", "int8"),
        ("float16", "uint8"),
        ("bfloat16", "int8"),
        ("bfloat16", "uint8"),
    ],
)
@pytest.mark.parametrize("vectorized", [False, True])
def test_low_precision_cross_casts(src_dtype: str, dst_dtype: str, vectorized: bool):
    n = 256 if vectorized else 128
    if dst_dtype == "uint8":
        base = [0.0, 1.0, 2.0, 15.0, 42.0, 127.0, 200.0, 255.0]
    elif dst_dtype == "int8":
        base = [-128.0, -42.0, -1.0, 0.0, 1.0, 15.0, 42.0, 127.0]
    else:
        base = [-64.5, -1.25, -0.5, 0.0, 0.5, 1.25, 42.0, 256.0]
    padded = (base * (n // len(base)))[:n]

    x = torch.tensor(padded, dtype=getattr(torch, src_dtype), device="cuda")
    out = torch.empty(n, dtype=getattr(torch, dst_dtype), device="cuda")

    kernel = _make_cast_kernel(src_dtype, dst_dtype, n, vectorized)
    kernel(x, out)

    expected = x.to(getattr(torch, dst_dtype))
    assert torch.equal(out, expected)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("src_dtype", ["float8_e4m3fn", "float8_e5m2", "float4_e2m1fn"])
def test_16lane_fp8_fp4_to_bf16_fallback_cast(src_dtype: str):
    """16-lane fp8/fp4 -> bf16 uses the elementwise tl::cast<__ppu_bfloat16> fallback."""

    @T.prim_func
    def main(X: T.Tensor((16,), src_dtype), O: T.Tensor((16,), "bfloat16")):
        with T.Kernel(1, threads=1):
            idx = T.Ramp(0, 1, 16)
            O[idx] = T.cast(X[idx], "bfloat16x16")

    kernel = tilelang.compile(main, target="ppu")
    assert "tl::cast<__ppu_bfloat16>(" in kernel.get_kernel_source()

    if src_dtype == "float4_e2m1fn":
        if not hasattr(torch, "float4_e2m1fn_x2"):
            pytest.skip("torch.float4_e2m1fn_x2 is unavailable")
        e2m1_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        packed = torch.tensor([(2 * i) | ((2 * i + 1) << 4) for i in range(8)], dtype=torch.uint8, device="cuda")
        x = packed.view(torch.float4_e2m1fn_x2)
        out = torch.empty(16, dtype=torch.bfloat16, device="cuda")
        kernel(x, out)
        expected = torch.tensor(e2m1_lut, dtype=torch.bfloat16, device="cuda")
        assert torch.equal(out, expected)
    else:
        if not hasattr(torch, src_dtype):
            pytest.skip(f"torch.{src_dtype} is unavailable")
        base = [-8.0, -4.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0]
        x = torch.tensor(base, dtype=torch.float32, device="cuda").to(getattr(torch, src_dtype))
        out = torch.empty(16, dtype=torch.bfloat16, device="cuda")
        kernel(x, out)
        expected = x.to(torch.bfloat16)
        assert torch.equal(out, expected)


@tilelang.testing.requires_ppu
@pytest.mark.skipif(not is_hgrtc_available(), reason="PPU SDK is required for hgrtc")
@pytest.mark.parametrize("src_dtype", ["int64", "uint64"])
@pytest.mark.parametrize("dst_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("vectorized", [False, True])
def test_int64_to_f16_bf16_cast_hgrtc(src_dtype: str, dst_dtype: str, vectorized: bool):
    if src_dtype == "uint64" and not hasattr(torch, "uint64"):
        pytest.skip("torch.uint64 is unavailable")

    values = _INT64_VALUES if src_dtype == "int64" else _UINT64_VALUES
    n = 256 if vectorized else 128
    padded = values + [0] * (n - len(values))

    x = torch.tensor(padded, dtype=getattr(torch, src_dtype), device="cuda")
    out = torch.empty(n, dtype=getattr(torch, dst_dtype), device="cuda")

    kernel = _make_cast_kernel(
        src_dtype,
        dst_dtype,
        n,
        vectorized=vectorized,
        pass_configs={PassConfigKey.TL_PPU_COMPILER: "hgrtc"},
    )
    kernel(x, out)

    got = [b & 0xFFFF for b in out.view(torch.int16).cpu().tolist()[: len(values)]]
    assert got == _expected_bits(values, dst_dtype)


if __name__ == "__main__":
    tilelang.testing.main()
