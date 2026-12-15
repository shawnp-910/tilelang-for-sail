# PPU variant of testing/python/language/test_tilelang_language_vectorized_cast.py.
# Same test bodies and assertions; only the dialect, the device gate, the compile
# target and PPU backend symbol names differ from upstream.
import pytest
import torch
from tilelang import tvm
import tilelang.testing
import tilelang.ppu.language as T
from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET
from tvm import tirx


@tilelang.jit
def vectorized_cast_kernel(M: int, dtype_A: str, dtype_B: str):
    assert M % 256 == 0

    @T.prim_func
    def main(
        A: T.Tensor[(M,), dtype_A],  # noqa: F821
        B: T.Tensor[(M,), dtype_B],  # noqa: F821
    ):
        with T.Kernel(1, threads=128):
            T.copy(A, B)

    return main


@tilelang.jit
def parallel_vectorized_cast_kernel(M: int, dtype_A: str, dtype_B: str):
    assert M % 256 == 0

    @T.prim_func
    def main(
        A: T.Tensor[(M,), dtype_A],  # noqa: F821
        B: T.Tensor[(M,), dtype_B],  # noqa: F821
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((M,), dtype_A)
            B_local = T.alloc_fragment((M,), dtype_B)

            T.copy(A, A_local)
            for i in T.Parallel(M):
                B_local[i] = A_local[i]
            T.copy(B_local, B)

    return main


def run_vectorized_cast(src_dtype: T.dtype, dst_dtype: T.dtype, check_str: str, lanes: int = 2):
    """Run the vectorized cast kernel and check the correctness.
    Args:
        src_dtype: The source data type.
        dst_dtype: The destination data type.
        check_str: Used to ensure vectorized cast is used.
        lanes: The number of lanes of the source and destination data types.
    """

    M = 128 * lanes
    kernel = vectorized_cast_kernel(M, src_dtype, dst_dtype)
    kernel_parallel = parallel_vectorized_cast_kernel(M, src_dtype, dst_dtype)

    code = kernel.get_kernel_source()
    code_parallel = kernel_parallel.get_kernel_source()
    assert check_str in code and check_str in code_parallel, f"Cast {src_dtype} to {dst_dtype} with {lanes=} is not vectorized!"

    # Requires torch >= 2.8
    if src_dtype == T.float8_e8m0fnu or dst_dtype == T.float8_e8m0fnu:
        return

    if src_dtype == T.float4_e2m1fn or dst_dtype == T.float4_e2m1fn:
        return

    A_float = torch.randn(M, dtype=torch.float32, device="cuda")
    A = A_float.to(src_dtype.as_torch())

    A = A_float.to(src_dtype.as_torch())
    B = torch.zeros(M, dtype=dst_dtype.as_torch(), device="cuda")
    C = torch.zeros(M, dtype=dst_dtype.as_torch(), device="cuda")

    kernel(A, B)
    kernel_parallel(A, C)

    torch.testing.assert_close(A.to(dst_dtype.as_torch()), B)
    torch.testing.assert_close(A.to(dst_dtype.as_torch()), C)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "src_dtype, dst_dtype, check_str, lanes",
    [
        (T.float32, T.float16, "__float22half2_rn", 2),
        (T.float32, T.float16, "__float22half2_rn", 4),
        (T.float16, T.float32, "__half22float2", 2),
        (T.float16, T.float32, "__half22float2", 4),
        (T.float32, T.bfloat16, "__float22bfloat162_rn", 2),
        (T.float32, T.bfloat16, "__float22bfloat162_rn", 4),
        # PPU emits the SDK __bfloat1622float2 intrinsic for bf16x2 -> f32x2.
        (T.bfloat16, T.float32, "__bfloat1622float2", 2),
        (T.bfloat16, T.float32, "__bfloat1622float2", 4),
    ],
)
def test_vectorized_cast(src_dtype, dst_dtype, check_str, lanes):
    run_vectorized_cast(src_dtype, dst_dtype, check_str, lanes)


def fp4_to_fp8_helper(lanes):
    if lanes == 1:
        return "__tl_cvt_e2m1_to_e4m3("
    if lanes == 2:
        return "__tl_cvt_e2m1x2_to_e4m3x2("
    return "__tl_cvt_e2m1x4_to_e4m3x4("


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("lanes", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("destination", ["float8_e4m3", "float8_e4m3fn"])
@pytest.mark.parametrize("via_fp32", [False, True])
def test_fp4_fp8_codegen(lanes, destination, via_fp32):
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True)
    if build is None:
        pytest.skip("TileLang was built without the PPU code generator")
    suffix = f"x{lanes}" if lanes > 1 else ""
    value = tirx.Var("value", "float4_e2m1fn" + suffix)
    source_value = tirx.Cast("float32" + suffix, value) if via_fp32 else value
    converted = tirx.Cast(destination + suffix, source_value)
    func = tirx.PrimFunc([value], tirx.Evaluate(converted))
    func = func.with_attr("global_symbol", "fp4_fp8_cast")
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    source = build(tvm.IRModule({"fp4_fp8_cast": func}), tvm.target.Target(_PPU_TARGET())).inspect_source()
    assert source.count(fp4_to_fp8_helper(lanes)) == max(1, lanes // 4)
    assert "__tl_cvt_fp4x2_to_float2" not in source
    assert "__hg_cvt_float2_to_fp8x2" not in source

    if via_fp32 and lanes == 2:
        # An annotation on either cast keeps the fp32 detour.
        for annotation_owner in ("inner", "outer"):
            annotations = {"sat": tirx.IntImm("bool", 1)}
            intermediate = tirx.Cast("float32" + suffix, value, annotations if annotation_owner == "inner" else None)
            annotated = tirx.Cast(destination + suffix, intermediate, annotations if annotation_owner == "outer" else None)
            annotated_func = func.with_body(tirx.Evaluate(annotated))
            annotated_source = build(tvm.IRModule({"fp4_fp8_cast": annotated_func}), tvm.target.Target(_PPU_TARGET())).inspect_source()
            assert "__tl_cvt_e2m1" not in annotated_source
            assert "__tl_cvt_fp4x2_to_float2" in annotated_source
            assert "__hg_cvt_float2_to_fp8x2" in annotated_source


if __name__ == "__main__":
    tilelang.testing.main()
