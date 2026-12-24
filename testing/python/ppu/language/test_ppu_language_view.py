# PPU variant of testing/python/language/test_tilelang_language_view.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  4 case(s) measured green on both boards.
import tilelang.ppu.language as T
from tilelang import tvm as tvm
import tilelang.testing
import tilelang as tl
import pytest
import torch


def annotated_layout_on_dtype_changing_view_test():
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), T.float16),
        B: T.Tensor((64, 128), T.int8),
    ):
        with T.Kernel(1, threads=128) as _:
            A_stage = T.alloc_shared((2, 64, 64), T.float16, scope="shared.dyn")
            A_i8 = T.view(A_stage, (2, 64, 128), dtype=T.int8)
            T.annotate_layout({A_i8: T.Layout((2, 64, 128), lambda s, i, j: [s, i, j])})

            for i, j in T.Parallel(64, 64):
                A_stage[0, i, j] = A[i, j]

            for i, j in T.Parallel(64, 128):
                B[i, j] = A_i8[0, i, j]

    return main


@tilelang.testing.requires_ppu
def test_annotated_layout_on_dtype_changing_view_compile():
    program = annotated_layout_on_dtype_changing_view_test()
    kernel = tl.compile(program, out_idx=-1)
    assert kernel.get_kernel_source()


def shared_reinterpret_view_test(shape, dtype, new_shape, new_dtype, swizzled):
    """Write through the shared allocation, read through its reinterpreting
    view: the view's derived layout must induce the same storage-bit map as
    the allocation's. The swizzled variant additionally covers the widening
    contiguity proof and the TMA descriptor encoding of the derived layout."""

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),
        B: T.Tensor(new_shape, new_dtype),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared(shape, dtype)
            A_view = T.view(A_shared, new_shape, dtype=new_dtype)
            if swizzled:
                T.annotate_layout({A_shared: tilelang.layout.make_swizzled_layout(A_shared)})
            T.copy(A, A_shared)
            T.copy(A_view, B)

    return main


def run_shared_reinterpret_view(shape, dtype, new_shape, new_dtype, swizzled):
    program = shared_reinterpret_view_test(shape, dtype, new_shape, new_dtype, swizzled)
    jit_kernel = tl.compile(program, out_idx=-1)

    torch_dtype = T.dtype(dtype).as_torch()
    lanes = torch.randn(shape[0], shape[1] * torch_dtype.itemsize // 2, device="cuda", dtype=torch.bfloat16)
    a = lanes.view(dtype=torch_dtype)
    d = jit_kernel(a)
    ref = a.view(dtype=T.dtype(new_dtype).as_torch()).view(new_shape)
    torch.testing.assert_close(d.view(torch.int16), ref.view(torch.int16), rtol=0, atol=0)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("swizzled", [False, True], ids=["linear", "swizzled"])
def test_shared_view_narrowing_numeric(swizzled):
    run_shared_reinterpret_view((64, 64), T.float32, (64, 128), T.bfloat16, swizzled)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("swizzled", [False, True], ids=["linear", "swizzled"])
def test_shared_view_widening_numeric(swizzled):
    run_shared_reinterpret_view((64, 128), T.bfloat16, (64, 64), T.float32, swizzled)


def fp4_to_uint8_view_test(rows_per_cta=16, mask_k=256):
    @T.prim_func
    def main(
        A: T.Tensor((rows_per_cta, mask_k), T.bfloat16),
        B: T.Tensor((rows_per_cta, mask_k // 2), T.uint8),
    ):
        with T.Kernel(1, threads=256) as _:
            A_frag = T.alloc_fragment((rows_per_cta, mask_k), T.bfloat16)
            B_shared_fp4 = T.alloc_shared((rows_per_cta, mask_k), T.float4_e2m1fn)
            B_shared_uint8 = T.view(B_shared_fp4, (rows_per_cta, mask_k // 2), dtype=T.uint8)

            T.copy(A, A_frag)
            for i, j in T.Parallel(rows_per_cta, mask_k):
                B_shared_fp4[i, j] = T.cast(A_frag[i, j], T.float4_e2m1fn)
            T.copy(B_shared_uint8, B)

    return main


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 10, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_view_shared_fp4_to_uint8_compile():
    program = fp4_to_uint8_view_test()
    kernel = tl.compile(program, out_idx=-1)
    src = kernel.get_kernel_source()
    assert "fp4_e2" in src

    dummy_input = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
    output = kernel(dummy_input)
    assert output.shape == (16, 128)
    assert output.dtype == torch.uint8


if __name__ == "__main__":
    tilelang.testing.main()
