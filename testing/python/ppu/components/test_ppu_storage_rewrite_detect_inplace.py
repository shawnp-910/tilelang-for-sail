"""PPU mirror of testing/python/components/test_storage_rewrite_detect_inplace.py: storage_rewrite inplace detection toggle.

Bodies are copied verbatim from the upstream file; only the dialect import, the target
and the @requires_cuda -> @requires_ppu gate differ.  The upstream copies stay skip-listed
on PPU-only builds because they are driven with the CUDA target.
"""

import tilelang

import tilelang.testing

from tilelang.ppu import language as T
from tilelang import tvm


@tilelang.jit
def _compile_kernel_without_inplace():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def buggy_kernel(x: T.Tensor[(num_tokens,), T.float]):
        with T.Kernel(num_tokens, threads=32) as pid:
            read = T.alloc_var(T.int)
            read = x[pid]

            write = T.alloc_var(T.int)
            write = read * 2
            x[pid] = write

    return buggy_kernel


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_STORAGE_REWRITE_DETECT_INPLACE: True,
    },
)
def _compile_kernel_with_inplace():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def buggy_kernel(x: T.Tensor[(num_tokens,), T.float]):
        with T.Kernel(num_tokens, threads=32) as pid:
            read = T.alloc_var(T.int)
            read = x[pid]

            write = T.alloc_var(T.int)
            write = read * 2
            x[pid] = write

    return buggy_kernel


def _get_device_kernel_script(detect_inplace: bool) -> str:
    kernel = _compile_kernel_with_inplace if detect_inplace else _compile_kernel_without_inplace
    pass_configs = {}
    if detect_inplace:
        pass_configs[tilelang.PassConfigKey.TL_STORAGE_REWRITE_DETECT_INPLACE] = True
    with tvm.transform.PassContext(config=pass_configs):
        artifact = tilelang.lower(kernel.get_tir(), target="ppu")
    return artifact.kernel_source


@tilelang.testing.requires_ppu
def test_storage_rewrite_detect_inplace_toggle():
    script_off = _get_device_kernel_script(detect_inplace=False)
    script_on = _get_device_kernel_script(detect_inplace=True)

    pattern_on = "read = (read * 2);"
    pattern_off = "write = (read * 2);"
    assert script_off.count(pattern_on) == 0, f"inplace pattern found when disabled:\n{script_off}"
    assert script_on.count(pattern_on) > 0, f"inplace pattern not found when enabled:\n{script_on}"
    assert script_off.count(pattern_off) > 0, f"separate-write pattern not found when disabled:\n{script_off}"


if __name__ == "__main__":
    tilelang.testing.main()
