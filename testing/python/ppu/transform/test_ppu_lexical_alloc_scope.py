"""PPU mirror of testing/python/transform/test_tilelang_transform_lexical_alloc_scope.py: lexical_alloc_scope brace emission.

Bodies are copied verbatim from the upstream file; only the dialect import, the target
and the @requires_cuda -> @requires_ppu gate differ.  The upstream copies stay skip-listed
on PPU-only builds because they are driven with the CUDA target.
"""

import tilelang.ppu.language as T


import tilelang.testing


@tilelang.testing.requires_ppu
def test_codegen_emits_braces():
    """The generated CUDA source should contain scoped { } blocks for explicitly marked allocs."""

    @T.prim_func
    def func(
        A: T.Tensor((128, 4), T.float32),
        B: T.Tensor((128, 4), T.float32),
    ):
        with T.Kernel(1, threads=128):
            for k in T.serial(4):
                with T.sblock():
                    T.sblock_attr({"lexical_alloc_scope": 1})
                    S = T.alloc_buffer((128,), dtype=T.float32, scope="local")
                    S[T.get_thread_binding()] = A[T.get_thread_binding(), k]
                    B[T.get_thread_binding(), k] = S[T.get_thread_binding()]
                # Sibling statement keeps the scope from being the sole loop
                # body, so its braces are not elided as redundant.
                B[T.get_thread_binding(), k] = B[T.get_thread_binding(), k] + T.float32(1)

    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    src = kernel.get_kernel_source()
    print("=== lexical_alloc_scope codegen ===")
    print(src)
    import re

    standalone_open_braces = re.findall(r"^\s*\{\s*$", src, re.MULTILINE)
    assert len(standalone_open_braces) >= 1, f"Expected at least 1 standalone '{{' for lexical scope, found {len(standalone_open_braces)}"


@tilelang.testing.requires_ppu
def test_codegen_skips_redundant_top_level_braces():
    """The outermost top-level lexical scope should not emit a redundant brace block."""

    @T.prim_func
    def func(
        A: T.Tensor((128, 4), T.float32),
        B: T.Tensor((128, 4), T.float32),
    ):
        with T.Kernel(1, threads=128):
            C = T.alloc_fragment((128,), T.float32)
            T.clear(C)
            for k in T.serial(4):
                with T.sblock():
                    T.sblock_attr({"lexical_alloc_scope": 1})
                    S = T.alloc_buffer((128,), dtype=T.float32, scope="local")
                    S[T.get_thread_binding()] = A[T.get_thread_binding(), k]
                    C[T.get_thread_binding()] = S[T.get_thread_binding()]
                # Sibling statement keeps the inner scope's braces from being
                # elided as redundant with the loop body.
                C[T.get_thread_binding()] = C[T.get_thread_binding()] + T.float32(1)
            for k in T.serial(4):
                B[T.get_thread_binding(), k] = C[T.get_thread_binding()]

    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    src = kernel.get_kernel_source()
    print("=== top-level lexical_alloc_scope codegen ===")
    print(src)
    import re

    assert re.search(r"^\s*float [A-Za-z_]\w*\[\d+\];\s*$", src, re.MULTILINE), (
        "Expected top-level fragment allocation to stay directly in function scope"
    )
    kernel_match = re.search(
        r'extern "C" __global__ void(?: __launch_bounds__\([^)]*\))? [A-Za-z_]\w*_kernel\(',
        src,
    )
    assert kernel_match, "Expected generated CUDA source to contain a kernel signature"
    body_open_idx = src.find("{", kernel_match.start())
    assert body_open_idx >= 0, "Expected generated CUDA kernel body"
    first_nonempty = next(line.strip() for line in src[body_open_idx + 1 :].splitlines() if line.strip())
    assert first_nonempty != "{", "Unexpected redundant top-level lexical scope brace"
    standalone_open_braces = re.findall(r"^\s*\{\s*$", src, re.MULTILINE)
    assert len(standalone_open_braces) >= 1, "Expected inner lexical scopes to still emit standalone braces"


if __name__ == "__main__":
    tilelang.testing.main()
