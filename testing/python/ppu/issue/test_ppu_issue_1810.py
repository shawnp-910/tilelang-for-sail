"""PPU variant of testing/python/issue/test_tilelang_issue_1810.py.

Same kernel, same float16 buffer and all four host-source assertions; only the dialect import,
the device gate, the compile target and the access-policy-window symbol names are switched to PPU.
The float16 dtype is the point of the regression and is kept: the existing
test_ppu_jit_tvm_ffi.py::test_tvm_ffi_l2_persistent_map uses float32 and drops the `half*`
assertions, so it does not exercise this premise.
"""

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.backend.target import determine_target


@tilelang.testing.requires_ppu
def test_issue_1810_l2_persistent_float16_host_stub_no_half(monkeypatch):
    """Regression for issue #1810.

    `annotate_l2_hit_ratio` lowers to PPU stream access policy window calls.
    The runtime API only needs an opaque base pointer, but older lowering used a
    typed access pointer. For float16 buffers, TVM's C host codegen prints the
    type as `half`, which is not defined by the stable C ABI headers, causing
    host-side compilation failures when exporting the executable.
    """

    @T.prim_func
    def minimal_kernel(A: T.Buffer((1,), "float16")):
        with T.Kernel():
            T.annotate_l2_hit_ratio({A: 0.9})
            T.evaluate(0)

    kernel = tilelang.compile(minimal_kernel, execution_backend="tvm_ffi", target=determine_target("ppu", return_object=True))
    source = kernel.get_host_source()
    assert "__tvm_ppu_stream_set_access_policy_window_packed" in source
    assert "__tvm_ppu_stream_reset_access_policy_window_packed" in source
    assert "half*" not in source
    assert "((half*" not in source


if __name__ == "__main__":
    tilelang.testing.main()
