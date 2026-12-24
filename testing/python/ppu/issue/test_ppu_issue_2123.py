"""PPU mirror of testing/python/issue/test_tilelang_issue_2123.py: atomic-load repro lowered through the pass pipeline.

The body and the asserted property are copied verbatim from the upstream file; only the
dialect import, the pipeline prologue, the target and the @requires_cuda -> @requires_ppu
gate differ.  PPUPassPipelineBodyPrologue also runs LowerAccessPtr, so the target-independent
property (tl.access_ptr rewritten to tirx.tvm_access_ptr) is checked on the PPU pipeline.
The upstream copy stays skip-listed on PPU-only builds because it drives the CUDA prologue.
"""

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ppu.pipeline import PPUPassPipelineBodyPrologue
from tilelang.backend.target import determine_target
from tilelang.testing.ir import assert_call_count, collect_calls


def issue_2123_atomic_load_repro(num_tiles, threads=32):
    @T.prim_func
    def kernel(status: T.Tensor((num_tiles,), T.int32), out: T.Tensor((1,), T.int32)):
        with T.Kernel(num_tiles, threads=threads) as tile:
            look = T.alloc_var(T.int32)
            state = T.alloc_var(T.int32)
            done = T.alloc_var(T.bool)
            tx = T.get_thread_binding()
            if tx == 0:
                look = tile - 1
                done = look < 0
                state = 0
                while not done:
                    state = T.atomic_load(status[look], memory_order="acquire")
                    if state != 0:
                        done = True
                    else:
                        look -= 1
                        done = look < 0
                if tile == num_tiles - 1:
                    out[0] = state

    return kernel


def _assert_access_ptr_lowered(mod):
    assert collect_calls(mod["main"], op="tirx.tvm_access_ptr")
    assert_call_count(mod["main"], op="tl.access_ptr", count=0)


@tilelang.testing.requires_ppu
def test_issue_2123_atomic_load_lower_access_ptr_pipeline():
    target = determine_target("ppu", return_object=True)
    func = issue_2123_atomic_load_repro(4).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)

    lowered = PPUPassPipelineBodyPrologue(mod, target)

    _assert_access_ptr_lowered(lowered)


if __name__ == "__main__":
    tilelang.testing.main()
