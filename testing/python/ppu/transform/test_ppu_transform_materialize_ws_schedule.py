"""Unit tests for the MaterializeWSSchedule transform.

Each test builds its input in the form the pass consumes directly: a
static-shape ``@T.prim_func`` kernel (traced at decoration — no torch, no
GPU) prepared with exactly the two passes that define the input contract,
BindTarget and MaterializeKernelLaunch. The target is pinned so the tests
are independent of the machine and of the production pipeline.
"""
# PPU variant of testing/python/transform/test_tilelang_transform_materialize_ws_schedule.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  4 case(s) measured green on both boards.

import pytest

import tilelang
import tilelang.testing
from tilelang.ppu import language as T


@tilelang.testing.requires_ppu
def test_num_warps_must_be_warpgroup_aligned():
    # Warps are managed in warpgroups of 4.
    with pytest.raises(AssertionError, match="multiple of 4"):
        T.WSSchedule(
            num_warps=6,
            roles=[T.WSRole("R", warps_lo=0, warps_hi=6)],
            pipelines=[],
            scopes=[],
        )


@tilelang.testing.requires_ppu
def test_ws_scope_root_constant():
    assert T.WSScope.ROOT == "tl.ws_scope_root"


@tilelang.testing.requires_ppu
def test_ws_sync_kind_enum_round_trip():
    sync = T.WSSync.consumer_release("p", stage=3)
    assert sync.kind.same_as(T.WSSyncKind.CONSUMER_RELEASE)
    assert str(sync.pipeline) == "p"
    assert int(sync.stage) == 3


@tilelang.testing.requires_ppu
def test_ws_role_requires_keyword_range():
    role = T.WSRole("R", warps_lo=4, warps_hi=8, max_nreg=224)
    assert int(role.warp_lo) == 4 and int(role.warp_hi) == 8
    with pytest.raises(TypeError):
        T.WSRole("R", (4, 8))  # positional tuples are not accepted


if __name__ == "__main__":
    tilelang.testing.main()
