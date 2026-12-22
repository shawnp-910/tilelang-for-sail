import os
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.jit.kernel import JITKernel
from tilelang.ppu import PassConfigKey

pytestmark = pytest.mark.skipif(
    tvm.ffi.get_global_func("target.build.tilelang_ppu", allow_missing=True) is None, reason="PPU codegen required"
)


@T.prim_func
def _add_one(a: T.Tensor((256,), "float32"), b: T.Tensor((256,), "float32")):
    with T.Kernel(2, threads=128) as bx:
        i = bx * 128 + T.get_thread_binding()
        b[i] = a[i] + 1


def _compile(config, arch="ppu_15"):
    return tilelang.compile(_add_one, target={"kind": "ppu", "arch": arch}, execution_backend="tvm_ffi", pass_configs=config)


@pytest.mark.parametrize(
    "arch, key, value",
    [
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 0),
        ("ppu_15", PassConfigKey.TL_PPU_TB_PER_CU, 9),
        ("ppu_10", PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, True),
    ],
)
def test_invalid_dispatch_config(arch, key, value):
    with pytest.raises(ValueError, match=key.value):
        _compile({key: value}, arch)


def test_dispatch_rejects_unknown_arch():
    with pytest.raises(ValueError, match="Unsupported PPU arch 'ppu_17'"):
        _compile({PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True}, "ppu_17")


@pytest.mark.parametrize(
    "key, value",
    [
        (PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG, 2),
        (PassConfigKey.TL_PPU_ONE_BATCH_PER_CE, "false"),
        (PassConfigKey.TL_PPU_TB_PER_CU, True),
    ],
)
def test_dispatch_config_types(key, value):
    with pytest.raises(TypeError, match=key.value):
        _compile({key: value})


@pytest.mark.parametrize("backend", ["cython", "hgrtc"])
def test_dispatch_requires_tvm_ffi(backend):
    if backend == "hgrtc":
        from tilelang.jit.adapter.hgrtc import is_hgrtc_available

        if not is_hgrtc_available():
            pytest.skip("Hgrtc unavailable")
    with pytest.raises(ValueError, match="execution_backend='tvm_ffi'"):
        JITKernel(
            _add_one,
            target={"kind": "ppu", "arch": "ppu_15"},
            execution_backend=backend,
            pass_configs={PassConfigKey.TL_PPU_TB_PER_CU: 1},
        )


def _launch_concurrently(kernel):
    device = torch.cuda.current_device()
    start = threading.Barrier(4, timeout=30)

    def launch(index):
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
            a = torch.arange(256, dtype=torch.float32, device="cuda") + index
            b = torch.empty_like(a)
            start.wait()
            for _ in range(2):
                b.zero_()
                kernel(a, b)
                torch.testing.assert_close(b, a + 1)

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        list(pool.map(launch, range(start.parties)))


def _exercise_dispatch_configs():
    for config in (
        {},
        {"tl.ppu.d2d_dispatch_pingpong": False},
        {"tl.ppu.tb_per_cu": 8},
        {"tl.ppu.d2d_dispatch_pingpong": True, "tl.ppu.one_batch_per_ce": False, "tl.ppu.tb_per_cu": 2},
    ):
        kernel = _compile(config)
        # Argument validation must not mark the lazy host JIT as initialized.
        with pytest.raises(ValueError, match="expected 2 inputs"):
            kernel()
        _launch_concurrently(kernel)


@tilelang.testing.requires_ppu_compute_version_eq(1, 5)
def test_dispatch_attribute_once_per_kernel_on_compile_and_cache_hit(tmp_path):
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    trace = tmp_path / "dispatch_trace.so"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{sdk}/include",
            f"-I{sdk}/targets/x86_64-linux/include",
            str(Path(__file__).with_name("dispatch_trace.cc")),
            "-ldl",
            "-o",
            str(trace),
        ],
        check=True,
    )
    env = os.environ.copy()
    # Keep the driver visible to RTLD_NEXT even if TVM loads its dependencies locally.
    env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(trace), "libhggc.so", env.get("LD_PRELOAD"))))
    env["TILELANG_CACHE_DIR"] = str(tmp_path / "cache")
    env["TILELANG_DISABLE_CACHE"] = "0"
    for phase in ("cold", "warm"):
        result = subprocess.run(
            [sys.executable, __file__, phase],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{phase} cache: {result.stderr}"
        calls = [line for line in result.stderr.splitlines() if line.startswith("PPU_DISPATCH ")]
        # The default makes no call. Explicit off, eight TBs, then ping-pong without one-batch.
        assert calls == ["PPU_DISPATCH 0x00000014", "PPU_DISPATCH 0x00000084", "PPU_DISPATCH 0x02000020"], phase


if __name__ == "__main__":
    if sys.argv[1:] == ["warm"]:
        with patch.object(JITKernel, "_compile_and_create_adapter", side_effect=AssertionError("Expected a disk cache hit")):
            _exercise_dispatch_configs()
    elif sys.argv[1:] == ["cold"]:
        _exercise_dispatch_configs()
    else:
        tilelang.testing.main()
