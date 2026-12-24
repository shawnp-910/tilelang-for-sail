"""Validate PPU 16-byte cp.async lowers to .ca / .kp1 (not .cg / .kp2) without requiring a device."""

import os
from pathlib import Path
import subprocess

import pytest

import tilelang.language as T
from tilelang import tvm
from tilelang.contrib.hgcc import compile_ppu
from tilelang.engine.lower import lower

pytestmark = pytest.mark.skipif(
    tvm.get_global_func("target.build.tilelang_ppu_without_compile", allow_missing=True) is None,
    reason="Requires a build with PPU codegen",
)


def _lower_source(program, arch):
    target = tvm.target.Target({"kind": "ppu", "arch": arch})
    with target, tvm.transform.PassContext(opt_level=3):
        return lower(program, target=target, enable_device_compile=False).kernel_source


@pytest.fixture(scope="module")
def sdk_tools():
    sdk = os.environ.get("PPU_SDK")
    if not sdk or not Path(sdk, "bin", "hgcc").is_file():
        pytest.skip("PPU SDK compiler is required; no PPU device is needed")
    tools = (Path(sdk, "bin", "llvm-dis"), Path(sdk, "bin", "llvm-objdump"))
    if not all(tool.is_file() for tool in tools):
        pytest.skip("PPU SDK llvm-dis and llvm-objdump are required to inspect cp.async SASS")
    return tools


def _assemble(source, arch, tmp_path, tools, extra_options=None):
    target = tvm.target.Target({"kind": "ppu", "arch": arch})
    options = ["-keep", "--keep-dir", str(tmp_path), *(extra_options or [])]
    binary = compile_ppu(source, target=target, options=options)
    assert binary
    arch_tag = "ppu001" if arch == "ppu_10" else "ppu0015"
    bitcode = list(tmp_path.glob(f"*ppu-{arch_tag}.bc"))
    objects = list(tmp_path.glob(f"*{arch_tag}.o"))
    assert len(bitcode) == 1, f"Expected 1 bitcode file for {arch_tag}, found {bitcode}"
    assert len(objects) == 1, f"Expected 1 object file for {arch_tag}, found {objects}"
    dis = subprocess.run([str(tools[0]), str(bitcode[0]), "-o", "-"], capture_output=True, text=True, timeout=30)
    assert dis.returncode == 0, dis.stderr
    obj = subprocess.run([str(tools[1]), "-d", str(objects[0])], capture_output=True, text=True, timeout=30)
    assert obj.returncode == 0, obj.stderr
    return dis.stdout, obj.stdout


@pytest.mark.parametrize("arch", ["ppu_10", "ppu_15"])
@pytest.mark.parametrize("conditional", [False, True])
def test_lowered_16b_cp_async_emits_kp1_sass(sdk_tools, tmp_path, arch, conditional):
    if conditional:

        @T.prim_func
        def main(A: T.Tensor((20, 64), "float16"), B: T.Tensor((20, 64), "float16")):
            with T.Kernel(2, threads=32) as bx:
                s = T.alloc_shared((16, 64), "float16")
                T.async_copy(A[bx * 16 : bx * 16 + 16, 0:64], s)
                T.ptx_wait_group(0)
                T.copy(s, B[bx * 16 : bx * 16 + 16, 0:64])

        expected_helper = "tl::cp_async_gs_conditional<16>("
        expected_opcode = "vmem.ld.tsm.zfill.b32x4"
    else:

        @T.prim_func
        def main(A: T.Tensor((16, 64), "float16"), B: T.Tensor((16, 64), "float16")):
            with T.Kernel(1, threads=32):
                s = T.alloc_shared((16, 64), "float16")
                T.async_copy(A, s)
                T.ptx_wait_group(0)
                T.copy(s, B)

        expected_helper = "tl::cp_async_gs<16>("
        expected_opcode = "vmem.ld.tsm.b32x4"

    src = _lower_source(main, arch)
    assert expected_helper in src

    bc, sass = _assemble(src, arch, tmp_path, sdk_tools)
    assert "ppu.cp.async.ca.shared.global" in bc
    assert "ppu.cp.async.cg.shared.global" not in bc

    acp_lines = [line for line in sass.splitlines() if "vmem.ld.tsm." in line]
    assert acp_lines, f"No vmem.ld.tsm instructions found for arch={arch}, conditional={conditional}"
    assert any(f"{expected_opcode}." in line for line in acp_lines), f"Expected {expected_opcode}. in {acp_lines}"
    assert all(".kp1" in line for line in acp_lines), f"Expected .kp1 on all cp.async loads: {acp_lines}"
    assert all(".kp2" not in line for line in acp_lines), f"Unexpected .kp2 on cp.async loads: {acp_lines}"


@pytest.mark.parametrize("arch", ["ppu_10", "ppu_15"])
@pytest.mark.parametrize("enable_l2_prefetch", [0, 1])
def test_cp_async_template_variants_emit_kp1_sass(sdk_tools, tmp_path, arch, enable_l2_prefetch):
    source = """
#include <tl_templates/ppu/copy.h>

extern "C" __global__ void cp_async_variants(
    const uint4 *src16, const uint2 *src8, const uint32_t *src4,
    uint4 *dst16, uint4 *dst16_cond,
    uint2 *dst8, uint2 *dst8_cond,
    uint32_t *dst4, uint32_t *dst4_cond, int cond) {
  __shared__ __align__(16) uint4 s16[32];
  __shared__ __align__(16) uint4 s16_cond[32];
  __shared__ __align__(8) uint2 s8[32];
  __shared__ __align__(8) uint2 s8_cond[32];
  __shared__ __align__(4) uint32_t s4[32];
  __shared__ __align__(4) uint32_t s4_cond[32];
  int tid = threadIdx.x;
  tl::cp_async_gs<16>(&s16[tid], &src16[tid]);
  tl::cp_async_gs_conditional<16>(&s16_cond[tid], &src16[tid], cond != 0);
  tl::cp_async_gs<8>(&s8[tid], &src8[tid]);
  tl::cp_async_gs_conditional<8>(&s8_cond[tid], &src8[tid], cond != 0);
  tl::cp_async_gs<4>(&s4[tid], &src4[tid]);
  tl::cp_async_gs_conditional<4>(&s4_cond[tid], &src4[tid], cond != 0);
  tl::cp_async_commit();
  tl::cp_async_wait<0>();
  dst16[tid] = s16[tid];
  dst16_cond[tid] = s16_cond[tid];
  dst8[tid] = s8[tid];
  dst8_cond[tid] = s8_cond[tid];
  dst4[tid] = s4[tid];
  dst4_cond[tid] = s4_cond[tid];
}
"""
    bc, sass = _assemble(
        source,
        arch,
        tmp_path,
        sdk_tools,
        extra_options=[f"-DTL_ENABLE_L2_PREFETCH={enable_l2_prefetch}"],
    )
    if enable_l2_prefetch:
        assert "ppu.cp.async.ca.shared.global.L2::128B " in bc
        assert "ppu.cp.async.ca.shared.global " not in bc
    else:
        assert "ppu.cp.async.ca.shared.global " in bc
        assert "ppu.cp.async.ca.shared.global.L2::128B" not in bc
    assert "ppu.cp.async.cg.shared.global" not in bc

    acp_lines = [line for line in sass.splitlines() if "vmem.ld.tsm." in line]
    expected_opcodes = (
        "vmem.ld.tsm.b32x4",
        "vmem.ld.tsm.zfill.b32x4",
        "vmem.ld.tsm.b32x2",
        "vmem.ld.tsm.zfill.b32x2",
        "vmem.ld.tsm.b32",
        "vmem.ld.tsm.zfill.b32",
    )
    for opcode in expected_opcodes:
        assert any(f"{opcode}." in line for line in acp_lines), f"Missing {opcode}. in {acp_lines}"
    assert all(".kp1" in line for line in acp_lines), f"Expected .kp1 on all cp.async loads: {acp_lines}"
    assert all(".kp2" not in line for line in acp_lines), f"Unexpected .kp2 on cp.async loads: {acp_lines}"
    if arch == "ppu_15":
        if enable_l2_prefetch:
            assert all(".pref128.kp1" in line for line in acp_lines), f"Expected .pref128.kp1: {acp_lines}"
        else:
            assert all(".pref128" not in line for line in acp_lines), f"Unexpected .pref128: {acp_lines}"
