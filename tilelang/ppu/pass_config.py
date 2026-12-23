from enum import StrEnum


class PassConfigKey(StrEnum):
    """Pass configuration keys owned by the PPU target pipeline."""

    TL_PPU_COMPILER = "tl.ppu_compiler"
    """PPU device compiler for the TVM-FFI and Hgrtc execution backends: "hgcc" or "hgrtc".

    Default: "hgcc". "hgrtc" compiles in-process through the PPU SDK's
    libhgrtc.so instead of spawning hgcc, and needs the SDK's device-side
    standard library headers (targets/x86_64-linux/include/hggc/std).
    """

    TL_PPU_D2D_DISPATCH_PINGPONG = "tl.ppu.d2d_dispatch_pingpong"
    """Alternate CTA dispatch between dies on PPU 1.5 (bool, default False).

    On PPU 1.0 and 1.5, the tvm_ffi backend applies explicit dispatch
    settings once per device function before its first launch. Setting any
    option uses the defaults below for omitted fields. Omit all three to
    preserve the driver's strategy.
    """

    TL_PPU_ONE_BATCH_PER_CE = "tl.ppu.one_batch_per_ce"
    """Dispatch one batch per CE (bool, default True, PPU tvm_ffi only)."""

    TL_PPU_TB_PER_CU = "tl.ppu.tb_per_cu"
    """Thread blocks per CU (int, 1–8, default 1, PPU tvm_ffi only)."""

    TL_DISABLE_AIU_LOWER = "tl.disable_aiu_lower"
    """Disable PPU AIU global->swizzled-shared bulk copy lowering. Default: True"""

    TL_DISABLE_LDMAT_SWZL = "tl.disable_ldmat_swzl"
    """Control PPU1.5 ldmatrix swizzled bulk tensor load lowering.

    ``True`` bypasses the FP8 cost model and disables SWZL. ``False`` or an
    unset option allows the model to keep the existing lowering or to select
    ordinary ldmatrix for an eligible function. When ordinary ldmatrix is
    selected, lowering observes a temporary nested value of ``True``; the
    caller's outer PassContext is not modified.

    Default: False
    """

    TL_DISABLE_LDMAT_SWZL_COST_MODEL = "tl.disable_ldmat_swzl_cost_model"
    """Disable the PPU1.5 FP8 ldmatrix SWZL cost model. Default: False

    By default, TileLang analyzes each eligible function once immediately
    before ``LowerTileOp`` and selects either the existing SWZL path or the
    ordinary ldmatrix path. Other data types and unsupported functions keep
    the existing lowering. Set this option to restore the previous SWZL
    policy. An explicit ``tl.disable_ldmat_swzl=True`` always takes precedence;
    setting it to ``False`` does not disable the model.
    """

    TL_PPU_ENABLE_N8_COMPAT = "tl.ppu_enable_n8_compat"
    """Enable the PPU layout-inference m16n8 compatibility retry. Default: True

    When enabled (default), the PPU LayoutInference pass catches layout
    conflicts (LayoutConflictException or other failures during layout
    collection) and retries once with ``tl.ppu_force_gemm_n8`` flipped to
    True, which forces gemm warp partitions onto the m16n8 fallback atoms
    even when the warp N slice is divisible by 16. The retry may reduce
    performance. Set to False to restore the strict fail-fast behavior.

    The retry decision is persisted per function (``tl.ppu_n8_forced``
    attribute): the Lower stage re-enables the flag only for retried
    functions; a failed retry rethrows the original error.

    Only effective on PPU0015+ targets: PPU0010 has no m16n8 MMA atoms,
    so layout collection there always fails fast with the original error.
    """

    TL_PPU_FORCE_GEMM_N8 = "tl.ppu_force_gemm_n8"
    """Force gemm warp partitions onto the m16n8 fallback atoms. Default: False

    When True, the gemm warp partition uses kNPerWarp = 8 (instead of 16
    whenever N % 16 == 0) and the MMA emitter selects m16n8 atoms even for
    warp N slices divisible by 16. Normally set per function by the PPU
    LayoutInference pass during the ``tl.ppu_enable_n8_compat`` retry; can
    also be set manually to reproduce the fallback code path for
    N % 16 == 0 shapes.

    Only effective on PPU0015+ targets.
    """
