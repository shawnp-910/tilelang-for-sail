"""PPU-owned shared-memory layout helpers."""

from tilelang import _ffi_api
from tilelang._typing import BufferLikeType
from tilelang.layout.swizzle import _get_buffer_info


def make_ppu_swizzled_layout(
    buffer: BufferLikeType,
    k_major: bool = True,
    allow_pad: bool = True,
    is_gemm_rs: bool = False,
):
    """Use the CUDA-compatible PPU swizzle, including the GEMM-RS variant."""
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_ppu_swizzled_layout(buf, k_major, allow_pad, is_gemm_rs)


__all__ = ["make_ppu_swizzled_layout"]
