"""FFI APIs for PPU-specific TileLang transforms and helpers."""

import tvm_ffi

tvm_ffi.init_ffi_api("tl.ppu.transform", __name__)
tvm_ffi.init_ffi_api("tl.ppu", __name__)
