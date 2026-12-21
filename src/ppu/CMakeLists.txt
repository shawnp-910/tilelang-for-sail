# PPU backend: source files, toolchain, and build configuration.
file(GLOB TILE_LANG_PPU_ALWAYS_SRCS
  src/ppu/codegen/intrin_rule_ppu.cc
  src/ppu/op/builtin.cc
  src/ppu/target/target_ppu.cc
  src/ppu/target_utils.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_PPU_ALWAYS_SRCS})

if(NOT USE_PPU)
  return()
endif()

message(STATUS "PPU Backend is enabled")

set(_TILELANG_PPU_SDK_EXPLICIT OFF)
if(NOT USE_PPU STREQUAL "ON" AND NOT USE_PPU STREQUAL "TRUE" AND
   NOT USE_PPU STREQUAL "1")
  set(_TILELANG_PPU_SDK_DEFAULT "${USE_PPU}")
  set(_TILELANG_PPU_SDK_EXPLICIT ON)
elseif(DEFINED ENV{PPU_SDK} AND NOT "$ENV{PPU_SDK}" STREQUAL "")
  set(_TILELANG_PPU_SDK_DEFAULT "$ENV{PPU_SDK}")
  set(_TILELANG_PPU_SDK_EXPLICIT ON)
else()
  set(_TILELANG_PPU_SDK_DEFAULT "/usr/local/PPU_SDK")
endif()
set(PPU_SDK_ROOT "${_TILELANG_PPU_SDK_DEFAULT}" CACHE PATH
    "PPU SDK root directory")
unset(_TILELANG_PPU_SDK_DEFAULT)

# Source generation and lowering do not require the vendor SDK.
file(GLOB TILE_LANG_PPU_ACTIVE_SRCS
  src/ppu/codegen/*.cc
  src/ppu/layout/*.cc
  src/ppu/op/*.cc
  src/ppu/transform/*.cc
)
list(REMOVE_ITEM TILE_LANG_PPU_ACTIVE_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ppu/codegen/intrin_rule_ppu.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ppu/codegen/rt_mod_ppu.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ppu/op/builtin.cc"
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_PPU_ACTIVE_SRCS})

# A build tree can be reconfigured against a different SDK or without one.
unset(_TILELANG_PPU_DRIVER_INCLUDE_DIR CACHE)
unset(_TILELANG_PPU_HGGC_LIBRARY CACHE)
unset(_TILELANG_PPU_HGGCRT1_LIBRARY CACHE)
find_path(_TILELANG_PPU_DRIVER_INCLUDE_DIR hggc.h
  HINTS "${PPU_SDK_ROOT}/include"
        "${PPU_SDK_ROOT}/targets/x86_64-linux/include"
  NO_DEFAULT_PATH)
find_library(_TILELANG_PPU_HGGC_LIBRARY hggc
  HINTS "${PPU_SDK_ROOT}/targets/x86_64-linux/lib"
        "${PPU_SDK_ROOT}/lib"
  NO_DEFAULT_PATH)
find_library(_TILELANG_PPU_HGGCRT1_LIBRARY hggcrt1
  HINTS "${PPU_SDK_ROOT}/targets/x86_64-linux/lib"
        "${PPU_SDK_ROOT}/lib"
  NO_DEFAULT_PATH)

if(_TILELANG_PPU_DRIVER_INCLUDE_DIR AND
   _TILELANG_PPU_HGGC_LIBRARY AND _TILELANG_PPU_HGGCRT1_LIBRARY)
  message(STATUS "PPU SDK runtime: ${_TILELANG_PPU_HGGC_LIBRARY}")
  list(APPEND TILE_LANG_INCLUDES
    "${PPU_SDK_ROOT}/include"
    "${PPU_SDK_ROOT}/targets/x86_64-linux/include"
    "${_TILELANG_PPU_DRIVER_INCLUDE_DIR}"
  )
  file(GLOB TILE_LANG_PPU_RUNTIME_SRCS src/ppu/runtime/*.cc)
  list(APPEND TILE_LANG_SRCS
    ${TILE_LANG_PPU_RUNTIME_SRCS}
    src/ppu/codegen/rt_mod_ppu.cc
  )
  list(APPEND TILELANG_ACTIVE_BACKEND_STUB_LINK
    ${_TILELANG_PPU_HGGC_LIBRARY}
    ${_TILELANG_PPU_HGGCRT1_LIBRARY}
  )
elseif(_TILELANG_PPU_SDK_EXPLICIT)
  message(FATAL_ERROR
    "PPU SDK runtime was not found under ${PPU_SDK_ROOT}. "
    "Expected hggc.h, libhggc.so, and libhggcrt1.so.")
else()
  message(STATUS "PPU SDK runtime not found; building source-only PPU backend")
endif()
