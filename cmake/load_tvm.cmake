# todo: support prebuilt tvm

set(TVM_BUILD_FROM_SOURCE TRUE)
set(TVM_SOURCE ${CMAKE_SOURCE_DIR}/3rdparty/tvm)

if(DEFINED ENV{TVM_ROOT})
  if(EXISTS $ENV{TVM_ROOT}/cmake/config.cmake)
    set(TVM_SOURCE $ENV{TVM_ROOT})
    message(STATUS "Using TVM_ROOT from environment variable: ${TVM_SOURCE}")
  endif()
endif()

message(STATUS "Using TVM source: ${TVM_SOURCE}")

find_package(Git REQUIRED)
tilelang_get_python_interpreter(_tilelang_patch_python)
execute_process(
  COMMAND "${_tilelang_patch_python}" "${CMAKE_SOURCE_DIR}/cmake/apply_tvm_patches.py"
          --tvm-source "${TVM_SOURCE}"
          --manifest "${CMAKE_SOURCE_DIR}/cmake/patches/tvm/manifest.json"
  RESULT_VARIABLE _tilelang_patch_result
  OUTPUT_VARIABLE _tilelang_patch_output
  ERROR_VARIABLE _tilelang_patch_error
)
if(_tilelang_patch_output)
  message(STATUS "${_tilelang_patch_output}")
endif()
if(NOT _tilelang_patch_result EQUAL 0)
  message(FATAL_ERROR "Failed to prepare TVM sources: ${_tilelang_patch_error}")
endif()

set(TVM_INCLUDES
  ${TVM_SOURCE}/include
  ${TVM_SOURCE}/src
  ${TVM_SOURCE}/3rdparty/dlpack/include
)

if(EXISTS ${TVM_SOURCE}/ffi/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/ffi/include)
elseif(EXISTS ${TVM_SOURCE}/3rdparty/tvm-ffi/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/3rdparty/tvm-ffi/include)
endif()

if(EXISTS ${TVM_SOURCE}/3rdparty/tvm-ffi/3rdparty/dlpack/include)
  list(APPEND TVM_INCLUDES ${TVM_SOURCE}/3rdparty/tvm-ffi/3rdparty/dlpack/include)
endif()
