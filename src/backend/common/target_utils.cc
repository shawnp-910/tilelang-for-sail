/*!
 * \file tl/backend/common/target_utils.cc
 * \brief Common target helper dispatch.
 */

#include "backend/common/target_utils.h"

#include <tvm/ffi/reflection/registry.h>

#include "dlpack/dlpack.h"

namespace tvm {
namespace tl {

bool DeviceTypeAcceptsActual(int expected_device_type, int actual_device_type) {
  return expected_device_type == actual_device_type ||
         (expected_device_type == kDLPPU && actual_device_type == kDLCUDA);
}

int TorchVisibleDeviceType(int device_type) {
  return device_type == kDLPPU ? static_cast<int>(kDLCUDA) : device_type;
}

const char *CurrentDeviceFuncName(int device_type) {
  if (device_type == kDLExtDev) {
    return "tl.ascend.current_device";
  }
  if (device_type == kDLPPU) {
    return "tl.ppu.current_device";
  }
  return "tl.cuda.current_device";
}

const char *HostMappedPointerFuncName(int device_type) {
  if (device_type == kDLExtDev) {
    return "tl.ascend.get_host_mapped_pointer";
  }
  if (device_type == kDLPPU) {
    return "tl.ppu.get_host_mapped_pointer";
  }
  if (device_type == kDLCUDA) {
    return "tl.cuda.get_host_mapped_pointer";
  }
  return nullptr;
}

bool TargetHasAsyncCopy(Target target) {
  if (TargetIsCuda(target)) {
    return TargetCudaHasAsyncCopy(target);
  }
  if (TargetIsRocm(target)) {
    return TargetRocmHasAsyncCopy(target);
  }
  if (TargetIsPPU(target)) {
    return TargetPPUHasAsyncCopy(target);
  }
  return false;
}

bool TargetHasNamedBarrier(Target target) {
  if (TargetIsCuda(target)) {
    return TargetSupportsNamedBarrier(target);
  }
  if (TargetIsPPU(target)) {
    return TargetPPUHasNamedBarrier(target);
  }
  return false;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.TargetHasAsyncCopy", [](Target target) {
    return TargetHasAsyncCopy(target);
  });
}

} // namespace tl
} // namespace tvm
