/*!
 * \file tl/backend/common/target_utils.h
 * \brief Common entry points for target attribute helpers.
 *
 */

#ifndef TVM_TL_BACKEND_COMMON_TARGET_UTILS_H_
#define TVM_TL_BACKEND_COMMON_TARGET_UTILS_H_

#include <tvm/target/target.h>

#include "ascend/target_utils.h"
#include "cpu/target_utils.h"
#include "cuda/target_utils.h"
#include "metal/target_utils.h"
#include "ppu/target_utils.h"
#include "rocm/target_utils.h"

namespace tvm {
namespace tl {

bool TargetHasAsyncCopy(Target target);
bool TargetHasNamedBarrier(Target target);

// Expected/actual DLPack device type compatibility, including the Torch alias
// where PPU tensors surface as kDLCUDA.
bool DeviceTypeAcceptsActual(int expected_device_type, int actual_device_type);
// Device type as seen by Torch/DLPack on the host side.
int TorchVisibleDeviceType(int device_type);
// Global packed function returning the current device for host-mapped calls.
const char *CurrentDeviceFuncName(int device_type);
// Global packed function resolving a host-mapped buffer pointer, or nullptr
// when the device type does not support host-mapped buffers.
const char *HostMappedPointerFuncName(int device_type);
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_TARGET_UTILS_H_
