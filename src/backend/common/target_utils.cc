/*!
 * \file tl/backend/common/target_utils.cc
 * \brief Common target helper dispatch.
 */

#include "backend/common/target_utils.h"

#include <tvm/ffi/reflection/registry.h>

namespace tvm {
namespace tl {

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
