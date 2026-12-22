/*!
 * \file tl/ppu/op/builtin.cc
 * \brief Registration of PPU-specific TileLang intrinsic Ops.
 */

#include "builtin.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/op_attr_types.h>

#include "layout/layout.h"
#include "op/builtin_registry.h"

namespace tvm {
namespace tl {

using namespace tirx;

TVM_REGISTER_PASS_CONFIG_OPTION(kDisableAIULower, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kDisableLdmatSwzl, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kDisableLdmatSwzlCostModel, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kPpuEnableN8Compat, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kPpuForceGemmN8, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kPPUCompiler, ffi::String);
// PrimExpr preserves the distinction between bool and int. TVM's Bool and
// Integer conversions coerce one to the other before dispatch validation.
TVM_REGISTER_PASS_CONFIG_OPTION(kPpuD2DDispatchPingPong, PrimExpr);
TVM_REGISTER_PASS_CONFIG_OPTION(kPpuOneBatchPerCE, PrimExpr);
TVM_REGISTER_PASS_CONFIG_OPTION(kPpuTbPerCu, PrimExpr);

// tl.clamp_symmetric (registered by the CUDA op set, whose builtin.h this
// file's header includes) intentionally keeps no ppu.FLowerIntrinsic
// registration: like the CUDA backend, the op survives lowering and is
// emitted by the PPU codegen's NaN-propagating tl::clamp_symmetric /
// tl::clamp_symmetric2 branch.

TIR_DEFINE_TL_BUILTIN(ppu_aiu_load)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(tix_ldmatrix_b8)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(tix_ldmatrix_swzl)
    .set_num_inputs(6)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_DEFINE_TL_BUILTIN(ppu_to_uniform_b32)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kPure));

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.ppu.detect_swizzle_mode", DetectSwizzleMode);
}

} // namespace tl
} // namespace tvm

#undef TIR_DEFINE_TL_BUILTIN
