#include "codegen_ppu.h"
#include "codegen_ppu_utils.h"
#include "config.h"
#include "ppu/op/builtin.h"
#include "support/check.h"
#include "transform/common/attr.h"

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>

namespace tvm {
namespace codegen {

using ppu::CodeGenTileLangPPU;

ffi::Module BuildTileLangPPUWithoutCompile(IRModule mod, Target target) {
  auto ctx = tvm::transform::PassContext::Current();
  if (ctx->config.count(tl::kPpuD2DDispatchPingPong) ||
      ctx->config.count(tl::kPpuOneBatchPerCE) ||
      ctx->config.count(tl::kPpuTbPerCu)) {
    TVM_FFI_THROW(ValueError)
        << "PPU dispatch options require device compilation with "
           "execution_backend='tvm_ffi'";
  }
  bool output_ssa = false;
  CodeGenTileLangPPU cg;
  cg.Init(output_ssa);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  ValidateUniqueDeviceGlobalSymbols(mod);
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ppu_validate")) {
    (*f)(mod, target);
  }

  for (auto kv : mod->functions) {
    ICHECK(kv.second->IsInstance<PrimFuncNode>())
        << "CodeGenTileLangPPU: Can only take PrimFunc";
    auto gvar = Downcast<GlobalVar>(kv.first);
    auto f = Downcast<PrimFunc>(kv.second);
    auto calling_conv = f->GetAttr<Integer>(tvm::attr::kCallingConv);
    ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch);
    cg.AddFunction(gvar, f);
  }

  std::string code = cg.Finish();
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ppu_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }

  return CSourceModuleCreate(code, "ppu", ffi::Array<ffi::String>());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("target.build.tilelang_ppu_without_compile",
                        BuildTileLangPPUWithoutCompile);
}

} // namespace codegen
} // namespace tvm
