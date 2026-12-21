#ifndef TVM_TL_PPU_CODEGEN_CODEGEN_PPU_UTILS_H_
#define TVM_TL_PPU_CODEGEN_CODEGEN_PPU_UTILS_H_

#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/cast.h>
#include <tvm/ir/module.h>
#include <tvm/tirx/function.h>

#include <string>
#include <unordered_map>

namespace tvm {
namespace codegen {

inline std::string GetDeviceGlobalSymbol(const GlobalVar &gvar,
                                         const tirx::PrimFunc &f) {
  if (auto global_symbol = f->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
    return static_cast<std::string>(global_symbol.value());
  }
  return gvar->name_hint;
}

inline void ValidateUniqueDeviceGlobalSymbols(const IRModule &mod) {
  std::unordered_map<std::string, std::string> symbol_to_gvar;
  for (auto kv : mod->functions) {
    ICHECK(kv.second->IsInstance<tirx::PrimFuncNode>())
        << "Can only lower IR Module with PrimFuncs";
    auto gvar = Downcast<GlobalVar>(kv.first);
    auto f = Downcast<tirx::PrimFunc>(kv.second);
    std::string global_symbol = GetDeviceGlobalSymbol(gvar, f);
    auto [it, inserted] =
        symbol_to_gvar.emplace(global_symbol, gvar->name_hint);
    ICHECK(inserted) << "Duplicate PPU kernel global_symbol `" << global_symbol
                     << "` found on PrimFuncs `" << it->second << "` and `"
                     << gvar->name_hint << "`.";
  }
}

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_PPU_CODEGEN_CODEGEN_PPU_UTILS_H_
