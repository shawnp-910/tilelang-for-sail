#include <cstdio>
#include <dlfcn.h>
#include <hggc.h>

// Trace driver calls in the test subprocess without replacing the dispatcher.
extern "C" HGresult HGGCAPI hgFuncSetAttribute(HGfunction func,
                                               HGfunction_attribute attr,
                                               int value) {
  static auto set_attribute = reinterpret_cast<decltype(&hgFuncSetAttribute)>(
      dlsym(RTLD_NEXT, "hgFuncSetAttribute"));
  if (!set_attribute) {
    return HGGC_ERROR_NOT_SUPPORTED;
  }
  if (attr == HG_FUNC_ATTRIBUTE_DISPATCH_STRATEGY) {
    std::fprintf(stderr, "PPU_DISPATCH 0x%08x\n", static_cast<unsigned>(value));
  }
  return set_attribute(func, attr, value);
}
