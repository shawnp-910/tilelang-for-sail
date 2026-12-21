/*!
 * \file tl/ppu/op/reduce.cc
 * \brief PPU implementation registration for tl.reduce AllReduce lowering.
 */

#include "backend/common/op/reduce.h"

#include "backend/common/target_utils.h"
#include "ppu/target_utils.h"

#include <tvm/ir/transform.h>

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace ppu {

struct Reduce : backend::ReduceLowerer<Reduce> {
  static PrimExpr ProjectThreadOwnedStep(const PrimExpr &projected, const Var &,
                                         const PrimExpr &lower,
                                         const PrimExpr &extent) {
    // Keep nested div/mod indices provable without introducing subtraction.
    PrimExpr upper = lower * extent;
    return FloorDiv(projected, upper) * upper + FloorMod(projected, lower);
  }

  static bool AllReduceNeedsWorkspace(int reducing_threads, int, Target) {
    return reducing_threads > 32;
  }

  static bool SupportsFp16Bf16NanReduce(Target target) {
    return TargetIsPPU(target);
  }

  static bool IsFAdd2Enabled(const ReduceOpNode &op) {
    auto pass_ctx = tvm::transform::PassContext::Current();
    bool globally_enabled =
        pass_ctx->GetConfig<Bool>(kEnableFP32x2Reduction, Bool(true)).value();
    if (!globally_enabled) {
      return false;
    }

    constexpr const char *kEnableFAdd2 = "enable_fadd2";
    if (auto value = op.annotations.Get(kEnableFAdd2)) {
      if (auto enabled = value.value().as<Bool>()) {
        return enabled.value();
      }
      if (auto enabled = value.value().as<IntImm>()) {
        return enabled.value()->value != 0;
      }
      LOG(FATAL) << "PPU ReduceOp annotation `" << kEnableFAdd2
                 << "` must be a boolean";
    }
    return true;
  }

  static int GetPreferredVectorizedSize(const ReduceOpNode &op, Target target) {
    if (!TargetIsPPU(target)) {
      return 1;
    }
    bool supports_fp32x2 = GetPPUArchInt(target) >= 15;
    int vsize = backend::reduce::GetPreferredVectorizedSize(op.dst->dtype,
                                                            supports_fp32x2);
    if (vsize == 2 && op.dst->dtype.is_float() && op.dst->dtype.bits() == 32 &&
        (op.type->IsSum() || op.type->IsAbsSum()) && !IsFAdd2Enabled(op)) {
      return 1;
    }
    return vsize;
  }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset,
                                        PrimExpr all_threads, int batch,
                                        int workspace_stride, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset;
    if (TargetPPUHasNamedBarrier(target)) {
      ss << ", tl::NamedBarrier<" << all_threads << ">";
    } else {
      ss << ", tl::SyncThreadsBarrier";
    }
    ss << ", " << batch << ", " << workspace_stride << ">::run_batch";
    return ss.str();
  }

  static std::string MakeScalarAllReduce(std::string reducer,
                                         int reducing_threads, int scale,
                                         PrimExpr thread_offset,
                                         PrimExpr all_threads, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset;
    if (TargetPPUHasNamedBarrier(target)) {
      ss << ", tl::NamedBarrier<" << all_threads << ">";
    }
    ss << ">::run";
    return ss.str();
  }
};

} // namespace ppu

namespace {

bool MatchPpuReduceTarget(Target target) { return TargetIsPPU(target); }

bool RegisterPpuReduce() {
  RegisterReduceImpl(ReduceImpl{
      "ppu.Reduce",
      MatchPpuReduceTarget,
      ppu::Reduce::Lower,
  });
  return true;
}

const bool ppu_reduce_registered = RegisterPpuReduce();

} // namespace

} // namespace tl
} // namespace tvm
