/*!
 * \file tl/ppu/op/builtin.h
 * \brief PPU-specific TileLang intrinsic Ops and pass configuration keys.
 */

#ifndef TVM_TL_PPU_OP_BUILTIN_H_
#define TVM_TL_PPU_OP_BUILTIN_H_

#include "cuda/op/builtin.h"

namespace tvm {
namespace tl {

static constexpr const char *kDisableAIULower = "tl.disable_aiu_lower";
static constexpr const char *kDisableLdmatSwzl = "tl.disable_ldmat_swzl";
static constexpr const char *kDisableLdmatSwzlCostModel =
    "tl.disable_ldmat_swzl_cost_model";
// Total switch (default true) for the LayoutInference m16n8 compatibility
// retry; see kPpuForceGemmN8 below.
static constexpr const char *kPpuEnableN8Compat = "tl.ppu_enable_n8_compat";
// Force gemm warp partitions onto the m16n8 atoms even when N is divisible by
// 16; set by the LayoutInference retry, or manually to reproduce the fallback
// path.
static constexpr const char *kPpuForceGemmN8 = "tl.ppu_force_gemm_n8";
static constexpr const char *kPPUCompiler = "tl.ppu_compiler";
static constexpr const char *kPpuD2DDispatchPingPong =
    "tl.ppu.d2d_dispatch_pingpong";
static constexpr const char *kPpuOneBatchPerCE = "tl.ppu.one_batch_per_ce";
static constexpr const char *kPpuTbPerCu = "tl.ppu.tb_per_cu";

TVM_DLL const Op &tix_ldmatrix_b8();
TVM_DLL const Op &tix_ldmatrix_swzl();
TVM_DLL const Op &ppu_to_uniform_b32();
/*!
 * \brief AIU global-to-shared byte copy.
 *
 * ppu_aiu_load(smem_ptr, gmem_ptr, dim_c, dim_w, cube_c, cube_w,
 *              stride_w_bytes, start_c, start_w, swzl_mode,
 *              is_swizzle=1, prefetch_bytes=128)
 *
 * prefetch_bytes is a compile-time integer: 0, 64, 128, or 256.
 * Zero omits the LLC prefetch modifier.
 */
TVM_DLL const Op &ppu_aiu_load();

} // namespace tl
} // namespace tvm

#endif // TVM_TL_PPU_OP_BUILTIN_H_
