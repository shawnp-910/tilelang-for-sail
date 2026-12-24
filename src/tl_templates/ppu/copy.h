#pragma once

#include "common.h"

namespace tl {

TL_DEVICE void cp_async_commit() {
  asm volatile("ppu.cp.async.commit_group;\n" ::);
}

template <int N> TL_DEVICE void cp_async_wait() {
  if constexpr (N == 0) {
    asm volatile("ppu.cp.async.wait_all;\n" ::);
  } else {
    asm volatile("ppu.cp.async.wait_group %0;\n" ::"n"(N));
  }
}

template <int N>
TL_DEVICE void cp_async_gs(void const *const smem_addr,
                           void const *global_ptr) {
  static_assert(N == 16 || N == 8 || N == 4);
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  // Use .ca across all transfer sizes so PPU TIX consistently lowers async
  // copies to kp1 (L2+LLC) instead of kp2 (.cg), which bypasses L2 and
  // saturates LLC bandwidth on async copy pipelines.
  asm volatile(
#if TL_ENABLE_L2_PREFETCH
      "ppu.cp.async.ca.shared.global.L2::128B [%0], [%1], %2;"
#else
      "ppu.cp.async.ca.shared.global [%0], [%1], %2;"
#endif
      ::"r"(addr),
      "l"((void const *)(global_ptr)), "n"(N));
}

template <int N>
TL_DEVICE void cp_async_gs_conditional(void const *const smem_addr,
                                       void const *global_ptr, bool cond) {
  static_assert(N == 16 || N == 8 || N == 4);
  int bytes = cond ? N : 0;
  unsigned int addr = smem_ptr_to_uint(smem_addr);
  asm volatile(
#if TL_ENABLE_L2_PREFETCH
      "ppu.cp.async.ca.shared.global.L2::128B [%0], [%1], %2, %3;"
#else
      "ppu.cp.async.ca.shared.global [%0], [%1], %2, %3;"
#endif
      ::"r"(addr),
      "l"((void const *)(global_ptr)), "n"(N), "r"(bytes));
}

// Global memory load intrinsics with explicit vector widths
// Following CUTLASS style with template specialization

// Primary template declaration
template <typename AccessType, int LoadBytes> struct global_load;

// ldg32: Load 32 bits (4 bytes) from global memory
template <typename AccessType> struct global_load<AccessType, 4> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    unsigned &data = reinterpret_cast<unsigned &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %2, 0;\n"
                 "  ppu.mov.b32 %0, %3;\n"
#if TL_ENABLE_L2_PREFETCH
                 "  @p ppu.ld.global.L2::128B.u32 %0, [%1];\n"
#else
                 "  @p ppu.ld.global.u32 %0, [%1];\n"
#endif
                 "}\n"
                 : "=r"(data)
                 : "l"(ptr), "r"((int)pred_guard), "r"(data));
  }
};

// ldg64: Load 64 bits (8 bytes) from global memory
template <typename AccessType> struct global_load<AccessType, 8> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    uint2 &data = reinterpret_cast<uint2 &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %3, 0;\n"
                 "  ppu.mov.b32 %0, %4;\n"
                 "  ppu.mov.b32 %1, %5;\n"
#if TL_ENABLE_L2_PREFETCH
                 "  @p ppu.ld.global.L2::128B.v2.u32 {%0, %1}, [%2];\n"
#else
                 "  @p ppu.ld.global.v2.u32 {%0, %1}, [%2];\n"
#endif
                 "}\n"
                 : "=r"(data.x), "=r"(data.y)
                 : "l"(ptr), "r"((int)pred_guard), "r"(data.x), "r"(data.y));
  }
};

// ldg128: Load 128 bits (16 bytes) from global memory
template <typename AccessType> struct global_load<AccessType, 16> {
  TL_DEVICE global_load(AccessType &D, void const *ptr, bool pred_guard) {
    uint4 &data = reinterpret_cast<uint4 &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %5, 0;\n"
                 "  ppu.mov.b32 %0, %6;\n"
                 "  ppu.mov.b32 %1, %7;\n"
                 "  ppu.mov.b32 %2, %8;\n"
                 "  ppu.mov.b32 %3, %9;\n"
#if TL_ENABLE_L2_PREFETCH
                 "  @p ppu.ld.global.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
#else
                 "  @p ppu.ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
#endif
                 "}\n"
                 : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w)
                 : "l"(ptr), "r"((int)pred_guard), "r"(data.x), "r"(data.y),
                   "r"(data.z), "r"(data.w));
  }
};

// Convenience wrapper functions for direct use
// load_global_32: Load 32 bits, return uint32_t
TL_DEVICE uint32_t load_global_32(const void *ptr) {
  uint32_t ret{};
  global_load<uint32_t, 4>(ret, ptr, true);
  return ret;
}

// load_global_64: Load 64 bits, return uint64_t
TL_DEVICE uint2 load_global_64(const void *ptr) {
  uint2 ret{};
  global_load<uint2, 8>(ret, ptr, true);
  return ret;
}

// load_global_128: Load 128 bits, return uint4
TL_DEVICE uint4 load_global_128(const void *ptr) {
  uint4 ret{};
  global_load<uint4, 16>(ret, ptr, true);
  return ret;
}

// Predicated (conditional) versions
TL_DEVICE uint32_t load_global_32_conditional(const void *ptr, bool pred) {
  uint32_t ret{};
  global_load<uint32_t, 4>(ret, ptr, pred);
  return ret;
}

TL_DEVICE uint2 load_global_64_conditional(const void *ptr, bool pred) {
  uint2 ret{};
  global_load<uint2, 8>(ret, ptr, pred);
  return ret;
}

TL_DEVICE uint4 load_global_128_conditional(const void *ptr, bool pred) {
  uint4 ret{};
  global_load<uint4, 16>(ret, ptr, pred);
  return ret;
}

// Shared memory load/store intrinsics with explicit vector widths

TL_DEVICE uint32_t load_shared_32(const void *ptr) {
  return *reinterpret_cast<const uint32_t *>(ptr);
}

TL_DEVICE uint2 load_shared_64(const void *ptr) {
  return *reinterpret_cast<const uint2 *>(ptr);
}

TL_DEVICE uint4 load_shared_128(const void *ptr) {
  return *reinterpret_cast<const uint4 *>(ptr);
}

TL_DEVICE void store_shared_32(void *ptr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(ptr) = value;
}

TL_DEVICE void store_shared_64(void *ptr, uint2 value) {
  *reinterpret_cast<uint2 *>(ptr) = value;
}

TL_DEVICE void store_shared_128(void *ptr, uint4 value) {
  *reinterpret_cast<uint4 *>(ptr) = value;
}

// Global memory store intrinsics with explicit vector widths
// Following CUTLASS style with template specialization

// Primary template declaration
template <typename AccessType, int StoreBytes> struct global_store;

// stg32: Store 32 bits (4 bytes) to global memory
template <typename AccessType> struct global_store<AccessType, 4> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    unsigned const &data = reinterpret_cast<unsigned const &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %2, 0;\n"
                 "  @p ppu.st.global.u32 [%0], %1;\n"
                 "}\n"
                 :
                 : "l"(ptr), "r"(data), "r"((int)pred_guard));
  }
};

// stg64: Store 64 bits (8 bytes) to global memory
template <typename AccessType> struct global_store<AccessType, 8> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    uint2 const &data = reinterpret_cast<uint2 const &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %3, 0;\n"
                 "  @p ppu.st.global.v2.u32 [%0], {%1, %2};\n"
                 "}\n"
                 :
                 : "l"(ptr), "r"(data.x), "r"(data.y), "r"((int)pred_guard));
  }
};

// stg128: Store 128 bits (16 bytes) to global memory
template <typename AccessType> struct global_store<AccessType, 16> {
  TL_DEVICE global_store(void *ptr, AccessType const &D, bool pred_guard) {
    uint4 const &data = reinterpret_cast<uint4 const &>(D);
    asm volatile("{\n"
                 "  .reg .pred p;\n"
                 "  ppu.cmpp.ne.b32 p, %5, 0;\n"
                 "  @p ppu.st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 "}\n"
                 :
                 : "l"(ptr), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w),
                   "r"((int)pred_guard));
  }
};

// Convenience wrapper functions for direct use
// store_global_32: Store 32 bits
TL_DEVICE void store_global_32(void *ptr, uint32_t value) {
  global_store<uint32_t, 4>(ptr, value, true);
}

// store_global_64: Store 64 bits
TL_DEVICE void store_global_64(void *ptr, uint2 value) {
  global_store<uint2, 8>(ptr, value, true);
}

// store_global_128: Store 128 bits
TL_DEVICE void store_global_128(void *ptr, uint4 value) {
  global_store<uint4, 16>(ptr, value, true);
}

// Predicated (conditional) versions
TL_DEVICE void store_global_32_conditional(void *ptr, uint32_t value,
                                           bool pred) {
  global_store<uint32_t, 4>(ptr, value, pred);
}

TL_DEVICE void store_global_64_conditional(void *ptr, uint2 value, bool pred) {
  global_store<uint2, 8>(ptr, value, pred);
}

TL_DEVICE void store_global_128_conditional(void *ptr, uint4 value, bool pred) {
  global_store<uint4, 16>(ptr, value, pred);
}

// 256-bit global accessors. The PPU ISA exposes vector loads/stores up to
// 128 bits (v4.u32), so a 256-bit access is performed as two 128-bit halves.
// The generic template returns the pointee type so assignments to vector
// structs (fp8_e4_32_t, ...) type-check without a hand-written operator=
// from ulonglong4 on every such type.

template <typename T> TL_DEVICE T load_global_256(const T *ptr) {
  static_assert(sizeof(T) == 32,
                "tl::load_global_256 requires a 32-byte vector type");
  uint4 lo{};
  uint4 hi{};
  global_load<uint4, 16>(lo, ptr, true);
  global_load<uint4, 16>(hi, reinterpret_cast<const uint8_t *>(ptr) + 16, true);
  ulonglong4 ret;
  ret.x = (static_cast<unsigned long long>(lo.y) << 32) | lo.x;
  ret.y = (static_cast<unsigned long long>(lo.w) << 32) | lo.z;
  ret.z = (static_cast<unsigned long long>(hi.y) << 32) | hi.x;
  ret.w = (static_cast<unsigned long long>(hi.w) << 32) | hi.z;
  return *reinterpret_cast<T *>(&ret);
}

template <typename T>
TL_DEVICE T load_global_256_conditional(const T *ptr, bool pred) {
  static_assert(
      sizeof(T) == 32,
      "tl::load_global_256_conditional requires a 32-byte vector type");
  uint4 lo{};
  uint4 hi{};
  global_load<uint4, 16>(lo, ptr, pred);
  global_load<uint4, 16>(hi, reinterpret_cast<const uint8_t *>(ptr) + 16, pred);
  ulonglong4 ret;
  ret.x = (static_cast<unsigned long long>(lo.y) << 32) | lo.x;
  ret.y = (static_cast<unsigned long long>(lo.w) << 32) | lo.z;
  ret.z = (static_cast<unsigned long long>(hi.y) << 32) | hi.x;
  ret.w = (static_cast<unsigned long long>(hi.w) << 32) | hi.z;
  return *reinterpret_cast<T *>(&ret);
}

template <typename T>
TL_DEVICE void store_global_256(void *ptr, const T &value) {
  static_assert(sizeof(T) == 32,
                "tl::store_global_256 requires a 32-byte vector type");
  const ulonglong4 &v = reinterpret_cast<const ulonglong4 &>(value);
  uint4 lo;
  lo.x = static_cast<unsigned>(v.x);
  lo.y = static_cast<unsigned>(v.x >> 32);
  lo.z = static_cast<unsigned>(v.y);
  lo.w = static_cast<unsigned>(v.y >> 32);
  uint4 hi;
  hi.x = static_cast<unsigned>(v.z);
  hi.y = static_cast<unsigned>(v.z >> 32);
  hi.z = static_cast<unsigned>(v.w);
  hi.w = static_cast<unsigned>(v.w >> 32);
  global_store<uint4, 16>(ptr, lo, true);
  global_store<uint4, 16>(reinterpret_cast<uint8_t *>(ptr) + 16, hi, true);
}

template <typename T>
TL_DEVICE void store_global_256_conditional(void *ptr, const T &value,
                                            bool pred) {
  static_assert(
      sizeof(T) == 32,
      "tl::store_global_256_conditional requires a 32-byte vector type");
  const ulonglong4 &v = reinterpret_cast<const ulonglong4 &>(value);
  uint4 lo;
  lo.x = static_cast<unsigned>(v.x);
  lo.y = static_cast<unsigned>(v.x >> 32);
  lo.z = static_cast<unsigned>(v.y);
  lo.w = static_cast<unsigned>(v.y >> 32);
  uint4 hi;
  hi.x = static_cast<unsigned>(v.z);
  hi.y = static_cast<unsigned>(v.z >> 32);
  hi.z = static_cast<unsigned>(v.w);
  hi.w = static_cast<unsigned>(v.w >> 32);
  global_store<uint4, 16>(ptr, lo, pred);
  global_store<uint4, 16>(reinterpret_cast<uint8_t *>(ptr) + 16, hi, pred);
}

enum class AiuPrefetch : uint32_t {
  kNone = 0,
  kLLC64B = 64,
  kLLC128B = 128,
  kLLC256B = 256,
};

template <bool Swizzled = true>
TL_DEVICE void aiu_load(void const *smem_ptr, void const *global_ptr,
                        uint32_t dim_c, uint32_t dim_w, uint32_t cube_c,
                        uint32_t cube_w, uint64_t stride_w_bytes,
                        int32_t start_c, int32_t start_w, uint32_t swzl_mode,
                        AiuPrefetch prefetch = AiuPrefetch::kLLC128B) {
  uint32_t smem_addr = smem_ptr_to_uint(smem_ptr);
  uint64_t stride_n_bytes = stride_w_bytes * dim_w;
#define TL_AIU_LOAD_ASM(PREFETCH, LAYOUT)                                      \
  asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile" PREFETCH   \
               ".padz." LAYOUT ".b8 [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, "  \
               "{%8, %9}, {%10, %11, %12}, %13;\n"                             \
               :                                                               \
               : "r"(smem_addr), "l"(global_ptr), "r"(dim_c), "r"(dim_w),      \
                 "r"(1), "r"(cube_c), "r"(cube_w), "r"(1),                     \
                 "l"(stride_w_bytes), "l"(stride_n_bytes), "r"(start_c),       \
                 "r"(start_w), "r"(0), "r"(swzl_mode))

  switch (prefetch) {
  case AiuPrefetch::kNone:
    if constexpr (Swizzled) {
      TL_AIU_LOAD_ASM("", "swzl");
    } else {
      TL_AIU_LOAD_ASM("", "linear");
    }
    break;
  case AiuPrefetch::kLLC64B:
    if constexpr (Swizzled) {
      TL_AIU_LOAD_ASM(".LLC::64B", "swzl");
    } else {
      TL_AIU_LOAD_ASM(".LLC::64B", "linear");
    }
    break;
  case AiuPrefetch::kLLC128B:
    if constexpr (Swizzled) {
      TL_AIU_LOAD_ASM(".LLC::128B", "swzl");
    } else {
      TL_AIU_LOAD_ASM(".LLC::128B", "linear");
    }
    break;
  case AiuPrefetch::kLLC256B:
    if constexpr (Swizzled) {
      TL_AIU_LOAD_ASM(".LLC::256B", "swzl");
    } else {
      TL_AIU_LOAD_ASM(".LLC::256B", "linear");
    }
    break;
  default:
    TILELANG_UNREACHABLE("Invalid AIU prefetch mode");
  }
#undef TL_AIU_LOAD_ASM
}

// Global L2 prefetch (vmem.prefetch.b32.kp6). Eviction policies are not
// supported: the toolchain drops the policy suffix and degrades the prefetch
// to the L1 path (kp1), so only the policy-less form is emitted.
template <int EvictPriority, bool IsGlobal>
TL_DEVICE void prefetch_l2(const void *ptr) {
  static_assert(IsGlobal, "tl::prefetch_l2 on PPU only supports global memory");
  static_assert(EvictPriority == -1,
                "tl::prefetch_l2 on PPU does not support eviction policies");
  asm volatile("ppu.prefetch.global.L2 [%0];" : : "l"(ptr) : "memory");
}

// Global L1 prefetch (vmem.prefetch.b32.kp1). The local L1 and uniform-L1 forms
// have no distinct PPU encoding, so only the global form exists.
template <bool IsGlobal> TL_DEVICE void prefetch_l1(const void *ptr) {
  static_assert(IsGlobal, "tl::prefetch_l1 on PPU only supports global memory");
  asm volatile("ppu.prefetch.global.L1 [%0];" : : "l"(ptr) : "memory");
}

} // namespace tl
