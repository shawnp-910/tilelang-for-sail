#pragma once

#ifndef __HGGCCC_RTC__
#include <cstdio>
#include <cstdlib>
#include <hggc_runtime.h>
#include <type_traits>
#else
// hgrtc has no host standard library; the std:: names used by the templates
// come from the SDK's device-side one instead.
#include "rtc_std.h"
#endif

#if !defined(__GNUC__) && !defined(__clang__)
#define __asm__ asm
#define __volatile__ volatile
#endif

#include <cute/arch/util.hpp>
#include <cutlass/numeric_types.h>
#include <hggc_math_constants.h>

#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>

using cutlass::bfloat16_t;
using cutlass::half_t;

using cute::cast_smem_ptr_to_uint;

using int4_t = int4;

using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

#define TL_DEVICE __forceinline__ __device__
#define TL_DEVICE_NOINLINE __noinline__ __device__
#define TL_PATCH

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    hggcError_t __err = (stmt);                                                \
    if (__err != hggcSuccess) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: %s - %s", __FILE__,          \
               __LINE__, hggcGetErrorName(__err), hggcGetErrorString(__err));  \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    hggcError_t __err = hggcGetLastError();                                    \
    if (__err != hggcSuccess) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, kernel_name ": %s - %s",             \
               hggcGetErrorName(__err), hggcGetErrorString(__err));            \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#if defined(__HGGC_ARCH__)
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    printf("%s, %s:%d\n", msg, __FILE__, __LINE__);                            \
    __trap();                                                                  \
  } while (0)
#elif defined(__HGGCCC_RTC__)
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    __builtin_trap();                                                          \
  } while (0)
#else
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    fprintf(stderr, "%s, %s:%d\n", msg, __FILE__, __LINE__);                   \
    abort();                                                                   \
  } while (0)
#endif

TL_PATCH TL_DEVICE half_t __habs(const half_t x) {
  return half_t(__habs(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __habs(const bfloat16_t x) {
  return bfloat16_t(__habs(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hrsqrt(const half_t x) {
  return half_t(hrsqrt(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hrsqrt(const bfloat16_t x) {
  return bfloat16_t(hrsqrt(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hsqrt(const half_t x) {
  return half_t(hsqrt(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hsqrt(const bfloat16_t x) {
  return bfloat16_t(hsqrt(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hrcp(const half_t x) {
  return half_t(hrcp(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hrcp(const bfloat16_t x) {
  return bfloat16_t(hrcp(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hadd_rn(const half_t x, const half_t y) {
  return half_t(__hadd_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hadd_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hadd_rn(x.to_ppu_bfloat16(), y.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hsub_rn(const half_t x, const half_t y) {
  return half_t(__hsub_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hsub_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hsub_rn(x.to_ppu_bfloat16(), y.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hmul_rn(const half_t x, const half_t y) {
  return half_t(__hmul_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hmul_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hmul_rn(x.to_ppu_bfloat16(), y.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hdiv(const half_t x, const half_t y) {
  return half_t(__hdiv(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hdiv(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(__hdiv(x.to_ppu_bfloat16(), y.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hfma(const half_t x, const half_t y,
                                 const half_t z) {
  return half_t(__hfma(x.to_half(), y.to_half(), z.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hfma(const bfloat16_t x, const bfloat16_t y,
                                     const bfloat16_t z) {
  return bfloat16_t(
      __hfma(x.to_ppu_bfloat16(), y.to_ppu_bfloat16(), z.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t htan(const half_t x) {
  return half_t(tanf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t htan(const bfloat16_t x) {
  return bfloat16_t(tanf(float(x)));
}

TL_PATCH TL_DEVICE half_t hsinh(const half_t x) {
  return half_t(sinhf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t hsinh(const bfloat16_t x) {
  return bfloat16_t(sinhf(float(x)));
}

TL_PATCH TL_DEVICE half_t hcosh(const half_t x) {
  return half_t(coshf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t hcosh(const bfloat16_t x) {
  return bfloat16_t(coshf(float(x)));
}

TL_PATCH TL_DEVICE half_t htanh(const half_t x) {
  return half_t(tanhf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t htanh(const bfloat16_t x) {
  return bfloat16_t(tanhf(float(x)));
}

TL_PATCH TL_DEVICE half_t hatan(const half_t x) {
  return half_t(atanf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t hatan(const bfloat16_t x) {
  return bfloat16_t(atanf(float(x)));
}

TL_PATCH TL_DEVICE half_t herf(const half_t x) {
  return half_t(erff(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t herf(const bfloat16_t x) {
  return bfloat16_t(erff(float(x)));
}

TL_PATCH TL_DEVICE half_t hnearbyint(const half_t x) {
  return half_t(nearbyintf(float(x)));
}

TL_PATCH TL_DEVICE bfloat16_t hnearbyint(const bfloat16_t x) {
  return bfloat16_t(nearbyintf(float(x)));
}

TL_PATCH TL_DEVICE half_t hpow(const half_t x, const half_t y) {
  return half_t(powf(float(x), float(y)));
}

TL_PATCH TL_DEVICE bfloat16_t hpow(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(powf(float(x), float(y)));
}

TL_PATCH TL_DEVICE half_t hfmod(const half_t x, const half_t y) {
  return half_t(fmodf(float(x), float(y)));
}

TL_PATCH TL_DEVICE bfloat16_t hfmod(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(fmodf(float(x), float(y)));
}

// Math family from upstream #3172: PPU has no native 16-bit entries for
// these, so evaluate in float32 and cast back (the established PPU style).
#define TL_DEFINE_UNARY_16BIT_MATH(name)                                       \
  TL_PATCH TL_DEVICE half_t h##name(const half_t x) {                          \
    return half_t(name##f(float(x)));                                          \
  }                                                                            \
  TL_PATCH TL_DEVICE bfloat16_t h##name(const bfloat16_t x) {                  \
    return bfloat16_t(name##f(float(x)));                                      \
  }

TL_DEFINE_UNARY_16BIT_MATH(asin)
TL_DEFINE_UNARY_16BIT_MATH(acos)
TL_DEFINE_UNARY_16BIT_MATH(asinh)
TL_DEFINE_UNARY_16BIT_MATH(acosh)
TL_DEFINE_UNARY_16BIT_MATH(atanh)
TL_DEFINE_UNARY_16BIT_MATH(log1p)

#undef TL_DEFINE_UNARY_16BIT_MATH

TL_PATCH TL_DEVICE half_t hatan2(const half_t x, const half_t y) {
  return half_t(atan2f(float(x), float(y)));
}

TL_PATCH TL_DEVICE bfloat16_t hatan2(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(atan2f(float(x), float(y)));
}

TL_PATCH TL_DEVICE half_t hhypot(const half_t x, const half_t y) {
  return half_t(hypotf(float(x), float(y)));
}

TL_PATCH TL_DEVICE bfloat16_t hhypot(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(hypotf(float(x), float(y)));
}

// A wider RHS stays in float32 rather than being rounded to the result dtype
// first (mirrors the CUDA overloads from upstream #3172).
template <typename T>
TL_PATCH TL_DEVICE half_t hatan2(const half_t x, const T y) {
  return half_t(atan2f(float(x), float(y)));
}

template <typename T>
TL_PATCH TL_DEVICE bfloat16_t hatan2(const bfloat16_t x, const T y) {
  return bfloat16_t(atan2f(float(x), float(y)));
}

template <typename T>
TL_PATCH TL_DEVICE half_t hhypot(const half_t x, const T y) {
  return half_t(hypotf(float(x), float(y)));
}

template <typename T>
TL_PATCH TL_DEVICE bfloat16_t hhypot(const bfloat16_t x, const T y) {
  return bfloat16_t(hypotf(float(x), float(y)));
}

// copysign: magnitude bits of x, sign bit of y. The 16-bit/16-bit forms use
// the raw encoding so a NaN y keeps its payload's sign untouched.
TL_PATCH TL_DEVICE half_t hcopysign(const half_t x, const half_t y) {
  return half_t::bitcast((x.raw() & 0x7FFFu) | (y.raw() & 0x8000u));
}

TL_PATCH TL_DEVICE bfloat16_t hcopysign(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t::bitcast((x.raw() & 0x7FFFu) | (y.raw() & 0x8000u));
}

template <typename T>
TL_PATCH TL_DEVICE half_t hcopysign(const half_t x, const T y) {
  // Inspect the sign before any conversion can canonicalize a NaN.
  return half_t::bitcast((x.raw() & 0x7FFFu) | (signbit(y) ? 0x8000u : 0u));
}

template <typename T>
TL_PATCH TL_DEVICE bfloat16_t hcopysign(const bfloat16_t x, const T y) {
  return bfloat16_t::bitcast((x.raw() & 0x7FFFu) | (signbit(y) ? 0x8000u : 0u));
}

// ldexp's second operand is an exponent, not a value of the same type.
TL_PATCH TL_DEVICE half_t hldexp(const half_t x, const int n) {
  return half_t(ldexpf(float(x), n));
}

TL_PATCH TL_DEVICE bfloat16_t hldexp(const bfloat16_t x, const int n) {
  return bfloat16_t(ldexpf(float(x), n));
}

// Step the 16-bit encoding directly: a float32 step is below one 16-bit ulp
// and rounds back. Compare as integers too, so subnormal handling does not
// depend on the device's flushing behavior. `inf` is the dtype's +inf
// encoding.
TL_DEVICE uint16_t nextafter_bits16(const uint16_t ux, const uint16_t uy,
                                    const uint16_t inf) {
  const uint16_t mx = ux & 0x7FFF, my = uy & 0x7FFF;
  if (mx > inf || my > inf)
    return 0x7FFF;
  if (ux == uy || (mx | my) == 0)
    return uy;
  if (mx == 0)
    return (uy & 0x8000) | 0x0001;
  const int kx = (ux & 0x8000) ? -int(mx) : int(mx);
  const int ky = (uy & 0x8000) ? -int(my) : int(my);
  const bool away = (kx < ky) == !(ux & 0x8000);
  return ux + (away ? 1 : -1);
}

TL_PATCH TL_DEVICE half_t hnextafter(const half_t x, const half_t y) {
  return half_t::bitcast(nextafter_bits16(x.raw(), y.raw(), 0x7C00));
}

TL_PATCH TL_DEVICE bfloat16_t hnextafter(const bfloat16_t x,
                                         const bfloat16_t y) {
  return bfloat16_t::bitcast(nextafter_bits16(x.raw(), y.raw(), 0x7F80));
}

// Directed rounding brackets a wider target without losing its direction
// when round-to-nearest would produce x. Treat both zero encodings as equal
// here.
TL_DEVICE uint16_t nextafter_bits16(const uint16_t ux, const uint16_t lower,
                                    const uint16_t upper, const uint16_t inf) {
  const bool at_lower = ux == lower || ((ux | lower) & 0x7FFF) == 0;
  return nextafter_bits16(ux, at_lower ? upper : lower, inf);
}

// The brackets come from the nearest 16-bit value of the wider target and
// its directed neighbors, computed on the 16-bit encoding itself (PPU has no
// __float2half_rd/__float2half_ru directed-conversion intrinsics).
TL_PATCH TL_DEVICE half_t hnextafter(const half_t x, const float y) {
  const half_t rn = half_t(y);
  const float frn = float(rn);
  uint16_t lower, upper;
  if (frn == y) {
    lower = upper = rn.raw();
  } else if (frn < y) {
    lower = rn.raw();
    upper = nextafter_bits16(rn.raw(), 0x7C00, 0x7C00);
  } else {
    upper = rn.raw();
    lower = nextafter_bits16(rn.raw(), 0xFC00, 0x7C00);
  }
  return half_t::bitcast(nextafter_bits16(x.raw(), lower, upper, 0x7C00));
}

TL_PATCH TL_DEVICE bfloat16_t hnextafter(const bfloat16_t x, const float y) {
  const bfloat16_t rn = bfloat16_t(y);
  const float frn = float(rn);
  uint16_t lower, upper;
  if (frn == y) {
    lower = upper = rn.raw();
  } else if (frn < y) {
    lower = rn.raw();
    upper = nextafter_bits16(rn.raw(), 0x7F80, 0x7F80);
  } else {
    upper = rn.raw();
    lower = nextafter_bits16(rn.raw(), 0xFF80, 0x7F80);
  }
  return bfloat16_t::bitcast(nextafter_bits16(x.raw(), lower, upper, 0x7F80));
}

TL_PATCH TL_DEVICE half_t hnextafter(const half_t x, const double y) {
  const half_t rn = half_t(y);
  const float frn = float(rn);
  uint16_t lower, upper;
  if (frn == y) {
    lower = upper = rn.raw();
  } else if (frn < y) {
    lower = rn.raw();
    upper = nextafter_bits16(rn.raw(), 0x7C00, 0x7C00);
  } else {
    upper = rn.raw();
    lower = nextafter_bits16(rn.raw(), 0xFC00, 0x7C00);
  }
  return half_t::bitcast(nextafter_bits16(x.raw(), lower, upper, 0x7C00));
}

TL_PATCH TL_DEVICE bfloat16_t hnextafter(const bfloat16_t x, const double y) {
  const bfloat16_t rn = bfloat16_t(y);
  const float frn = float(rn);
  uint16_t lower, upper;
  if (frn == y) {
    lower = upper = rn.raw();
  } else if (frn < y) {
    lower = rn.raw();
    upper = nextafter_bits16(rn.raw(), 0x7F80, 0x7F80);
  } else {
    upper = rn.raw();
    lower = nextafter_bits16(rn.raw(), 0xFF80, 0x7F80);
  }
  return bfloat16_t::bitcast(nextafter_bits16(x.raw(), lower, upper, 0x7F80));
}

TL_PATCH TL_DEVICE half_t hexp(const half_t x) {
  return half_t(hexp(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hexp(const bfloat16_t x) {
  return bfloat16_t(hexp(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hexp2(const half_t x) {
  return half_t(hexp2(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hexp2(const bfloat16_t x) {
  return bfloat16_t(hexp2(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hexp10(const half_t x) {
  return half_t(hexp10(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hexp10(const bfloat16_t x) {
  return bfloat16_t(hexp10(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hlog(const half_t x) {
  return half_t(hlog(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hlog(const bfloat16_t x) {
  return bfloat16_t(hlog(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hlog2(const half_t x) {
  return half_t(hlog2(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hlog2(const bfloat16_t x) {
  return bfloat16_t(hlog2(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hlog10(const half_t x) {
  return half_t(hlog10(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hlog10(const bfloat16_t x) {
  return bfloat16_t(hlog10(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hsin(const half_t x) {
  return half_t(hsin(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hsin(const bfloat16_t x) {
  return bfloat16_t(hsin(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hcos(const half_t x) {
  return half_t(hcos(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hcos(const bfloat16_t x) {
  return bfloat16_t(hcos(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hfloor(const half_t x) {
  return half_t(hfloor(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hfloor(const bfloat16_t x) {
  return bfloat16_t(hfloor(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hceil(const half_t x) {
  return half_t(hceil(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hceil(const bfloat16_t x) {
  return bfloat16_t(hceil(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hrint(const half_t x) {
  return half_t(hrint(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hrint(const bfloat16_t x) {
  return bfloat16_t(hrint(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t htrunc(const half_t x) {
  return half_t(htrunc(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t htrunc(const bfloat16_t x) {
  return bfloat16_t(htrunc(x.to_ppu_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __ldg(const half_t *ptr) {
  return half_t(__ldg(reinterpret_cast<const __half *>(ptr)));
}

TL_PATCH TL_DEVICE bfloat16_t __ldg(const bfloat16_t *ptr) {
  return bfloat16_t(__ldg(reinterpret_cast<const __ppu_bfloat16 *>(ptr)));
}

// Pack two half values.
TL_DEVICE unsigned __pack_half2(const half x, const half y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

// Pack two half_t values.
TL_DEVICE unsigned __pack_half2(const half_t x, const half_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

// Pack two bfloat16_t values.
TL_DEVICE unsigned __pack_half2(const bfloat16_t x, const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

// Pack two bfloat16_t values.
TL_DEVICE unsigned __pack_ppu_bfloat162(const bfloat16_t x,
                                        const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

namespace tl {

template <typename V, typename U> TL_DEVICE V broadcast(const U unit) {
  static_assert(sizeof(V) % sizeof(U) == 0,
                "tl::broadcast requires the vector size to be a multiple of "
                "the unit size");
  V result;
  U *parts = reinterpret_cast<U *>(&result);
#pragma unroll
  for (int i = 0; i < static_cast<int>(sizeof(V) / sizeof(U)); ++i) {
    parts[i] = unit;
  }
  return result;
}

template <typename V, typename E, typename... Ts>
TL_DEVICE V make_vec(const E first, const Ts... rest) {
  constexpr int kN = 1 + static_cast<int>(sizeof...(rest));
  static_assert(sizeof(V) == kN * sizeof(E),
                "tl::make_vec element count does not match the vector size");
  const E vals[] = {first, static_cast<E>(rest)...};
  V result;
  E *parts = reinterpret_cast<E *>(&result);
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    parts[i] = vals[i];
  }
  return result;
}

} // namespace tl

// Pack four char values.
TL_DEVICE int make_int(signed char x0, signed char x1, signed char x2,
                       signed char x3) {
  const unsigned int b0 = static_cast<unsigned char>(x0);
  const unsigned int b1 = static_cast<unsigned char>(x1);
  const unsigned int b2 = static_cast<unsigned char>(x2);
  const unsigned int b3 = static_cast<unsigned char>(x3);
  return static_cast<int>((b3 << 24) | (b2 << 16) | (b1 << 8) | b0);
}

// Pack eight char values.
TL_DEVICE int2 make_int2(signed char x0, signed char x1, signed char x2,
                         signed char x3, signed char y0, signed char y1,
                         signed char y2, signed char y3) {
  int2 result;
  result.x = make_int(x0, x1, x2, x3);
  result.y = make_int(y0, y1, y2, y3);
  return result;
}

// Pack sixteen char values.
TL_DEVICE int4_t make_int4(signed char x0, signed char x1, signed char x2,
                           signed char x3, signed char y0, signed char y1,
                           signed char y2, signed char y3, signed char z0,
                           signed char z1, signed char z2, signed char z3,
                           signed char w0, signed char w1, signed char w2,
                           signed char w3) {
  int4_t result;
  result.x = make_int(x0, x1, x2, x3);
  result.y = make_int(y0, y1, y2, y3);
  result.z = make_int(z0, z1, z2, z3);
  result.w = make_int(w0, w1, w2, w3);
  return result;
}

TL_DEVICE int4_t make_int4(short x0, short x1, short y0, short y1, short z0,
                           short z1, short w0, short w1) {
  int4_t result;
  *((short2 *)&result.x) = make_short2(x0, x1);
  *((short2 *)&result.y) = make_short2(y0, y1);
  *((short2 *)&result.z) = make_short2(z0, z1);
  *((short2 *)&result.w) = make_short2(w0, w1);
  return result;
}

// Pack four char values.
TL_DEVICE unsigned int make_uint(unsigned char x0, unsigned char x1,
                                 unsigned char x2, unsigned char x3) {
  return (x3 << 24) | (x2 << 16) | (x1 << 8) | x0;
}

// Pack eight char values.
TL_DEVICE uint2 make_uint2(unsigned char x0, unsigned char x1, unsigned char x2,
                           unsigned char x3, unsigned char y0, unsigned char y1,
                           unsigned char y2, unsigned char y3) {
  uint2 result;
  result.x = make_uint(x0, x1, x2, x3);
  result.y = make_uint(y0, y1, y2, y3);
  return result;
}

// Pack sixteen char values.
TL_DEVICE uint4 make_uint4(unsigned char x0, unsigned char x1, unsigned char x2,
                           unsigned char x3, unsigned char y0, unsigned char y1,
                           unsigned char y2, unsigned char y3, unsigned char z0,
                           unsigned char z1, unsigned char z2, unsigned char z3,
                           unsigned char w0, unsigned char w1, unsigned char w2,
                           unsigned char w3) {
  uint4 result;
  result.x = make_uint(x0, x1, x2, x3);
  result.y = make_uint(y0, y1, y2, y3);
  result.z = make_uint(z0, z1, z2, z3);
  result.w = make_uint(w0, w1, w2, w3);
  return result;
}

TL_DEVICE uint4 make_uint4(unsigned short x0, unsigned short x1,
                           unsigned short y0, unsigned short y1,
                           unsigned short z0, unsigned short z1,
                           unsigned short w0, unsigned short w1) {
  uint4 result;
  *((ushort2 *)&result.x) = make_ushort2(x0, x1);
  *((ushort2 *)&result.y) = make_ushort2(y0, y1);
  *((ushort2 *)&result.z) = make_ushort2(z0, z1);
  *((ushort2 *)&result.w) = make_ushort2(w0, w1);
  return result;
}

// ============================================================================
// Packed INT4 Buffer Access Helpers
// ============================================================================
// TileLang lowers scalar int4/uint4 storage through byte-packed buffers, where
// each byte carries 2 logical 4-bit elements.

TL_DEVICE int8_t tl_pack_int4x2(int low, int high) {
  unsigned int packed = (static_cast<unsigned int>(low) & 0xF) |
                        ((static_cast<unsigned int>(high) & 0xF) << 4);
  return static_cast<int8_t>(packed);
}

TL_DEVICE uint8_t tl_pack_uint4x2(unsigned int low, unsigned int high) {
  return static_cast<uint8_t>((low & 0xF) | ((high & 0xF) << 4));
}

TL_DEVICE int16_t tl_pack_int4x4(int v0, int v1, int v2, int v3) {
  unsigned int packed = (static_cast<unsigned int>(v0) & 0xF) |
                        ((static_cast<unsigned int>(v1) & 0xF) << 4) |
                        ((static_cast<unsigned int>(v2) & 0xF) << 8) |
                        ((static_cast<unsigned int>(v3) & 0xF) << 12);
  return static_cast<int16_t>(packed);
}

TL_DEVICE uint16_t tl_pack_uint4x4(unsigned int v0, unsigned int v1,
                                   unsigned int v2, unsigned int v3) {
  return static_cast<uint16_t>((v0 & 0xF) | ((v1 & 0xF) << 4) |
                               ((v2 & 0xF) << 8) | ((v3 & 0xF) << 12));
}

TL_DEVICE int tl_int4_packed_load(const signed char *packed, int idx) {
  unsigned char byte = static_cast<unsigned char>(packed[idx >> 1]);
  unsigned int shift = (idx & 1) * 4;
  int value = static_cast<int>((byte >> shift) & 0xF);
  return (value ^ 8) - 8;
}

TL_DEVICE unsigned int tl_uint4_packed_load(const unsigned char *packed,
                                            int idx) {
  unsigned char byte = packed[idx >> 1];
  unsigned int shift = (idx & 1) * 4;
  return (byte >> shift) & 0xF;
}

TL_DEVICE void tl_int4_packed_store(signed char *packed, int idx, int val) {
  unsigned int shift = (idx & 1) * 4;
  unsigned char mask = static_cast<unsigned char>(0xFu << shift);
  unsigned char nibble = static_cast<unsigned char>(
      (static_cast<unsigned int>(val) & 0xF) << shift);
  unsigned char byte = static_cast<unsigned char>(packed[idx >> 1]);
  packed[idx >> 1] = static_cast<signed char>((byte & ~mask) | nibble);
}

TL_DEVICE void tl_uint4_packed_store(unsigned char *packed, int idx,
                                     unsigned int val) {
  unsigned int shift = (idx & 1) * 4;
  unsigned char mask = static_cast<unsigned char>(0xFu << shift);
  unsigned char nibble = static_cast<unsigned char>((val & 0xF) << shift);
  packed[idx >> 1] =
      static_cast<unsigned char>((packed[idx >> 1] & ~mask) | nibble);
}

// Pack eight int values.
TL_DEVICE longlong4 make_longlong4(int x0, int x1, int y0, int y1, int z0,
                                   int z1, int w0, int w1) {
  longlong4 result;
  *((int2 *)&result.x) = make_int2(x0, x1);
  *((int2 *)&result.y) = make_int2(y0, y1);
  *((int2 *)&result.z) = make_int2(z0, z1);
  *((int2 *)&result.w) = make_int2(w0, w1);
  return result;
}

// Pack thirty-two char values.
TL_DEVICE longlong4
make_longlong4(signed char x0, signed char x1, signed char x2, signed char x3,
               signed char x4, signed char x5, signed char x6, signed char x7,
               signed char y0, signed char y1, signed char y2, signed char y3,
               signed char y4, signed char y5, signed char y6, signed char y7,
               signed char z0, signed char z1, signed char z2, signed char z3,
               signed char z4, signed char z5, signed char z6, signed char z7,
               signed char w0, signed char w1, signed char w2, signed char w3,
               signed char w4, signed char w5, signed char w6, signed char w7) {
  longlong4 result;
  *((int2 *)&result.x) = make_int2(x0, x1, x2, x3, x4, x5, x6, x7);
  *((int2 *)&result.y) = make_int2(y0, y1, y2, y3, y4, y5, y6, y7);
  *((int2 *)&result.z) = make_int2(z0, z1, z2, z3, z4, z5, z6, z7);
  *((int2 *)&result.w) = make_int2(w0, w1, w2, w3, w4, w5, w6, w7);
  return result;
}

// Pack thirty-two unsigned char values.
TL_DEVICE ulonglong4 make_ulonglong4(
    unsigned char x0, unsigned char x1, unsigned char x2, unsigned char x3,
    unsigned char x4, unsigned char x5, unsigned char x6, unsigned char x7,
    unsigned char y0, unsigned char y1, unsigned char y2, unsigned char y3,
    unsigned char y4, unsigned char y5, unsigned char y6, unsigned char y7,
    unsigned char z0, unsigned char z1, unsigned char z2, unsigned char z3,
    unsigned char z4, unsigned char z5, unsigned char z6, unsigned char z7,
    unsigned char w0, unsigned char w1, unsigned char w2, unsigned char w3,
    unsigned char w4, unsigned char w5, unsigned char w6, unsigned char w7) {
  ulonglong4 result;
  *((uint2 *)&result.x) = make_uint2(x0, x1, x2, x3, x4, x5, x6, x7);
  *((uint2 *)&result.y) = make_uint2(y0, y1, y2, y3, y4, y5, y6, y7);
  *((uint2 *)&result.z) = make_uint2(z0, z1, z2, z3, z4, z5, z6, z7);
  *((uint2 *)&result.w) = make_uint2(w0, w1, w2, w3, w4, w5, w6, w7);
  return result;
}

// Helper to cast SMEM pointer to unsigned
TL_DEVICE uint32_t smem_ptr_to_uint(void const *const ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

/**
 * Convert a shared-memory pointer to a 32-bit unsigned integer address.
 *
 * Casts the given pointer (expected to reference shared memory) into a 32-bit
 * unsigned integer using the device address-space conversion required for
 * shared-memory pointers.
 *
 * @param smem_ptr Pointer into shared memory.
 * @return 32-bit unsigned integer representation of the shared-memory address.
 *
 * @note The pointer must refer to shared memory; behavior is undefined for
 *       pointers in other address spaces.
 */
TL_DEVICE unsigned int cast_smem_ptr_to_int(const void *const smem_ptr) {
  unsigned int smem_int;
  asm volatile("{ .reg .u64 smem_int; ppu.cvta.to.shared.u64 smem_int, %1; "
               "ppu.cvt.u32.u64 %0, smem_int; }"
               : "=r"(smem_int)
               : "l"(smem_ptr));
  return smem_int;
}

// DP4A
template <typename InDatatype, typename OutDatatype>
TL_DEVICE /**
           * Compute a 4×8-bit dot-product-accumulate using the HGGC DP4A
           * intrinsic.
           *
           * Reads 32-bit packed values from `a` and `b` (each containing four
           * signed 8-bit lanes), applies the __dp4a operation (dot product of
           * the four lane pairs added to an accumulator), and stores the 32-bit
           * integer result through `c`.
           *
           * @param a Pointer to a 32-bit packed input containing four signed
           * 8-bit elements.
           * @param b Pointer to a 32-bit packed input containing four signed
           * 8-bit elements.
           * @param c Pointer to a 32-bit accumulator; its current value is used
           * as the initial accumulator and overwritten with the resulting int32
           * sum.
           */
    void
    DP4A(InDatatype *a, InDatatype *b, OutDatatype *c) {
  const int a_int = *((int *)a);
  const int b_int = *((int *)b);
  const int c_int = *((int *)c);
  *c = __dp4a(a_int, b_int, c_int);
}

namespace tl {

enum class DataType : int {
  kInt4 = 0,
  kUInt4 = 1,
  kInt8 = 2,
  kUInt8 = 3,
  kInt16 = 4,
  kUInt16 = 5,
  kInt32 = 6,
  kUInt32 = 7,
  kInt64 = 8,
  kUInt64 = 9,
  kFloat8_e4m3 = 10,
  kFloat8_e5m2 = 11,
  kFloat16 = 12,
  kBFloat16 = 13,
  kFloat16x2 = 14,
  kFloat32 = 15,
  kTensorFloat32 = 16,
  kFloat64 = 17,
  kBit1 = 18,
  kBit8 = 19,
  kBit16 = 20,
  kBit32 = 21,
  kBit64 = 22,
  kFloat6_e2m3fn = 23,
  kFloat6_e3m2fn = 24,
  kFloat4_e2m1fn = 25
};

// Any
template <typename T> TL_DEVICE bool Any(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (a[i]) {
      return true;
    }
  }
  return false;
}

// All
template <typename T> TL_DEVICE bool All(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (!a[i]) {
      return false;
    }
  }
  return true;
}

// Pow of int
template <int y = 1, typename T> TL_DEVICE T pow_of_int(T x) {
  T result = x;
  for (int i = 1; i < y; i++) {
    result *= x;
  }
  return result;
}

// Pack four 8-bit payloads (reinterpreted as raw bytes) into a 32-bit word.
template <typename T> TL_DEVICE unsigned int pack_b8x4(T x0, T x1, T x2, T x3) {
  return make_uint(*reinterpret_cast<unsigned char *>(&x0),
                   *reinterpret_cast<unsigned char *>(&x1),
                   *reinterpret_cast<unsigned char *>(&x2),
                   *reinterpret_cast<unsigned char *>(&x3));
}

// Find the position of the offset-th set bit in `mask` relative to `base`.
// Positive offsets scan upward starting at (and including) `base`;
// negative offsets scan downward starting just below `base`.
// Returns 0xFFFFFFFF when no such bit exists.
TL_DEVICE unsigned int fns(unsigned int mask, unsigned int base, int offset) {
  if (offset > 0) {
    for (unsigned int pos = base; pos < 32; ++pos) {
      if (mask & (1U << pos)) {
        if (--offset == 0) {
          return pos;
        }
      }
    }
  } else if (offset < 0) {
    for (int pos = static_cast<int>(base) - 1; pos >= 0; --pos) {
      if (mask & (1U << pos)) {
        if (++offset == 0) {
          return static_cast<unsigned int>(pos);
        }
      }
    }
  }
  return 0xFFFFFFFFU;
}

// Thread partial barrier synchronization
TL_DEVICE void __sync_thread_partial(int barrier_id = 0, int thread_count = 0) {
  asm volatile("ppu.bar.sync %0, %1;" : : "r"(barrier_id), "r"(thread_count));
}

// CTA named barrier one-sided arrive (bar.arrive).
// Signals arrival at the named barrier without waiting for other participants.
// Useful in warp-specialized pipelines where one warp group signals readiness
// without blocking, while the other waits with bar.sync /
// __sync_thread_partial.
TL_DEVICE void __named_barrier_arrive(int barrier_id, int thread_count) {
  asm volatile("ppu.bar.arrive %0, %1;" : : "r"(barrier_id), "r"(thread_count));
}

// and add the desired implicit conversion from bfloat16_t.
struct float_e4m3_t : public cute::float_e4m3_t {
  using cute::float_e4m3_t::float_e4m3_t;
  CUTLASS_HOST_DEVICE
  float_e4m3_t() = default;

  CUTLASS_HOST_DEVICE
  explicit float_e4m3_t(__ppu_bfloat16 x)
      : float_e4m3_t(static_cast<float>(x)) {}

  CUTLASS_HOST_DEVICE
  float_e4m3_t(cutlass::float_e4m3_t x)
      : cute::float_e4m3_t(*reinterpret_cast<cute::float_e4m3_t *>(&x)) {}
};

struct float_e5m2_t : public cute::float_e5m2_t {
  using cute::float_e5m2_t::float_e5m2_t;
  CUTLASS_HOST_DEVICE
  float_e5m2_t() = default;

  CUTLASS_HOST_DEVICE
  explicit float_e5m2_t(__ppu_bfloat16 x)
      : float_e5m2_t(static_cast<float>(x)) {}

  CUTLASS_HOST_DEVICE
  float_e5m2_t(cutlass::float_e5m2_t x)
      : cute::float_e5m2_t(*reinterpret_cast<cute::float_e5m2_t *>(&x)) {}
};

struct tfloat32_t : public cute::tfloat32_t {
  using cute::tfloat32_t::tfloat32_t;
  CUTLASS_HOST_DEVICE
  tfloat32_t() = default;

  CUTLASS_HOST_DEVICE
  explicit tfloat32_t(__ppu_bfloat16 x) : tfloat32_t(static_cast<float>(x)) {}

  CUTLASS_HOST_DEVICE
  tfloat32_t(cutlass::tfloat32_t x)
      : cute::tfloat32_t(*reinterpret_cast<cute::tfloat32_t *>(&x)) {}
};

// Round-to-nearest-even float32 -> tfloat32 (upstream #3714). PPU has no
// cvt.rn.tf32.f32 instruction, so round the encoding by hand: keep mantissa
// bits [22:13], round bits [12:0] with ties-to-even; a mantissa carry
// ripples into the exponent. tf32 shares the float32 exponent width, so
// subnormals stay put and NaN canonicalizes. As with cvt.rn.satfinite.tf32.f32,
// saturation maps ±Inf and every value that rounds past the exponent range to
// the largest finite tf32; without it ±Inf passes through unchanged.
template <bool kSat> TL_DEVICE tfloat32_t __tl_cvt_f32_to_tf32_rn(float src) {
  const uint32_t ux = reinterpret_cast<const uint32_t &>(src);
  const uint32_t sign = ux & 0x80000000u;
  const uint32_t exp = (ux >> 23) & 0xFFu;
  if (exp == 0xFFu) {
    if ((ux & 0x7FFFFFu) != 0u)
      return tfloat32_t::bitcast(0x7FFFFFFFu); // canonical NaN
    if constexpr (kSat)
      return tfloat32_t::bitcast(sign | 0x7F7FE000u); // ±Inf: largest finite
    return tfloat32_t::bitcast(ux);                   // ±Inf
  }
  uint32_t kept = ux & 0xFFFFE000u;
  const uint32_t rest = ux & 0x1FFFu;
  const bool round_up =
      rest > 0x1000u || (rest == 0x1000u && (kept & 0x2000u) != 0u);
  if (round_up)
    kept += 0x2000u;
  if constexpr (kSat) {
    if ((kept & 0x7F800000u) == 0x7F800000u) // overflow: largest finite
      kept = sign | 0x7F7FE000u;
  }
  return tfloat32_t::bitcast(kept);
}

template <typename T> struct to_cute_type {
  using type = T;
};
template <> struct to_cute_type<tl::float_e4m3_t> {
  using type = cute::float_e4m3_t;
};
template <> struct to_cute_type<tl::float_e5m2_t> {
  using type = cute::float_e5m2_t;
};
template <> struct to_cute_type<tl::tfloat32_t> {
  using type = cute::tfloat32_t;
};

// =========================================================================
// Packed x2 element-wise math helpers
//
// Each operation (add2, sub2, mul2, fma2, max2, min2, abs2) is provided for
// three dtype families:
//   1. float2           (FP32x2)
//   2. __ppu_bfloat162   (BF16x2)
//   3. __half2          (FP16x2)
//
// TVM stores bfloat16x2 and float16x2 as ``uint1`` in generated HGGC code.
// The HGGC codegen emits explicit casts from uint1 to __ppu_bfloat162 or
// __half2 based on the TIR dtype, so C++ overload resolution correctly
// dispatches to the right overload without ambiguous uint1 bridges.
// =========================================================================

// Cast helpers between uint1 and native packed types.
// Used by the HGGC codegen to convert between TVM's uint1 representation
// and the native __ppu_bfloat162 / __half2 types.
template <typename T> TL_DEVICE T from_uint1(uint1 v) {
  T r;
  memcpy(&r, &v, sizeof(T));
  return r;
}

template <typename T> TL_DEVICE uint1 to_uint1(T v) {
  uint1 r;
  memcpy(&r, &v, sizeof(uint1));
  return r;
}

// Pack two half_t into a uint1.
TL_DEVICE uint1 pack_half2(half_t a, half_t b) {
  unsigned packed =
      __pack_half2(static_cast<__half>(a), static_cast<__half>(b));
  return uint1{packed};
}

// --- add2 ----------------------------------------------------------------

TL_DEVICE float2 add2(float2 a, float2 b) { return __fadd2_rn(a, b); }

TL_DEVICE __ppu_bfloat162 add2(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hadd2(a, b);
}

TL_DEVICE __half2 add2(__half2 a, __half2 b) { return __hadd2(a, b); }

// Note: uint1 bridge overloads removed -- the HGGC codegen now emits
// explicit casts to __ppu_bfloat162 or __half2 based on the TIR dtype,
// so C++ overload resolution correctly dispatches to the right overload.

// --- sub2 ----------------------------------------------------------------

TL_DEVICE float2 sub2(float2 a, float2 b) {
  unsigned long long const &a_bits =
      reinterpret_cast<unsigned long long const &>(a);
  unsigned long long const &b_bits =
      reinterpret_cast<unsigned long long const &>(b);
  unsigned long long result_bits;
  asm("sub.rn.f32x2 %0, %1, %2;"
      : "=l"(result_bits)
      : "l"(a_bits), "l"(b_bits));
  return reinterpret_cast<float2 const &>(result_bits);
}

TL_DEVICE __ppu_bfloat162 sub2(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hsub2(a, b);
}

TL_DEVICE __half2 sub2(__half2 a, __half2 b) { return __hsub2(a, b); }

// --- mul2 ----------------------------------------------------------------

TL_DEVICE float2 mul2(float2 a, float2 b) { return __fmul2_rn(a, b); }

TL_DEVICE __ppu_bfloat162 mul2(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hmul2(a, b);
}

TL_DEVICE __half2 mul2(__half2 a, __half2 b) { return __hmul2(a, b); }

// --- fma2 ----------------------------------------------------------------

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
  return __ffma2_rn(a, b, c);
}

TL_DEVICE __ppu_bfloat162 fma2(__ppu_bfloat162 a, __ppu_bfloat162 b,
                               __ppu_bfloat162 c) {
  return __hfma2(a, b, c);
}

TL_DEVICE __half2 fma2(__half2 a, __half2 b, __half2 c) {
  return __hfma2(a, b, c);
}

// --- fast_max / fast_min -------------------------------------------------

template <typename T> TL_DEVICE T fast_max(T a, T b) { return a < b ? b : a; }

template <> TL_DEVICE float fast_max(float a, float b) { return fmaxf(a, b); }

template <typename T> TL_DEVICE T fast_min(T a, T b) { return b < a ? b : a; }

template <> TL_DEVICE float fast_min(float a, float b) { return fminf(a, b); }

TL_DEVICE float_e4m3_t max(float_e4m3_t lhs, float_e4m3_t rhs) {
  return float_e4m3_t(
      ::fmaxf(static_cast<float>(lhs), static_cast<float>(rhs)));
}

TL_DEVICE float_e4m3_t min(float_e4m3_t lhs, float_e4m3_t rhs) {
  return float_e4m3_t(
      ::fminf(static_cast<float>(lhs), static_cast<float>(rhs)));
}

TL_DEVICE float_e5m2_t max(float_e5m2_t lhs, float_e5m2_t rhs) {
  return float_e5m2_t(
      ::fmaxf(static_cast<float>(lhs), static_cast<float>(rhs)));
}

TL_DEVICE float_e5m2_t min(float_e5m2_t lhs, float_e5m2_t rhs) {
  return float_e5m2_t(
      ::fminf(static_cast<float>(lhs), static_cast<float>(rhs)));
}

// --- max2 ----------------------------------------------------------------

TL_DEVICE float2 max2(float2 a, float2 b) {
  return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
}

TL_DEVICE __ppu_bfloat162 max2(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hmax2(a, b);
}

TL_DEVICE __half2 max2(__half2 a, __half2 b) { return __hmax2(a, b); }

// --- min2 ----------------------------------------------------------------

TL_DEVICE float2 min2(float2 a, float2 b) {
  return make_float2(fminf(a.x, b.x), fminf(a.y, b.y));
}

TL_DEVICE __ppu_bfloat162 min2(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hmin2(a, b);
}

TL_DEVICE __half2 min2(__half2 a, __half2 b) { return __hmin2(a, b); }

// --- max2_nan ------------------------------------------------------------

TL_DEVICE __ppu_bfloat162 max2_nan(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hmax2_nan(a, b);
}

TL_DEVICE __half2 max2_nan(__half2 a, __half2 b) { return __hmax2_nan(a, b); }

// --- min2_nan ------------------------------------------------------------

TL_DEVICE __ppu_bfloat162 min2_nan(__ppu_bfloat162 a, __ppu_bfloat162 b) {
  return __hmin2_nan(a, b);
}

TL_DEVICE __half2 min2_nan(__half2 a, __half2 b) { return __hmin2_nan(a, b); }

// --- abs2 ----------------------------------------------------------------

TL_DEVICE float2 abs2(float2 a) { return make_float2(fabsf(a.x), fabsf(a.y)); }

TL_DEVICE __ppu_bfloat162 abs2(__ppu_bfloat162 a) { return __habs2(a); }

TL_DEVICE __half2 abs2(__half2 a) { return __habs2(a); }

} // namespace tl

using tl::tfloat32_t;

// The PPU SDK declares __shfl_*_sync only for its native arithmetic types, so
// shuffling a CUTLASS sub-32-bit float wrapper binds to the `float` overload
// and fails to compile when assigned back to the wrapper type. Carry the raw
// bits through the native 32-bit unsigned overload instead (same approach as
// the tl::shfl_*_sync helpers below).
#define TL_DEFINE_SHFL_SYNC_OVERLOADS(TYPE, RAW)                               \
  TL_PATCH TL_DEVICE TYPE __shfl_sync(unsigned mask, TYPE val, int src_lane,   \
                                      int width = warpSize) {                  \
    RAW raw = reinterpret_cast<RAW &>(val);                                    \
    RAW ret = static_cast<RAW>(                                                \
        __shfl_sync(mask, static_cast<uint32_t>(raw), src_lane, width));       \
    return reinterpret_cast<TYPE &>(ret);                                      \
  }                                                                            \
  TL_PATCH TL_DEVICE TYPE __shfl_xor_sync(                                     \
      unsigned mask, TYPE val, int lane_mask, int width = warpSize) {          \
    RAW raw = reinterpret_cast<RAW &>(val);                                    \
    RAW ret = static_cast<RAW>(                                                \
        __shfl_xor_sync(mask, static_cast<uint32_t>(raw), lane_mask, width));  \
    return reinterpret_cast<TYPE &>(ret);                                      \
  }                                                                            \
  TL_PATCH TL_DEVICE TYPE __shfl_down_sync(unsigned mask, TYPE val, int delta, \
                                           int width = warpSize) {             \
    RAW raw = reinterpret_cast<RAW &>(val);                                    \
    RAW ret = static_cast<RAW>(                                                \
        __shfl_down_sync(mask, static_cast<uint32_t>(raw), delta, width));     \
    return reinterpret_cast<TYPE &>(ret);                                      \
  }                                                                            \
  TL_PATCH TL_DEVICE TYPE __shfl_up_sync(unsigned mask, TYPE val, int delta,   \
                                         int width = warpSize) {               \
    RAW raw = reinterpret_cast<RAW &>(val);                                    \
    RAW ret = static_cast<RAW>(                                                \
        __shfl_up_sync(mask, static_cast<uint32_t>(raw), delta, width));       \
    return reinterpret_cast<TYPE &>(ret);                                      \
  }

TL_DEFINE_SHFL_SYNC_OVERLOADS(half_t, uint16_t)
TL_DEFINE_SHFL_SYNC_OVERLOADS(bfloat16_t, uint16_t)
TL_DEFINE_SHFL_SYNC_OVERLOADS(tl::float_e4m3_t, uint8_t)
TL_DEFINE_SHFL_SYNC_OVERLOADS(tl::float_e5m2_t, uint8_t)

#undef TL_DEFINE_SHFL_SYNC_OVERLOADS

//
// Optimized type-punned warp shuffle helpers for 16-bit types
// Directly shuffle the underlying bits (as uint16/uint32) to avoid
// costly fp32 conversions and instruction overhead.
//
namespace tl {

// Generic passthroughs
template <typename T>
TL_DEVICE T shfl_xor_sync(unsigned mask, T val, int laneMask) {
  return __shfl_xor_sync(mask, val, laneMask);
}

template <typename T>
TL_DEVICE T shfl_down_sync(unsigned mask, T val, int delta) {
  return __shfl_down_sync(mask, val, delta);
}

template <typename T>
TL_DEVICE T shfl_up_sync(unsigned mask, T val, int delta) {
  return __shfl_up_sync(mask, val, delta);
}

template <typename T> TL_DEVICE T shfl_sync(unsigned mask, T val, int srcLane) {
  return __shfl_sync(mask, val, srcLane);
}

// Specializations for cutlass::half_t
template <>
TL_DEVICE half_t shfl_xor_sync(unsigned mask, half_t val, int laneMask) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_xor_sync(mask, raw32, laneMask);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <>
TL_DEVICE half_t shfl_down_sync(unsigned mask, half_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_down_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <>
TL_DEVICE half_t shfl_up_sync(unsigned mask, half_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_up_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <> TL_DEVICE half_t shfl_sync(unsigned mask, half_t val, int srcLane) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_sync(mask, raw32, srcLane);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

// Specializations for cutlass::bfloat16_t
template <>
TL_DEVICE bfloat16_t shfl_xor_sync(unsigned mask, bfloat16_t val,
                                   int laneMask) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_xor_sync(mask, raw32, laneMask);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_down_sync(unsigned mask, bfloat16_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_down_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_up_sync(unsigned mask, bfloat16_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_up_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_sync(unsigned mask, bfloat16_t val, int srcLane) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_sync(mask, raw32, srcLane);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

// Specializations for uint1 (packed bfloat16x2 / float16x2).
// uint1 is a 32-bit struct { unsigned x; } used to represent packed pairs.
// __shfl_xor_sync operates on native 32-bit types, so we pass the raw unsigned.

template <>
TL_DEVICE uint1 shfl_xor_sync(unsigned mask, uint1 val, int laneMask) {
  return uint1{__shfl_xor_sync(mask, val.x, laneMask)};
}

template <>
TL_DEVICE uint1 shfl_down_sync(unsigned mask, uint1 val, int delta) {
  return uint1{__shfl_down_sync(mask, val.x, delta)};
}

template <> TL_DEVICE uint1 shfl_up_sync(unsigned mask, uint1 val, int delta) {
  return uint1{__shfl_up_sync(mask, val.x, delta)};
}

template <> TL_DEVICE uint1 shfl_sync(unsigned mask, uint1 val, int srcLane) {
  return uint1{__shfl_sync(mask, val.x, srcLane)};
}

template <>
TL_DEVICE float2 shfl_xor_sync(unsigned mask, float2 val, int laneMask) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_xor_sync(mask, raw, laneMask);
  return reinterpret_cast<float2 const &>(raw);
}

template <>
TL_DEVICE float2 shfl_down_sync(unsigned mask, float2 val, int delta) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_down_sync(mask, raw, delta);
  return reinterpret_cast<float2 const &>(raw);
}

template <>
TL_DEVICE float2 shfl_up_sync(unsigned mask, float2 val, int delta) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_up_sync(mask, raw, delta);
  return reinterpret_cast<float2 const &>(raw);
}

template <> TL_DEVICE float2 shfl_sync(unsigned mask, float2 val, int srcLane) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_sync(mask, raw, srcLane);
  return reinterpret_cast<float2 const &>(raw);
}

TL_DEVICE half_t RoundTiesAwayFromZero(half_t x) {
  return half_t(roundf(float(x)));
}

TL_DEVICE float RoundTiesAwayFromZero(float x) { return roundf(x); }

TL_DEVICE double RoundTiesAwayFromZero(double x) { return round(x); }

TL_DEVICE bfloat16_t RoundTiesAwayFromZero(bfloat16_t x) {
  return bfloat16_t(roundf(float(x)));
}

TL_DEVICE float_e4m3_t RoundTiesAwayFromZero(float_e4m3_t x) {
  return float_e4m3_t(cutlass::float_e4m3_t(roundf(float(x))));
}

TL_DEVICE float_e5m2_t RoundTiesAwayFromZero(float_e5m2_t x) {
  return float_e5m2_t(cutlass::float_e5m2_t(roundf(float(x))));
}

// Unified scalar cast helper for PPU/ACTLIZE low-precision float types.
// Centralizes constructor disambiguation (64-bit integer -> fp16/bf16/fp8/
// fp4/tf32, custom-float <-> custom-float, fp16 -> int8/uint8) and preserves
// single round-to-nearest-even for 64-bit integer -> fp16/bf16 via PPU SDK
// intrinsics.
template <typename Dst, typename Src> TL_DEVICE Dst cast(Src x) {
  constexpr bool kSrcIsSigned64 =
      std::is_same_v<Src, long long> ||
      (std::is_same_v<Src, long> && sizeof(long) == 8);
  constexpr bool kSrcIsUnsigned64 =
      std::is_same_v<Src, unsigned long long> ||
      (std::is_same_v<Src, unsigned long> && sizeof(unsigned long) == 8);
  constexpr bool kSrcIsInt64 = kSrcIsSigned64 || kSrcIsUnsigned64;
  constexpr bool kSrcIsBuiltin = std::is_integral_v<Src> ||
                                 std::is_same_v<Src, float> ||
                                 std::is_same_v<Src, double>;
  constexpr bool kSrcIsHalf =
      std::is_same_v<Src, half_t> || std::is_same_v<Src, __half>;
  constexpr bool kDstIsBuiltin = std::is_integral_v<Dst> ||
                                 std::is_same_v<Dst, float> ||
                                 std::is_same_v<Dst, double>;

  if constexpr (std::is_same_v<Dst, Src>) {
    return x;
  } else if constexpr (std::is_same_v<Src, half_t> &&
                       std::is_same_v<Dst, __half>) {
    return x.to_half();
  } else if constexpr (std::is_same_v<Src, __half> &&
                       std::is_same_v<Dst, half_t>) {
    return half_t(x);
  } else if constexpr (std::is_same_v<Src, bfloat16_t> &&
                       std::is_same_v<Dst, __ppu_bfloat16>) {
    return x.to_ppu_bfloat16();
  } else if constexpr (std::is_same_v<Src, __ppu_bfloat16> &&
                       std::is_same_v<Dst, bfloat16_t>) {
    return bfloat16_t(x);
  } else if constexpr (kSrcIsInt64 && std::is_same_v<Dst, __half>) {
    if constexpr (kSrcIsSigned64) {
      return __ll2half_rn(x);
    } else {
      return __ull2half_rn(x);
    }
  } else if constexpr (kSrcIsInt64 && std::is_same_v<Dst, half_t>) {
    return half_t(cast<__half>(x));
  } else if constexpr (kSrcIsInt64 && std::is_same_v<Dst, __ppu_bfloat16>) {
    if constexpr (kSrcIsSigned64) {
      return __ll2bfloat16_rn(x);
    } else {
      return __ull2bfloat16_rn(x);
    }
  } else if constexpr (kSrcIsInt64 && std::is_same_v<Dst, bfloat16_t>) {
    return bfloat16_t(cast<__ppu_bfloat16>(x));
  } else if constexpr ((kSrcIsInt64 || !kSrcIsBuiltin) && !kDstIsBuiltin) {
    // Disambiguate remaining 64-bit int or custom-float -> custom-float casts
    // (cross-half, fp8/fp4 -> __ppu_bfloat16, fp8, fp6, fp4, tf32) through
    // float.
    return static_cast<Dst>(static_cast<float>(x));
  } else if constexpr (kSrcIsHalf && std::is_integral_v<Dst> &&
                       sizeof(Dst) == 1 && !std::is_same_v<Dst, bool>) {
    if constexpr (std::is_same_v<Dst, unsigned char>) {
      return static_cast<Dst>(static_cast<unsigned int>(x));
    } else {
      return static_cast<Dst>(static_cast<int>(x));
    }
  } else {
    return static_cast<Dst>(x);
  }
}

} // namespace tl
