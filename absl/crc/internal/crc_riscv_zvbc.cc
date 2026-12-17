// Copyright 2026 The Abseil Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Vector Zvbc carry-less multiplication kernel for RISC-V CRC32C.
// Isolated in its own translation unit so -march=rv64gcv_zvbc applies only to
// this file and never leaks vector instructions into baseline or Zbc-only
// builds. Uses 4-stream (64-byte) deinterleaved folding at e64,m2,vl=4 which
// works for any VLEN >= 128 without vector shuffles.

#include <cstddef>
#include <cstdint>

#include "absl/base/config.h"
#include "absl/base/internal/endian.h"

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_v) && \
    defined(__riscv_zvbc) && defined(ABSL_IS_LITTLE_ENDIAN)
#include <riscv_vector.h>
#define ABSL_INTERNAL_HAVE_CRC_RISCV_ZVBC 1
#endif

namespace absl {
ABSL_NAMESPACE_BEGIN
namespace crc_internal {

bool HasCrc32cRiscvZvbcKernel();
uint32_t Crc32cFoldRiscvZvbc(uint32_t crc, const unsigned char* buf,
                             size_t len);

#if defined(ABSL_INTERNAL_HAVE_CRC_RISCV_ZVBC)

namespace {

struct V128 {
  uint64_t lo;
  uint64_t hi;
};

// 64x64 -> 128 carry-less multiply using Zvbc at vl=1 (no scalar Zbc needed).
inline V128 ClMul128Zvbc(uint64_t a, uint64_t b) {
  uint64_t lo;
  uint64_t hi;
  vuint64m1_t va = __riscv_vmv_v_x_u64m1(a, 1);
  vuint64m1_t vlo;
  vuint64m1_t vhi;
  __asm__(
      "vsetivli zero, 1, e64, m1, ta, ma\n\t"
      "vclmul.vx %0, %2, %3\n\t"
      "vclmulh.vx %1, %2, %3"
      : "=&vr"(vlo), "=&vr"(vhi)
      : "vr"(va), "r"(b)
      : "vl", "vtype");
  lo = __riscv_vmv_x_s_u64m1_u64(vlo);
  hi = __riscv_vmv_x_s_u64m1_u64(vhi);
  return V128{lo, hi};
}

inline V128 Xor(V128 a, V128 b) { return V128{a.lo ^ b.lo, a.hi ^ b.hi}; }

inline V128 AndMask32(V128 a) {
  constexpr uint64_t kMask = 0x00000000FFFFFFFFULL;
  return V128{a.lo & kMask, a.hi & kMask};
}

inline V128 ShiftRight64(V128 a) { return V128{a.hi, 0}; }

inline V128 ShiftRight32(V128 a) {
  return V128{(a.lo >> 32) | (a.hi << 32), a.hi >> 32};
}

inline V128 Load128(const unsigned char* p) {
  return V128{absl::little_endian::Load64(p),
              absl::little_endian::Load64(p + 8)};
}

}  // namespace

bool HasCrc32cRiscvZvbcKernel() { return true; }

// Precondition: len >= 32 and len % 16 == 0.
uint32_t Crc32cFoldRiscvZvbc(uint32_t crc, const unsigned char* buf,
                             size_t len) {
  // CRC32C (Castagnoli) reflected folding and Barrett reduction constants:
  // rk(n) = bit_reflect(x^n mod P, 33).
  constexpr uint64_t kFold64Lo = 0x0740eef02ULL;  // x^(512 + 64 - 32) mod P
  constexpr uint64_t kFold64Hi = 0x09e4addf8ULL;  // x^(512 - 32) mod P
  constexpr uint64_t kK5 = 0x0f20c0dfeULL;        // x^(128 + 64 - 32) mod P
  constexpr uint64_t kK6 = 0x14cd00bd6ULL;        // x^(128 - 32) mod P
  constexpr uint64_t kK7 = 0x0dd45aab8ULL;        // x^64 mod P
  constexpr uint64_t kP1 = 0x105ec76f0ULL;        // P (reflected, shifted)
  constexpr uint64_t kP2 = 0x0dea713f1ULL;        // mu (reflected)

  V128 x;

  if (len >= 128) {
    // 4-stream (64-byte) deinterleaved vector folding at e64,m2,vl=4.
    // v_lo holds [s0.lo, s1.lo, s2.lo, s3.lo], v_hi holds [s0.hi..s3.hi].
    const uint64_t crc_init[4] = {static_cast<uint64_t>(crc), 0, 0, 0};
    vuint64m2_t v_lo = __riscv_vxor_vv_u64m2(
        __riscv_vlse64_v_u64m2(reinterpret_cast<const uint64_t*>(buf), 16, 4),
        __riscv_vle64_v_u64m2(crc_init, 4), 4);
    vuint64m2_t v_hi = __riscv_vlse64_v_u64m2(
        reinterpret_cast<const uint64_t*>(buf + 8), 16, 4);
    buf += 64;
    len -= 64;

    while (len >= 64) {
      vuint64m2_t next_lo =
          __riscv_vlse64_v_u64m2(reinterpret_cast<const uint64_t*>(buf), 16, 4);
      vuint64m2_t next_hi = __riscv_vlse64_v_u64m2(
          reinterpret_cast<const uint64_t*>(buf + 8), 16, 4);

      vuint64m2_t t_lo;
      vuint64m2_t t_hi;
      vuint64m2_t u_lo;
      vuint64m2_t u_hi;
      __asm__(
          "vsetivli zero, 4, e64, m2, ta, ma\n\t"
          "vclmul.vx %0, %4, %6\n\t"
          "vclmulh.vx %1, %4, %6\n\t"
          "vclmul.vx %2, %5, %7\n\t"
          "vclmulh.vx %3, %5, %7"
          : "=&vr"(t_lo), "=&vr"(t_hi), "=&vr"(u_lo), "=&vr"(u_hi)
          : "vr"(v_lo), "vr"(v_hi), "r"(kFold64Lo), "r"(kFold64Hi)
          : "vl", "vtype");

      v_lo = __riscv_vxor_vv_u64m2(__riscv_vxor_vv_u64m2(t_lo, u_lo, 4),
                                   next_lo, 4);
      v_hi = __riscv_vxor_vv_u64m2(__riscv_vxor_vv_u64m2(t_hi, u_hi, 4),
                                   next_hi, 4);
      buf += 64;
      len -= 64;
    }

    // Reduce the 4 streams [0..3] sequentially into a single 128-bit state.
    uint64_t lo_arr[4];
    uint64_t hi_arr[4];
    __riscv_vse64_v_u64m2(lo_arr, v_lo, 4);
    __riscv_vse64_v_u64m2(hi_arr, v_hi, 4);

    x = V128{lo_arr[0], hi_arr[0]};
    for (int i = 1; i < 4; ++i) {
      const V128 lo = ClMul128Zvbc(x.lo, kK5);
      const V128 hi = ClMul128Zvbc(x.hi, kK6);
      x = Xor(Xor(lo, hi), V128{lo_arr[i], hi_arr[i]});
    }
  } else {
    x = Load128(buf);
    x.lo ^= static_cast<uint64_t>(crc);
    buf += 16;
    len -= 16;
  }

  // Fold any remaining 16-byte blocks.
  while (len >= 16) {
    const V128 block = Load128(buf);
    const V128 lo = ClMul128Zvbc(x.lo, kK5);
    const V128 hi = ClMul128Zvbc(x.hi, kK6);
    x = Xor(Xor(lo, hi), block);
    buf += 16;
    len -= 16;
  }

  // Fold 128 -> 64.
  x = Xor(ShiftRight64(x), ClMul128Zvbc(kK6, x.lo));

  // Fold 64 -> 32.
  {
    const V128 tmp = ShiftRight32(x);
    x = AndMask32(x);
    x = Xor(ClMul128Zvbc(kK7, x.lo), tmp);
  }

  // Barrett reduction to 32-bit.
  {
    V128 tmp = AndMask32(x);
    tmp = AndMask32(ClMul128Zvbc(kP2, tmp.lo));
    tmp = ClMul128Zvbc(kP1, tmp.lo);
    x = Xor(x, tmp);
  }

  return static_cast<uint32_t>((x.lo >> 32) & 0xFFFFFFFFU);
}

#else

bool HasCrc32cRiscvZvbcKernel() { return false; }

uint32_t Crc32cFoldRiscvZvbc(uint32_t crc, const unsigned char*, size_t) {
  return crc;
}

#endif

}  // namespace crc_internal
ABSL_NAMESPACE_END
}  // namespace absl
