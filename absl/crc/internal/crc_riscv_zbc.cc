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

// Scalar Zbc/Zbkc carry-less multiplication kernel for RISC-V CRC32C.
// Isolated in its own translation unit so -march=rv64gc_zbc (or rv64gc_zbkc)
// applies only to this file and never leaks Zbc instructions into baseline
// code. Based on https://github.com/abseil/abseil-cpp/pull/1986.

#include <cstddef>
#include <cstdint>

#include "absl/base/config.h"
#include "absl/base/internal/endian.h"

namespace absl {
ABSL_NAMESPACE_BEGIN
namespace crc_internal {

bool HasCrc32cRiscvZbcKernel();
uint32_t Crc32cFoldRiscvZbc(uint32_t crc, const unsigned char* buf, size_t len);

#if defined(__riscv) && (__riscv_xlen == 64) && \
    (defined(__riscv_zbc) || defined(__riscv_zbkc))

namespace {

struct V128 {
  uint64_t lo;
  uint64_t hi;
};

inline uint64_t ClMul(uint64_t a, uint64_t b) {
  uint64_t out;
  __asm__("clmul %0, %1, %2" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

inline uint64_t ClMulH(uint64_t a, uint64_t b) {
  uint64_t out;
  __asm__("clmulh %0, %1, %2" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

inline V128 ClMul128(uint64_t a, uint64_t b) {
  return V128{ClMul(a, b), ClMulH(a, b)};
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

bool HasCrc32cRiscvZbcKernel() { return true; }

// Precondition: len >= 32 and len % 16 == 0.
uint32_t Crc32cFoldRiscvZbc(uint32_t crc, const unsigned char* buf,
                            size_t len) {
  // CRC32C (Castagnoli) folding and Barrett reduction constants matching
  // Abseil's x86/ARM combined implementation and PR #1986.
  constexpr uint64_t kK5 = 0x0f20c0dfeULL;  // x^160 mod P (reflected)
  constexpr uint64_t kK6 = 0x14cd00bd6ULL;  // x^96 mod P (reflected)
  constexpr uint64_t kK7 = 0x0dd45aab8ULL;  // x^64 mod P (reflected)
  constexpr uint64_t kP1 = 0x105ec76f0ULL;  // P (reflected, shifted)
  constexpr uint64_t kP2 = 0x0dea713f1ULL;  // mu (reflected)

  V128 x = Load128(buf);
  x.lo ^= static_cast<uint64_t>(crc);
  buf += 16;
  len -= 16;

  while (len >= 16) {
    const V128 block = Load128(buf);
    const V128 lo = ClMul128(x.lo, kK5);
    const V128 hi = ClMul128(x.hi, kK6);
    x = Xor(Xor(lo, hi), block);
    buf += 16;
    len -= 16;
  }

  // Fold 128 -> 64.
  x = Xor(ShiftRight64(x), ClMul128(kK6, x.lo));

  // Fold 64 -> 32.
  {
    const V128 tmp = ShiftRight32(x);
    x = AndMask32(x);
    x = Xor(ClMul128(kK7, x.lo), tmp);
  }

  // Barrett reduction to 32-bit.
  {
    V128 tmp = AndMask32(x);
    tmp = AndMask32(ClMul128(kP2, tmp.lo));
    tmp = ClMul128(kP1, tmp.lo);
    x = Xor(x, tmp);
  }

  return static_cast<uint32_t>((x.lo >> 32) & 0xFFFFFFFFU);
}

#else

bool HasCrc32cRiscvZbcKernel() { return false; }

uint32_t Crc32cFoldRiscvZbc(uint32_t crc, const unsigned char*, size_t) {
  return crc;
}

#endif

}  // namespace crc_internal
ABSL_NAMESPACE_END
}  // namespace absl
