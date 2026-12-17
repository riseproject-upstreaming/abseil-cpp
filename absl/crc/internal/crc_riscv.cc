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

// Runtime dispatch for RISC-V hardware-accelerated CRC32C implementations.
// Prefers vector Zvbc folding (crc_riscv_zvbc.cc) when V + Zvbc are supported,
// falling back to scalar Zbc/Zbkc folding (crc_riscv_zbc.cc, based on PR
// #1986), and finally to portable CRC32.

#include <cstddef>
#include <cstdint>

#include "absl/base/config.h"
#include "absl/base/internal/cpu_detect.h"
#include "absl/crc/internal/crc_internal.h"

namespace absl {
ABSL_NAMESPACE_BEGIN
namespace crc_internal {

bool HasCrc32cRiscvZvbcKernel();
uint32_t Crc32cFoldRiscvZvbc(uint32_t crc, const unsigned char* buf,
                             size_t len);
bool HasCrc32cRiscvZbcKernel();
uint32_t Crc32cFoldRiscvZbc(uint32_t crc, const unsigned char* buf, size_t len);

#if defined(__riscv) && (__riscv_xlen == 64)

namespace {

using FoldFn = uint32_t (*)(uint32_t, const unsigned char*, size_t);

template <FoldFn kFoldFn>
class CRC32AcceleratedRISCV final : public CRC32 {
 public:
  CRC32AcceleratedRISCV() = default;
  ~CRC32AcceleratedRISCV() override = default;

  void Extend(uint32_t* crc, const void* bytes, size_t length) const override {
    const unsigned char* buf = static_cast<const unsigned char*>(bytes);
    constexpr size_t kMinLen = 32;
    constexpr size_t kChunkLen = 16;

    if (length < kMinLen) {
      CRC32::Extend(crc, bytes, length);
      return;
    }

    // Align buf to an 8-byte boundary so vector 64-bit loads are naturally
    // aligned even on strict-alignment cores.
    const size_t align_bytes = (8 - (reinterpret_cast<uintptr_t>(buf) & 7)) & 7;
    if (align_bytes != 0) {
      if (length - align_bytes < kMinLen) {
        CRC32::Extend(crc, buf, length);
        return;
      }
      CRC32::Extend(crc, buf, align_bytes);
      buf += align_bytes;
      length -= align_bytes;
    }

    const size_t tail_length = length % kChunkLen;
    const size_t bulk_length = length - tail_length;
    *crc = kFoldFn(*crc, buf, bulk_length);
    if (tail_length != 0) {
      CRC32::Extend(crc, buf + bulk_length, tail_length);
    }
  }
};

}  // namespace

CRCImpl* TryNewCRC32AcceleratedRISCV() {
  if (base_internal::SupportsRiscvZvbc() && HasCrc32cRiscvZvbcKernel()) {
    return new CRC32AcceleratedRISCV<&Crc32cFoldRiscvZvbc>();
  }
  if (base_internal::SupportsRiscvClmul() && HasCrc32cRiscvZbcKernel()) {
    return new CRC32AcceleratedRISCV<&Crc32cFoldRiscvZbc>();
  }
  return nullptr;
}

#else

CRCImpl* TryNewCRC32AcceleratedRISCV() { return nullptr; }

#endif

}  // namespace crc_internal
ABSL_NAMESPACE_END
}  // namespace absl
