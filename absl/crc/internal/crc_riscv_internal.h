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

#ifndef ABSL_CRC_INTERNAL_CRC_RISCV_INTERNAL_H_
#define ABSL_CRC_INTERNAL_CRC_RISCV_INTERNAL_H_

#include <cstddef>
#include <cstdint>

#include "absl/base/config.h"

namespace absl {
ABSL_NAMESPACE_BEGIN
namespace crc_internal {

bool HasCrc32cRiscvZbcKernel();
uint32_t Crc32cFoldRiscvZbc(uint32_t crc, const unsigned char* buf, size_t len);

bool HasCrc32cRiscvZvbcKernel();
uint32_t Crc32cFoldRiscvZvbc(uint32_t crc, const unsigned char* buf,
                             size_t len);

}  // namespace crc_internal
ABSL_NAMESPACE_END
}  // namespace absl

#endif  // ABSL_CRC_INTERNAL_CRC_RISCV_INTERNAL_H_
