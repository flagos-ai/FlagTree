// Copyright 2026-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// MLIR C-interface wrappers for FlagCX's Ascend device API.
//
// FlagCX's Ascend device bitcode exposes raw CCE symbols with the `.vector`
// suffix and generic LLVM pointer arguments. The Ascend HIVM pipeline lowers
// `hivm.custom` external calls to `_mlir_ciface_<symbol>` entries, so this
// translation unit provides matching scalar-ABI entry points that reinterpret
// the 64-bit handles/pointers emitted by the TLE lowering pass and forward
// them to the FlagCX device implementations.

#include <cstdint>

extern "C" {
[aicore] int flagcxDevCommGetIntraRank(const void *)
    __asm__("flagcxDevCommGetIntraRank.vector");
[aicore] int flagcxDevCommGetRank(const void *)
    __asm__("flagcxDevCommGetRank.vector");
[aicore] int flagcxDevCommGetIntraSize(const void *)
    __asm__("flagcxDevCommGetIntraSize.vector");
[aicore] void flagcxDevBarrierSync(const void *, int32_t, uint32_t, int32_t,
                                    int32_t, int32_t, int32_t)
    __asm__("flagcxDevBarrierSync.vector");
[aicore] void flagcxDevBarrierArrive(const void *, int32_t, uint32_t, int32_t,
                                      int32_t, int32_t, int32_t)
    __asm__("flagcxDevBarrierArrive.vector");
[aicore] void flagcxDevBarrierWait(const void *, int32_t, uint32_t, int32_t,
                                    int32_t, int32_t, int32_t)
    __asm__("flagcxDevBarrierWait.vector");
}

extern "C" [aicore] __attribute__((always_inline)) int
_mlir_ciface_flagcxDevCommGetIntraRank(int64_t comm) {
  return flagcxDevCommGetIntraRank(reinterpret_cast<const void *>(comm));
}

extern "C" [aicore] __attribute__((always_inline)) int
_mlir_ciface_flagcxDevCommGetRank(int64_t comm) {
  return flagcxDevCommGetRank(reinterpret_cast<const void *>(comm));
}

extern "C" [aicore] __attribute__((always_inline)) int
_mlir_ciface_flagcxDevCommGetIntraSize(int64_t comm) {
  return flagcxDevCommGetIntraSize(reinterpret_cast<const void *>(comm));
}

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_flagcxDevBarrierSync(int64_t comm, int32_t teamKind,
                                  int32_t index, int32_t contextId,
                                  int32_t coopKind, int32_t order,
                                  int32_t scope) {
  flagcxDevBarrierSync(reinterpret_cast<const void *>(comm), teamKind,
                       static_cast<uint32_t>(index), contextId, coopKind, order,
                       scope);
}

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_flagcxDevBarrierArrive(int64_t comm, int32_t teamKind,
                                    int32_t index, int32_t contextId,
                                    int32_t coopKind, int32_t order,
                                    int32_t scope) {
  flagcxDevBarrierArrive(reinterpret_cast<const void *>(comm), teamKind,
                         static_cast<uint32_t>(index), contextId, coopKind,
                         order, scope);
}

extern "C" [aicore] __attribute__((always_inline)) void
_mlir_ciface_flagcxDevBarrierWait(int64_t comm, int32_t teamKind, int32_t index,
                                  int32_t contextId, int32_t coopKind,
                                  int32_t order, int32_t scope) {
  flagcxDevBarrierWait(reinterpret_cast<const void *>(comm), teamKind,
                       static_cast<uint32_t>(index), contextId, coopKind, order,
                       scope);
}
