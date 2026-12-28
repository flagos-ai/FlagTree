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
[aicore] int flagcxDevCommGetIntraRank(const void *) __asm__(
    "flagcxDevCommGetIntraRank.vector");
[aicore] int
flagcxDevCommGetRank(const void *) __asm__("flagcxDevCommGetRank.vector");
[aicore] int flagcxDevCommGetIntraSize(const void *) __asm__(
    "flagcxDevCommGetIntraSize.vector");
[aicore] void
flagcxDevBarrierSync(const void *, int32_t, uint32_t, int32_t, int32_t, int32_t,
                     int32_t) __asm__("flagcxDevBarrierSync.vector");
[aicore] void
flagcxDevBarrierArrive(const void *, int32_t, uint32_t, int32_t, int32_t,
                       int32_t,
                       int32_t) __asm__("flagcxDevBarrierArrive.vector");
[aicore] void
flagcxDevBarrierWait(const void *, int32_t, uint32_t, int32_t, int32_t, int32_t,
                     int32_t) __asm__("flagcxDevBarrierWait.vector");
[aicore] void flagcxDevSignalInc(const void *, int32_t, int32_t, uint32_t,
                                 int32_t, int32_t,
                                 int32_t) __asm__("flagcxDevSignalInc.vector");
[aicore] void flagcxDevSignalAdd(const void *, int32_t, int32_t, uint32_t,
                                 uint64_t, int32_t, int32_t,
                                 int32_t) __asm__("flagcxDevSignalAdd.vector");
[aicore] void
flagcxDevWaitSignal(const void *, uint32_t, uint64_t, int32_t, int32_t, int32_t,
                    int32_t) __asm__("flagcxDevWaitSignal.vector");
[aicore] void
flagcxDevWaitCounter(const void *, uint32_t, uint64_t, int32_t, int32_t,
                     int32_t, int32_t) __asm__("flagcxDevWaitCounter.vector");
[aicore] void flagcxDevWaitSignalMeetShadow(
    const void *, int32_t, uint32_t, int32_t, int32_t,
    int32_t) __asm__("flagcxDevWaitSignalMeetShadow.vector");
[aicore] void flagcxDevPut(const void *, const void *, int64_t, const void *,
                           int64_t, int64_t, int32_t, int32_t, int32_t, int32_t,
                           int32_t, int32_t) __asm__("flagcxDevPut.vector");
[aicore] void flagcxDevGet(const void *, const void *, int64_t, const void *,
                           int64_t, int64_t, int32_t, int32_t, int32_t, int32_t,
                           int32_t, int32_t) __asm__("flagcxDevGet.vector");
}

extern "C" [aicore]
    __attribute__((always_inline)) int
    _mlir_ciface_flagcxDevCommGetIntraRank(int64_t comm) {
      return flagcxDevCommGetIntraRank(reinterpret_cast<const void *>(comm));
    }

extern "C" [aicore]
    __attribute__((always_inline)) int _mlir_ciface_flagcxDevCommGetRank(
        int64_t comm) {
      return flagcxDevCommGetRank(reinterpret_cast<const void *>(comm));
    }

extern "C" [aicore]
    __attribute__((always_inline)) int _mlir_ciface_flagcxDevCommGetIntraSize(
        int64_t comm) {
      return flagcxDevCommGetIntraSize(reinterpret_cast<const void *>(comm));
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevBarrierSync(
        int64_t comm, int32_t teamKind, int32_t index, int32_t contextId,
        int32_t coopKind, int32_t order, int32_t scope) {
      flagcxDevBarrierSync(reinterpret_cast<const void *>(comm), teamKind,
                           static_cast<uint32_t>(index), contextId, coopKind,
                           order, scope);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevBarrierArrive(
        int64_t comm, int32_t teamKind, int32_t index, int32_t contextId,
        int32_t coopKind, int32_t order, int32_t scope) {
      flagcxDevBarrierArrive(reinterpret_cast<const void *>(comm), teamKind,
                             static_cast<uint32_t>(index), contextId, coopKind,
                             order, scope);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevBarrierWait(
        int64_t comm, int32_t teamKind, int32_t index, int32_t contextId,
        int32_t coopKind, int32_t order, int32_t scope) {
      flagcxDevBarrierWait(reinterpret_cast<const void *>(comm), teamKind,
                           static_cast<uint32_t>(index), contextId, coopKind,
                           order, scope);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevSignalInc(
        int64_t comm, int32_t teamKind, int32_t peer, int32_t slotId,
        int32_t contextId, int32_t coopKind, int32_t scope) {
      flagcxDevSignalInc(reinterpret_cast<const void *>(comm), teamKind, peer,
                         static_cast<uint32_t>(slotId), contextId, coopKind,
                         scope);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevSignalAdd(
        int64_t comm, int32_t teamKind, int32_t peer, int32_t slotId,
        int64_t value, int32_t contextId, int32_t coopKind, int32_t scope) {
      flagcxDevSignalAdd(reinterpret_cast<const void *>(comm), teamKind, peer,
                         static_cast<uint32_t>(slotId),
                         static_cast<uint64_t>(value), contextId, coopKind,
                         scope);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevWaitSignal(
        int64_t comm, int32_t slotId, int64_t target, int32_t bits,
        int32_t contextId, int32_t coopKind, int32_t order) {
      flagcxDevWaitSignal(
          reinterpret_cast<const void *>(comm), static_cast<uint32_t>(slotId),
          static_cast<uint64_t>(target), bits, contextId, coopKind, order);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevWaitCounter(
        int64_t comm, int32_t slotId, int64_t target, int32_t bits,
        int32_t contextId, int32_t coopKind, int32_t order) {
      flagcxDevWaitCounter(
          reinterpret_cast<const void *>(comm), static_cast<uint32_t>(slotId),
          static_cast<uint64_t>(target), bits, contextId, coopKind, order);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevWaitSignalMeetShadow(
        int64_t comm, int32_t contextId, int32_t slotId, int32_t bits,
        int32_t coopKind, int32_t order) {
      flagcxDevWaitSignalMeetShadow(reinterpret_cast<const void *>(comm),
                                    contextId, static_cast<uint32_t>(slotId),
                                    bits, coopKind, order);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevPut(
        int64_t comm, int64_t dstMem, int64_t dstOffset, int64_t srcMem,
        int64_t srcOffset, int64_t bytes, int32_t teamKind, int32_t peer,
        int32_t contextId, int32_t coopKind, int32_t scope, int32_t order) {
      flagcxDevPut(reinterpret_cast<const void *>(comm),
                   reinterpret_cast<const void *>(dstMem), dstOffset,
                   reinterpret_cast<const void *>(srcMem), srcOffset, bytes,
                   teamKind, peer, contextId, coopKind, scope, order);
    }

extern "C" [aicore]
    __attribute__((always_inline)) void _mlir_ciface_flagcxDevGet(
        int64_t comm, int64_t srcMem, int64_t srcOffset, int64_t dstMem,
        int64_t dstOffset, int64_t bytes, int32_t teamKind, int32_t peer,
        int32_t contextId, int32_t coopKind, int32_t scope, int32_t order) {
      flagcxDevGet(reinterpret_cast<const void *>(comm),
                   reinterpret_cast<const void *>(srcMem), srcOffset,
                   reinterpret_cast<const void *>(dstMem), dstOffset, bytes,
                   teamKind, peer, contextId, coopKind, scope, order);
    }
