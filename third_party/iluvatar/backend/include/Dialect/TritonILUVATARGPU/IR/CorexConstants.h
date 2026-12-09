#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCONSTANTS_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCONSTANTS_H_

namespace mlir::triton::gpu {

// ---------------------------------------------------------------------------
// TCU tile geometry
// ---------------------------------------------------------------------------

constexpr unsigned kTcuTileElems = 16;

// ---------------------------------------------------------------------------
// SME global->shared tile geometry
// ---------------------------------------------------------------------------
//
constexpr unsigned kSmeTileRows = 16;
constexpr unsigned kSmeTileContigBytes = 64;

constexpr unsigned kSmeTileContigBits = kSmeTileContigBytes * 8;
static_assert(kSmeTileContigBits == 512, "SME tile contiguous row is 512 bit");

constexpr unsigned kSmeThreadsPerWarpContig = 4;
constexpr unsigned kSmeThreadsPerWarpStrided = 16;

// ---------------------------------------------------------------------------
// operand encoding of the `llvm.bi.sl.waitcnt` intrinsic
// ---------------------------------------------------------------------------
//
constexpr long long kCorexWaitLmQueue = 1 << 2;  // regular shared-memory stores
constexpr long long kCorexWaitG2SQueue = 1 << 3; // SME global->shared
constexpr int kCorexWaitCountShift = 23;

inline long long corexWaitCnt(long long queueMask, unsigned outstanding) {
  return queueMask |
         (static_cast<long long>(outstanding) << kCorexWaitCountShift);
}

// ---------------------------------------------------------------------------
// load/store intrinsic hint fields
// ---------------------------------------------------------------------------

constexpr int kCorexLoadKopCacheAll = 0;

} // namespace mlir::triton::gpu

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCONSTANTS_H_
