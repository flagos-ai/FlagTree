//===- TileSimdDist.cpp - CommonIR SIMD distribution hint metadata ---------===//

#include "TileSimdDist.h"
#include "TileSimdUtils.h"
#include "ascend/include/CommonIRToHIVM/SimdScopeUtils.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::triton::simd_scope {
namespace {
using hivmave::LoadDist;
using hivmave::StoreDist;

#define LOAD_DIST_FULL(name, pattern, bits, readBits, oneElem, block)          \
  {name, DistSide::Load, true, false, oneElem, block, bits, readBits,          \
   pattern, std::nullopt}
#define LOAD_DIST_UNSUPPORTED(name, pattern, multi)                            \
  {name, DistSide::Load, false, multi, false, false, std::nullopt, 0,          \
   std::optional<LoadDist>(pattern), std::nullopt}
#define STORE_DIST_FULL(name, pattern, bits, oneElem)                          \
  {name, DistSide::Store, true, false, oneElem, false, bits, 0, std::nullopt,  \
   pattern}
#define STORE_DIST_UNSUPPORTED(name, pattern)                                  \
  {name, DistSide::Store, false, false, false, false, std::nullopt, 0,         \
   std::nullopt, std::optional<StoreDist>(pattern)}

const DistInfo kDistTable[] = {
    // Loads emitted by the direct hint path.
    LOAD_DIST_FULL("NORM", LoadDist::NORM, std::nullopt, kVectorRegisterBits,
                   false, false),
    LOAD_DIST_FULL("BRC_B8", LoadDist::BRC_B8, 8, 8, true, false),
    LOAD_DIST_FULL("BRC_B16", LoadDist::BRC_B16, 16, 16, true, false),
    LOAD_DIST_FULL("BRC_B32", LoadDist::BRC_B32, 32, 32, true, false),
    LOAD_DIST_FULL("BRC_B64", LoadDist::BRC_B64, 64, 64, true, false),
    LOAD_DIST_FULL("E2B_B16", LoadDist::E2B_B16, 16, 256, false, true),
    LOAD_DIST_FULL("E2B_B32", LoadDist::E2B_B32, 32, 256, false, true),
    LOAD_DIST_FULL("BLK", LoadDist::BLK, std::nullopt, 256, false, true),
    LOAD_DIST_FULL("UNPK_B8", LoadDist::UNPK_B8, 8, 1024, false, false),
    LOAD_DIST_FULL("UNPK_B16", LoadDist::UNPK_B16, 16, 1024, false, false),
    LOAD_DIST_FULL("UNPK_B32", LoadDist::UNPK_B32, 32, 1024, false, false),
    LOAD_DIST_FULL("UNPK4_B8", LoadDist::UNPK4_B8, 8, 512, false, false),

    // Known load distributions the direct hint path does not support yet.
    LOAD_DIST_UNSUPPORTED("DINTLV_B8", LoadDist::DINTLV_B8, true),
    LOAD_DIST_UNSUPPORTED("DINTLV_B16", LoadDist::DINTLV_B16, true),
    LOAD_DIST_UNSUPPORTED("DINTLV_B32", LoadDist::DINTLV_B32, true),
    LOAD_DIST_UNSUPPORTED("BDINTLV", LoadDist::BDINTLV, false),
    LOAD_DIST_UNSUPPORTED("SPLT2CHN_B8", LoadDist::SPLT2CHN_B8, false),
    LOAD_DIST_UNSUPPORTED("SPLT2CHN_B16", LoadDist::SPLT2CHN_B16, false),
    LOAD_DIST_UNSUPPORTED("SPLT4CHN_B8", LoadDist::SPLT4CHN_B8, false),
    LOAD_DIST_UNSUPPORTED("US", LoadDist::US, false),
    LOAD_DIST_UNSUPPORTED("DS", LoadDist::DS, false),
    LOAD_DIST_UNSUPPORTED("US_B8", LoadDist::US_B8, false),
    LOAD_DIST_UNSUPPORTED("US_B16", LoadDist::US_B16, false),
    LOAD_DIST_UNSUPPORTED("DS_B8", LoadDist::DS_B8, false),
    LOAD_DIST_UNSUPPORTED("DS_B16", LoadDist::DS_B16, false),
    LOAD_DIST_UNSUPPORTED("PK", LoadDist::PK, false),

    // Stores emitted by the direct hint path.
    STORE_DIST_FULL("NORM_B8", StoreDist::NORM_B8, 8, false),
    STORE_DIST_FULL("NORM_B16", StoreDist::NORM_B16, 16, false),
    STORE_DIST_FULL("NORM_B32", StoreDist::NORM_B32, 32, false),
    STORE_DIST_FULL("NORM_B64", StoreDist::NORM_B64, 64, false),
    STORE_DIST_FULL("ONEPT_B8", StoreDist::ONEPT_B8, 8, true),
    STORE_DIST_FULL("ONEPT_B16", StoreDist::ONEPT_B16, 16, true),
    STORE_DIST_FULL("ONEPT_B32", StoreDist::ONEPT_B32, 32, true),
    STORE_DIST_FULL("ONEPT_B64", StoreDist::ONEPT_B64, 64, true),

    // Known store distributions needing layout normalization; not direct hints.
    STORE_DIST_UNSUPPORTED("PK_B16", StoreDist::PK_B16),
    STORE_DIST_UNSUPPORTED("PK_B32", StoreDist::PK_B32),
    STORE_DIST_UNSUPPORTED("PK_B64", StoreDist::PK_B64),
    STORE_DIST_UNSUPPORTED("PK4_B32", StoreDist::PK4_B32),
    STORE_DIST_UNSUPPORTED("INTLV_B8", StoreDist::INTLV_B8),
    STORE_DIST_UNSUPPORTED("INTLV_B16", StoreDist::INTLV_B16),
    STORE_DIST_UNSUPPORTED("INTLV_B32", StoreDist::INTLV_B32),
    STORE_DIST_UNSUPPORTED("MRG4CHN_B8", StoreDist::MRG4CHN_B8),
    STORE_DIST_UNSUPPORTED("MRG2CHN_B8", StoreDist::MRG2CHN_B8),
    STORE_DIST_UNSUPPORTED("MRG2CHN_B16", StoreDist::MRG2CHN_B16),
};

#undef LOAD_DIST_FULL
#undef LOAD_DIST_UNSUPPORTED
#undef STORE_DIST_FULL
#undef STORE_DIST_UNSUPPORTED

} // namespace

const DistInfo *lookupDistHint(StringRef name, DistSide side) {
  static const llvm::StringMap<const DistInfo *> loadMap = [] {
    llvm::StringMap<const DistInfo *> map;
    for (const DistInfo &info : kDistTable)
      if (info.side == DistSide::Load)
        map[info.name] = &info;
    return map;
  }();
  static const llvm::StringMap<const DistInfo *> storeMap = [] {
    llvm::StringMap<const DistInfo *> map;
    for (const DistInfo &info : kDistTable)
      if (info.side == DistSide::Store)
        map[info.name] = &info;
    return map;
  }();
  const auto &map = side == DistSide::Load ? loadMap : storeMap;
  auto it = map.find(name);
  return it == map.end() ? nullptr : it->second;
}

int64_t requiredLoadReadableBits(const DistInfo *info) {
  return info ? info->requiredReadBits : kVectorRegisterBits;
}

FailureOr<const DistInfo *> resolveDistHint(Operation *op, MemRefType tileType,
                                            StringAttr dist, DistSide side) {
  if (!dist)
    return nullptr;
  bool isLoad = side == DistSide::Load;
  StringRef name = dist.getValue();
  const DistInfo *info = lookupDistHint(name, side);
  if (!info) {
    DistSide otherSide = isLoad ? DistSide::Store : DistSide::Load;
    if (lookupDistHint(name, otherSide))
      return op->emitOpError()
             << "unknown dist hint '" << name << "' for "
             << (isLoad ? "tile.vload" : "tile.vstore") << "; it is a "
             << (isLoad ? "store" : "load") << " distribution, not a "
             << (isLoad ? "load" : "store") << " distribution";
    return op->emitOpError()
           << "unknown dist hint '" << name << "' for "
           << (isLoad ? "tile.vload" : "tile.vstore");
  }
  if (info->multiResult)
    return op->emitOpError()
           << "dist hint '" << name
           << "' is a two-register deinterleaving load and is not supported by "
              "the single-result hint path; use NORM plus tl.split instead";
  if (!info->supported) {
    if (isLoad)
      return op->emitOpError()
             << "dist hint '" << name
             << "' is not supported by TLE's direct hint path; supported load "
                "hints are NORM, BRC_*, E2B_B16/B32, BLK, and UNPK_*";
    return op->emitOpError()
           << "dist hint '" << name
           << "' is not supported by TLE's direct hint path; supported store "
              "hints are NORM_B* and ONEPT_B*";
  }
  int64_t elemBits = tileType.getElementTypeBitWidth();
  if (info->elemBits && *info->elemBits != elemBits)
    return op->emitOpError()
           << "dist hint '" << name << "' requires " << *info->elemBits
           << "-bit elements, but the tile element type is " << elemBits
           << " bits";
  if (info->oneElementTile && tileType.getNumElements() != 1)
    return op->emitOpError()
           << "dist hint '" << name << "' requires a one-element tile";
  if (info->blockOriented) {
    if (elemBits <= 0 || (32 * 8) % elemBits != 0)
      return op->emitOpError()
             << "dist hint '" << name
             << "' requires an element width dividing a 32-byte block";
    int64_t blockElements = (32 * 8) / elemBits;
    int64_t totalElements = tileType.getNumElements();
    if (totalElements % blockElements != 0 ||
        totalElements / blockElements > 8)
      return op->emitOpError()
             << "dist hint '" << name
             << "' requires a whole number of 32-byte blocks (at most 8)";
  }
  if (!isLoad && !hasContiguousLayout(tileType))
    return op->emitOpError()
           << "dist-hinted stores are not supported on strided tiles; use a "
              "plain tle.vstore so the backend can choose a stride-aware store";
  return info;
}

} // namespace mlir::triton::simd_scope
