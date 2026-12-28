#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCAPABILITIES_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCAPABILITIES_H_

namespace mlir::triton::gpu {

enum class CorexGeneration : int {
  Unknown = 0,
  MR = 1, // IVCore11
  QS = 2, // IVCore20
  CQ = 3, // IVCore30
};

constexpr unsigned corexVersionMajor(CorexGeneration gen) {
  return static_cast<unsigned>(gen);
}

constexpr CorexGeneration corexGenerationFromCapability(int computeCapability) {
  switch (computeCapability) {
  case 71:
    return CorexGeneration::MR;
  case 80:
    return CorexGeneration::QS;
  case 81:
    return CorexGeneration::CQ;
  default:
    return CorexGeneration::Unknown;
  }
}

constexpr bool isUnknown(CorexGeneration gen) {
  return gen == CorexGeneration::Unknown;
}
constexpr bool isMR(CorexGeneration gen) { return gen == CorexGeneration::MR; }
constexpr bool isQS(CorexGeneration gen) { return gen == CorexGeneration::QS; }
constexpr bool isCQ(CorexGeneration gen) { return gen == CorexGeneration::CQ; }

constexpr bool operator<(CorexGeneration a, CorexGeneration b) {
  return static_cast<int>(a) < static_cast<int>(b);
}
constexpr bool operator>(CorexGeneration a, CorexGeneration b) {
  return static_cast<int>(a) > static_cast<int>(b);
}
constexpr bool operator<=(CorexGeneration a, CorexGeneration b) {
  return static_cast<int>(a) <= static_cast<int>(b);
}
constexpr bool operator>=(CorexGeneration a, CorexGeneration b) {
  return static_cast<int>(a) >= static_cast<int>(b);
}

enum CorexLoadType : unsigned {
  CorexLoadNone = 0,    // normal (non-Corex) load
  CorexLoadSME = 1,     // MR: sme intrinsic
  CorexLoadAsyncCp = 2, // QS: async_cp intrinsic
};

// The tile addressing a layout for this generation carries. A generation with
// no tile load maps to CorexLoadNone, and an SME layout can never be built for
// it.
constexpr CorexLoadType corexDefaultTileLoad(CorexGeneration gen) {
  switch (gen) {
  case CorexGeneration::MR:
    return CorexLoadSME;
  case CorexGeneration::QS:
    return CorexLoadAsyncCp;
  case CorexGeneration::CQ:
  case CorexGeneration::Unknown:
    break;
  }
  return CorexLoadNone;
}

} // namespace mlir::triton::gpu

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_IR_COREXCAPABILITIES_H_
