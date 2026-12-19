#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "BufferOpsEmitter.h"

#include <limits>

using namespace triton::HCU;

namespace {

// HCU GFX9 128-bit buffer resource descriptor (V#) layout for supported HCU
// GFX9 targets (gfx928, gfx92a, gfx936, gfx938, gfx946):
//   Low 64-bit word (SQ_BUF_RSRC_WORD0..1):
//     bits [47:0]  (48 bits): base address
//     bits [63:48] (16 bits): stride and cache-swizzle control
//   High 64-bit word (SQ_BUF_RSRC_WORD2..3):
//     bits [31:0]  (32 bits): num_records in bytes
//     bits [63:32] (32 bits): resource flags (DST_SEL[11:0]=0,
//                             NUM_FORMAT[14:12]=7 (float),
//                             DATA_FORMAT[18:15]=4 (32-bit), TYPE[31:30]=0)
constexpr unsigned kGFX9BufferRsrcAddrSpace = 8;
constexpr unsigned kGFX9BufferRsrcBitWidth = 128;
constexpr unsigned kGFX9BaseAddrBitWidth = 48;
constexpr uint64_t kGFX9BaseAddrMask =
    (uint64_t{1} << kGFX9BaseAddrBitWidth) - 1;
constexpr unsigned kGFX9StrideBitWidth = 16;
constexpr unsigned kGFX9StrideShift = kGFX9BaseAddrBitWidth;
constexpr unsigned kGFX9NumRecordsBitWidth = 32;
constexpr unsigned kGFX9FlagsBitWidth = 32;
constexpr unsigned kGFX9FlagsShift = kGFX9NumRecordsBitWidth;
constexpr uint32_t kGFX9NumFormatShift = 12;
constexpr uint32_t kGFX9NumFormatFloat = 7;
constexpr uint32_t kGFX9DataFormatShift = 15;
constexpr uint32_t kGFX9DataFormat32Bit = 4;
constexpr uint32_t kGFX9DefaultBufferFlags =
    (kGFX9NumFormatFloat << kGFX9NumFormatShift) |
    (kGFX9DataFormat32Bit << kGFX9DataFormatShift);
constexpr uint32_t kGFX9DefaultNumRecordsBytes =
    static_cast<uint32_t>(std::numeric_limits<int32_t>::max() - 1);

static_assert(kGFX9BaseAddrBitWidth + kGFX9StrideBitWidth == 64,
              "GFX9 buffer descriptor low word must be 64 bits");
static_assert(kGFX9NumRecordsBitWidth + kGFX9FlagsBitWidth == 64,
              "GFX9 buffer descriptor high word must be 64 bits");

bool supportsGFX9BufferResourceDescriptor(const TargetInfo &targetInfo) {
  switch (targetInfo.getGPUKind()) {
  case llvm::AMDGPU::GK_GFX928: /* ZD */
  case llvm::AMDGPU::GK_GFX92A: /* YY */
  case llvm::AMDGPU::GK_GFX936: /* BMZ */
  case llvm::AMDGPU::GK_GFX938: /* NMZ */
  case llvm::AMDGPU::GK_GFX946: /* SB */
    return true;
  default:
    return false;
  }
}

// Utility function to determine if a scalar/tensor value is zero
bool isZero(Value v) {
  if (auto constantOp = v.getDefiningOp<LLVM::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(constantOp.getValue()))
      return attr.getValue().isZero();
    if (auto attr = dyn_cast<FloatAttr>(constantOp.getValue()))
      return attr.getValue().isZero();
    if (auto denseAttr =
            dyn_cast<DenseFPElementsAttr>(constantOp.getValueAttr()))
      return denseAttr.isSplat() && denseAttr.getSplatValue<APFloat>().isZero();
    if (auto denseAttr =
            dyn_cast<DenseIntElementsAttr>(constantOp.getValueAttr()))
      return denseAttr.isSplat() && denseAttr.getSplatValue<APInt>().isZero();
  }
  return false;
}
} // namespace

namespace mlir::LLVM::HCU {
BufferEmitter::BufferEmitter(RewriterBase &rw, Location loc, TargetInfo ti)
    : rewriter(rw), loc(loc), targetInfo(ti) {}

Value BufferEmitter::createResourceDescriptor(Value basePtr,
                                              Value blockStride) {
  (void)blockStride;
  if (!supportsGFX9BufferResourceDescriptor(targetInfo)) {
    emitError(loc)
        << "native GFX9 addrspace(8) buffer resource descriptor is only "
           "supported on HCU GFX9 targets (gfx928, gfx92a, gfx936, gfx938, "
           "gfx946), got '"
        << targetInfo.getArch() << "'";
    return Value{};
  }

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value stride = b.int_val(kGFX9StrideBitWidth, 0);
#if 0
  // Turn off cache-swizzling for the time being while we are figuring out
  // how to safely use it on HCU GFX9 targets.
  if (blockStride) {
    Value enableSwizzle = b.int_val(kGFX9StrideBitWidth, 16384);
    Value mask14b = b.int_val(kGFX9StrideBitWidth, 16383);
    // Cache swizzle supports only upto 8k stride. Also simply swizzling the
    // largest available stride (8k) doesn't help those unsupported large
    // stride. Especially better to avoid using the stride which is 2^N when
    // N>13, e.g. by add padding to the buffer.
    Value stride16b =
        LLVM::TruncOp::create(rewriter, loc, i16_ty, blockStride);
    Value strideSat = LLVM::AndOp::create(rewriter, loc, stride16b, mask14b);
    // stride[13:0] = swizzling stride
    // stride[14] = swizzle enabling bit
    stride = LLVM::OrOp::create(rewriter, loc, enableSwizzle, strideSat);
  }
#endif

  // Bundled FlagTree LLVM and DTK clang disagree on the num_records integer
  // bit-width of llvm.amdgcn.make.buffer.rsrc (i64 vs. i32). Both accept the
  // native 128-bit GFX9 descriptor in address space 8.
  Value base =
      b.and_(b.ptrtoint(i64_ty, basePtr), b.i64_val(kGFX9BaseAddrMask));
  Value baseAndStride =
      b.or_(base, b.shl(b.zext(i64_ty, stride), b.i64_val(kGFX9StrideShift)));
  constexpr uint64_t extentAndFlags =
      (uint64_t{kGFX9DefaultBufferFlags} << kGFX9FlagsShift) |
      uint64_t{kGFX9DefaultNumRecordsBytes};
  Value words =
      packLLVector(loc, {baseAndStride, b.i64_val(extentAndFlags)}, rewriter);
  Value descriptor =
      b.bitcast(words, rewriter.getIntegerType(kGFX9BufferRsrcBitWidth));
  Type rsrcType = LLVM::LLVMPointerType::get(rewriter.getContext(),
                                             kGFX9BufferRsrcAddrSpace);
  return b.inttoptr(rsrcType, descriptor);
}

Value BufferEmitter::emitLoad(Type type, Value rsrcDesc, Value offset,
                              Value pred, Value falseVal,
                              triton::CacheModifier cm) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value, 6> args;
  fillCommonArgs(type, rsrcDesc, offset, pred, cm, /*isBufferLoad=*/true, args);
  Type bufferType = getBufferOpType(type, false);
  Value data = ROCDL::RawPtrBufferLoadOp::create(
      rewriter, loc, bufferType, args, ArrayRef<NamedAttribute>());
  data = b.bitcast(data, type);
  if (!isZero(falseVal))
    data = b.select(pred, data, falseVal);
  return data;
}

ROCDL::RawPtrBufferLoadLdsOp
BufferEmitter::emitLoadToLds(Type type, Value byteWidth, Value rsrcDesc,
                             Value offset, Value dst, Value pred,
                             triton::CacheModifier cm) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value, 6> commonArgs;
  fillCommonArgs(type, rsrcDesc, offset, pred, cm, /*isBufferLoad=*/true,
                 commonArgs);
  Type bufferType = getBufferOpType(type, false);
  return ROCDL::RawPtrBufferLoadLdsOp::create(
      rewriter, loc, TypeRange{},
      ValueRange{
          commonArgs[0], // Buffer descriptor
          dst,           // LDS base ptr
          byteWidth,     // Instr size
          commonArgs[1], // Buffer offset
          b.i32_val(0),  // LDS offset
          commonArgs[2], // Instruction offset
          commonArgs[3], // AUX
      },
      ArrayRef<NamedAttribute>());
}

Value BufferEmitter::emitAtomicCAS(Type type, Value rsrcDesc, Value offset,
                                   Value casCmpVal, Value casStoreVal,
                                   Value pred, bool hasUsers) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  VectorType storeVecTy = cast<VectorType>(casStoreVal.getType());
  VectorType cmpVecTy = cast<VectorType>(casCmpVal.getType());
  Type bufferType = getBufferOpType(type, true);
  if (storeVecTy != bufferType)
    casStoreVal = b.bitcast(casStoreVal, bufferType);
  if (cmpVecTy != bufferType)
    casCmpVal = b.bitcast(casCmpVal, bufferType);
  // Note: rocdl.raw.ptr.buffer.atomic.cmpswap expects
  // val to be before cmp in the arg list. This is
  // the opposite of the order in tl.atomic_cmpxchg
  // and hcug.buffer_atomic_cas
  SmallVector<Value, 6> args{casStoreVal, casCmpVal};
  fillCommonArgsAtomics(type, rsrcDesc, offset, pred, hasUsers, args);

  Value data = ROCDL::RawPtrBufferAtomicCmpSwap::create(
      rewriter, loc, bufferType, args, ArrayRef<NamedAttribute>());
  data = b.bitcast(data, type);
  return data;
}

Value BufferEmitter::emitAtomicRMW(RMWOp rmwType, Type type, Value rsrcDesc,
                                   Value offset, Value data, Value pred,
                                   bool hasUsers) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  VectorType vecTy = cast<VectorType>(data.getType());
  Type bufferType = getBufferOpType(type, true);
  if (vecTy != bufferType)
    data = b.bitcast(data, bufferType);

  SmallVector<Value, 6> args{data};
  fillCommonArgsAtomics(type, rsrcDesc, offset, pred, hasUsers, args);

  // TODO:
  //   The ops in ROCDL (e.g., RawPtrBufferAtomicFaddOp) have no return value,
  //   but they lower to instrinsics that can return values. This causes the
  //   LLVM verifier to fail. When this is fixed, the ROCDL ops should be used
  //   here.
  auto rmwOpStr = stringifyRMWOp(rmwType).str();
  auto instrinsic = "llvm.amdgcn.raw.ptr.buffer.atomic." + rmwOpStr;
  auto bufferAtomicRMW = LLVM::createLLVMIntrinsicCallOp(
      rewriter, loc, instrinsic, bufferType, args);

  return b.bitcast(bufferAtomicRMW.getResult(0), type);
}

void BufferEmitter::emitStore(Value rsrcDesc, Value offset, Value data,
                              Value pred, triton::CacheModifier cm) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  VectorType vecTy = cast<VectorType>(data.getType());
  Type bufferType = getBufferOpType(vecTy, false);
  if (vecTy != bufferType)
    data = b.bitcast(data, bufferType);
  SmallVector<Value, 6> args{data};
  fillCommonArgs(vecTy, rsrcDesc, offset, pred, cm, /*isBufferLoad=*/false,
                 args);
  ROCDL::RawPtrBufferStoreOp::create(rewriter, loc, TypeRange{}, args,
                                     ArrayRef<NamedAttribute>());
}

Type BufferEmitter::getBufferOpType(Type type, bool atomicsOp) {
  int64_t vecSize = 1;
  Type elementType = type;
  if (auto vecType = dyn_cast<VectorType>(type)) {
    vecSize = vecType.getNumElements();
    elementType = vecType.getElementType();
  }

  const int valueElemNBits = std::max(8u, elementType.getIntOrFloatBitWidth());
  const size_t totalWidthBits = valueElemNBits * vecSize;

  Type bufferElementType = elementType;
  // We don't want to cast from bf16 if we are emitting buffer atomics
  if (elementType.isBF16() && !atomicsOp) {
    bufferElementType = rewriter.getI16Type();
  }

  // If we are dealing with a subword type (e.g., i8 or f16) but we
  // still need multiple words, then pack the subwords into 32bit integers
  // and update the vector length and the type
  // We never need to pack for buffer atomics because we ensure
  // 1) We can always emit a 32-bit / 64-bit atomics op
  // 2) For tensors of 16-bit values that the values are contiguous
  int64_t bufferVecSize = vecSize;
  if (valueElemNBits < 32 && !atomicsOp) {
    if (totalWidthBits > 32) {
      bufferElementType = rewriter.getI32Type();
      bufferVecSize = totalWidthBits / 32;
    } else {
      bufferElementType = rewriter.getIntegerType(totalWidthBits);
      bufferVecSize = 1;
    }
  }

  // This is the buffer type that the buffer operation will use. It
  // will be bitcast-able to the original type. So if the types
  // ended up different, we simply have to emit a `bitcastOp` to convert
  Type bufferType = type;
  if (bufferVecSize != vecSize || bufferElementType != elementType)
    bufferType = VectorType::get(bufferVecSize, bufferElementType);
  if (bufferVecSize == 1)
    bufferType = getElementTypeOrSelf(bufferType);

  return bufferType;
}

void BufferEmitter::fillCommonArgs(Type type, Value rsrcDesc,
                                   Value vOffsetElems, Value pred,
                                   triton::CacheModifier cm, bool isBufferLoad,
                                   SmallVector<Value> &args) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // 1. Create the (masked) offset
  Type elementType = getElementTypeOrSelf(type);
  const int valueElemNBits = std::max(8u, elementType.getIntOrFloatBitWidth());
  const int elementByteWidth = valueElemNBits / 8;
  // Please note: the index passed is not in bytes, but in number of elements
  // In order to pass the index to the buffer operation, we need to convert in
  // bytes (i.e., we need to multiply by `elementByteWidth`)
  // HCU : modify to compatible with HCU llvm.
  // Value vOffsetOutOfBunds = b.int_val(
  //     32, static_cast<int>(std::numeric_limits<int>::max() + int64_t(1)));
  Value vOffsetOutOfBunds = b.int_val(32, -8);
  Value vOffsetBytes = b.mul(b.int_val(32, elementByteWidth), vOffsetElems);
  Value maskedOffsetBytes = b.select(pred, vOffsetBytes, vOffsetOutOfBunds);

  // 2. Set the sgprOffset to 0
  Value sgprOffset = b.int_val(32, 0);

  // 3. Create the cache modifiers word
  int32_t aux =
      getCtrlBitsForCacheModifierOnTarget(cm, isBufferLoad, targetInfo);
  Value cacheModifiers = b.int_val(32, aux);

  // 4. Add the arguments
  args.push_back(rsrcDesc);
  args.push_back(maskedOffsetBytes);
  args.push_back(sgprOffset);
  args.push_back(cacheModifiers);
}

void BufferEmitter::fillCommonArgsAtomics(Type type, Value rsrcDesc,
                                          Value vOffsetElems, Value pred,
                                          bool hasUsers,
                                          SmallVector<Value> &args) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // 1. Create the (masked) offset
  Type elementType = getElementTypeOrSelf(type);
  const int valueElemNBits = std::max(8u, elementType.getIntOrFloatBitWidth());
  const int elementByteWidth = valueElemNBits / 8;
  // Please note: the index passed is not in bytes, but in number of elements
  // In order to pass the index to the buffer operation, we need to convert in
  // bytes (i.e., we need to multiply by `elementByteWidth`)
  // HCU : modify to compatible with HCU llvm.
  // Value vOffsetOutOfBunds = b.int_val(
  //     32, static_cast<int>(std::numeric_limits<int>::max() + int64_t(1)));
  Value vOffsetOutOfBunds = b.int_val(32, -8);
  Value vOffsetBytes = b.mul(b.int_val(32, elementByteWidth), vOffsetElems);
  Value maskedOffsetBytes = b.select(pred, vOffsetBytes, vOffsetOutOfBunds);

  // 2. Set the sgprOffset to 0
  Value sgprOffset = b.int_val(32, 0);

  // 3. Create the cache modifiers word
  int32_t aux = 0;
  if (hasUsers)
    aux = getCtrlBitsForBufferAtomicsOnGFX_942_950(/*setSC0*/ true,
                                                   /*setSC1*/ false,
                                                   /*setNT*/ false);
  else
    aux = getCtrlBitsForBufferAtomicsOnGFX_942_950(
        /*setSC0*/ false, /*setSC1*/ false, /*setNT*/ false);

  Value cacheModifiers = b.int_val(32, aux);

  // 4. Add the arguments
  args.push_back(rsrcDesc);
  args.push_back(maskedOffsetBytes);
  args.push_back(sgprOffset);
  args.push_back(cacheModifiers);
}

} // namespace mlir::LLVM::HCU
