/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TLE_CONVERSION_FLAGCX_POINTER_TO_LLVM_H
#define TLE_CONVERSION_FLAGCX_POINTER_TO_LLVM_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "tle/dialect/include/Tools/FlagcxPointerAccess.h"
#include "tle/dialect/include/Tools/FlagcxRange.h"

namespace mlir::triton::flagcx {

inline FailureOr<LLVM::LLVMFuncOp> getOrDeclare(Operation *op, StringRef name,
                                                LLVM::LLVMFunctionType type,
                                                ConversionPatternRewriter &r) {
  auto mod = op->getParentOfType<ModuleOp>();
  if (!mod)
    return r.notifyMatchFailure(op, "expected a parent module");
  if (auto *symbol = mod.lookupSymbol(name)) {
    auto func = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    if (!func || func.getFunctionType() != type) {
      op->emitOpError() << "FlagCX device signature mismatch for " << name;
      return failure();
    }
    return func;
  }
  OpBuilder::InsertionGuard guard(r);
  r.setInsertionPointToStart(mod.getBody());
  return r.create<LLVM::LLVMFuncOp>(op->getLoc(), name, type);
}

// One unsigned comparison rejects both negative and overflowing offsets.
inline Value fitsBytes(ConversionPatternRewriter &r, Location loc, Value count,
                       int64_t width, bool signedOffset = false) {
  Value limit = r.create<LLVM::ConstantOp>(loc, r.getI64Type(),
                                           elementLimit(width, signedOffset));
  return r.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule, count, limit);
}

inline Value toBytes(ConversionPatternRewriter &r, Location loc, Value count,
                     int64_t width) {
  if (width == 1)
    return count;
  Value scale = r.create<LLVM::ConstantOp>(loc, r.getI64Type(), width);
  return r.create<LLVM::MulOp>(loc, count, scale);
}

// CUDA, HCU and MUSA use generic pointers at the C boundary. CoreX and XPU
// use AS1 throughout. A failed dynamic conversion is a null mapping and
// must not issue a lookup at the wrapped offset.
inline FailureOr<Value> lowerPointer(Operation *op, Value mem, Value offset,
                                     Value peer, unsigned abiSpace,
                                     ConversionPatternRewriter &r,
                                     bool signedOffset = false) {
  auto access = op->getAttrOfType<IntegerAttr>(accessAttr);
  if (!access || !mem || !mem.getType().isInteger(64) || !offset ||
      !offset.getType().isInteger(64) || !peer.getType().isInteger(32))
    return r.notifyMatchFailure(
        op, "expected analyzed FlagCX pointer and scalar operands");
  auto loc = op->getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(r.getContext(), abiSpace);
  auto i32 = r.getI32Type();
  auto type =
      LLVM::LLVMFunctionType::get(ptrTy, {ptrTy, r.getI64Type(), i32, i32});
  auto func = getOrDeclare(op, "flagcxGetIntraPointerWithAccessC", type, r);
  if (failed(func))
    return failure();

  auto elem = cast<PointerType>(op->getResult(0).getType()).getPointeeType();
  int64_t width = elem.getIntOrFloatBitWidth() / 8;
  auto global = LLVM::LLVMPointerType::get(r.getContext(), 1);
  Value valid = fitsBytes(r, loc, offset, width, signedOffset);
  Value zero = r.create<LLVM::ConstantOp>(loc, r.getI64Type(), 0);
  Value hasMemory =
      r.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, mem, zero);
  valid = r.create<LLVM::AndOp>(loc, valid, hasMemory);
  Value nullPtr = r.create<LLVM::ZeroOp>(loc, global);
  Block *start = r.getInsertionBlock();
  Block *merge = r.splitBlock(start, r.getInsertionPoint());
  merge->addArgument(global, loc);
  Block *lookup = r.createBlock(merge);
  r.setInsertionPointToEnd(start);
  r.create<LLVM::CondBrOp>(loc, valid, lookup, ValueRange{}, merge,
                           ValueRange{nullPtr});
  r.setInsertionPointToStart(lookup);
  Value handle = r.create<LLVM::IntToPtrOp>(loc, ptrTy, mem);
  Value bytes = toBytes(r, loc, offset, width);
  Value mode = r.create<LLVM::ConstantOp>(loc, i32, access);
  Value result =
      r.create<LLVM::CallOp>(loc, *func, ValueRange{handle, bytes, peer, mode})
          .getResult();
  if (ptrTy != global)
    result = r.create<LLVM::AddrSpaceCastOp>(loc, global, result);
  r.create<LLVM::BrOp>(loc, ValueRange{result}, merge);
  r.setInsertionPointToStart(merge);
  return merge->getArgument(0);
}
} // namespace mlir::triton::flagcx
#endif
