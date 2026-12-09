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

#include "IR/Dialect.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include <cstdint>

#include <cstdint>

namespace mlir::triton::tle {
using namespace mlir;

LLVM::CallOp getLocalPeFuncCall(mlir::Location loc,
                                ConversionPatternRewriter &rewriter,
                                Value memPtrInt, unsigned ptrAddressSpace = 1,
                                unsigned srcPtrAddressSpace = 1);

LLVM::CallOp getWorldRankFuncCall(mlir::Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  Value memPtrInt,
                                  unsigned ptrAddressSpace = 1,
                                  unsigned srcPtrAddressSpace = 1);

LLVM::CallOp getNumPesFunCall(mlir::Location loc,
                              ConversionPatternRewriter &rewriter,
                              Value memPtrInt, unsigned ptrAddressSpace = 1,
                              unsigned srcPtrAddressSpace = 1);

LLVM::CallOp getUnifiedBarrierFuncCall(
    mlir::Location loc, ConversionPatternRewriter &rewriter, Value comm,
    int32_t teamKind, int32_t barrierIndex, int32_t contextId, int32_t coopKind,
    int32_t order, int32_t scope, llvm::StringRef barrierType,
    unsigned ptrAddressSpace = 1, bool collectiveFence = false,
    unsigned srcPtrAddressSpace = 1);

LLVM::CallOp getSignalFuncCall(mlir::Location loc,
                               ConversionPatternRewriter &rewriter, Value comm,
                               Value peer, Value slotId, Value value,
                               uint32_t contextId, FlagCXTeamKind teamKind,
                               FlagCXCoopKind coopKind, SignalOpKind signalOp,
                               SyncScope scope, unsigned ptrAddressSpace = 1,
                               bool collectiveFence = false,
                               unsigned srcPtrAddressSpace = 1);

LLVM::CallOp getDevNetWaitFuncCallByKind(
    mlir::Location loc, ConversionPatternRewriter &rewriter, Value comm,
    Value slot_id, SignalWaitKind wait_kind, std::optional<Value> target,
    FlagCXCoopKind coop_kind, uint32_t contextId, MemoryOrder order,
    unsigned ptrAddressSpace = 1, bool collectiveFence = false,
    unsigned srcPtrAddressSpace = 1);

} // namespace mlir::triton::tle
