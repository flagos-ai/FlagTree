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

#include "tle/utils/include/Protocol.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::tle::protocol {
namespace signature {

// Both tensors and memory descriptors use the same flattened buffer layout.
static Protocol::Result expandBuffer(TritonOpBuilder &builder, TypeRange &tgts,
                                     Value src, size_t rank) {
  const size_t count = 3 + 2 * rank;
  if (tgts.size() < count)
    return failure();

  auto allocated = dyn_cast<LLVM::LLVMPointerType>(tgts[0]);
  auto aligned = dyn_cast<LLVM::LLVMPointerType>(tgts[1]);
  if (!allocated || !aligned)
    return failure();
  for (size_t i = 2; i < count; ++i)
    if (!tgts[i].isInteger(64))
      return failure();

  SmallVector<Value> fields;
  fields.push_back(builder.create<ExtractAllocatedPtrOp>(allocated, src));
  fields.push_back(builder.create<ExtractAlignedPtrOp>(aligned, src));
  fields.push_back(builder.create<ExtractOffsetOp>(src));
  auto sizes = builder.create<ExtractSizesOp>(rank, src);
  auto strides = builder.create<ExtractStridesOp>(rank, src);
  llvm::append_range(fields, sizes.getResults());
  llvm::append_range(fields, strides.getResults());
  tgts = tgts.drop_front(count);
  return fields;
}

Protocol::Result RankedTensor::apply(TritonOpBuilder &builder, TypeRange &tgts,
                                     TypedValue<Source> src) {
  return expandBuffer(builder, tgts, src, src.getType().getRank());
}

Protocol::Result MemDesc::apply(TritonOpBuilder &builder, TypeRange &tgts,
                                TypedValue<Source> src) {
  return expandBuffer(builder, tgts, src, src.getType().getShape().size());
}

Protocol::Result Pointer::apply(TritonOpBuilder &builder, TypeRange &tgts,
                                TypedValue<Source> src) {
  if (tgts.empty())
    return failure();
  auto ptr = dyn_cast<LLVM::LLVMPointerType>(tgts.front());
  if (!ptr)
    return failure();
  tgts = tgts.drop_front();
  return SmallVector<Value>{builder.create<ExtractPtrOp>(ptr, src)};
}

} // namespace signature

static LogicalResult
collectStructFields(LLVM::LLVMStructType type,
                    SmallVectorImpl<int64_t> &curPath,
                    SmallVectorImpl<Type> &fields,
                    SmallVectorImpl<SmallVector<int64_t>> &paths) {
  if (type.isOpaque())
    return failure();
  for (auto [index, field] : llvm::enumerate(type.getBody())) {
    curPath.push_back(index);
    if (auto nested = dyn_cast<LLVM::LLVMStructType>(field)) {
      if (failed(collectStructFields(nested, curPath, fields, paths)))
        return failure();
    } else {
      fields.push_back(field);
      paths.emplace_back(curPath.begin(), curPath.end());
    }
    curPath.pop_back();
  }
  return success();
}

Protocol::Result ret::LLVMStructure::apply(TritonOpBuilder &builder,
                                           TypeRange &tgts,
                                           TypedValue<Source> src) {
  if (tgts.empty())
    return failure();

  Type tgt = tgts.front();
  size_t rank;
  if (auto tensor = dyn_cast<RankedTensorType>(tgt))
    rank = tensor.getRank();
  else if (auto memdesc = dyn_cast<ttg::MemDescType>(tgt))
    rank = memdesc.getShape().size();
  else
    return failure();

  SmallVector<Type, 5> fields;
  SmallVector<SmallVector<int64_t>, 5> paths;
  SmallVector<int64_t> path;
  if (failed(collectStructFields(src.getType(), path, fields, paths)))
    return failure();

  if (fields.size() != 5 || !isa<LLVM::LLVMPointerType>(fields[0]) ||
      !isa<LLVM::LLVMPointerType>(fields[1]) || !fields[2].isInteger(64))
    return failure();
  for (Type field : ArrayRef<Type>(fields).take_back(2)) {
    auto array = dyn_cast<LLVM::LLVMArrayType>(field);
    if (!array || !array.getElementType().isInteger(64) ||
        array.getNumElements() != rank)
      return failure();
  }

  Value descriptor = src;
  if (src.getType().getBody() != ArrayRef<Type>(fields)) {
    auto flatType = LLVM::LLVMStructType::getLiteral(src.getContext(), fields);
    descriptor = builder.create<LLVM::PoisonOp>(flatType);
    int64_t index = 0;
    for (const auto &indices : paths) {
      Value field = builder.create<LLVM::ExtractValueOp>(src, indices);
      descriptor = builder.create<LLVM::InsertValueOp>(
          flatType, descriptor, field, ArrayRef<int64_t>{index++});
    }
  }

  tgts = tgts.drop_front();
  return SmallVector<Value>{builder.create<PackOp>(tgt, descriptor)};
}

} // namespace mlir::triton::tle::protocol
