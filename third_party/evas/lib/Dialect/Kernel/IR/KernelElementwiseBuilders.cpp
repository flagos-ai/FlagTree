// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelElementwiseBuilders.cpp - Elementwise builders ---------------===//

#include "evas/Dialect/Kernel/IR/Kernel.h"

#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/STLExtras.h"

#include <cassert>
#include <iterator>
#include <optional>

namespace mlir::kernel {

namespace {

using ElementwiseRegionBuilder = llvm::function_ref<void(
    ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
    function_ref<InFlightDiagnostic()>)>;

static void buildElementwiseRegion(OpBuilder &opBuilder, Region &region,
                                   TypeRange inputTypes, TypeRange outputTypes,
                                   ArrayRef<NamedAttribute> attrs,
                                   ElementwiseRegionBuilder regionBuilder) {
  assert(llvm::all_of(outputTypes, llvm::IsaPred<ShapedType>));

  SmallVector<Type, 8> argumentTypes;
  SmallVector<Location, 8> argumentLocations;
  for (TypeRange types : {inputTypes, outputTypes}) {
    for (Type type : types) {
      argumentTypes.push_back(isa<MemRefType, RankedTensorType>(type)
                                  ? getElementTypeOrSelf(type)
                                  : type);
      argumentLocations.push_back(opBuilder.getUnknownLoc());
    }
  }

  OpBuilder::InsertionGuard guard(opBuilder);
  Block *body =
      opBuilder.createBlock(&region, {}, argumentTypes, argumentLocations);
  opBuilder.setInsertionPointToStart(body);
  ImplicitLocOpBuilder builder(opBuilder.getUnknownLoc(), opBuilder);
  regionBuilder(builder, *body, attrs, /*emitError=*/{});
}

static void buildElementwiseOp(OpBuilder &builder, OperationState &state,
                               std::optional<TypeRange> resultTensorTypes,
                               ValueRange inputs, ValueRange outputs,
                               ArrayRef<NamedAttribute> attributes,
                               ElementwiseRegionBuilder regionBuilder) {
  SmallVector<Type> derivedResultTypes =
      resultTensorTypes.value_or(TypeRange());
  if (!resultTensorTypes)
    llvm::copy_if(outputs.getTypes(), std::back_inserter(derivedResultTypes),
                  llvm::IsaPred<RankedTensorType>);

  state.addOperands(inputs);
  state.addOperands(outputs);
  state.addTypes(derivedResultTypes);
  state.addAttributes(attributes);
  state.addAttribute(
      "operandSegmentSizes",
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(inputs.size()),
                                    static_cast<int32_t>(outputs.size())}));

  Region &region = *state.addRegion();
  buildElementwiseRegion(builder, region, TypeRange(inputs), TypeRange(outputs),
                         state.attributes.getAttrs(), regionBuilder);
}

} // namespace

} // namespace mlir::kernel

#define GET_OP_CLASSES
#include "evas/Dialect/Kernel/IR/KernelElementwiseOps.cpp.inc"
