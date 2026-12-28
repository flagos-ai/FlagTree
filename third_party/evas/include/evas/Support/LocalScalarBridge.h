// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_SUPPORT_LOCALSCALARBRIDGE_H
#define EVAS_SUPPORT_LOCALSCALARBRIDGE_H

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"

namespace mlir::triton::evas {

// SDK address spaces, not cache-control flags. Changing a memref's space does
// not copy its contents. The scalar bridge uses explicitly allocated MM.
inline constexpr unsigned kLocalScalarMemorySpace = 3;

inline Value createLocalDescriptor(OpBuilder &builder, Location loc,
                                   Value local) {
  auto descriptorType = emitc::ArrayType::get({3}, builder.getI64Type());
  return builder.create<UnrealizedConversionCastOp>(loc, descriptorType, local)
      .getResult(0);
}

// Materialize into a real MM destination. Unlike to_buffer with a requested
// memory space, this also copies a DDR-backed tensor before MCU access. DPS
// bufferization can reuse this destination for a local producer.
inline Value createLocalScalarReadViaMM(OpBuilder &builder, Location loc,
                                        Value singleton, Type resultType,
                                        StringRef helper) {
  auto element = cast<RankedTensorType>(singleton.getType()).getElementType();
  auto type =
      MemRefType::get({1}, element, MemRefLayoutAttrInterface{},
                      builder.getI64IntegerAttr(kLocalScalarMemorySpace));
  Value local = builder.create<memref::AllocOp>(loc, type);
  // A producer may still be running on VE when TE starts this copy.
  builder.create<emitc::CallOpaqueOp>(loc, TypeRange{}, "FENCE_ALL",
                                      ValueRange{});
  builder.create<bufferization::MaterializeInDestinationOp>(
      loc, TypeRange{}, singleton, local, false, true);
  Value descriptor = createLocalDescriptor(builder, loc, local);
  return builder
      .create<emitc::CallOpaqueOp>(loc, TypeRange{resultType}, helper,
                                   ValueRange{descriptor})
      .getResult(0);
}

} // namespace mlir::triton::evas

#endif // EVAS_SUPPORT_LOCALSCALARBRIDGE_H
