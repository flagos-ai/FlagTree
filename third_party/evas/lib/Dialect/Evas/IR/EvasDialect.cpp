// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Dialect/Evas/IR/Evas.h"

#include "mlir/Transforms/InliningUtils.h"

#include "evas/Dialect/Evas/IR/EvasDialect.cpp.inc"

namespace mlir::triton::evas {

namespace {

struct EvasInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final {
    return true;
  }
};

} // namespace

void EvasDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "evas/Dialect/Evas/IR/EvasOps.cpp.inc"
      >();
  addInterfaces<EvasInlinerInterface>();
}

} // namespace mlir::triton::evas
