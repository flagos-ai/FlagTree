// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_DIALECT_EVAS_IR_EVAS_H
#define EVAS_DIALECT_EVAS_IR_EVAS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "evas/Dialect/Evas/IR/EvasDialect.h.inc"

#define GET_OP_CLASSES
#include "evas/Dialect/Evas/IR/EvasOps.h.inc"

#endif // EVAS_DIALECT_EVAS_IR_EVAS_H
