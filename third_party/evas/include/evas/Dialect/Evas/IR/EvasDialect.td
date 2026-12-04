// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_EVAS_DIALECT
#define EVAS_EVAS_DIALECT

include "mlir/IR/OpBase.td"

def Evas_Dialect : Dialect {
  let name = "evas";
  let cppNamespace = "::mlir::triton::evas";
  let description = [{
    Named compute ops that EVAS carries through TTIR untouched and lowers
    into SDK-compatible `kernel.*` operations.
  }];
  let dependentDialects = [];
  let usePropertiesForAttributes = 1;
}

#endif
