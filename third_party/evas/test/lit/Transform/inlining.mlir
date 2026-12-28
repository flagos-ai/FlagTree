// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -inline | FileCheck %s

module {
  // CHECK-LABEL: tt.func public @caller
  // CHECK-NOT: tt.call
  // CHECK: evas.topk
  // CHECK-NOT: tt.func private @topk_body
  tt.func public @caller(%arg0: tensor<8xf32>) -> (tensor<4xf32>, tensor<4xi32>) {
    %values, %indices = tt.call @topk_body(%arg0) : (tensor<8xf32>) -> (tensor<4xf32>, tensor<4xi32>)
    tt.return %values, %indices : tensor<4xf32>, tensor<4xi32>
  }

  tt.func private @topk_body(%arg0: tensor<8xf32>) -> (tensor<4xf32>, tensor<4xi32>) {
    %values, %indices = evas.topk %arg0 {dimension = 0 : i64, k = 4 : i64, largest = true} : tensor<8xf32> -> tensor<4xf32>, tensor<4xi32>
    tt.return %values, %indices : tensor<4xf32>, tensor<4xi32>
  }
}
