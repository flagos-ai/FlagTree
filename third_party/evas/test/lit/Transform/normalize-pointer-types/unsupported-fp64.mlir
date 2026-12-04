// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s

// CHECK-LABEL: tt.func public @unsupported_f64(
// CHECK-NOT: arith.divsi
// CHECK-NOT: tt.ptr_to_int
// CHECK: tt.bitcast {{.*}} : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f64>>
module {
  tt.func public @unsupported_f64(%base: !tt.ptr<i8>, %unknown: tensor<4xi32>) {
    %one = arith.constant dense<1> : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %two : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %cast = tt.bitcast %pa : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f64>>
    %v = tt.load %cast : tensor<4x!tt.ptr<f64>>
    tt.return
  }
}
