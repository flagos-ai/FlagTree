// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// CHECK-LABEL: @select_pair
// CHECK-SAME: %[[MASK:.*]]: tensor<4xi1>, %[[A:.*]]: tensor<4xi32>, %[[B:.*]]: tensor<4xi32>
// CHECK: %[[SELECT:.*]] = arith.select %[[MASK]], %[[A]], %[[B]] : tensor<4xi1>, tensor<4xi32>
// CHECK: %[[WIDE:.*]] = arith.extsi %[[SELECT]] : tensor<4xi32> to tensor<4xi64>
// CHECK: tt.return %[[WIDE]]
module {
  tt.func @select_pair(%mask: tensor<4xi1>, %a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi64> {
    %a64 = arith.extsi %a : tensor<4xi32> to tensor<4xi64>
    %b64 = arith.extsi %b : tensor<4xi32> to tensor<4xi64>
    %value = arith.select %mask, %a64, %b64 : tensor<4xi1>, tensor<4xi64>
    tt.return %value : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: @minmax_pair
// CHECK: arith.minsi {{.*}} : tensor<4xi32>
// CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: arith.maxsi {{.*}} : tensor<4xi32>
// CHECK: arith.minui {{.*}} : tensor<4xi32>
// CHECK: arith.maxui {{.*}} : tensor<4xi32>
module {
  tt.func @minmax_pair(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) {
    %a64 = arith.extsi %a : tensor<4xi32> to tensor<4xi64>
    %b64 = arith.extsi %b : tensor<4xi32> to tensor<4xi64>
    %si_min = arith.minsi %a64, %b64 : tensor<4xi64>
    %si_max = arith.maxsi %a64, %b64 : tensor<4xi64>
    %ui_min = arith.minui %a64, %b64 : tensor<4xi64>
    %ui_max = arith.maxui %a64, %b64 : tensor<4xi64>
    tt.return %si_min, %si_max, %ui_min, %ui_max : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: @compare_pair
// CHECK-COUNT-6: arith.cmpi {{.*}} : tensor<4xi32>
module {
  tt.func @compare_pair(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
    %a64 = arith.extsi %a : tensor<4xi32> to tensor<4xi64>
    %b64 = arith.extsi %b : tensor<4xi32> to tensor<4xi64>
    %eq = arith.cmpi eq, %a64, %b64 : tensor<4xi64>
    %ne = arith.cmpi ne, %a64, %b64 : tensor<4xi64>
    %slt = arith.cmpi slt, %a64, %b64 : tensor<4xi64>
    %ult = arith.cmpi ult, %a64, %b64 : tensor<4xi64>
    %sge = arith.cmpi sge, %a64, %b64 : tensor<4xi64>
    %uge = arith.cmpi uge, %a64, %b64 : tensor<4xi64>
    tt.return %eq, %ne, %slt, %ult, %sge, %uge : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
  }
}

// -----

// CHECK-LABEL: @shape_selection_division
// CHECK: tt.splat {{.*}} : i32 -> tensor<1xi32>
// CHECK: tt.expand_dims {{.*}} : tensor<1xi32> -> tensor<1x1xi32>
// CHECK: tt.broadcast {{.*}} : tensor<1x1xi32> -> tensor<4x8xi32>
// CHECK: arith.select {{.*}} : tensor<4x8xi1>, tensor<4x8xi32>
// CHECK: arith.divsi {{.*}} : tensor<4x8xi32>
// CHECK: arith.extsi {{.*}} : tensor<4x8xi32> to tensor<4x8xi64>
module {
  tt.func @shape_selection_division(%x: i32, %mask: tensor<4x8xi1>) -> tensor<4x8xi64> {
    %wide = arith.extsi %x : i32 to i64
    %splat = tt.splat %wide : i64 -> tensor<1xi64>
    %expanded = tt.expand_dims %splat {axis = 1 : i32} : tensor<1xi64> -> tensor<1x1xi64>
    %broadcast = tt.broadcast %expanded : tensor<1x1xi64> -> tensor<4x8xi64>
    %zeros = arith.constant dense<0> : tensor<4x8xi64>
    %divisor = arith.constant dense<128> : tensor<4x8xi64>
    %selected = arith.select %mask, %broadcast, %zeros : tensor<4x8xi1>, tensor<4x8xi64>
    %result = arith.divsi %selected, %divisor : tensor<4x8xi64>
    tt.return %result : tensor<4x8xi64>
  }
}

// -----

// Genuine wide input must not be truncated just to fit the SDK.
// CHECK-LABEL: @wide_input
// CHECK: arith.select {{.*}} : i64
// CHECK: arith.minsi {{.*}} : i64
module {
  tt.func @wide_input(%mask: i1, %a: i64, %b: i32) -> (i64, i64) {
    %b64 = arith.extsi %b : i32 to i64
    %selected = arith.select %mask, %a, %b64 : i64
    %minimum = arith.minsi %a, %b64 : i64
    tt.return %selected, %minimum : i64, i64
  }
}

// -----

// u32 values above INT_MAX do not have a signed i32 representation in i64.
// CHECK-LABEL: @unsigned_extension
// CHECK: arith.extui {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  tt.func @unsigned_extension(%mask: tensor<4xi1>, %x: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extui %x : tensor<4xi32> to tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %value = arith.select %mask, %wide, %zero : tensor<4xi1>, tensor<4xi64>
    tt.return %value : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: @wide_constant
// CHECK: arith.constant 1099511627776 : i64
// CHECK: arith.select {{.*}} : i64
module {
  tt.func @wide_constant(%mask: i1, %x: i32) -> i64 {
    %wide = arith.extsi %x : i32 to i64
    %constant = arith.constant 1099511627776 : i64
    %value = arith.select %mask, %wide, %constant : i64
    tt.return %value : i64
  }
}
