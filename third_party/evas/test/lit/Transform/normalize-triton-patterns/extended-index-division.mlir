// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// Every i32 numerator, including INT_MIN, has the same signed quotient before
// extension when the divisor is positive and representable in signed i32.
// CHECK-LABEL: tt.func @tensor_index
// CHECK-SAME: %[[INPUT:.*]]: tensor<4xi32>
// CHECK: %[[DIVISOR:.*]] = arith.constant dense<128> : tensor<4xi32>
// CHECK: %[[QUOTIENT:.*]] = arith.divsi %[[INPUT]], %[[DIVISOR]] : tensor<4xi32>
// CHECK: %[[RESULT:.*]] = arith.extsi %[[QUOTIENT]] : tensor<4xi32> to tensor<4xi64>
// CHECK: tt.return %[[RESULT]]
module {
  tt.func @tensor_index(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<128> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: tt.func @scalar_index
// CHECK: arith.constant 2147483647 : i32
// CHECK: arith.divsi {{.*}} : i32
// CHECK: arith.extsi {{.*}} : i32 to i64
module {
  tt.func @scalar_index(%input: i32) -> i64 {
    %wide = arith.extsi %input : i32 to i64
    %divisor = arith.constant 2147483647 : i64
    %quotient = arith.divsi %wide, %divisor : i64
    tt.return %quotient : i64
  }
}

// -----

// CHECK-LABEL: tt.func @actual_wide_input
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @actual_wide_input(%input: tensor<4xi64>) -> tensor<4xi64> {
    %divisor = arith.constant dense<128> : tensor<4xi64>
    %quotient = arith.divsi %input, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// Unsigned i32 input can exceed INT_MAX; signed i32 division would be wrong.
// CHECK-LABEL: tt.func @unsigned_extension
// CHECK: arith.extui {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @unsigned_extension(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extui %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<128> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: tt.func @negative_divisor
// CHECK: arith.constant dense<-128> : tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @negative_divisor(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<-128> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: tt.func @wide_divisor
// CHECK: arith.constant dense<4294967296> : tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @wide_divisor(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<4294967296> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// The finite rule only accepts a positive splat, not a per-lane divisor.
// CHECK-LABEL: tt.func @varying_divisor
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @varying_divisor(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<[2, 4, 128, 255]> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// INT32_MIN / -1 is 2147483648 in i64; doing this division in i32 overflows.
// CHECK-LABEL: tt.func @negative_one
// CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: {{arith.(divsi|subi|muli)}} {{.*}} : tensor<4xi64>
module {
  tt.func @negative_one(%input: tensor<4xi32>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %divisor = arith.constant dense<-1> : tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}

// -----

// CHECK-LABEL: tt.func @dynamic_divisor
// CHECK: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
module {
  tt.func @dynamic_divisor(%input: tensor<4xi32>, %divisor: tensor<4xi64>) -> tensor<4xi64> {
    %wide = arith.extsi %input : tensor<4xi32> to tensor<4xi64>
    %quotient = arith.divsi %wide, %divisor : tensor<4xi64>
    tt.return %quotient : tensor<4xi64>
  }
}
