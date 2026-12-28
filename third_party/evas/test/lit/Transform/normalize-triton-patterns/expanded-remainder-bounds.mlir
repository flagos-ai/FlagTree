// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// Keep the explicit quotient required by pointer analysis, but recover the
// signed remainder's bounds for subsequent wide offset arithmetic.
// CHECK-LABEL: func.func @expanded_remainder
// CHECK: arith.divsi {{.*}} : tensor<4xi32>
// CHECK: arith.subi {{.*}} : tensor<4xi32>
// CHECK: %[[SELECT:.*]] = arith.select {{.*}} : tensor<4xi1>, tensor<4xi32>
// CHECK: arith.extsi %[[SELECT]] : tensor<4xi32> to tensor<4xi64>
module {
  func.func @expanded_remainder(%x: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<8> : tensor<4xi32>
    %scale = arith.constant dense<9> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi32>
    %p = arith.muli %q, %d : tensor<4xi32>
    %r = arith.subi %x, %p : tensor<4xi32>
    %w = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %offset = arith.muli %w, %scale : tensor<4xi64>
    %selected = arith.select %mask, %offset, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}

// -----

// The multiplication's operands may be commuted.
// CHECK-LABEL: func.func @commuted
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi32>
module {
  func.func @commuted(%x: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<8> : tensor<4xi32>
    %scale = arith.constant dense<9> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi32>
    %p = arith.muli %d, %q : tensor<4xi32>
    %r = arith.subi %x, %p : tensor<4xi32>
    %w = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %offset = arith.muli %w, %scale : tensor<4xi64>
    %selected = arith.select %mask, %offset, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}

// -----

// A different dividend cannot establish remainder bounds for this subtraction.
// CHECK-LABEL: func.func @different_dividend
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  func.func @different_dividend(%x: tensor<4xi32>, %y: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<8> : tensor<4xi32>
    %scale = arith.constant dense<9> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %q = arith.divsi %y, %d : tensor<4xi32>
    %p = arith.muli %q, %d : tensor<4xi32>
    %r = arith.subi %x, %p : tensor<4xi32>
    %w = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %offset = arith.muli %w, %scale : tensor<4xi64>
    %selected = arith.select %mask, %offset, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}

// -----

// An unknown divisor does not match the positive constant proof.
// CHECK-LABEL: func.func @unknown_divisor
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  func.func @unknown_divisor(%x: tensor<4xi32>, %d: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %scale = arith.constant dense<9> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi32>
    %p = arith.muli %q, %d : tensor<4xi32>
    %r = arith.subi %x, %p : tensor<4xi32>
    %w = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %offset = arith.muli %w, %scale : tensor<4xi64>
    %selected = arith.select %mask, %offset, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}

// -----

// Genuine i64 inputs retain their wide arithmetic even if the remainder is small.
// CHECK-LABEL: func.func @wide_input
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  func.func @wide_input(%x: tensor<4xi64>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<8> : tensor<4xi64>
    %scale = arith.constant dense<9> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi64>
    %p = arith.muli %q, %d : tensor<4xi64>
    %r = arith.subi %x, %p : tensor<4xi64>
    %offset = arith.muli %r, %scale : tensor<4xi64>
    %selected = arith.select %mask, %offset, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}

// -----

// Unsupported wide divisions must not establish a narrow SDK select.
// CHECK-LABEL: func.func @zero_extended_word
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  func.func @zero_extended_word(%bits: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<3> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %x = arith.extui %bits : tensor<4xi32> to tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi64>
    %p = arith.muli %q, %d : tensor<4xi64>
    %r = arith.subi %x, %p : tensor<4xi64>
    %selected = arith.select %mask, %r, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}
// -----
// CHECK-LABEL: func.func @wide_divisor
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi64>
module {
  func.func @wide_divisor(%word: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4xi64> {
    %d = arith.constant dense<3000000000> : tensor<4xi64>
    %zero = arith.constant dense<0> : tensor<4xi64>
    %x = arith.extsi %word : tensor<4xi32> to tensor<4xi64>
    %q = arith.divsi %x, %d : tensor<4xi64>
    %p = arith.muli %q, %d : tensor<4xi64>
    %r = arith.subi %x, %p : tensor<4xi64>
    %selected = arith.select %mask, %r, %zero : tensor<4xi1>, tensor<4xi64>
    return %selected : tensor<4xi64>
  }
}
