// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// The active branch proves 0 <= local < 16. An i64 batch offset plus a
// constant range therefore has an exact i32 representation.
// CHECK-LABEL: @guarded_program_offset
// CHECK: scf.if
// CHECK: arith.muli {{.*}} : i32
// CHECK: arith.addi {{.*}} : tensor<64xi32>
// CHECK: arith.select {{.*}} : tensor<64xi1>, tensor<64xi32>
// CHECK: arith.extsi {{.*}} : tensor<64xi32> to tensor<64xi64>
module {
  tt.func @guarded_program_offset(%mask: tensor<64xi1>) -> tensor<64xi64> {
    %c2 = arith.constant 2 : i32
    %c16 = arith.constant 16 : i32
    %c256 = arith.constant 256 : i64
    %zero = arith.constant dense<0> : tensor<64xi64>
    %pid = tt.get_program_id x : i32
    %grid = tt.get_num_programs x : i32
    %half = arith.divsi %grid, %c2 : i32
    %local = arith.remsi %pid, %half : i32
    %condition = arith.cmpi slt, %local, %c16 : i32
    %result = scf.if %condition -> tensor<64xi64> {
      %batch = arith.divsi %local, %c16 : i32
      %batch64 = arith.extsi %batch : i32 to i64
      %base = arith.muli %batch64, %c256 : i64
      %base_tensor = tt.splat %base : i64 -> tensor<64xi64>
      %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
      %wide_range = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
      %offsets = arith.addi %base_tensor, %wide_range : tensor<64xi64>
      %selected = arith.select %mask, %offsets, %zero : tensor<64xi1>, tensor<64xi64>
      scf.yield %selected : tensor<64xi64>
    } else {
      scf.yield %zero : tensor<64xi64>
    }
    tt.return %result : tensor<64xi64>
  }
}

// -----

// The same condition remains valid after pointer-branch normalization.
// CHECK-LABEL: @guarded_zero_or_one_loop
// CHECK: scf.for
// CHECK: arith.addi {{.*}} : tensor<4xi32>
// CHECK: arith.select {{.*}} : tensor<4xi1>, tensor<4xi32>
module {
  tt.func @guarded_zero_or_one_loop(%mask: tensor<4xi1>) -> tensor<4xi64> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : i32
    %zero = arith.constant dense<0> : tensor<4xi64>
    %pid = tt.get_program_id x : i32
    %active = arith.cmpi slt, %pid, %c16 : i32
    %upper = arith.select %active, %c1, %c0 : index
    %result = scf.for %i = %c0 to %upper step %c1 iter_args(%old = %zero) -> tensor<4xi64> {
      %wide = arith.extsi %pid : i32 to i64
      %base = tt.splat %wide : i64 -> tensor<4xi64>
      %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
      %range64 = arith.extsi %range : tensor<4xi32> to tensor<4xi64>
      %offsets = arith.addi %base, %range64 : tensor<4xi64>
      %selected = arith.select %mask, %offsets, %zero : tensor<4xi1>, tensor<4xi64>
      scf.yield %selected : tensor<4xi64>
    }
    tt.return %result : tensor<4xi64>
  }
}

// -----

// A nonnegative program ID alone does not bound a scaled offset to i32.
// CHECK-LABEL: @unbounded_program_offset
// CHECK: arith.muli {{.*}} : i64
// CHECK: arith.select {{.*}} : i64
module {
  tt.func @unbounded_program_offset(%mask: i1) -> i64 {
    %pid = tt.get_program_id x : i32
    %wide = arith.extsi %pid : i32 to i64
    %scale = arith.constant 65536 : i64
    %zero = arith.constant 0 : i64
    %offset = arith.muli %wide, %scale : i64
    %selected = arith.select %mask, %offset, %zero : i64
    tt.return %selected : i64
  }
}

// -----

// The largest i32 plus one requires i64 even though its operands fit i32.
// CHECK-LABEL: @possible_i32_overflow
// CHECK: arith.addi {{.*}} : i64
// CHECK: arith.select {{.*}} : i64
module {
  tt.func @possible_i32_overflow(%x: i32, %mask: i1) -> i64 {
    %wide = arith.extsi %x : i32 to i64
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %sum = arith.addi %wide, %one : i64
    %selected = arith.select %mask, %sum, %zero : i64
    tt.return %selected : i64
  }
}

// -----

// General i64 input is outside this word-index optimization, including when
// only low bits are consumed. The SDK's i64 data path is not legalized here.
// CHECK-LABEL: @bounded_low_bits
// CHECK-NOT: arith.trunci
// CHECK: arith.andi {{.*}} : i64
module {
  tt.func @bounded_low_bits(%x: i64) -> i64 {
    %mask = arith.constant 65535 : i64
    %result = arith.andi %x, %mask : i64
    tt.return %result : i64
  }
}

// -----

// An upper bound alone must not remove very large negative input values.
// CHECK-LABEL: @upper_bound_only
// CHECK: scf.if
// CHECK: arith.select {{.*}} : i64
module {
  tt.func @upper_bound_only(%x: i64, %mask: i1) -> i64 {
    %zero = arith.constant 0 : i64
    %eight = arith.constant 8 : i64
    %active = arith.cmpi slt, %x, %eight : i64
    %result = scf.if %active -> i64 {
      %selected = arith.select %mask, %x, %zero : i64
      scf.yield %selected : i64
    } else {
      scf.yield %x : i64
    }
    tt.return %result : i64
  }
}

// -----

// Bounds on a genuine wide argument do not add general i64 comparison/data
// support to the SDK. Both branches retain their original wide semantics.
// CHECK-LABEL: @bounded_wide_argument
// CHECK-SAME: %[[X:.*]]: i64,
// CHECK: scf.if
// CHECK-NOT: arith.trunci
// CHECK: arith.select {{.*}} : i64
// CHECK: else
// CHECK: scf.yield %[[X]] : i64
module {
  tt.func @bounded_wide_argument(%x: i64, %mask: i1) -> i64 {
    %zero = arith.constant 0 : i64
    %eight = arith.constant 8 : i64
    %low = arith.cmpi sge, %x, %zero : i64
    %high = arith.cmpi slt, %x, %eight : i64
    %active = arith.andi %low, %high : i1
    %result = scf.if %active -> i64 {
      %selected = arith.select %mask, %x, %zero : i64
      scf.yield %selected : i64
    } else {
      scf.yield %x : i64
    }
    tt.return %result : i64
  }
}
