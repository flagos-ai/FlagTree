// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// Exact issue #2108 broadcast 2D pattern: pid.to(i64) * 256 + arange(0, 256)
// with runtime i32 n_elements and runtime i32 n_cols. Both row = offsets // d
// and col = offsets - row * d lower to scalar i64 + single vector u32 divui,
// and offsets < n_elements lowers to a clamped i32 tensor comparison.
// CHECK-LABEL: tt.func @affine_broadcast_2d_runtime_divisor
// CHECK-NOT: arith.cmpi {{.*}} : tensor<256xi64>
// CHECK-NOT: arith.divsi {{.*}} : tensor<256xi64>
// CHECK-NOT: arith.muli {{.*}} : tensor<256xi64>
// CHECK-NOT: arith.subi {{.*}} : tensor<256xi64>
// CHECK: arith.cmpi slt, {{.*}} : tensor<256xi32>
// CHECK: arith.divsi {{.*}} : i64
// CHECK-COUNT-1: arith.divui {{.*}} : tensor<256xi32>
// CHECK-NOT: arith.divui {{.*}} : tensor<256xi32>
// CHECK: arith.select {{.*}} : tensor<256xi1>, tensor<256xi32>
// CHECK: arith.extsi {{.*}} : tensor<256xi32> to tensor<256xi64>
module {
  tt.func @affine_broadcast_2d_runtime_divisor(
      %n_elements: i32, %n_cols: i32) -> (tensor<256xi1>, tensor<256xi64>, tensor<256xi64>) {
    %c256 = arith.constant 256 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c256 : i64
    %range = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %range64 = arith.extsi %range : tensor<256xi32> to tensor<256xi64>
    %base_t = tt.splat %base : i64 -> tensor<256xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<256xi64>
    %n64 = arith.extsi %n_elements : i32 to i64
    %n_t = tt.splat %n64 : i64 -> tensor<256xi64>
    %mask = arith.cmpi slt, %offsets, %n_t : tensor<256xi64>
    %d64 = arith.extsi %n_cols : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<256xi64>
    %row = arith.divsi %offsets, %d_t : tensor<256xi64>
    %prod = arith.muli %row, %d_t : tensor<256xi64>
    %col = arith.subi %offsets, %prod : tensor<256xi64>
    tt.return %mask, %row, %col : tensor<256xi1>, tensor<256xi64>, tensor<256xi64>
  }
}

// -----

// Known-positive constant divisor skips sign handling; power-of-2 remainder
// uses arith.remui directly.
// CHECK-LABEL: tt.func @affine_positive_constant_and_pow2_rem
// CHECK-NOT: arith.divsi {{.*}} : tensor<64xi64>
// CHECK-NOT: arith.remsi {{.*}} : tensor<64xi64>
// CHECK-NOT: arith.select {{.*}} : tensor<64xi1>
// CHECK: arith.divui {{.*}} : tensor<64xi32>
// CHECK: arith.remui {{.*}} : tensor<64xi32>
module {
  tt.func @affine_positive_constant_and_pow2_rem() -> (tensor<64xi64>, tensor<64xi64>) {
    %c64 = arith.constant 64 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c64 : i64
    %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %range64 = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
    %base_t = tt.splat %base : i64 -> tensor<64xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<64xi64>
    %d7 = arith.constant dense<7> : tensor<64xi64>
    %d16 = arith.constant dense<16> : tensor<64xi64>
    %q = arith.divsi %offsets, %d7 : tensor<64xi64>
    %r = arith.remsi %offsets, %d16 : tensor<64xi64>
    tt.return %q, %r : tensor<64xi64>, tensor<64xi64>
  }
}

// -----

// Iterated ND division, constant stride distribution, affine sum combination,
// and truncation to i32 stay closed under the affine representation.
// CHECK-LABEL: tt.func @affine_iterated_div_stride_and_trunc
// CHECK-NOT: arith.divsi {{.*}} : tensor<64xi64>
// CHECK-NOT: arith.remsi {{.*}} : tensor<64xi64>
// CHECK-NOT: arith.muli {{.*}} : tensor<64xi64>
// CHECK-COUNT-2: arith.divui {{.*}} : tensor<64xi32>
// CHECK: arith.muli {{.*}} : tensor<64xi32>
// CHECK: arith.addi {{.*}} : tensor<64xi32>
module {
  tt.func @affine_iterated_div_stride_and_trunc() -> (tensor<64xi64>, tensor<64xi32>) {
    %c64 = arith.constant 64 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c64 : i64
    %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %range64 = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
    %base_t = tt.splat %base : i64 -> tensor<64xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<64xi64>
    %d7 = arith.constant dense<7> : tensor<64xi64>
    %d5 = arith.constant dense<5> : tensor<64xi64>
    %stride = arith.constant dense<16> : tensor<64xi64>
    %q1 = arith.divsi %offsets, %d7 : tensor<64xi64>
    %r1 = arith.remsi %offsets, %d7 : tensor<64xi64>
    %q2 = arith.divsi %q1, %d5 : tensor<64xi64>
    %scaled = arith.muli %q2, %stride : tensor<64xi64>
    %addr = arith.addi %scaled, %r1 : tensor<64xi64>
    %trunc = arith.trunci %q2 : tensor<64xi64> to tensor<64xi32>
    tt.return %addr, %trunc : tensor<64xi64>, tensor<64xi32>
  }
}

// -----

// All six supported signed/equality predicates and commuted limit operand work
// with a genuine scalar i64 limit.
// CHECK-LABEL: tt.func @affine_compare_predicates_and_commuted
// CHECK-NOT: arith.cmpi {{.*}} : tensor<32xi64>
// CHECK: arith.cmpi slt, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi sle, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi sgt, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi sge, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi eq, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi ne, {{.*}} : tensor<32xi32>
// CHECK: arith.cmpi slt, {{.*}} : tensor<32xi32>
module {
  tt.func @affine_compare_predicates_and_commuted(%limit: i64)
      -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>,
          tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    %c32 = arith.constant 32 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c32 : i64
    %range = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %range64 = arith.extsi %range : tensor<32xi32> to tensor<32xi64>
    %base_t = tt.splat %base : i64 -> tensor<32xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<32xi64>
    %lim_t = tt.splat %limit : i64 -> tensor<32xi64>
    %lt = arith.cmpi slt, %offsets, %lim_t : tensor<32xi64>
    %le = arith.cmpi sle, %offsets, %lim_t : tensor<32xi64>
    %gt = arith.cmpi sgt, %offsets, %lim_t : tensor<32xi64>
    %ge = arith.cmpi sge, %offsets, %lim_t : tensor<32xi64>
    %eq = arith.cmpi eq, %offsets, %lim_t : tensor<32xi64>
    %ne = arith.cmpi ne, %offsets, %lim_t : tensor<32xi64>
    %comm = arith.cmpi sgt, %lim_t, %offsets : tensor<32xi64>
    tt.return %lt, %le, %gt, %ge, %eq, %ne, %comm
        : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>,
          tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// Unbounded i64 base may overflow base + lane; do not rewrite compare or div.
// CHECK-LABEL: tt.func @reject_unbounded_base
// CHECK: arith.cmpi slt, {{.*}} : tensor<16xi64>
// CHECK: arith.divsi {{.*}} : tensor<16xi64>
module {
  tt.func @reject_unbounded_base(%base: i64, %limit: i64, %d: i32)
      -> (tensor<16xi1>, tensor<16xi64>) {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %range64 = arith.extsi %range : tensor<16xi32> to tensor<16xi64>
    %base_t = tt.splat %base : i64 -> tensor<16xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<16xi64>
    %lim_t = tt.splat %limit : i64 -> tensor<16xi64>
    %mask = arith.cmpi slt, %offsets, %lim_t : tensor<16xi64>
    %d64 = arith.extsi %d : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<16xi64>
    %q = arith.divsi %offsets, %d_t : tensor<16xi64>
    tt.return %mask, %q : tensor<16xi1>, tensor<16xi64>
  }
}

// -----

// Potentially negative base does not satisfy the non-negative affine div proof.
// CHECK-LABEL: tt.func @reject_possibly_negative_base_div
// CHECK: arith.divsi {{.*}} : tensor<16xi64>
module {
  tt.func @reject_possibly_negative_base_div(%x: i32, %d: i32) -> tensor<16xi64> {
    %c16 = arith.constant 16 : i64
    %x64 = arith.extsi %x : i32 to i64
    %base = arith.muli %x64, %c16 : i64
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %range64 = arith.extsi %range : tensor<16xi32> to tensor<16xi64>
    %base_t = tt.splat %base : i64 -> tensor<16xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<16xi64>
    %d64 = arith.extsi %d : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<16xi64>
    %q = arith.divsi %offsets, %d_t : tensor<16xi64>
    tt.return %q : tensor<16xi64>
  }
}

// -----

// Unsigned comparisons and wide i64 divisors remain untouched.
// CHECK-LABEL: tt.func @reject_unsigned_cmp_and_wide_divisor
// CHECK: arith.cmpi ult, {{.*}} : tensor<16xi64>
// CHECK: arith.divsi {{.*}} : tensor<16xi64>
module {
  tt.func @reject_unsigned_cmp_and_wide_divisor(%limit: i64)
      -> (tensor<16xi1>, tensor<16xi64>) {
    %c16 = arith.constant 16 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c16 : i64
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %range64 = arith.extsi %range : tensor<16xi32> to tensor<16xi64>
    %base_t = tt.splat %base : i64 -> tensor<16xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<16xi64>
    %lim_t = tt.splat %limit : i64 -> tensor<16xi64>
    %mask = arith.cmpi ult, %offsets, %lim_t : tensor<16xi64>
    %wide_d = arith.constant dense<4294967296> : tensor<16xi64>
    %q = arith.divsi %offsets, %wide_d : tensor<16xi64>
    tt.return %mask, %q : tensor<16xi1>, tensor<16xi64>
  }
}
