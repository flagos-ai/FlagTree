// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas -split-input-file %s | FileCheck %s

// Full pipeline lowering of the FlagGems mul_broadcast_2d_kernel reproducer
// (issue #2108): eliminates all tensor<256xi64> arithmetic and linalg.generic
// comparisons while preserving 64-bit base pointer offsets via reinterpret_cast.
// CHECK-LABEL: func.func @broadcast_2d_issue_2108
// CHECK-NOT: tensor<256xi64>
// CHECK-NOT: tensor<1xi64>
// CHECK-NOT: linalg.generic
// CHECK: "kernel.less"({{.*}})
// CHECK: -> tensor<256xi8>
// CHECK: arith.divsi {{.*}} : i64
// CHECK: "kernel.truncdiv"({{.*}})
// CHECK: (tensor<256xui32>, tensor<256xui32>, tensor<256xui32>) -> tensor<256xui32>
// CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: kernel.take ins({{.*}}, %{{.*}}, %{{.*}} : tensor<1xf32>, tensor<256xi32>, tensor<256xi32>)
// CHECK: memref.reinterpret_cast %arg1 to offset: [0], sizes: [1], strides: [1]
// CHECK: kernel.take ins({{.*}}, %{{.*}}, %{{.*}} : tensor<1xf32>, tensor<256xi32>, tensor<256xi32>)
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @broadcast_2d_issue_2108(
      %a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>,
      %n_elements: i32, %n_cols: i32) {
    %c256 = arith.constant 256 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c256 : i64
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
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
    %a_base = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %a_ptrs = tt.addptr %a_base, %row : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    %a = tt.load %a_ptrs, %mask : tensor<256x!tt.ptr<f32>>
    %b_base = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %b_ptrs = tt.addptr %b_base, %col : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    %b = tt.load %b_ptrs, %mask : tensor<256x!tt.ptr<f32>>
    %out_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %out_off = arith.addi %prod, %col : tensor<256xi64>
    %out_ptrs = tt.addptr %out_base, %out_off : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    %res = arith.mulf %a, %b : tensor<256xf32>
    tt.store %out_ptrs, %res, %mask : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Strided scatter with an affine i64 row index hoists the 64-bit base offset
// into memref.reinterpret_cast and keeps kernel.ev_scatter indices in i32.
// CHECK-LABEL: func.func @affine_strided_scatter
// CHECK-NOT: tensor<64xi64>
// CHECK: memref.reinterpret_cast %arg1 to offset: [%{{.*}}], sizes: [64], strides: [1]
// CHECK: "kernel.ev_scatter"({{.*}}) {{.*}} : (tensor<64xi32>, tensor<64xf32>, tensor<64xf32>, tensor<64xui8>, tensor<64xi32>, tensor<1028xui8>) -> tensor<64xf32>
module {
  tt.func public @affine_strided_scatter(
      %in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n_elements: i32, %n_cols: i32) {
    %c64 = arith.constant 64 : i64
    %stride = arith.constant dense<32> : tensor<64xi64>
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c64 : i64
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %range64 = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
    %base_t = tt.splat %base : i64 -> tensor<64xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<64xi64>
    %n64 = arith.extsi %n_elements : i32 to i64
    %n_t = tt.splat %n64 : i64 -> tensor<64xi64>
    %mask = arith.cmpi slt, %offsets, %n_t : tensor<64xi64>
    %d64 = arith.extsi %n_cols : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<64xi64>
    %row = arith.divsi %offsets, %d_t : tensor<64xi64>
    %out_off = arith.muli %row, %stride : tensor<64xi64>
    %in_base = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in_base, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %vals = tt.load %in_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    %out_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %out_off : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    tt.store %out_ptrs, %vals, %mask : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Multiple gathers and a scatter sharing the exact same affine i64 offset and
// shared extsi i64 offset must deduplicate dead-offset cleanup without double
// free.
// CHECK-LABEL: func.func @shared_affine_and_extsi_offsets
// CHECK-NOT: tensor<64xi64>
// CHECK-COUNT-2: memref.reinterpret_cast %arg{{[01]}} to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: memref.reinterpret_cast %arg2 to offset: [%{{.*}}], sizes: [64], strides: [1]
// CHECK: "kernel.ev_scatter"({{.*}}) {{.*}} : (tensor<64xi32>, tensor<64xf32>, tensor<64xf32>, tensor<64xui8>, tensor<64xi32>, tensor<1028xui8>) -> tensor<64xf32>
module {
  tt.func public @shared_affine_and_extsi_offsets(
      %a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>,
      %c_ptr: !tt.ptr<f32>, %d_ptr: !tt.ptr<f32>,
      %n_elements: i32, %n_cols: i32) {
    %c64 = arith.constant 64 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c64 : i64
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %range64 = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
    %base_t = tt.splat %base : i64 -> tensor<64xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<64xi64>
    %n64 = arith.extsi %n_elements : i32 to i64
    %n_t = tt.splat %n64 : i64 -> tensor<64xi64>
    %mask = arith.cmpi slt, %offsets, %n_t : tensor<64xi64>
    %d64 = arith.extsi %n_cols : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<64xi64>
    %row = arith.divsi %offsets, %d_t : tensor<64xi64>
    %col = arith.remsi %offsets, %d_t : tensor<64xi64>
    // Two gathers + one scatter share the exact same affine `%row` offset.
    %a_base = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %a_ptrs = tt.addptr %a_base, %row : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %a = tt.load %a_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    %b_base = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %b_ptrs = tt.addptr %b_base, %row : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %b = tt.load %b_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    // Two gathers share the exact same extsi `%col` offset.
    %c_base = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %c_ptrs = tt.addptr %c_base, %col : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %c = tt.load %c_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    %d_base = tt.splat %d_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %d_ptrs = tt.addptr %d_base, %col : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %d = tt.load %d_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    %sum0 = arith.addf %a, %b : tensor<64xf32>
    %sum1 = arith.addf %c, %d : tensor<64xf32>
    %res = arith.mulf %sum0, %sum1 : tensor<64xf32>
    %out_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %row : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    tt.store %out_ptrs, %res, %mask : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// 2D broadcast with runtime i32 strides (FlagGems mul_broadcast_2d_kernel):
// hoists guarded 64-bit scalar base offsets onto memref.reinterpret_cast and
// bridges masked-gather i64 kernel.where ops through i8/i32 for the SDK.
// CHECK-LABEL: func.func @broadcast_2d_runtime_strides
// CHECK-NOT: linalg.generic
// CHECK-NOT: (tensor<256xi1>, tensor<256xi64>,
// CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: "kernel.where"({{.*}}) <{operandSegmentSizes = array<i32: 3, 1>}> ({
// CHECK-NOT: arith.select {{.*}} : i64
// CHECK: }) : (tensor<256xi8>, tensor<256xi32>, tensor<256xi32>, tensor<256xi32>) -> tensor<256xi32>
// CHECK: memref.reinterpret_cast %arg1 to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: "kernel.where"({{.*}}) <{operandSegmentSizes = array<i32: 3, 1>}> ({
// CHECK-NOT: arith.select {{.*}} : i64
// CHECK: }) : (tensor<256xi8>, tensor<256xi32>, tensor<256xi32>, tensor<256xi32>) -> tensor<256xi32>
// CHECK: memref.reinterpret_cast %arg2 to offset: [%{{.*}}], sizes: [256], strides: [1]
// CHECK: "kernel.ev_scatter"
module {
  tt.func public @broadcast_2d_runtime_strides(
      %a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>,
      %n_elements: i32, %n_cols: i32,
      %a_s0: i32, %a_s1: i32, %b_s0: i32, %b_s1: i32,
      %out_s0: i32, %out_s1: i32) {
    %c256 = arith.constant 256 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c256 : i64
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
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
    %as0 = arith.extsi %a_s0 : i32 to i64
    %as0_t = tt.splat %as0 : i64 -> tensor<256xi64>
    %as1 = arith.extsi %a_s1 : i32 to i64
    %as1_t = tt.splat %as1 : i64 -> tensor<256xi64>
    %a_r = arith.muli %row, %as0_t : tensor<256xi64>
    %a_c = arith.muli %col, %as1_t : tensor<256xi64>
    %a_off = arith.addi %a_r, %a_c : tensor<256xi64>
    %a_base = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %a_ptrs = tt.addptr %a_base, %a_off : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    %a = tt.load %a_ptrs, %mask : tensor<256x!tt.ptr<f32>>
    %bs0 = arith.extsi %b_s0 : i32 to i64
    %bs0_t = tt.splat %bs0 : i64 -> tensor<256xi64>
    %bs1 = arith.extsi %b_s1 : i32 to i64
    %bs1_t = tt.splat %bs1 : i64 -> tensor<256xi64>
    %b_r = arith.muli %row, %bs0_t : tensor<256xi64>
    %b_c = arith.muli %col, %bs1_t : tensor<256xi64>
    %b_off = arith.addi %b_r, %b_c : tensor<256xi64>
    %b_base = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %b_ptrs = tt.addptr %b_base, %b_off : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    %b = tt.load %b_ptrs, %mask : tensor<256x!tt.ptr<f32>>
    %res = arith.mulf %a, %b : tensor<256xf32>
    %os0 = arith.extsi %out_s0 : i32 to i64
    %os0_t = tt.splat %os0 : i64 -> tensor<256xi64>
    %os1 = arith.extsi %out_s1 : i32 to i64
    %os1_t = tt.splat %os1 : i64 -> tensor<256xi64>
    %o_r = arith.muli %row, %os0_t : tensor<256xi64>
    %o_c = arith.muli %col, %os1_t : tensor<256xi64>
    %o_off = arith.addi %o_r, %o_c : tensor<256xi64>
    %out_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %o_off : tensor<256x!tt.ptr<f32>>, tensor<256xi64>
    tt.store %out_ptrs, %res, %mask : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// 2D tiled linearized affine i64 index (`rm[:, None] * N + rn[None, :] < M * N`):
// distributing expand_dims/broadcast over affine add eliminates all i64 tensors
// and linalg.generic comparisons while hoisting the 64-bit base pointer.
// CHECK-LABEL: func.func @tiled_2d_affine_linear_cmp_and_gather
// CHECK-NOT: tensor<{{[^>]*}}xi64>
// CHECK-NOT: linalg.generic
// CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: memref.reinterpret_cast %arg1 to offset: [%{{.*}}], sizes: [64], strides: [1]
module {
  tt.func public @tiled_2d_affine_linear_cmp_and_gather(
      %a_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %m: i32) {
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c64_t = arith.constant dense<64> : tensor<8x8xi64>
    %pid0 = tt.get_program_id x : i32
    %pid1 = tt.get_program_id y : i32
    %pid0_64 = arith.extsi %pid0 : i32 to i64
    %pid1_64 = arith.extsi %pid1 : i32 to i64
    %bm = arith.muli %pid0_64, %c8 : i64
    %bn = arith.muli %pid1_64, %c8 : i64
    %r = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %r64 = arith.extsi %r : tensor<8xi32> to tensor<8xi64>
    %bm_t = tt.splat %bm : i64 -> tensor<8xi64>
    %bn_t = tt.splat %bn : i64 -> tensor<8xi64>
    %rm = arith.addi %bm_t, %r64 : tensor<8xi64>
    %rn = arith.addi %bn_t, %r64 : tensor<8xi64>
    %rm_e = tt.expand_dims %rm {axis = 1 : i32} : tensor<8xi64> -> tensor<8x1xi64>
    %rm_b = tt.broadcast %rm_e : tensor<8x1xi64> -> tensor<8x8xi64>
    %rn_e = tt.expand_dims %rn {axis = 0 : i32} : tensor<8xi64> -> tensor<1x8xi64>
    %rn_b = tt.broadcast %rn_e : tensor<1x8xi64> -> tensor<8x8xi64>
    %rm_scaled = arith.muli %rm_b, %c64_t : tensor<8x8xi64>
    %lin = arith.addi %rm_scaled, %rn_b : tensor<8x8xi64>
    %m64 = arith.extsi %m : i32 to i64
    %limit = arith.muli %m64, %c64 : i64
    %limit_t = tt.splat %limit : i64 -> tensor<8x8xi64>
    %mask = arith.cmpi slt, %lin, %limit_t : tensor<8x8xi64>
    %a_base = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
    %a_ptrs = tt.addptr %a_base, %lin : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi64>
    %vals = tt.load %a_ptrs, %mask : tensor<8x8x!tt.ptr<f32>>
    %o_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
    %o_ptrs = tt.addptr %o_base, %lin : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi64>
    tt.store %o_ptrs, %vals, %mask : tensor<8x8x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Subtracted bounded lane term (`row * s0 - arange * s1`) hoists the 64-bit
// scalar base `base_row * s0 - 63 * s1` onto memref.reinterpret_cast so the
// residual offset stays non-negative for TE gather.
// CHECK-LABEL: func.func @runtime_stride_subi_hoist
// CHECK-NOT: linalg.generic
// CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [1], strides: [1]
// CHECK: "kernel.where"({{.*}}) <{operandSegmentSizes = array<i32: 3, 1>}> ({
// CHECK-NOT: arith.select {{.*}} : i64
// CHECK: }) : (tensor<64xi8>, tensor<64xi32>, tensor<64xi32>, tensor<64xi32>) -> tensor<64xi32>
module {
  tt.func public @runtime_stride_subi_hoist(
      %a_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>,
      %n_elements: i32, %n_cols: i32, %s0: i32, %s1: i32) {
    %c64 = arith.constant 64 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %base = arith.muli %pid64, %c64 : i64
    %range = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %range64 = arith.extsi %range : tensor<64xi32> to tensor<64xi64>
    %base_t = tt.splat %base : i64 -> tensor<64xi64>
    %offsets = arith.addi %base_t, %range64 : tensor<64xi64>
    %n64 = arith.extsi %n_elements : i32 to i64
    %n_t = tt.splat %n64 : i64 -> tensor<64xi64>
    %mask = arith.cmpi slt, %offsets, %n_t : tensor<64xi64>
    %d64 = arith.extsi %n_cols : i32 to i64
    %d_t = tt.splat %d64 : i64 -> tensor<64xi64>
    %row = arith.divsi %offsets, %d_t : tensor<64xi64>
    %s0_64 = arith.extsi %s0 : i32 to i64
    %s0_t = tt.splat %s0_64 : i64 -> tensor<64xi64>
    %s1_64 = arith.extsi %s1 : i32 to i64
    %s1_t = tt.splat %s1_64 : i64 -> tensor<64xi64>
    %t0 = arith.muli %row, %s0_t : tensor<64xi64>
    %t1 = arith.muli %range64, %s1_t : tensor<64xi64>
    %a_off = arith.subi %t0, %t1 : tensor<64xi64>
    %a_base = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %a_ptrs = tt.addptr %a_base, %a_off : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    %vals = tt.load %a_ptrs, %mask : tensor<64x!tt.ptr<f32>>
    %out_base = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
    tt.store %out_ptrs, %vals, %mask : tensor<64x!tt.ptr<f32>>
    tt.return
  }
}
