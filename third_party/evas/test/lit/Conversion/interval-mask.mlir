// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --split-input-file --triton-to-evas %s | FileCheck %s --implicit-check-not="tts."

// Interval masks with non-zero lower bounds lower through FLIR mask_offsets
// into shifted subview / extract_slice transfers.
// CHECK-LABEL: func.func @interval_mask_load_store
// CHECK: memref.subview {{.*}}[2] [8] [1]
// CHECK: memref.subview {{.*}}[2] [8] [1]
// CHECK: memref.copy
// CHECK: tensor.extract_slice {{.*}}[2] [8] [1]
// CHECK: memref.subview {{.*}}[2] [8] [1]
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @interval_mask_load_store(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %c2 = arith.constant dense<2> : tensor<16xi32>
    %c10 = arith.constant dense<10> : tensor<16xi32>
    %ge = arith.cmpi sge, %r, %c2 : tensor<16xi32>
    %lt = arith.cmpi slt, %r, %c10 : tensor<16xi32>
    %mask = arith.andi %ge, %lt : tensor<16xi1>
    %other = arith.constant dense<0.0> : tensor<16xf32>
    %ip = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %iptrs = tt.addptr %ip, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %v = tt.load %iptrs, %mask, %other : tensor<16x!tt.ptr<f32>>
    %op = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %optrs = tt.addptr %op, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %optrs, %v, %mask : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Shifting a 2D range by a scalar offset (pid * 8 + arange(0, 8)[:, None])
// must keep the non-compared dimension's mask offset statically 0 rather than
// emitting `max(0 - pid * 8, 0)` (which underflows unsigned size_t in EvoFC).
// CHECK-LABEL: func.func @shifted_2d_row_mask_keeps_zero_col_offset
// CHECK-NOT: arith.subi %c0,
// CHECK: tensor.extract_slice {{.*}}[0, 0] [%{{.*}}, 1] [1, 1]
// CHECK: memref.subview {{.*}}[0, 0] [%{{.*}}, 1] [1, 1]
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @shifted_2d_row_mask_keeps_zero_col_offset(%out: !tt.ptr<f32>, %M: i32) {
    %c8 = arith.constant 8 : i32
    %cst = arith.constant dense<1.0> : tensor<8x1xf32>
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c8 : i32
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %r2 = tt.expand_dims %r {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %bs = tt.splat %base : i32 -> tensor<8x1xi32>
    %rows = arith.addi %bs, %r2 : tensor<8x1xi32>
    %ms = tt.splat %M : i32 -> tensor<8x1xi32>
    %mask = arith.cmpi slt, %rows, %ms : tensor<8x1xi32>
    %op = tt.splat %out : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %ptrs = tt.addptr %op, %rows : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    tt.store %ptrs, %cst, %mask : tensor<8x1x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Dynamic sge lower bounds must clamp in signed i64 before converting to index
// so negative bounds or rhs < start never underflow unsigned size_t in EvoFC.
// CHECK-LABEL: func.func @dynamic_sge_signed_clamp
// CHECK-NOT: arith.subi {{.*}} : index
// CHECK: arith.maxsi {{.*}} : i{{32|64}}
// CHECK: arith.minsi {{.*}} : i64
// CHECK: arith.subi {{.*}} : i64
// CHECK: arith.select {{.*}} : i64
// CHECK: memref.subview
// CHECK: memref.copy
module {
  tt.func public @dynamic_sge_signed_clamp(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %lo: i32) {
    %c16 = arith.constant 16 : i32
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c16 : i32
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %bs = tt.splat %base : i32 -> tensor<16xi32>
    %offs = arith.addi %bs, %r : tensor<16xi32>
    %slo = tt.splat %lo : i32 -> tensor<16xi32>
    %mask = arith.cmpi sge, %offs, %slo : tensor<16xi32>
    %other = arith.constant dense<0.0> : tensor<16xf32>
    %ip = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %iptrs = tt.addptr %ip, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %v = tt.load %iptrs, %mask, %other : tensor<16x!tt.ptr<f32>>
    %op = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %optrs = tt.addptr %op, %offs : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %optrs, %v, %mask : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Dynamic scalar boolean masks (`(offs < N) & cond`) stay in the structured
// interval model as [0, select(cond, dim, 0)) instead of degrading to
// unstructured gather/scatter (which breaks when base pointers use i64 offsets).
// CHECK-LABEL: func.func @scalar_bool_splat_mask_stays_structured
// CHECK-NOT: kernel.take
// CHECK-NOT: kernel.ev_scatter
// CHECK: arith.select %{{.*}}, %c16, %c0 : index
// CHECK: memref.subview {{.*}}[0] [%{{.*}}] [1]
// CHECK: memref.copy
// CHECK: bufferization.materialize_in_destination
module {
  tt.func public @scalar_bool_splat_mask_stays_structured(
      %in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n: i32, %block_id: i32, %max_blocks: i32) {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i64
    %ge0 = arith.cmpi sge, %block_id, %c0 : i32
    %ltm = arith.cmpi slt, %block_id, %max_blocks : i32
    %cond = arith.andi %ge0, %ltm : i1
    %cond_t = tt.splat %cond : i1 -> tensor<16xi1>
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %sn = tt.splat %n : i32 -> tensor<16xi32>
    %lt = arith.cmpi slt, %r, %sn : tensor<16xi32>
    %mask = arith.andi %lt, %cond_t : tensor<16xi1>
    %blk64 = arith.extsi %block_id : i32 to i64
    %boff = arith.muli %blk64, %c64 : i64
    %base_in = tt.addptr %in_ptr, %boff : !tt.ptr<f32>, i64
    %ip = tt.splat %base_in : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %iptrs = tt.addptr %ip, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %other = arith.constant dense<0.0> : tensor<16xf32>
    %v = tt.load %iptrs, %mask, %other : tensor<16x!tt.ptr<f32>>
    %op = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %optrs = tt.addptr %op, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %optrs, %v, %mask : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
