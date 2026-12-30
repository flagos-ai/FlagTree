// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --split-input-file --triton-to-evas %s | FileCheck %s --implicit-check-not="tts." --implicit-check-not="!tt.ptr"
// Complete lowering must preserve loop-carried scalar
// pointers; successful exit alone does not establish this boundary.
// CHECK-LABEL: func.func @reduce_kernel_2d_0d
// CHECK: scf.for
// CHECK: builtin.unrealized_conversion_cast {{.*}} : memref<1xf32, 3> to !emitc.array<3xi64>
// CHECK: emitc.call_opaque "__evas_write_local_scalar"
// CHECK: memref.copy
// CHECK: emitc.call_opaque "FENCE_TE"
// CHECK: scf.yield

module {
  tt.func @reduce_kernel_2d_0d(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) {
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tt.addptr %arg0, %arg4 : !tt.ptr<f32>, i32
    %1 = scf.for %arg7 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg8 = %0) -> (!tt.ptr<f32>)  : i32 {
      %2 = scf.for %arg9 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg10 = %arg8) -> (!tt.ptr<f32>)  : i32 {
        %3 = arith.muli %arg7, %arg9 : i32
        %4 = arith.sitofp %3 : i32 to f32
        tt.store %arg10, %4 : !tt.ptr<f32>
        %5 = tt.addptr %arg10, %c1_i32 : !tt.ptr<f32>, i32
        scf.yield %5 : !tt.ptr<f32>
      }
      scf.yield %2 : !tt.ptr<f32>
    }
    tt.return
  }
}

// -----

// Loop-carried integer tensors enter FLIR's pointer-tuple decomposition; the
// source materialization must preserve tuple types across LLVM >= 22
// DialectConversion assertions and fold away cleanly before lowering.
// CHECK-LABEL: func.func @loop_carried_int_tensor_accumulator
// CHECK: scf.for
// CHECK: linalg.reduce
// CHECK: linalg.add
// CHECK: scf.yield {{.*}} : tensor<1xi32>
// CHECK: kernel.ev_scatter
module {
  tt.func public @loop_carried_int_tensor_accumulator(
      %in: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %n: i32, %target: i32) {
    %cst = arith.constant dense<0> : tensor<1xi32>
    %c256_i32 = arith.constant 256 : i32
    %cst_neg = arith.constant dense<-1> : tensor<256xi32>
    %c0_i32 = arith.constant 0 : i32
    %pid = tt.get_program_id x : i32
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %n_splat = tt.splat %n : i32 -> tensor<256xi32>
    %in_splat = tt.splat %in : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %target_splat = tt.splat %target : i32 -> tensor<256xi32>
    %total = scf.for %i = %c0_i32 to %n step %c256_i32 iter_args(%acc = %cst) -> (tensor<1xi32>) : i32 {
      %i_splat = tt.splat %i : i32 -> tensor<256xi32>
      %offs = arith.addi %i_splat, %range : tensor<256xi32>
      %mask = arith.cmpi slt, %offs, %n_splat : tensor<256xi32>
      %ptrs = tt.addptr %in_splat, %offs : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
      %vals = tt.load %ptrs, %mask, %cst_neg : tensor<256x!tt.ptr<i32>>
      %eq = arith.cmpi eq, %vals, %target_splat : tensor<256xi32>
      %hit = arith.andi %mask, %eq : tensor<256xi1>
      %hit_i32 = arith.extui %hit : tensor<256xi1> to tensor<256xi32>
      %sum = "tt.reduce"(%hit_i32) <{axis = 0 : i32}> ({
      ^bb0(%lhs: i32, %rhs: i32):
        %add = arith.addi %lhs, %rhs : i32
        tt.reduce.return %add : i32
      }) : (tensor<256xi32>) -> i32
      %sum_1 = tt.splat %sum : i32 -> tensor<1xi32>
      %next = arith.addi %acc, %sum_1 : tensor<1xi32>
      scf.yield %next : tensor<1xi32>
    }
    %out_ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    %out_vec = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    tt.store %out_vec, %total : tensor<1x!tt.ptr<i32>>
    tt.return
  }
}
