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
