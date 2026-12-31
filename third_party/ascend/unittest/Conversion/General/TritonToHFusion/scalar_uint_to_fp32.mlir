// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9391/' %s | triton-opt -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9579/' %s | triton-opt -triton-to-hfusion | FileCheck %s --check-prefix=NATIVE

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  // CHECK-LABEL: tt.func @unsigned
  // CHECK: arith.uitofp %arg0 : i1 to f32
  // CHECK: arith.uitofp %arg1 : i8 to f32
  // CHECK-NOT: arith.uitofp
  // CHECK: %[[EXT:.*]] = arith.extsi %arg2 : i16 to i32
  // CHECK: %[[MASKED:.*]] = arith.andi %[[EXT]], {{.*}} : i32
  // CHECK: arith.sitofp %[[MASKED]] : i32 to f32
  // CHECK: arith.andi %arg3,
  // CHECK: arith.shrui %arg3,
  // CHECK: arith.andi
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: arith.andi %arg4,
  // CHECK: arith.sitofp {{.*}} : i64 to f32
  // CHECK: arith.addf
  // CHECK: arith.cmpi ne
  // CHECK: arith.cmpi ne
  // CHECK: arith.andi {{.*}} : i1
  // CHECK: arith.select
  // CHECK: arith.cmpi slt, %arg4,
  // CHECK: arith.sitofp %arg4 : i64 to f32
  // CHECK: arith.select
  // CHECK: arith.uitofp %arg5 : tensor<4xi32> to tensor<4xf32>
  // CHECK: tt.return
  // NATIVE-LABEL: tt.func @unsigned
  // NATIVE-COUNT-6: arith.uitofp
  // NATIVE: tt.return
  tt.func @unsigned(%a: i1, %b: i8, %c: i16, %d: i32, %e: i64, %t: tensor<4xi32>) -> (f32, f32, f32, f32, f32, tensor<4xf32>) {
    %x1 = arith.uitofp %a : i1 to f32
    %x8 = arith.uitofp %b : i8 to f32
    %x16 = arith.uitofp %c : i16 to f32
    %x32 = arith.uitofp %d : i32 to f32
    %x64 = arith.uitofp %e : i64 to f32
    %xt = arith.uitofp %t : tensor<4xi32> to tensor<4xf32>
    tt.return %x1, %x8, %x16, %x32, %x64, %xt : f32, f32, f32, f32, f32, tensor<4xf32>
  }
}
