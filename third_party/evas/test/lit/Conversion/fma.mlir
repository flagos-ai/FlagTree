// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @fma_tensor(
// CHECK-SAME: %[[A:[a-zA-Z0-9_]+]]: tensor<4xf32>, %[[B:[a-zA-Z0-9_]+]]: tensor<4xf32>, %[[C:[a-zA-Z0-9_]+]]: tensor<4xf32>
// CHECK-NOT: linalg.generic
// CHECK: "kernel.macc"(%[[C]], %[[A]], %[[B]],
// CHECK: ^bb0(%[[ACC:[a-zA-Z0-9_]+]]: f32, %[[LHS:[a-zA-Z0-9_]+]]: f32, %[[RHS:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK-NEXT: %[[FUSED:[a-zA-Z0-9_]+]] = math.fma %[[LHS]], %[[RHS]], %[[ACC]] : f32
// CHECK-NEXT: linalg.yield %[[FUSED]] : f32
module {
  func.func @fma_tensor(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
    %result = math.fma %a, %b, %c : tensor<4xf32>
    return %result : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @fma_scalar_f16(
  // CHECK-NOT: math.fma
  // CHECK: memref.alloc() {{.*}}memref<1xf16, 3>
  // CHECK: "kernel.macc"
  // CHECK: math.fma {{.*}} : f16
  // CHECK: emitc.call_opaque "FENCE_ALL"
  // CHECK: bufferization.materialize_in_destination
  // CHECK: emitc.call_opaque "__evas_read_local_scalar"{{.*}}template_args = [f16]
  // CHECK-NOT: tensor.extract
  // CHECK-NOT: math.fma
  // CHECK: return
  func.func @fma_scalar_f16(%a: f16, %b: f16, %c: f16) -> f16 {
    %result = math.fma %a, %b, %c : f16
    return %result : f16
  }

  // CHECK-LABEL: func.func @fma_scalar_f32(
  // CHECK-NOT: math.fma
  // CHECK: memref.alloc() {{.*}}memref<1xf32, 3>
  // CHECK: "kernel.macc"
  // CHECK: math.fma {{.*}} : f32
  // CHECK: emitc.call_opaque "FENCE_ALL"
  // CHECK: bufferization.materialize_in_destination
  // CHECK: emitc.call_opaque "__evas_read_local_scalar"{{.*}}template_args = [f32]
  // CHECK-NOT: tensor.extract
  // CHECK-NOT: math.fma
  // CHECK: return
  func.func @fma_scalar_f32(%a: f32, %b: f32, %c: f32) -> f32 {
    %result = math.fma %a, %b, %c : f32
    return %result : f32
  }

  // CHECK-LABEL: func.func @fma_scalar_bf16(
  // CHECK-NOT: math.fma
  // CHECK: memref.alloc() {{.*}}memref<1xbf16, 3>
  // CHECK: "kernel.macc"
  // CHECK: math.fma {{.*}} : bf16
  // CHECK: emitc.call_opaque "FENCE_ALL"
  // CHECK: bufferization.materialize_in_destination
  // CHECK: emitc.call_opaque "__evas_read_local_scalar"{{.*}}template_args = [bf16]
  // CHECK-NOT: tensor.extract
  // CHECK-NOT: math.fma
  // CHECK: return
  func.func @fma_scalar_bf16(%a: bf16, %b: bf16, %c: bf16) -> bf16 {
    %result = math.fma %a, %b, %c : bf16
    return %result : bf16
  }
}
