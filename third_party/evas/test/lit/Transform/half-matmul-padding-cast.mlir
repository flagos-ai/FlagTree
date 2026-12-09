// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-prepare-sdk-input -split-input-file %s | FileCheck %s

// Narrow after padding: preserve the numeric conversion and its rounding mode,
// and erase the bypassed dead cast and its scratch allocation.
// CHECK-LABEL: func.func @cast_left
// CHECK-NOT: bufferization.alloc_tensor() : tensor<16x32xf16>
// CHECK-NOT: kernel.cast ins(%arg0 : tensor<16x32xf32>)
// CHECK: %[[FPAD:.*]] = tensor.insert_slice %arg0 {{.*}} : tensor<16x32xf32> into tensor<16x64xf32>
// CHECK: %[[HALF:.*]] = kernel.cast ins(%[[FPAD]] : tensor<16x64xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: linalg.matmul ins(%[[HALF]], {{.*}} : tensor<16x64xf16>, tensor<64x64xf16>) outs(%arg2
module {
  func.func @cast_left(%a: tensor<16x32xf32>, %b: tensor<32x64xf16>, %initial: tensor<16x64xf32>) -> tensor<16x64xf32> {
    %empty = bufferization.alloc_tensor() : tensor<16x32xf16>
    %half = kernel.cast ins(%a : tensor<16x32xf32>) outs(%empty : tensor<16x32xf16>) {rounding_mode : RNE} -> tensor<16x32xf16>
    %result = linalg.matmul ins(%half, %b : tensor<16x32xf16>, tensor<32x64xf16>) outs(%initial : tensor<16x64xf32>) -> tensor<16x64xf32>
    return %result : tensor<16x64xf32>
  }
}

// -----

// The contracting axis differs for the RHS; nondefault RTZ must also survive.
// CHECK-LABEL: func.func @cast_right
// CHECK-NOT: bufferization.alloc_tensor() : tensor<32x64xbf16>
// CHECK-NOT: kernel.cast ins(%arg1 : tensor<32x64xf32>)
// CHECK: %[[FPAD:.*]] = tensor.insert_slice %arg1 {{.*}} : tensor<32x64xf32> into tensor<64x64xf32>
// CHECK: %[[HALF:.*]] = kernel.cast ins(%[[FPAD]] : tensor<64x64xf32>)
// CHECK-SAME: rounding_mode : RTZ
// CHECK: linalg.matmul ins({{.*}}, %[[HALF]] : tensor<16x64xbf16>, tensor<64x64xbf16>) outs(%arg2
module {
  func.func @cast_right(%a: tensor<16x32xbf16>, %b: tensor<32x64xf32>, %initial: tensor<16x64xf32>) -> tensor<16x64xf32> {
    %empty = bufferization.alloc_tensor() : tensor<32x64xbf16>
    %half = kernel.cast ins(%b : tensor<32x64xf32>) outs(%empty : tensor<32x64xbf16>) {rounding_mode : RTZ} -> tensor<32x64xbf16>
    %result = linalg.matmul ins(%a, %half : tensor<16x32xbf16>, tensor<32x64xbf16>) outs(%initial : tensor<16x64xf32>) -> tensor<16x64xf32>
    return %result : tensor<16x64xf32>
  }
}

// -----

// When both operands narrow from FP32, reuse one FP32 zero constant across
// both sides and retain each operand's rounding mode independently.
// CHECK-LABEL: func.func @cast_both
// CHECK-NOT: kernel.cast ins(%arg0 : tensor<16x32xf32>)
// CHECK-NOT: kernel.cast ins(%arg1 : tensor<32x64xf32>)
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NOT: arith.constant 0.000000e+00 : f32
// CHECK: linalg.fill ins(%[[ZERO]] : f32)
// CHECK: %[[LPAD:.*]] = tensor.insert_slice %arg0 {{.*}} : tensor<16x32xf32> into tensor<16x64xf32>
// CHECK: %[[LHALF:.*]] = kernel.cast ins(%[[LPAD]] : tensor<16x64xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: linalg.fill ins(%[[ZERO]] : f32)
// CHECK: %[[RPAD:.*]] = tensor.insert_slice %arg1 {{.*}} : tensor<32x64xf32> into tensor<64x64xf32>
// CHECK: %[[RHALF:.*]] = kernel.cast ins(%[[RPAD]] : tensor<64x64xf32>)
// CHECK-SAME: rounding_mode : RTZ
// CHECK: linalg.matmul ins(%[[LHALF]], %[[RHALF]] : tensor<16x64xf16>, tensor<64x64xf16>) outs(%arg2
module {
  func.func @cast_both(%a: tensor<16x32xf32>, %b: tensor<32x64xf32>, %initial: tensor<16x64xf32>) -> tensor<16x64xf32> {
    %emptyA = bufferization.alloc_tensor() : tensor<16x32xf16>
    %lhs = kernel.cast ins(%a : tensor<16x32xf32>) outs(%emptyA : tensor<16x32xf16>) {rounding_mode : RNE} -> tensor<16x32xf16>
    %emptyB = bufferization.alloc_tensor() : tensor<32x64xf16>
    %rhs = kernel.cast ins(%b : tensor<32x64xf32>) outs(%emptyB : tensor<32x64xf16>) {rounding_mode : RTZ} -> tensor<32x64xf16>
    %result = linalg.matmul ins(%lhs, %rhs : tensor<16x32xf16>, tensor<32x64xf16>) outs(%initial : tensor<16x64xf32>) -> tensor<16x64xf32>
    return %result : tensor<16x64xf32>
  }
}

// -----

// A cast with another live user must remain intact while matmul uses the
// padded conversion.
// CHECK-LABEL: func.func @shared_cast_multi_use
// CHECK: %[[ORIG:.*]] = kernel.cast ins(%arg0 : tensor<16x32xf32>)
// CHECK: %[[FPAD:.*]] = tensor.insert_slice %arg0 {{.*}} : tensor<16x32xf32> into tensor<16x64xf32>
// CHECK: %[[HALF:.*]] = kernel.cast ins(%[[FPAD]] : tensor<16x64xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: %[[RES:.*]] = linalg.matmul ins(%[[HALF]], {{.*}} : tensor<16x64xf16>, tensor<64x64xf16>) outs(%arg2
// CHECK: return %[[RES]], %[[ORIG]] : tensor<16x64xf32>, tensor<16x32xf16>
module {
  func.func @shared_cast_multi_use(%a: tensor<16x32xf32>, %b: tensor<32x64xf16>, %initial: tensor<16x64xf32>) -> (tensor<16x64xf32>, tensor<16x32xf16>) {
    %empty = bufferization.alloc_tensor() : tensor<16x32xf16>
    %half = kernel.cast ins(%a : tensor<16x32xf32>) outs(%empty : tensor<16x32xf16>) {rounding_mode : RNE} -> tensor<16x32xf16>
    %result = linalg.matmul ins(%half, %b : tensor<16x32xf16>, tensor<32x64xf16>) outs(%initial : tensor<16x64xf32>) -> tensor<16x64xf32>
    return %result, %half : tensor<16x64xf32>, tensor<16x32xf16>
  }
}

// -----

// Self-matmul (lhs == rhs from one cast) pads along both contracting axes and
// erases the shared unpadded cast once both operands are updated.
// CHECK-LABEL: func.func @self_cast_matmul
// CHECK-NOT: kernel.cast ins(%arg0 : tensor<32x32xf32>)
// CHECK: %[[LPAD:.*]] = tensor.insert_slice %arg0 {{.*}} : tensor<32x32xf32> into tensor<32x64xf32>
// CHECK: %[[LHALF:.*]] = kernel.cast ins(%[[LPAD]] : tensor<32x64xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: %[[RPAD:.*]] = tensor.insert_slice %arg0 {{.*}} : tensor<32x32xf32> into tensor<64x32xf32>
// CHECK: %[[RHALF:.*]] = kernel.cast ins(%[[RPAD]] : tensor<64x32xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: linalg.matmul ins(%[[LHALF]], %[[RHALF]] : tensor<32x64xf16>, tensor<64x32xf16>) outs(%arg1
module {
  func.func @self_cast_matmul(%a: tensor<32x32xf32>, %initial: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %empty = bufferization.alloc_tensor() : tensor<32x32xf16>
    %half = kernel.cast ins(%a : tensor<32x32xf32>) outs(%empty : tensor<32x32xf16>) {rounding_mode : RNE} -> tensor<32x32xf16>
    %result = linalg.matmul ins(%half, %half : tensor<32x32xf16>, tensor<32x32xf16>) outs(%initial : tensor<32x32xf32>) -> tensor<32x32xf32>
    return %result : tensor<32x32xf32>
  }
}

// -----

// Aligned groups keep the original conversion and accumulator directly.
// CHECK-LABEL: func.func @aligned_cast
// CHECK-NOT: tensor.insert_slice
// CHECK: %[[HALF:.*]] = kernel.cast ins(%arg0 : tensor<16x64xf32>)
// CHECK-SAME: rounding_mode : RNE
// CHECK: linalg.matmul ins(%[[HALF]], %arg1 : tensor<16x64xf16>, tensor<64x64xf16>) outs(%arg2
module {
  func.func @aligned_cast(%a: tensor<16x64xf32>, %b: tensor<64x64xf16>, %initial: tensor<16x64xf32>) -> tensor<16x64xf32> {
    %empty = bufferization.alloc_tensor() : tensor<16x64xf16>
    %half = kernel.cast ins(%a : tensor<16x64xf32>) outs(%empty : tensor<16x64xf16>) {rounding_mode : RNE} -> tensor<16x64xf16>
    %result = linalg.matmul ins(%half, %b : tensor<16x64xf16>, tensor<64x64xf16>) outs(%initial : tensor<16x64xf32>) -> tensor<16x64xf32>
    return %result : tensor<16x64xf32>
  }
}
