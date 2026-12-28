// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-prepare-sdk-input -split-input-file %s | FileCheck %s

// Both operand tails are explicitly zero; a nonzero accumulator is retained.
// CHECK-LABEL: func.func @fp16_k32
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: bufferization.alloc_tensor() : tensor<8x64xf16>
// CHECK: %[[LZERO:.*]] = linalg.fill ins(%[[ZERO]] : f16)
// CHECK: %[[LEFT:.*]] = tensor.insert_slice %arg0 into %[[LZERO]][0, 0] [8, 32] [1, 1]
// CHECK: bufferization.alloc_tensor() : tensor<64x64xf16>
// CHECK: %[[RZERO:.*]] = linalg.fill ins(%[[ZERO]] : f16)
// CHECK: %[[RIGHT:.*]] = tensor.insert_slice %arg1 into %[[RZERO]][0, 0] [32, 64] [1, 1]
// CHECK: linalg.matmul ins(%[[LEFT]], %[[RIGHT]] : tensor<8x64xf16>, tensor<64x64xf16>) outs(%arg2 : tensor<8x64xf32>)
module {
  func.func @fp16_k32(%a: tensor<8x32xf16>, %b: tensor<32x64xf16>, %c: tensor<8x64xf32>) -> tensor<8x64xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<8x32xf16>, tensor<32x64xf16>) outs(%c : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %r : tensor<8x64xf32>
  }
}

// -----

// BF16 uses the same full K group, including a non-power-of-two logical K.
// CHECK-LABEL: func.func @bf16_k71
// CHECK: bufferization.alloc_tensor() : tensor<8x128xbf16>
// CHECK: tensor.insert_slice %arg0 {{.*}}[0, 0] [8, 71] [1, 1]
// CHECK: bufferization.alloc_tensor() : tensor<128x64xbf16>
// CHECK: tensor.insert_slice %arg1 {{.*}}[0, 0] [71, 64] [1, 1]
// CHECK: linalg.matmul ins({{.*}} : tensor<8x128xbf16>, tensor<128x64xbf16>) outs(%arg2
module {
  func.func @bf16_k71(%a: tensor<8x71xbf16>, %b: tensor<71x64xbf16>, %c: tensor<8x64xf32>) -> tensor<8x64xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<8x71xbf16>, tensor<71x64xbf16>) outs(%c : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %r : tensor<8x64xf32>
  }
}

// -----

// An already-complete group retains its inputs and accumulator directly.
// CHECK-LABEL: func.func @fp16_k64
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<8x64xf16>, tensor<64x64xf16>) outs(%arg2
module {
  func.func @fp16_k64(%a: tensor<8x64xf16>, %b: tensor<64x64xf16>, %c: tensor<8x64xf32>) -> tensor<8x64xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<8x64xf16>, tensor<64x64xf16>) outs(%c : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %r : tensor<8x64xf32>
  }
}

// -----

// The float32 matrix mode has a different K granularity and is unchanged.
// CHECK-LABEL: func.func @fp32_k32
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<8x32xf32>, tensor<32x64xf32>) outs(%arg2
module {
  func.func @fp32_k32(%a: tensor<8x32xf32>, %b: tensor<32x64xf32>, %c: tensor<8x64xf32>) -> tensor<8x64xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<8x32xf32>, tensor<32x64xf32>) outs(%c : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %r : tensor<8x64xf32>
  }
}

// -----

// Dynamic K shapes are outside static group padding and remain unchanged.
// CHECK-LABEL: func.func @fp16_dynamic_k
// CHECK-NOT: bufferization.alloc_tensor
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<8x?xf16>, tensor<?x64xf16>) outs(%arg2
module {
  func.func @fp16_dynamic_k(%a: tensor<8x?xf16>, %b: tensor<?x64xf16>, %c: tensor<8x64xf32>) -> tensor<8x64xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<8x?xf16>, tensor<?x64xf16>) outs(%c : tensor<8x64xf32>) -> tensor<8x64xf32>
    return %r : tensor<8x64xf32>
  }
}
