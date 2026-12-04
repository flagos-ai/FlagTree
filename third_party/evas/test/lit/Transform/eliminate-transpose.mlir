// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-eliminate-transpose -split-input-file %s | FileCheck %s

// CHECK-LABEL: @reconvergent
// CHECK-NOT: linalg.transpose
// CHECK: linalg.add {{.*}}tensor<4x8xf32>
// CHECK: linalg.sub {{.*}}tensor<4x8xf32>
// CHECK: linalg.mul {{.*}}tensor<4x8xf32>
// CHECK: linalg.add {{.*}}tensor<4x8xf32>
// CHECK-NOT: linalg.transpose
module {
  func.func @reconvergent(%input: tensor<4x8xf32>, %offset: index) -> tensor<4x8xf32> {
    %e = tensor.empty() : tensor<8x4xf32>
    %t = linalg.transpose ins(%input : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]

    %a = linalg.add ins(%t, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %b = linalg.sub ins(%t, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %c = linalg.mul ins(%b, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %joined = linalg.add ins(%a, %c : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %o = tensor.empty() : tensor<4x8xf32>
    %r = linalg.transpose ins(%joined : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    return %r : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @escaping
// CHECK-COUNT-2: linalg.transpose
module {
  func.func private @use(tensor<8x4xf32>)
  func.func @escaping(%input: tensor<4x8xf32>, %offset: index) -> tensor<4x8xf32> {
    %e = tensor.empty() : tensor<8x4xf32>
    %t = linalg.transpose ins(%input : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    call @use(%t) : (tensor<8x4xf32>) -> ()
    %a = linalg.add ins(%t, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %b = linalg.sub ins(%t, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %c = linalg.mul ins(%b, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %joined = linalg.add ins(%a, %c : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %o = tensor.empty() : tensor<4x8xf32>
    %r = linalg.transpose ins(%joined : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    return %r : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @dynamic_slice
// CHECK-COUNT-2: linalg.transpose
module {
  func.func @dynamic_slice(%input: tensor<4x8xf32>, %offset: index) -> tensor<4x8xf32> {
    %e = tensor.empty() : tensor<8x4xf32>
    %t = linalg.transpose ins(%input : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %slice = tensor.extract_slice %t[%offset, 0] [8, 4] [1, 1] : tensor<8x4xf32> to tensor<8x4xf32>
    %a = linalg.add ins(%slice, %slice : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %b = linalg.sub ins(%t, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %c = linalg.mul ins(%b, %t : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %joined = linalg.add ins(%a, %c : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %o = tensor.empty() : tensor<4x8xf32>
    %r = linalg.transpose ins(%joined : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    return %r : tensor<4x8xf32>
  }
}

// -----

// Interleaved transpose pairs and multi-source elementwise DAGs are eliminated.
// CHECK-LABEL: @interleaved_and_multi_source
// CHECK-NOT: linalg.transpose
// CHECK: linalg.fill {{.*}}tensor<4x8xf32>
// CHECK: linalg.add {{.*}}tensor<4x8xf32>
// CHECK: linalg.exp {{.*}}tensor<4x8xf32>
// CHECK: linalg.mul {{.*}}tensor<4x8xf32>
// CHECK-NOT: linalg.transpose
module {
  func.func @interleaved_and_multi_source(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
    %e = tensor.empty() : tensor<8x4xf32>
    %o = tensor.empty() : tensor<4x8xf32>
    %ta = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %tb = linalg.transpose ins(%b : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %c1 = arith.constant 1.0 : f32
    %bias = linalg.fill ins(%c1 : f32) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %sum = linalg.add ins(%ta, %tb : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %ex = linalg.exp ins(%sum : tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %scaled = linalg.mul ins(%ex, %bias : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %r1 = linalg.transpose ins(%scaled : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    %tb2 = linalg.transpose ins(%b : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %sq = linalg.mul ins(%tb2, %tb2 : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %r2 = linalg.transpose ins(%sq : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    return %r1, %r2 : tensor<4x8xf32>, tensor<4x8xf32>
  }
}

// -----

// Non-involutive 3D inverse permutations ([1, 2, 0] and [2, 0, 1]) cancel cleanly.
// CHECK-LABEL: @non_involutive_3d_inverse
// CHECK-NOT: linalg.transpose
// CHECK: linalg.add {{.*}}tensor<2x3x4xf32>
// CHECK-NOT: linalg.transpose
module {
  func.func @non_involutive_3d_inverse(%a: tensor<2x3x4xf32>, %b: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
    %e = tensor.empty() : tensor<3x4x2xf32>
    %o = tensor.empty() : tensor<2x3x4xf32>
    %ta = linalg.transpose ins(%a : tensor<2x3x4xf32>) outs(%e : tensor<3x4x2xf32>) permutation = [1, 2, 0]
    %tb = linalg.transpose ins(%b : tensor<2x3x4xf32>) outs(%e : tensor<3x4x2xf32>) permutation = [1, 2, 0]
    %sum = linalg.add ins(%ta, %tb : tensor<3x4x2xf32>, tensor<3x4x2xf32>) outs(%e : tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
    %r = linalg.transpose ins(%sum : tensor<3x4x2xf32>) outs(%o : tensor<2x3x4xf32>) permutation = [2, 0, 1]
    return %r : tensor<2x3x4xf32>
  }
}

// -----

// Non-inverse 3D permutations ([1, 2, 0] followed by [1, 2, 0]) must remain.
// CHECK-LABEL: @mismatched_3d_permutations_kept
// CHECK-COUNT-2: linalg.transpose
module {
  func.func @mismatched_3d_permutations_kept(%a: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
    %e1 = tensor.empty() : tensor<3x4x2xf32>
    %e2 = tensor.empty() : tensor<4x2x3xf32>
    %t1 = linalg.transpose ins(%a : tensor<2x3x4xf32>) outs(%e1 : tensor<3x4x2xf32>) permutation = [1, 2, 0]
    %t2 = linalg.transpose ins(%t1 : tensor<3x4x2xf32>) outs(%e2 : tensor<4x2x3xf32>) permutation = [1, 2, 0]
    return %t2 : tensor<4x2x3xf32>
  }
}

// -----

// Splat constants and kernel.where ops remap their shapes across inverse transposes.
// CHECK-LABEL: @splat_constant_and_kernel_where
// CHECK-NOT: linalg.transpose
// CHECK: arith.constant dense<2.500000e+00> : tensor<4x8xf32>
// CHECK: "kernel.where"
// CHECK: -> tensor<4x8xf32>
// CHECK-NOT: linalg.transpose
module {
  func.func @splat_constant_and_kernel_where(%mask: tensor<4x8xi1>, %a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %em = tensor.empty() : tensor<8x4xi1>
    %ef = tensor.empty() : tensor<8x4xf32>
    %of = tensor.empty() : tensor<4x8xf32>
    %tm = linalg.transpose ins(%mask : tensor<4x8xi1>) outs(%em : tensor<8x4xi1>) permutation = [1, 0]
    %ta = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%ef : tensor<8x4xf32>) permutation = [1, 0]
    %c = arith.constant dense<2.5> : tensor<8x4xf32>
    %w = "kernel.where"(%tm, %ta, %c, %ef) <{operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%m: i1, %x: f32, %y: f32, %out: f32):
      %s = arith.select %m, %x, %y : f32
      linalg.yield %s : f32
    }) : (tensor<8x4xi1>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
    %r = linalg.transpose ins(%w : tensor<8x4xf32>) outs(%of : tensor<4x8xf32>) permutation = [1, 0]
    return %r : tensor<4x8xf32>
  }
}

// -----

// Multi-source subgraph cannot eliminate when any source transpose escapes.
// CHECK-LABEL: @multi_source_one_escapes_kept
// CHECK-COUNT-3: linalg.transpose
module {
  func.func private @use(tensor<8x4xf32>)
  func.func @multi_source_one_escapes_kept(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %e = tensor.empty() : tensor<8x4xf32>
    %o = tensor.empty() : tensor<4x8xf32>
    %ta = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %tb = linalg.transpose ins(%b : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    call @use(%tb) : (tensor<8x4xf32>) -> ()
    %sum = linalg.add ins(%ta, %tb : tensor<8x4xf32>, tensor<8x4xf32>) outs(%e : tensor<8x4xf32>) -> tensor<8x4xf32>
    %r = linalg.transpose ins(%sum : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
    return %r : tensor<4x8xf32>
  }
}

// -----

// Cross-block inverse transposes stay intact.
// CHECK-LABEL: @cross_block_transpose_kept
// CHECK-COUNT-2: linalg.transpose
module {
  func.func @cross_block_transpose_kept(%cond: i1, %a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %e = tensor.empty() : tensor<8x4xf32>
    %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%e : tensor<8x4xf32>) permutation = [1, 0]
    %r = scf.if %cond -> (tensor<4x8xf32>) {
      %o = tensor.empty() : tensor<4x8xf32>
      %back = linalg.transpose ins(%t : tensor<8x4xf32>) outs(%o : tensor<4x8xf32>) permutation = [1, 0]
      scf.yield %back : tensor<4x8xf32>
    } else {
      scf.yield %a : tensor<4x8xf32>
    }
    return %r : tensor<4x8xf32>
  }
}
