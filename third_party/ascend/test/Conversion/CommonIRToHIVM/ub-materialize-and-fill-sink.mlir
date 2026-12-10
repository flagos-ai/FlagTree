// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s

// CHECK-LABEL: func.func @test_fold_onchip_copy_to_materialize
// CHECK-NOT: bufferization.to_buffer
// CHECK-NOT: hivm.hir.copy
// CHECK: bufferization.materialize_in_destination %arg0 in restrict writable %[[SV:.*]] : (tensor<16x64xf16>, memref<16x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
func.func @test_fold_onchip_copy_to_materialize(
    %t: tensor<16x64xf16>, %off: index) {
  %buf = memref.alloc() : memref<64x64xf16, #hivm.address_space<ub>>
  %sv = memref.subview %buf[%off, 0] [16, 64] [1, 1]
      : memref<64x64xf16, #hivm.address_space<ub>>
        to memref<16x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
  %m = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%m : memref<16x64xf16>)
                outs(%sv : memref<16x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @test_sink_cold_constant_fill
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : bf16
// CHECK: %[[SMALL_E:.*]] = tensor.empty() : tensor<16x1xf32>
// CHECK: %[[SMALL_F:.*]] = linalg.fill ins({{.*}}) outs(%[[SMALL_E]] : tensor<16x1xf32>)
// CHECK-NOT: tensor.empty() : tensor<16x256xbf16>
// CHECK: scf.if %arg0 {
// CHECK:   %[[E0:.*]] = tensor.empty() : tensor<16x256xbf16>
// CHECK:   %[[F0:.*]] = linalg.fill ins(%[[CST]] : bf16) outs(%[[E0]] : tensor<16x256xbf16>)
// CHECK:   bufferization.materialize_in_destination %[[F0]]
// CHECK: }
// CHECK: scf.if %arg1 {
// CHECK:   %[[E1:.*]] = tensor.empty() : tensor<16x256xbf16>
// CHECK:   %[[F1:.*]] = linalg.fill ins(%[[CST]] : bf16) outs(%[[E1]] : tensor<16x256xbf16>)
// CHECK:   bufferization.materialize_in_destination %[[F1]]
// CHECK: }
func.func @test_sink_cold_constant_fill(
    %c0: i1, %c1: i1,
    %out0: memref<16x256xbf16, #hivm.address_space<gm>>,
    %out1: memref<16x256xbf16, #hivm.address_space<gm>>,
    %small_out: memref<16x1xf32, #hivm.address_space<ub>>) {
  %cst_bf16 = arith.constant 0.0 : bf16
  %cst_f32 = arith.constant 1.0 : f32
  %big_empty = tensor.empty() : tensor<16x256xbf16>
  %big_fill = linalg.fill ins(%cst_bf16 : bf16) outs(%big_empty : tensor<16x256xbf16>) -> tensor<16x256xbf16>
  %small_empty = tensor.empty() : tensor<16x1xf32>
  %small_fill = linalg.fill ins(%cst_f32 : f32) outs(%small_empty : tensor<16x1xf32>) -> tensor<16x1xf32>
  scf.if %c0 {
    bufferization.materialize_in_destination %big_fill in restrict writable %out0
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
    bufferization.materialize_in_destination %small_fill in restrict writable %small_out
        : (tensor<16x1xf32>, memref<16x1xf32, #hivm.address_space<ub>>) -> ()
  }
  scf.if %c1 {
    bufferization.materialize_in_destination %big_fill in restrict writable %out1
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  return
}

// CHECK-LABEL: func.func @test_sink_materialize_and_fuse_elementwise
// CHECK: scf.if %arg0 {
// CHECK:   %[[DT0:.*]] = bufferization.to_tensor %[[SV:.*]] restrict writable
// CHECK:   %[[MUL:.*]] = hivm.hir.vmul ins(%arg1, %arg2 : tensor<16x512xf16>, tensor<16x512xf16>) outs(%[[DT0]] : tensor<16x512xf16>) -> tensor<16x512xf16>
// CHECK:   bufferization.materialize_in_destination %[[MUL]] in restrict writable %[[SV]]
// CHECK: } else {
// CHECK:   %[[DT1:.*]] = bufferization.to_tensor %[[SV]] restrict writable
// CHECK:   %[[ADD:.*]] = hivm.hir.vadd ins(%{{.*}}, %{{.*}} : tensor<16x512xf16>, tensor<16x512xf16>) outs(%[[DT1]] : tensor<16x512xf16>) -> tensor<16x512xf16>
// CHECK:   bufferization.materialize_in_destination %[[ADD]] in restrict writable %[[SV]]
// CHECK: }
// CHECK-NOT: bufferization.materialize_in_destination
func.func @test_sink_materialize_and_fuse_elementwise(
    %cond: i1, %u: tensor<16x512xf16>, %sc: tensor<16x512xf16>, %off: index) {
  %acc = memref.alloc() : memref<64x512xf16, #hivm.address_space<ub>>
  %sv = memref.subview %acc[%off, 0] [16, 512] [1, 1]
      : memref<64x512xf16, #hivm.address_space<ub>>
        to memref<16x512xf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
  %res = scf.if %cond -> (tensor<16x512xf16>) {
    %m = arith.mulf %u, %sc : tensor<16x512xf16>
    scf.yield %m : tensor<16x512xf16>
  } else {
    %prev = bufferization.to_tensor %sv restrict
        : memref<16x512xf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to tensor<16x512xf16>
    %p1 = arith.mulf %prev, %sc : tensor<16x512xf16>
    %p2 = arith.mulf %u, %sc : tensor<16x512xf16>
    %a = arith.addf %p1, %p2 : tensor<16x512xf16>
    scf.yield %a : tensor<16x512xf16>
  }
  %buf = bufferization.to_buffer %res : tensor<16x512xf16> to memref<16x512xf16>
  hivm.hir.copy ins(%buf : memref<16x512xf16>)
                outs(%sv : memref<16x512xf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @test_no_fuse_fill_operand_or_alias_read_after
// CHECK: arith.mulf
// CHECK-NOT: hivm.hir.vmul
// CHECK: arith.addf
// CHECK-NOT: hivm.hir.vadd
func.func @test_no_fuse_fill_operand_or_alias_read_after(
    %x: tensor<16x64xf32>, %y: tensor<16x64xf32>,
    %out: memref<16x64xf32, #hivm.address_space<gm>>) {
  %cst = arith.constant 0.5 : f32
  %e = tensor.empty() : tensor<16x64xf32>
  %f = linalg.fill ins(%cst : f32) outs(%e : tensor<16x64xf32>) -> tensor<16x64xf32>
  %ub0 = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %m = arith.mulf %x, %f : tensor<16x64xf32>
  bufferization.materialize_in_destination %m in restrict writable %ub0
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()

  %ub1 = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %snap = bufferization.to_tensor %ub1 restrict : memref<16x64xf32, #hivm.address_space<ub>> to tensor<16x64xf32>
  %a = arith.addf %x, %y : tensor<16x64xf32>
  bufferization.materialize_in_destination %a in restrict writable %ub1
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  // Reading %snap (which aliases %ub1) after the write prevents in-place fusion.
  bufferization.materialize_in_destination %snap in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<gm>>) -> ()
  return
}
