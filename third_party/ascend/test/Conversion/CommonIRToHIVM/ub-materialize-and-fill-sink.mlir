// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s

// CHECK-LABEL: func.func @test_fold_ub_copy_to_materialize
// CHECK-NOT: bufferization.to_buffer
// CHECK-NOT: hivm.hir.copy
// CHECK: bufferization.materialize_in_destination %arg0 in restrict writable %[[SV:.*]] : (tensor<16x64xf16>, memref<16x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
func.func @test_fold_ub_copy_to_materialize(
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

// CHECK-LABEL: func.func @test_no_fold_cc_copy
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[CC_SRC:.*]] = bufferization.to_buffer %arg0 : tensor<16x64xf16> to memref<16x64xf16>
// CHECK-NEXT: hivm.hir.copy ins(%[[CC_SRC]] : memref<16x64xf16>) outs(%arg1 : memref<16x64xf16, #hivm.address_space<cc>>)
// CHECK-NOT: bufferization.materialize_in_destination
func.func @test_no_fold_cc_copy(
    %t: tensor<16x64xf16>, %dst: memref<16x64xf16, #hivm.address_space<cc>>) {
  %m = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%m : memref<16x64xf16>)
                outs(%dst : memref<16x64xf16, #hivm.address_space<cc>>)
  return
}

// CHECK-LABEL: func.func @test_no_fold_cbuf_copy
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[CBUF_SRC:.*]] = bufferization.to_buffer %arg0 : tensor<16x64xf16> to memref<16x64xf16>
// CHECK-NEXT: hivm.hir.copy ins(%[[CBUF_SRC]] : memref<16x64xf16>) outs(%arg1 : memref<16x64xf16, #hivm.address_space<cbuf>>)
// CHECK-NOT: bufferization.materialize_in_destination
func.func @test_no_fold_cbuf_copy(
    %t: tensor<16x64xf16>, %dst: memref<16x64xf16, #hivm.address_space<cbuf>>) {
  %m = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%m : memref<16x64xf16>)
                outs(%dst : memref<16x64xf16, #hivm.address_space<cbuf>>)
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

// CHECK-LABEL: func.func @test_no_sink_fill_across_loop
// CHECK-NOT: tensor.empty() : tensor<32x32xf32>
// CHECK: scf.if %arg0 {
// CHECK: } else {
// CHECK:   %[[E:.*]] = tensor.empty() : tensor<32x32xf32>
// CHECK:   %[[F:.*]] = linalg.fill ins({{.*}}) outs(%[[E]] : tensor<32x32xf32>)
// CHECK:   scf.for
// CHECK:     scf.if %arg1 -> (tensor<32x32xf32>) {
// CHECK:     } else {
// CHECK-NOT:   linalg.fill
// CHECK:       tensor.insert_slice %{{.*}} into %[[F]]
// CHECK:     }
// CHECK:   }
// CHECK: }
func.func @test_no_sink_fill_across_loop(
    %outer: i1, %inner: i1, %n: index, %k: index, %s: tensor<32x32xf32>,
    %out: memref<32x32xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ninf = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<32x32xf32>
  %f = linalg.fill ins(%ninf : f32) outs(%e : tensor<32x32xf32>) -> tensor<32x32xf32>
  scf.if %outer {
    scf.yield
  } else {
    scf.for %iv = %c0 to %n step %c1 {
      %m = scf.if %inner -> (tensor<32x32xf32>) {
        scf.yield %s : tensor<32x32xf32>
      } else {
        %sl = tensor.extract_slice %s[0, 0] [32, %k] [1, 1]
            : tensor<32x32xf32> to tensor<32x?xf32>
        %ins = tensor.insert_slice %sl into %f[0, 0] [32, %k] [1, 1]
            : tensor<32x?xf32> into tensor<32x32xf32>
        scf.yield %ins : tensor<32x32xf32>
      }
      bufferization.materialize_in_destination %m in restrict writable %out
          : (tensor<32x32xf32>, memref<32x32xf32, #hivm.address_space<gm>>) -> ()
    }
  }
  return
}

// CHECK-LABEL: func.func @test_no_fuse_alias_read_after_loop
// CHECK: scf.for
// CHECK:   arith.addf
// CHECK-NOT: hivm.hir.vadd
func.func @test_no_fuse_alias_read_after_loop(
    %n: index, %x: tensor<16x64xf32>, %y: tensor<16x64xf32>,
    %out: memref<16x64xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %snap = bufferization.to_tensor %ub restrict : memref<16x64xf32, #hivm.address_space<ub>> to tensor<16x64xf32>
  scf.for %iv = %c0 to %n step %c1 {
    %a = arith.addf %x, %y : tensor<16x64xf32>
    bufferization.materialize_in_destination %a in restrict writable %ub
        : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  }
  bufferization.materialize_in_destination %snap in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<gm>>) -> ()
  return
}

// CHECK-LABEL: func.func @test_sink_readonly_fill_inside_persistent_loop
// CHECK-NOT: tensor.empty() : tensor<16x256xbf16>
// CHECK: scf.for
// CHECK:   scf.if %arg1 {
// CHECK:     %[[E:.*]] = tensor.empty() : tensor<16x256xbf16>
// CHECK:     %[[F:.*]] = linalg.fill ins({{.*}}) outs(%[[E]] : tensor<16x256xbf16>)
// CHECK:     bufferization.materialize_in_destination %[[F]]
// CHECK:   }
func.func @test_sink_readonly_fill_inside_persistent_loop(
    %n: index, %empty_cond: i1,
    %out: memref<16x256xbf16, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : bf16
  %e = tensor.empty() : tensor<16x256xbf16>
  %f = linalg.fill ins(%zero : bf16) outs(%e : tensor<16x256xbf16>) -> tensor<16x256xbf16>
  scf.for %iv = %c0 to %n step %c1 {
    scf.if %empty_cond {
      bufferization.materialize_in_destination %f in restrict writable %out
          : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
    }
  }
  return
}

// CHECK-LABEL: func.func @test_fuse_with_fresh_post_loop_read
// CHECK: scf.for
// CHECK:   %[[DT:.*]] = bufferization.to_tensor %[[UB:.*]] restrict writable
// CHECK:   %[[ADD:.*]] = hivm.hir.vadd ins(%arg1, %arg2 : tensor<16x64xf32>, tensor<16x64xf32>) outs(%[[DT]] : tensor<16x64xf32>) -> tensor<16x64xf32>
// CHECK:   bufferization.materialize_in_destination %[[ADD]] in restrict writable %[[UB]]
// CHECK: }
// CHECK: %[[FRESH:.*]] = bufferization.to_tensor %[[UB]] restrict
// CHECK: bufferization.materialize_in_destination %[[FRESH]] in restrict writable %arg3
func.func @test_fuse_with_fresh_post_loop_read(
    %n: index, %x: tensor<16x64xf32>, %y: tensor<16x64xf32>,
    %out: memref<16x64xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %a = arith.addf %x, %y : tensor<16x64xf32>
    bufferization.materialize_in_destination %a in restrict writable %ub
        : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  }
  %fresh = bufferization.to_tensor %ub restrict : memref<16x64xf32, #hivm.address_space<ub>> to tensor<16x64xf32>
  bufferization.materialize_in_destination %fresh in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<gm>>) -> ()
  return
}
