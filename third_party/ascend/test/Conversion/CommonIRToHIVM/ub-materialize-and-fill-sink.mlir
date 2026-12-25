// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s

// CHECK-LABEL: func.func @test_fold_ub_copy_to_materialize
// CHECK: %[[SV:.*]] = memref.subview
// CHECK-NOT: bufferization.to_buffer
// CHECK-NOT: hivm.hir.copy
// CHECK: bufferization.materialize_in_destination %arg0 in restrict writable %[[SV]] : (tensor<16x64xf16>, memref<16x64xf16, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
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
// CHECK: %[[CC_DST:.*]] = memref.alloc() : memref<16x64xf16, #hivm.address_space<cc>>
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[CC_SRC:.*]] = bufferization.to_buffer %arg0 : tensor<16x64xf16> to memref<16x64xf16>
// CHECK-NEXT: hivm.hir.copy ins(%[[CC_SRC]] : memref<16x64xf16>) outs(%[[CC_DST]] : memref<16x64xf16, #hivm.address_space<cc>>)
// CHECK-NOT: bufferization.materialize_in_destination
func.func @test_no_fold_cc_copy(%t: tensor<16x64xf16>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<cc>>
  %m = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%m : memref<16x64xf16>)
                outs(%dst : memref<16x64xf16, #hivm.address_space<cc>>)
  return
}

// CHECK-LABEL: func.func @test_no_fold_cbuf_copy
// CHECK: %[[CBUF_DST:.*]] = memref.alloc() : memref<16x64xf16, #hivm.address_space<cbuf>>
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[CBUF_SRC:.*]] = bufferization.to_buffer %arg0 : tensor<16x64xf16> to memref<16x64xf16>
// CHECK-NEXT: hivm.hir.copy ins(%[[CBUF_SRC]] : memref<16x64xf16>) outs(%[[CBUF_DST]] : memref<16x64xf16, #hivm.address_space<cbuf>>)
// CHECK-NOT: bufferization.materialize_in_destination
func.func @test_no_fold_cbuf_copy(%t: tensor<16x64xf16>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<cbuf>>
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

// A single tensor grants write access to the destination in both branches.
// CHECK-LABEL: func.func @test_fuse_branch_elementwise
// CHECK: %[[DT:.*]] = bufferization.to_tensor %[[DST:.*]] restrict writable
// CHECK: %[[RESULT:.*]] = scf.if %arg0 -> (tensor<16x64xf16>) {
// CHECK-NOT: bufferization.to_tensor
// CHECK: hivm.hir.vmul ins({{.*}}) outs(%[[DT]] : tensor<16x64xf16>)
// CHECK: } else {
// CHECK-NOT: bufferization.to_tensor
// CHECK: hivm.hir.vadd ins({{.*}}) outs(%[[DT]] : tensor<16x64xf16>)
// CHECK: } {ssbuffer.if = 5 : i32}
// CHECK: bufferization.materialize_in_destination %[[RESULT]] in writable %[[DST]]
func.func @test_fuse_branch_elementwise(
    %cond: i1, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %v = scf.if %cond -> (tensor<16x64xf16>) {
    %mul = arith.mulf %x, %y : tensor<16x64xf16>
    scf.yield %mul : tensor<16x64xf16>
  } else {
    %add = arith.addf %x, %y : tensor<16x64xf16>
    scf.yield %add : tensor<16x64xf16>
  } {ssbuffer.if = 5 : i32}
  %buf = bufferization.to_buffer %v : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>) outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @test_no_fuse_branch_reading_destination
// CHECK: scf.if
// CHECK-NOT: hivm.hir.vmul
// CHECK: bufferization.to_tensor
// CHECK-NOT: hivm.hir.vadd
// CHECK: hivm.hir.copy
func.func @test_no_fuse_branch_reading_destination(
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
  bufferization.materialize_in_destination %a in writable %ub1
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
    bufferization.materialize_in_destination %a in writable %ub
        : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  }
  bufferization.materialize_in_destination %snap in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<gm>>) -> ()
  return
}

// An arbitrary branch condition can be true on every iteration.
// CHECK-LABEL: func.func @test_keep_fill_outside_persistent_loop
// CHECK: %[[F:.*]] = linalg.fill
// CHECK: scf.for
// CHECK:   scf.if %arg1 {
// CHECK-NOT: linalg.fill
// CHECK:     bufferization.materialize_in_destination %[[F]]
func.func @test_keep_fill_outside_persistent_loop(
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

// A post-loop to_tensor already owns the restrict promise on this allocation.
// CHECK-LABEL: func.func @test_no_second_restrict_with_post_loop_read
// CHECK: scf.for
// CHECK-NOT: bufferization.to_tensor
// CHECK:   arith.addf
// CHECK:   bufferization.materialize_in_destination
// CHECK: }
// CHECK: %[[FRESH:.*]] = bufferization.to_tensor %{{.*}} restrict
// CHECK: bufferization.materialize_in_destination %[[FRESH]] in restrict writable %arg3
func.func @test_no_second_restrict_with_post_loop_read(
    %n: index, %x: tensor<16x64xf32>, %y: tensor<16x64xf32>,
    %out: memref<16x64xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ub = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %a = arith.addf %x, %y : tensor<16x64xf32>
    bufferization.materialize_in_destination %a in writable %ub
        : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  }
  %fresh = bufferization.to_tensor %ub restrict : memref<16x64xf32, #hivm.address_space<ub>> to tensor<16x64xf32>
  bufferization.materialize_in_destination %fresh in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<gm>>) -> ()
  return
}

// CHECK-LABEL: func.func @test_fuse_exclusive_destination
// CHECK: %[[INIT:.*]] = bufferization.to_tensor %[[DST:.*]] restrict writable
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins({{.*}}) outs(%[[INIT]] : tensor<16x64xf32>)
// CHECK: bufferization.materialize_in_destination %[[SUB]] in writable %[[DST]]
func.func @test_fuse_exclusive_destination(%x: tensor<16x64xf32>, %y: tensor<16x64xf32>) {
  %dst = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %v = arith.subf %x, %y : tensor<16x64xf32>
  bufferization.materialize_in_destination %v in restrict writable %dst
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  return
}

// CHECK-LABEL: func.func @test_keep_modified_source
// CHECK: %[[BUF:.*]] = bufferization.to_buffer
// CHECK: memref.store
// CHECK: hivm.hir.copy ins(%[[BUF]]
func.func @test_keep_modified_source(%t: tensor<16x64xf16>, %v: f16, %i: index) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %buf = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  memref.store %v, %buf[%i, %i] : memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>) outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @test_keep_copy_metadata
// CHECK: hivm.hir.copy {{.*}} {ssbuffer.transfer_id = 3 : i32}
func.func @test_keep_copy_metadata(%t: tensor<16x64xf16>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %buf = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>) outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>) {ssbuffer.transfer_id = 3 : i32}
  return
}

// Negative: 3-operand hivm.hir.copy with padding metadata must not fold.
// CHECK-LABEL: func.func @test_no_fold_3op_copy_pad
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: %[[BUF:.*]] = bufferization.to_buffer
// CHECK: hivm.hir.copy ins(%[[BUF]] : memref<16x64xf16>) outs(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %arg1 : f16
func.func @test_no_fold_3op_copy_pad(%t: tensor<16x64xf16>, %pad: f16) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %buf = bufferization.to_buffer %t : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>)
                outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                pad_mode = <PadValue> pad_value = %pad : f16
  return
}

// CHECK-LABEL: func.func @test_no_fold_overlapping_views
// CHECK: arith.addf
// CHECK-NOT: hivm.hir.vadd
// CHECK: hivm.hir.copy
func.func @test_no_fold_overlapping_views(%x: tensor<128xf32>) {
  %alloc = memref.alloc() : memref<192xf32, #hivm.address_space<ub>>
  %src = memref.subview %alloc[0] [128] [1]
      : memref<192xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1]>, #hivm.address_space<ub>>
  %dst = memref.subview %alloc[64] [128] [1]
      : memref<192xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
  %snap = bufferization.to_tensor %src restrict
      : memref<128xf32, strided<[1]>, #hivm.address_space<ub>> to tensor<128xf32>
  %sum = arith.addf %snap, %x : tensor<128xf32>
  %buf = bufferization.to_buffer %sum : tensor<128xf32> to memref<128xf32>
  hivm.hir.copy ins(%buf : memref<128xf32>) outs(%dst : memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @test_no_fuse_outer_stride_or_maximum
// CHECK: arith.addf
// CHECK-NOT: hivm.hir.vadd
// CHECK: arith.maximumf
// CHECK-NOT: hivm.hir.vmax
func.func @test_no_fuse_outer_stride_or_maximum(%x: tensor<16x64xf32>, %y: tensor<16x64xf32>) {
  %alloc = memref.alloc() : memref<16x128xf32, #hivm.address_space<ub>>
  %dst = memref.subview %alloc[0, 0] [16, 64] [1, 1]
      : memref<16x128xf32, #hivm.address_space<ub>> to memref<16x64xf32, strided<[128, 1]>, #hivm.address_space<ub>>
  %sum = arith.addf %x, %y : tensor<16x64xf32>
  bufferization.materialize_in_destination %sum in restrict writable %dst
      : (tensor<16x64xf32>, memref<16x64xf32, strided<[128, 1]>, #hivm.address_space<ub>>) -> ()
  %out = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %max = arith.maximumf %x, %y : tensor<16x64xf32>
  bufferization.materialize_in_destination %max in restrict writable %out
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  return
}

// Positive: post-write memref copy strictly after the write in the same loop
// block with no intervening tensor ops is safe to fold and fuse.
// CHECK-LABEL: func.func @test_fold_and_fuse_with_post_write_read
// CHECK: scf.for
// CHECK:   %[[INIT:.*]] = bufferization.to_tensor %[[DST:.*]] restrict writable
// CHECK:   %[[ADD:.*]] = hivm.hir.vadd ins({{.*}}) outs(%[[INIT]] : tensor<16x64xf16>)
// CHECK:   bufferization.materialize_in_destination %[[ADD]] in writable %[[DST]]
// CHECK:   hivm.hir.copy ins(%[[DST]] : memref<16x64xf16, #hivm.address_space<ub>>) outs(%arg3 : memref<16x64xf16, #hivm.address_space<ub>>)
func.func @test_fold_and_fuse_with_post_write_read(
    %n: index, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %out: memref<16x64xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %sum = arith.addf %x, %y : tensor<16x64xf16>
    %buf = bufferization.to_buffer %sum : tensor<16x64xf16> to memref<16x64xf16>
    hivm.hir.copy ins(%buf : memref<16x64xf16>)
                  outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
    hivm.hir.copy ins(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                  outs(%out : memref<16x64xf16, #hivm.address_space<ub>>)
  }
  return
}

// Negative WAR: reading %dst via hivm.hir.copy before overwriting it in a loop
// must not fold to materialize_in_destination restrict.
// CHECK-LABEL: func.func @test_no_fold_loop_war_copy
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.for
// CHECK:   arith.addf
// CHECK:   scf.if
// CHECK:     hivm.hir.copy ins(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>) outs(%arg4
// CHECK:   bufferization.to_buffer
// CHECK:   hivm.hir.copy ins(%{{.*}} : memref<16x64xf16>) outs(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>)
// CHECK-NOT: hivm.hir.vadd
func.func @test_no_fold_loop_war_copy(
    %n: index, %not_first: i1, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %out: memref<16x64xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %sum = arith.addf %x, %y : tensor<16x64xf16>
    scf.if %not_first {
      hivm.hir.copy ins(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                    outs(%out : memref<16x64xf16, #hivm.address_space<ub>>)
    }
    %buf = bufferization.to_buffer %sum : tensor<16x64xf16> to memref<16x64xf16>
    hivm.hir.copy ins(%buf : memref<16x64xf16>)
                  outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
  }
  return
}

// Negative WAR: memref.load reading %dst before overwriting it in a loop must
// not fold to materialize_in_destination restrict.
// CHECK-LABEL: func.func @test_no_fold_loop_war_load
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.for
// CHECK:   memref.load
// CHECK:   bufferization.to_buffer
// CHECK:   hivm.hir.copy
func.func @test_no_fold_loop_war_load(
    %n: index, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %scalar_out: memref<1xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %old = memref.load %dst[%c0, %c0] : memref<16x64xf16, #hivm.address_space<ub>>
    memref.store %old, %scalar_out[%c0] : memref<1xf16, #hivm.address_space<ub>>
    %sum = arith.addf %x, %y : tensor<16x64xf16>
    %buf = bufferization.to_buffer %sum : tensor<16x64xf16> to memref<16x64xf16>
    hivm.hir.copy ins(%buf : memref<16x64xf16>)
                  outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
  }
  return
}

// Negative WAR: scf.if branch reading %dst via memref copy before computing
// arith.addf must not fuse or hoist bufferization.to_tensor restrict.
// CHECK-LABEL: func.func @test_no_fuse_if_branch_memref_read
// CHECK-NOT: bufferization.to_tensor
// CHECK: scf.if
// CHECK:   hivm.hir.copy ins(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>) outs(%arg3
// CHECK:   arith.addf
// CHECK-NOT: hivm.hir.vadd
// CHECK: } else {
// CHECK:   arith.mulf
// CHECK-NOT: hivm.hir.vmul
// CHECK: }
// CHECK: bufferization.materialize_in_destination %{{.*}} in restrict writable
func.func @test_no_fuse_if_branch_memref_read(
    %cond: i1, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %out: memref<16x64xf16, #hivm.address_space<ub>>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %v = scf.if %cond -> (tensor<16x64xf16>) {
    hivm.hir.copy ins(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                  outs(%out : memref<16x64xf16, #hivm.address_space<ub>>)
    %add = arith.addf %x, %y : tensor<16x64xf16>
    scf.yield %add : tensor<16x64xf16>
  } else {
    %mul = arith.mulf %x, %y : tensor<16x64xf16>
    scf.yield %mul : tensor<16x64xf16>
  }
  bufferization.materialize_in_destination %v in restrict writable %dst
      : (tensor<16x64xf16>, memref<16x64xf16, #hivm.address_space<ub>>) -> ()
  return
}

// Negative: intervening tensor op between copyOp and a post-write memref read
// blocks folding so bufferization cannot reuse %dst in-place before the read.
// CHECK-LABEL: func.func @test_no_fold_intervening_tensor_before_read
// CHECK: %[[BUF:.*]] = bufferization.to_buffer
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: hivm.hir.copy ins(%[[BUF]]
// CHECK: arith.addf
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>) outs(%arg2
func.func @test_no_fold_intervening_tensor_before_read(
    %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %out: memref<16x64xf16, #hivm.address_space<ub>>,
    %gm: memref<16x64xf16, #hivm.address_space<gm>>) {
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %t0 = arith.mulf %x, %y : tensor<16x64xf16>
  %buf = bufferization.to_buffer %t0 : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>)
                outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
  %t1 = arith.addf %x, %y : tensor<16x64xf16>
  hivm.hir.copy ins(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                outs(%out : memref<16x64xf16, #hivm.address_space<ub>>)
  bufferization.materialize_in_destination %t1 in restrict writable %gm
      : (tensor<16x64xf16>, memref<16x64xf16, #hivm.address_space<gm>>) -> ()
  return
}

// Negative: non-none fastmath flags block elementwise fusion.
// CHECK-LABEL: func.func @test_no_fuse_fastmath
// CHECK-NOT: bufferization.to_tensor
// CHECK: arith.addf %arg0, %arg1 fastmath<fast>
// CHECK-NOT: hivm.hir.vadd
// CHECK: bufferization.materialize_in_destination
func.func @test_no_fuse_fastmath(%x: tensor<16x64xf32>, %y: tensor<16x64xf32>) {
  %dst = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %sum = arith.addf %x, %y fastmath<fast> : tensor<16x64xf32>
  bufferization.materialize_in_destination %sum in restrict writable %dst
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  return
}

// Negative: intervening memory side effect between producer and materialize
// blocks elementwise fusion.
// CHECK-LABEL: func.func @test_no_fuse_intervening_side_effect
// CHECK-NOT: bufferization.to_tensor
// CHECK: arith.addf
// CHECK: memref.store
// CHECK-NOT: hivm.hir.vadd
// CHECK: bufferization.materialize_in_destination
func.func @test_no_fuse_intervening_side_effect(
    %x: tensor<16x64xf32>, %y: tensor<16x64xf32>,
    %flag: memref<1xf32, #hivm.address_space<ub>>, %v: f32) {
  %c0 = arith.constant 0 : index
  %dst = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
  %sum = arith.addf %x, %y : tensor<16x64xf32>
  memref.store %v, %flag[%c0] : memref<1xf32, #hivm.address_space<ub>>
  bufferization.materialize_in_destination %sum in restrict writable %dst
      : (tensor<16x64xf32>, memref<16x64xf32, #hivm.address_space<ub>>) -> ()
  return
}

// Negative: non-32-byte-aligned UB subview offsets (static or dynamic) must not
// fold or fuse into in-place UB vector ops.
// CHECK-LABEL: func.func @test_no_fold_unaligned_ub_subview
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: bufferization.to_buffer
// CHECK: hivm.hir.copy
// CHECK: bufferization.to_buffer
// CHECK: hivm.hir.copy
func.func @test_no_fold_unaligned_ub_subview(
    %t1: tensor<64xf16>, %t2: tensor<16x4xf16>, %off: index) {
  %b1 = memref.alloc() : memref<128xf16, #hivm.address_space<ub>>
  %sv1 = memref.subview %b1[1] [64] [1]
      : memref<128xf16, #hivm.address_space<ub>>
        to memref<64xf16, strided<[1], offset: 1>, #hivm.address_space<ub>>
  %m1 = bufferization.to_buffer %t1 : tensor<64xf16> to memref<64xf16>
  hivm.hir.copy ins(%m1 : memref<64xf16>)
                outs(%sv1 : memref<64xf16, strided<[1], offset: 1>, #hivm.address_space<ub>>)

  %b2 = memref.alloc() : memref<64x4xf16, #hivm.address_space<ub>>
  %sv2 = memref.subview %b2[%off, 0] [16, 4] [1, 1]
      : memref<64x4xf16, #hivm.address_space<ub>>
        to memref<16x4xf16, strided<[4, 1], offset: ?>, #hivm.address_space<ub>>
  %m2 = bufferization.to_buffer %t2 : tensor<16x4xf16> to memref<16x4xf16>
  hivm.hir.copy ins(%m2 : memref<16x4xf16>)
                outs(%sv2 : memref<16x4xf16, strided<[4, 1], offset: ?>, #hivm.address_space<ub>>)
  return
}

// Negative WAR: reading %dst after an enclosing scf.for loop (outside the
// writer's block) blocks folding so conditional/loop writes cannot clobber %dst.
// CHECK-LABEL: func.func @test_no_fold_post_loop_read
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.for
// CHECK:   bufferization.to_buffer
// CHECK:   hivm.hir.copy
// CHECK: }
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x64xf16, #hivm.address_space<ub>>) outs(%arg4
func.func @test_no_fold_post_loop_read(
    %n: index, %cond: i1, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %out: memref<16x64xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dst = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  scf.for %iv = %c0 to %n step %c1 {
    %sum = arith.addf %x, %y : tensor<16x64xf16>
    scf.if %cond {
      %buf = bufferization.to_buffer %sum : tensor<16x64xf16> to memref<16x64xf16>
      hivm.hir.copy ins(%buf : memref<16x64xf16>)
                    outs(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
    }
  }
  hivm.hir.copy ins(%dst : memref<16x64xf16, #hivm.address_space<ub>>)
                outs(%out : memref<16x64xf16, #hivm.address_space<ub>>)
  return
}

// Negative: cap fill duplication when a constant fill feeds more than 8 scf.if
// branch blocks.
// CHECK-LABEL: func.func @test_no_sink_too_many_clones
// CHECK: %[[E:.*]] = tensor.empty() : tensor<16x256xbf16>
// CHECK: %[[F:.*]] = linalg.fill ins({{.*}}) outs(%[[E]] : tensor<16x256xbf16>)
// CHECK: scf.if %arg0 {
// CHECK-NOT: linalg.fill
// CHECK:   bufferization.materialize_in_destination %[[F]]
func.func @test_no_sink_too_many_clones(
    %c0: i1, %c1: i1, %c2: i1, %c3: i1, %c4: i1,
    %out: memref<16x256xbf16, #hivm.address_space<gm>>) {
  %cst = arith.constant 0.0 : bf16
  %e = tensor.empty() : tensor<16x256xbf16>
  %f = linalg.fill ins(%cst : bf16) outs(%e : tensor<16x256xbf16>) -> tensor<16x256xbf16>
  scf.if %c0 {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  } else {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  scf.if %c1 {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  } else {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  scf.if %c2 {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  } else {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  scf.if %c3 {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  } else {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  scf.if %c4 {
    bufferization.materialize_in_destination %f in restrict writable %out
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  return
}

// Negative: UB optimization patterns skip tt.func during the first
// CommonIRToHIVM pass (before TritonToLinalg lowers kernels to func.func).
// CHECK-LABEL: tt.func @test_skip_tt_func_first_pass
// CHECK: %[[FILL:.*]] = linalg.fill
// CHECK: scf.if %arg0 {
// CHECK-NOT: linalg.fill
// CHECK:   bufferization.materialize_in_destination %[[FILL]]
// CHECK: }
// CHECK: arith.addf
// CHECK-NOT: hivm.hir.vadd
// CHECK: bufferization.to_buffer
// CHECK: hivm.hir.copy
tt.func @test_skip_tt_func_first_pass(
    %c0: i1, %x: tensor<16x64xf16>, %y: tensor<16x64xf16>,
    %gm: memref<16x256xbf16, #hivm.address_space<gm>>) {
  %cst = arith.constant 0.0 : bf16
  %e = tensor.empty() : tensor<16x256xbf16>
  %f = linalg.fill ins(%cst : bf16) outs(%e : tensor<16x256xbf16>) -> tensor<16x256xbf16>
  scf.if %c0 {
    bufferization.materialize_in_destination %f in restrict writable %gm
        : (tensor<16x256xbf16>, memref<16x256xbf16, #hivm.address_space<gm>>) -> ()
  }
  %dst0 = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %sum = arith.addf %x, %y : tensor<16x64xf16>
  bufferization.materialize_in_destination %sum in restrict writable %dst0
      : (tensor<16x64xf16>, memref<16x64xf16, #hivm.address_space<ub>>) -> ()
  %dst1 = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
  %buf = bufferization.to_buffer %x : tensor<16x64xf16> to memref<16x64xf16>
  hivm.hir.copy ins(%buf : memref<16x64xf16>)
                outs(%dst1 : memref<16x64xf16, #hivm.address_space<ub>>)
  tt.return
}
