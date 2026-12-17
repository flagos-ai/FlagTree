// Copyright 2026- FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// RUN: triton-opt %s --commonir-to-hivm | FileCheck %s

module {
  // CHECK-LABEL: func.func @test_lower_builtin_nd2nz_4d_static
  // CHECK-SAME: mix_mode = "aic"
  // CHECK: %[[L1:.*]] = memref.alloc() : memref<16x4x16x32xi8, #hivm.address_space<cbuf>>
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0 to offset: [128], sizes: [64, 512], strides: [512, 1] : memref<?xi8> to memref<64x512xi8, strided<[512, 1], offset: 128>>
  // CHECK: hivm.hir.nd2nz {dst_continuous} ins(%[[GM]] : memref<64x512xi8, strided<[512, 1], offset: 128>>) outs(%[[L1]] : memref<16x4x16x32xi8, #hivm.address_space<cbuf>>)
  // CHECK-NOT: hivm.hir.custom
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK-NOT: hivm.hir.copy
  func.func @test_lower_builtin_nd2nz_4d_static(%src: memref<?xi8>) attributes {mix_mode = "aiv"} {
    %rc = memref.reinterpret_cast %src to offset: [128], sizes: [32768], strides: [1] : memref<?xi8> to memref<32768xi8, strided<[1], offset: 128>>
    %buf = memref.alloc() : memref<16x4x16x32xi8, #hivm.address_space<cbuf>>
    %t = bufferization.to_tensor %buf restrict writable : memref<16x4x16x32xi8, #hivm.address_space<cbuf>> to tensor<16x4x16x32xi8>
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %res = hivm.hir.custom {
      arg_attrs = [],
      hivm.pipe = #hivm.pipe<PIPE_MTE2>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "__builtin_nd2nz"
    } "__builtin_nd2nz" ins(%rc, %c64, %c512, %c512 : memref<32768xi8, strided<[1], offset: 128>>, i64, i64, i64) outs(%t : tensor<16x4x16x32xi8>) -> tensor<16x4x16x32xi8>
    %res_buf = bufferization.to_buffer %res : tensor<16x4x16x32xi8> to memref<16x4x16x32xi8>
    hivm.hir.copy ins(%res_buf : memref<16x4x16x32xi8>) outs(%buf : memref<16x4x16x32xi8, #hivm.address_space<cbuf>>)
    return
  }

  // CHECK-LABEL: func.func @test_lower_builtin_nd2nz_3d_subview_dynamic
  // CHECK-SAME: mix_mode = "mix"
  // CHECK: %[[L1:.*]] = memref.alloc() : memref<16x128x32xi8, #hivm.address_space<cbuf>>
  // CHECK: %[[SUB:.*]] = memref.subview %[[L1]][0, 64, 0] [16, 64, 32] [1, 1, 1]
  // CHECK: %[[EXP:.*]] = memref.expand_shape %[[SUB]] {{\[\[}}0], [1, 2], [3]] output_shape [16, 4, 16, 32] : memref<16x64x32xi8, strided<[4096, 32, 1], offset: 2048>, #hivm.address_space<cbuf>> into memref<16x4x16x32xi8, strided<[4096, 512, 32, 1], offset: 2048>, #hivm.address_space<cbuf>>
  // CHECK: %[[ROWS:.*]] = arith.index_cast %arg2 : i64 to index
  // CHECK: %[[STRIDE:.*]] = arith.index_cast %arg3 : i64 to index
  // CHECK: %[[GM:.*]] = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [%[[ROWS]], 512], strides: [%[[STRIDE]], 1] : memref<?xi8> to memref<?x512xi8, strided<[?, 1], offset: ?>>
  // CHECK: hivm.hir.nd2nz {dst_continuous} ins(%[[GM]] : memref<?x512xi8, strided<[?, 1], offset: ?>>) outs(%[[EXP]] : memref<16x4x16x32xi8, strided<[4096, 512, 32, 1], offset: 2048>, #hivm.address_space<cbuf>>)
  // CHECK-NOT: hivm.hir.custom
  func.func @test_lower_builtin_nd2nz_3d_subview_dynamic(%src: memref<?xi8>, %off: index, %rows: i64, %stride: i64, %val: tensor<16xf32>) attributes {mix_mode = "aiv"} {
    %c32768 = arith.constant 32768 : index
    %rc = memref.reinterpret_cast %src to offset: [%off], sizes: [%c32768], strides: [1] : memref<?xi8> to memref<?xi8, strided<[1], offset: ?>>
    %l1 = memref.alloc() : memref<16x128x32xi8, #hivm.address_space<cbuf>>
    %sub = memref.subview %l1[0, 64, 0] [16, 64, 32] [1, 1, 1] : memref<16x128x32xi8, #hivm.address_space<cbuf>> to memref<16x64x32xi8, strided<[4096, 32, 1], offset: 2048>, #hivm.address_space<cbuf>>
    %t = bufferization.to_tensor %sub restrict writable : memref<16x64x32xi8, strided<[4096, 32, 1], offset: 2048>, #hivm.address_space<cbuf>> to tensor<16x64x32xi8>
    %c512 = arith.constant 512 : i64
    %res = hivm.hir.custom {
      arg_attrs = [],
      hivm.pipe = #hivm.pipe<PIPE_MTE2>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "__builtin_nd2nz"
    } "__builtin_nd2nz" ins(%rc, %rows, %c512, %stride : memref<?xi8, strided<[1], offset: ?>>, i64, i64, i64) outs(%t : tensor<16x64x32xi8>) -> tensor<16x64x32xi8>
    bufferization.materialize_in_destination %res in restrict writable %sub : (tensor<16x64x32xi8>, memref<16x64x32xi8, strided<[4096, 32, 1], offset: 2048>, #hivm.address_space<cbuf>>) -> ()
    %ub = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
    bufferization.materialize_in_destination %val in restrict writable %ub : (tensor<16xf32>, memref<16xf32, #hivm.address_space<ub>>) -> ()
    return
  }

  // CHECK-LABEL: func.func @test_fold_inplace_self_copy_cbuf
  // CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x64xf16, #hivm.address_space<cbuf>>
  // CHECK: %[[RES:.*]] = hivm.hir.custom
  // CHECK: bufferization.materialize_in_destination %[[RES]] in restrict writable %[[BUF]]
  // CHECK-NOT: hivm.hir.copy
  func.func @test_fold_inplace_self_copy_cbuf(%src: memref<?xf16>, %idx: memref<?xi32>) attributes {mix_mode = "mix"} {
    %buf = memref.alloc() : memref<16x64xf16, #hivm.address_space<cbuf>>
    %t = bufferization.to_tensor %buf restrict writable : memref<16x64xf16, #hivm.address_space<cbuf>> to tensor<16x64xf16>
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %res = hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_MTE2>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_gather_gm_to_l1_half"
    } "gather_gm_to_l1" ins(%src, %idx, %c16, %c64 : memref<?xf16>, memref<?xi32>, i32, i32) outs(%t : tensor<16x64xf16>) -> tensor<16x64xf16>
    %res_buf = bufferization.to_buffer %res : tensor<16x64xf16> to memref<16x64xf16>
    hivm.hir.copy ins(%res_buf : memref<16x64xf16>) outs(%buf : memref<16x64xf16, #hivm.address_space<cbuf>>)
    return
  }

  // CHECK-LABEL: func.func @test_fold_inplace_self_copy_l0c
  // CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x16xi32, #hivm.address_space<cc>>
  // CHECK: hivm.hir.custom
  // CHECK-SAME: outs(%[[BUF]] : memref<16x16xi32, #hivm.address_space<cc>>)
  // CHECK: hivm.hir.custom
  // CHECK-SAME: outs(%[[BUF]] : memref<16x16xi32, #hivm.address_space<cc>>)
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[BUF]],
  func.func @test_fold_inplace_self_copy_l0c(%gm: memref<?xi32>) attributes {mix_mode = "aic"} {
    %buf = memref.alloc() : memref<16x16xi32, #hivm.address_space<cc>>
    %t = bufferization.to_tensor %buf restrict writable : memref<16x16xi32, #hivm.address_space<cc>> to tensor<16x16xi32>
    %c0_i32 = arith.constant 0 : i32
    %c16_i16 = arith.constant 16 : i16
    %c32_i16 = arith.constant 32 : i16
    %c0_i8 = arith.constant 0 : i8
    %false = arith.constant false
    %true = arith.constant true
    %partial = hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_M>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_mmad_s8_r2"
    } "mmad" ins(%c0_i32, %c0_i32, %c16_i16, %c16_i16, %c32_i16, %false, %c0_i32, %false, %false, %false, %c0_i8, %false, %false, %true : i32, i32, i16, i16, i16, i1, i32, i1, i1, i1, i8, i1, i1, i1) outs(%t : tensor<16x16xi32>) -> tensor<16x16xi32>
    %res = hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_M>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_mmad_s8_r2"
    } "mmad" ins(%c0_i32, %c0_i32, %c16_i16, %c16_i16, %c32_i16, %false, %c0_i32, %false, %false, %false, %c0_i8, %false, %false, %false : i32, i32, i16, i16, i16, i1, i32, i1, i1, i1, i8, i1, i1, i1) outs(%partial : tensor<16x16xi32>) -> tensor<16x16xi32>
    %res_buf = bufferization.to_buffer %res : tensor<16x16xi32> to memref<16x16xi32>
    hivm.hir.copy ins(%res_buf : memref<16x16xi32>) outs(%buf : memref<16x16xi32, #hivm.address_space<cc>>)
    %read = bufferization.to_tensor %buf restrict : memref<16x16xi32, #hivm.address_space<cc>> to tensor<16x16xi32>
    %stride = arith.constant 16 : i32
    %zero = arith.constant 0 : i16
    %one = arith.constant 1 : i16
    %deq = arith.constant 0 : i64
    hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_FIX>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s2"
    } "fixpipe_l0c2gm" ins(%gm, %read, %c16_i16, %c16_i16, %c16_i16, %stride, %c0_i32, %deq, %one, %zero, %zero, %false, %c0_i8, %false : memref<?xi32>, tensor<16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)
    return
  }

  // A 4D L0C BF16 accumulation bound directly to Fixpipe F322BF16.
  // CHECK-LABEL: func.func @test_bind_4d_l0c_bf16_fixpipe
  // CHECK: %[[BUF4:.*]] = memref.alloc() : memref<1x1x16x16xf32, #hivm.address_space<cc>>
  // CHECK: hivm.hir.custom
  // CHECK-SAME: outs(%[[BUF4]] : memref<1x1x16x16xf32, #hivm.address_space<cc>>)
  // CHECK: hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[BUF4]],
  func.func @test_bind_4d_l0c_bf16_fixpipe(%gm: memref<?xbf16>) attributes {mix_mode = "aic"} {
    %buf = memref.alloc() : memref<1x1x16x16xf32, #hivm.address_space<cc>>
    %t = bufferization.to_tensor %buf restrict writable : memref<1x1x16x16xf32, #hivm.address_space<cc>> to tensor<1x1x16x16xf32>
    %c0_i32 = arith.constant 0 : i32
    %c16_i16 = arith.constant 16 : i16
    %c16_i32 = arith.constant 16 : i32
    %c0_i8 = arith.constant 0 : i8
    %false = arith.constant false
    %true = arith.constant true
    %res = hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_M>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_mmad_bf16_r4"
    } "mmad" ins(%c0_i32, %c0_i32, %c16_i16, %c16_i16, %c16_i16, %false, %c0_i32, %false, %false, %false, %c0_i8, %false, %false, %true : i32, i32, i16, i16, i16, i1, i32, i1, i1, i1, i8, i1, i1, i1) outs(%t : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    bufferization.materialize_in_destination %res in restrict writable %buf : (tensor<1x1x16x16xf32>, memref<1x1x16x16xf32, #hivm.address_space<cc>>) -> ()
    %read = bufferization.to_tensor %buf restrict : memref<1x1x16x16xf32, #hivm.address_space<cc>> to tensor<1x1x16x16xf32>
    %zero = arith.constant 0 : i16
    %one = arith.constant 1 : i16
    %deq = arith.constant 0 : i64
    hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_FIX>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_fixpipe_l0c2gm_f32_to_bf16_d1_s4"
    } "fixpipe_l0c2gm" ins(%gm, %read, %c16_i16, %c16_i16, %c16_i16, %c16_i32, %c16_i32, %deq, %one, %zero, %zero, %false, %c0_i8, %false : memref<?xbf16>, tensor<1x1x16x16xf32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)
    return
  }

  // Native `hivm.hir.mmadL1` forwarded across two overwriting tiles inside a
  // loop on a shared L0C buffer: materialize_in_destination is dropped while
  // each tile keeps its own writable init view and feeds Fixpipe directly.
  // CHECK-LABEL: func.func @test_forward_mmad_l1_on_l0c_loop_reuse
  // CHECK: %[[CC:.*]] = memref.alloc() : memref<4x4x16x16xi32, #hivm.address_space<cc>>
  // CHECK: scf.for
  // CHECK:   %[[INIT0:.*]] = bufferization.to_tensor %[[CC]] restrict writable
  // CHECK:   %[[R0:.*]] = hivm.hir.mmadL1
  // CHECK-SAME: outs(%[[INIT0]] : tensor<4x4x16x16xi32>)
  // CHECK:   hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[R0]],
  // CHECK:   %[[INIT1:.*]] = bufferization.to_tensor %[[CC]] restrict writable
  // CHECK:   %[[R1:.*]] = hivm.hir.mmadL1
  // CHECK-SAME: outs(%[[INIT1]] : tensor<4x4x16x16xi32>)
  // CHECK:   hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[R1]],
  // CHECK-NOT: bufferization.materialize_in_destination
  func.func @test_forward_mmad_l1_on_l0c_loop_reuse(%gm: memref<?xi32>, %a: tensor<4x4x16x32xi8>, %b: tensor<4x4x16x32xi8>, %n: index) attributes {mix_mode = "aic"} {
    %cc = memref.alloc() : memref<4x4x16x16xi32, #hivm.address_space<cc>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c64_i16 = arith.constant 64 : i16
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i16 = arith.constant 1 : i16
    %c0_i16 = arith.constant 0 : i16
    %c0_i8 = arith.constant 0 : i8
    %true = arith.constant true
    %false = arith.constant false
    scf.for %iv = %c0 to %n step %c1 {
      %ct0 = bufferization.to_tensor %cc restrict writable : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
      %r0 = hivm.hir.mmadL1 {already_set_real_mkn, b_transpose, fixpipe_for_result_already_inserted = true} ins(%a, %b, %true, %c64, %c128, %c64 : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>, i1, index, index, index) outs(%ct0 : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
      bufferization.materialize_in_destination %r0 in restrict writable %cc : (tensor<4x4x16x16xi32>, memref<4x4x16x16xi32, #hivm.address_space<cc>>) -> ()
      %cf0 = bufferization.to_tensor %cc restrict : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
      hivm.hir.custom {
        arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
        bitcode = "/tmp/dummy.bc",
        hivm.pipe = #hivm.pipe<PIPE_FIX>,
        hivm.tcore_type = #hivm.tcore_type<CUBE>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s4"
      } "fixpipe_l0c2gm" ins(%gm, %cf0, %c64_i16, %c64_i16, %c64_i16, %c64_i32, %c0_i32, %c0_i64, %c1_i16, %c0_i16, %c0_i16, %false, %c0_i8, %false : memref<?xi32>, tensor<4x4x16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)

      %ct1 = bufferization.to_tensor %cc restrict writable : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
      %r1 = hivm.hir.mmadL1 {already_set_real_mkn, b_transpose, fixpipe_for_result_already_inserted = true} ins(%a, %b, %true, %c64, %c128, %c64 : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>, i1, index, index, index) outs(%ct1 : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
      bufferization.materialize_in_destination %r1 in restrict writable %cc : (tensor<4x4x16x16xi32>, memref<4x4x16x16xi32, #hivm.address_space<cc>>) -> ()
      %cf1 = bufferization.to_tensor %cc restrict : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
      hivm.hir.custom {
        arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
        bitcode = "/tmp/dummy.bc",
        hivm.pipe = #hivm.pipe<PIPE_FIX>,
        hivm.tcore_type = #hivm.tcore_type<CUBE>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>,
        symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s4"
      } "fixpipe_l0c2gm" ins(%gm, %cf1, %c64_i16, %c64_i16, %c64_i16, %c64_i32, %c0_i32, %c0_i64, %c1_i16, %c0_i16, %c0_i16, %false, %c0_i8, %false : memref<?xi32>, tensor<4x4x16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)
    }
    return
  }

  // Native `hivm.hir.mmadL1` bound via pre-fold `to_buffer + hivm.hir.copy`
  // reused across two tiles: ReadFixpipeFromL0C must defer to
  // ForwardMmadL1OnL0C so neither tile leaks a memref Fixpipe operand or
  // leaves an illegal materialize_in_destination on L0C.
  // CHECK-LABEL: func.func @test_forward_mmad_l1_copy_reuse_no_fixpipe_race
  // CHECK: %[[CC:.*]] = memref.alloc() : memref<4x4x16x16xi32, #hivm.address_space<cc>>
  // CHECK: %[[R0:.*]] = hivm.hir.mmadL1
  // CHECK: hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[R0]],
  // CHECK: %[[R1:.*]] = hivm.hir.mmadL1
  // CHECK: hivm.hir.custom
  // CHECK-SAME: "fixpipe_l0c2gm" ins(%arg0, %[[R1]],
  // CHECK-NOT: bufferization.materialize_in_destination
  // CHECK-NOT: hivm.hir.copy
  func.func @test_forward_mmad_l1_copy_reuse_no_fixpipe_race(%gm: memref<?xi32>, %a: tensor<4x4x16x32xi8>, %b: tensor<4x4x16x32xi8>) attributes {mix_mode = "aic"} {
    %cc = memref.alloc() : memref<4x4x16x16xi32, #hivm.address_space<cc>>
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c64_i16 = arith.constant 64 : i16
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i16 = arith.constant 1 : i16
    %c0_i16 = arith.constant 0 : i16
    %c0_i8 = arith.constant 0 : i8
    %true = arith.constant true
    %false = arith.constant false

    %ct0 = bufferization.to_tensor %cc restrict writable : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
    %r0 = hivm.hir.mmadL1 {already_set_real_mkn, b_transpose, fixpipe_for_result_already_inserted = true} ins(%a, %b, %true, %c64, %c128, %c64 : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>, i1, index, index, index) outs(%ct0 : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
    %b0 = bufferization.to_buffer %r0 : tensor<4x4x16x16xi32> to memref<4x4x16x16xi32>
    hivm.hir.copy ins(%b0 : memref<4x4x16x16xi32>) outs(%cc : memref<4x4x16x16xi32, #hivm.address_space<cc>>)
    %cf0 = bufferization.to_tensor %cc restrict : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
    hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_FIX>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s4"
    } "fixpipe_l0c2gm" ins(%gm, %cf0, %c64_i16, %c64_i16, %c64_i16, %c64_i32, %c0_i32, %c0_i64, %c1_i16, %c0_i16, %c0_i16, %false, %c0_i8, %false : memref<?xi32>, tensor<4x4x16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)

    %ct1 = bufferization.to_tensor %cc restrict writable : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
    %r1 = hivm.hir.mmadL1 {already_set_real_mkn, b_transpose, fixpipe_for_result_already_inserted = true} ins(%a, %b, %true, %c64, %c128, %c64 : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>, i1, index, index, index) outs(%ct1 : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
    %b1 = bufferization.to_buffer %r1 : tensor<4x4x16x16xi32> to memref<4x4x16x16xi32>
    hivm.hir.copy ins(%b1 : memref<4x4x16x16xi32>) outs(%cc : memref<4x4x16x16xi32, #hivm.address_space<cc>>)
    %cf1 = bufferization.to_tensor %cc restrict : memref<4x4x16x16xi32, #hivm.address_space<cc>> to tensor<4x4x16x16xi32>
    hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_FIX>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s4"
    } "fixpipe_l0c2gm" ins(%gm, %cf1, %c64_i16, %c64_i16, %c64_i16, %c64_i32, %c0_i32, %c0_i64, %c1_i16, %c0_i16, %c0_i16, %false, %c0_i8, %false : memref<?xi32>, tensor<4x4x16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)
    return
  }

  // A write between the view and Fixpipe must not change the value being read.
  // CHECK-LABEL: func.func @test_fixpipe_after_write
  // CHECK: "fixpipe_l0c2gm" ins(%arg0, %{{.*}}, {{.*}} : memref<?xi32>, tensor<16x16xi32>,
  func.func @test_fixpipe_after_write(%gm: memref<?xi32>, %data: tensor<16x16xi32>) attributes {mix_mode = "aic"} {
    %buf = memref.alloc() : memref<16x16xi32, #hivm.address_space<cc>>
    %read = bufferization.to_tensor %buf restrict : memref<16x16xi32, #hivm.address_space<cc>> to tensor<16x16xi32>
    bufferization.materialize_in_destination %data in writable %buf : (tensor<16x16xi32>, memref<16x16xi32, #hivm.address_space<cc>>) -> ()
    %c0_i32 = arith.constant 0 : i32
    %c16_i16 = arith.constant 16 : i16
    %c0_i8 = arith.constant 0 : i8
    %false = arith.constant false
    %stride = arith.constant 16 : i32
    %zero = arith.constant 0 : i16
    %one = arith.constant 1 : i16
    %deq = arith.constant 0 : i64
    hivm.hir.custom {
      arg_attrs = [{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}],
      bitcode = "/tmp/dummy.bc",
      hivm.pipe = #hivm.pipe<PIPE_FIX>,
      hivm.tcore_type = #hivm.tcore_type<CUBE>,
      hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "custom_fixpipe_l0c2gm_s32_noquant_d1_s2"
    } "fixpipe_l0c2gm" ins(%gm, %read, %c16_i16, %c16_i16, %c16_i16, %stride, %c0_i32, %deq, %one, %zero, %zero, %false, %c0_i8, %false : memref<?xi32>, tensor<16x16xi32>, i16, i16, i16, i32, i32, i64, i16, i16, i16, i1, i8, i1)
    return
  }

}
