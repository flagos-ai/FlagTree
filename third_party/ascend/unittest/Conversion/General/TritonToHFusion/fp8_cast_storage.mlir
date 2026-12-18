// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -ascend-legalize-cast-storage | FileCheck %s

// CHECK-LABEL: tt.func @desc_pad_zero_fp8
// CHECK: %[[SRC:.*]] = tt.bitcast %arg0 : !tt.ptr<f8E4M3FN> -> !tt.ptr<i8>
// CHECK: %[[IN_DESC:.*]] = tt.make_tensor_descriptor %[[SRC]], [%arg2, %arg3], [%arg4, %arg5] : <i8>, <tensor<16x32xui8>>
// CHECK: %[[DST:.*]] = tt.bitcast %arg1 : !tt.ptr<f8E4M3FN> -> !tt.ptr<i8>
// CHECK: %[[OUT_DESC:.*]] = tt.make_tensor_descriptor %[[DST]], [%arg2, %arg3], [%arg4, %arg5] : <i8>, <tensor<16x32xui8>>
// CHECK: %[[VAL:.*]] = tt.descriptor_load %[[IN_DESC]][%arg6, %arg7] : !tt.tensordesc<tensor<16x32xui8>> -> tensor<16x32xi8>
// CHECK: tt.descriptor_store %[[OUT_DESC]][%arg6, %arg7], %[[VAL]] : !tt.tensordesc<tensor<16x32xui8>>, tensor<16x32xi8>
// CHECK-NOT: tensor<16x32xf8E4M3FN>
tt.func @desc_pad_zero_fp8(%src: !tt.ptr<f8E4M3FN>, %dst: !tt.ptr<f8E4M3FN>, %m: i32, %n: i32, %s0: i64, %s1: i64, %i: i32, %j: i32) {
  %in_desc = tt.make_tensor_descriptor %src, [%m, %n], [%s0, %s1] : !tt.ptr<f8E4M3FN>, !tt.tensordesc<tensor<16x32xf8E4M3FN>>
  %out_desc = tt.make_tensor_descriptor %dst, [%m, %n], [%s0, %s1] : !tt.ptr<f8E4M3FN>, !tt.tensordesc<tensor<16x32xf8E4M3FN>>
  %v = tt.descriptor_load %in_desc[%i, %j] : !tt.tensordesc<tensor<16x32xf8E4M3FN>> -> tensor<16x32xf8E4M3FN>
  tt.descriptor_store %out_desc[%i, %j], %v : !tt.tensordesc<tensor<16x32xf8E4M3FN>>, tensor<16x32xf8E4M3FN>
  tt.return
}

// CHECK-LABEL: tt.func @desc_pad_nan_fp8
// CHECK-NOT: tt.make_tensor_descriptor
// CHECK-NOT: tt.descriptor_load
// CHECK: arith.constant dense<127> : tensor<8x16xi8>
// CHECK: tt.load {{.*}} : tensor<8x16x!tt.ptr<i8>>
// CHECK: tt.store {{.*}} : tensor<8x16x!tt.ptr<i8>>
tt.func @desc_pad_nan_fp8(%src: !tt.ptr<f8E4M3FN>, %dst: !tt.ptr<i8>, %m: i32, %n: i32, %s0: i64, %s1: i64, %i: i32, %j: i32, %dst_ptrs: tensor<8x16x!tt.ptr<i8>>) {
  %desc = tt.make_tensor_descriptor %src, [%m, %n], [%s0, %s1] {padding = 2 : i32} : !tt.ptr<f8E4M3FN>, !tt.tensordesc<tensor<8x16xf8E4M3FN>>
  %v = tt.descriptor_load %desc[%i, %j] : !tt.tensordesc<tensor<8x16xf8E4M3FN>> -> tensor<8x16xf8E4M3FN>
  %raw = tt.bitcast %v : tensor<8x16xf8E4M3FN> -> tensor<8x16xi8>
  tt.store %dst_ptrs, %raw : tensor<8x16x!tt.ptr<i8>>
  tt.return
}

// CHECK-LABEL: tt.func @structural_and_scf_fp8
// CHECK-NOT: arith.select {{.*}}f8E4M3FN
// CHECK-NOT: tt.trans {{.*}}f8E4M3FN
// CHECK-NOT: scf.for {{.*}}f8E4M3FN
// CHECK-NOT: arith.constant {{.*}}f8E4M3FN
// CHECK: arith.constant dense<56> : tensor<8x16xi8>
// CHECK: scf.for {{.*}} -> (tensor<8x16xi8>)
// CHECK: arith.select {{.*}} : tensor<8x16xi1>, tensor<8x16xi8>
// CHECK: scf.yield {{.*}} : tensor<8x16xi8>
// CHECK: tt.trans {{.*}} : tensor<8x16xi8> -> tensor<16x8xi8>
// CHECK: tt.store {{.*}} : tensor<16x8x!tt.ptr<i8>>
tt.func @structural_and_scf_fp8(%ptrs: tensor<8x16x!tt.ptr<f8E4M3FN>>, %dst: tensor<16x8x!tt.ptr<f8E4M3FN>>, %cond: tensor<8x16xi1>, %end: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant dense<1.0> : tensor<8x16xf8E4M3FN>
  %acc = scf.for %i = %c0 to %end step %c1 iter_args(%cur = %init) -> (tensor<8x16xf8E4M3FN>) {
    %v = tt.load %ptrs : tensor<8x16x!tt.ptr<f8E4M3FN>>
    %sel = arith.select %cond, %v, %cur : tensor<8x16xi1>, tensor<8x16xf8E4M3FN>
    scf.yield %sel : tensor<8x16xf8E4M3FN>
  }
  %t = tt.trans %acc {order = array<i32: 1, 0>} : tensor<8x16xf8E4M3FN> -> tensor<16x8xf8E4M3FN>
  tt.store %dst, %t : tensor<16x8x!tt.ptr<f8E4M3FN>>
  tt.return
}

// CHECK-LABEL: tt.func @cat_join_split_gather_slice_fp8
// CHECK-NOT: tt.cat {{.*}}f8E5M2
// CHECK-NOT: tt.join {{.*}}f8E5M2
// CHECK-NOT: tt.split {{.*}}f8E5M2
// CHECK-NOT: tt.gather {{.*}}f8E5M2
// CHECK-NOT: tensor.extract_slice {{.*}}f8E5M2
// CHECK-NOT: tensor.insert_slice {{.*}}f8E5M2
// CHECK: tt.cat {{.*}} : tensor<8xi8> -> tensor<16xi8>
// CHECK: tt.gather {{.*}} : (tensor<16xi8>, tensor<16xi32>) -> tensor<16xi8>
// CHECK: tt.join {{.*}} : tensor<16xi8> -> tensor<16x2xi8>
// CHECK: tt.split {{.*}} : tensor<16x2xi8> -> tensor<16xi8>
// CHECK: tensor.extract_slice {{.*}} : tensor<16xi8> to tensor<8xi8>
// CHECK: tensor.insert_slice {{.*}} : tensor<8xi8> into tensor<16xi8>
tt.func @cat_join_split_gather_slice_fp8(%pa: tensor<8x!tt.ptr<f8E5M2>>, %pb: tensor<8x!tt.ptr<f8E5M2>>, %idx: tensor<16xi32>, %dst: tensor<16x!tt.ptr<f8E5M2>>) {
  %a = tt.load %pa : tensor<8x!tt.ptr<f8E5M2>>
  %b = tt.load %pb : tensor<8x!tt.ptr<f8E5M2>>
  %c = tt.cat %a, %b : tensor<8xf8E5M2> -> tensor<16xf8E5M2>
  %g = tt.gather %c[%idx] {axis = 0 : i32} : (tensor<16xf8E5M2>, tensor<16xi32>) -> tensor<16xf8E5M2>
  %j = tt.join %c, %g : tensor<16xf8E5M2> -> tensor<16x2xf8E5M2>
  %s0, %s1 = tt.split %j : tensor<16x2xf8E5M2> -> tensor<16xf8E5M2>
  %sl = tensor.extract_slice %s0[0] [8] [1] : tensor<16xf8E5M2> to tensor<8xf8E5M2>
  %ins = tensor.insert_slice %sl into %s1[8] [8] [1] : tensor<8xf8E5M2> into tensor<16xf8E5M2>
  tt.store %dst, %ins : tensor<16x!tt.ptr<f8E5M2>>
  tt.return
}

// CHECK-LABEL: tt.func @native_fp16_untouched
// CHECK-NOT: tt.bitcast
// CHECK: tt.make_tensor_descriptor {{.*}} : <f16>, <tensor<16x32xf16>>
// CHECK: tt.trans {{.*}} : tensor<16x32xf16> -> tensor<32x16xf16>
tt.func @native_fp16_untouched(%src: !tt.ptr<f16>, %dst: tensor<32x16x!tt.ptr<f16>>, %m: i32, %n: i32, %s0: i64, %s1: i64, %i: i32, %j: i32) {
  %desc = tt.make_tensor_descriptor %src, [%m, %n], [%s0, %s1] : !tt.ptr<f16>, !tt.tensordesc<tensor<16x32xf16>>
  %v = tt.descriptor_load %desc[%i, %j] : !tt.tensordesc<tensor<16x32xf16>> -> tensor<16x32xf16>
  %t = tt.trans %v {order = array<i32: 1, 0>} : tensor<16x32xf16> -> tensor<32x16xf16>
  tt.store %dst, %t : tensor<32x16x!tt.ptr<f16>>
  tt.return
}
