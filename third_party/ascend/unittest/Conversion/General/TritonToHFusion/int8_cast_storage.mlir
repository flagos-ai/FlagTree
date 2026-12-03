// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -ascend-legalize-cast-storage | FileCheck %s

// CHECK-LABEL: tt.func @copy_fp8
// CHECK: tt.bitcast {{.*}} : !tt.ptr<f8E5M2> -> !tt.ptr<i8>
// CHECK: tt.bitcast {{.*}} : f8E5M2 -> i8
// CHECK: tt.load {{.*}} : !tt.ptr<i8>
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
tt.func @copy_fp8(%src: !tt.ptr<f8E5M2>, %dst: !tt.ptr<f8E5M2>, %mask: i1, %other: f8E5M2) {
  %v = tt.load %src, %mask, %other : !tt.ptr<f8E5M2>
  tt.store %dst, %v, %mask : !tt.ptr<f8E5M2>
  tt.return
}

// CHECK-LABEL: tt.func @load_f64
// CHECK: tt.load {{.*}} : !tt.ptr<i64>
// CHECK: tt.bitcast {{.*}} : i64 -> f64
tt.func @load_f64(%src: !tt.ptr<f64>) -> f64 {
  %v = tt.load %src : !tt.ptr<f64>
  tt.return %v : f64
}

// CHECK-LABEL: tt.func @native_f16
// CHECK-NOT: tt.bitcast
// CHECK: tt.load {{.*}} : !tt.ptr<f16>
tt.func @native_f16(%src: !tt.ptr<f16>) -> f16 {
  %v = tt.load %src : !tt.ptr<f16>
  tt.return %v : f16
}

// CHECK-LABEL: tt.func @mixed_f8E5M2
// CHECK-NOT: tt.make_tensor_ptr %arg0
// CHECK: tt.make_tensor_ptr %arg1, [%arg3], [%arg4], [%arg5] {order = array<i32: 0>} : <tensor<16xf16>>
// CHECK-NOT: tt.broadcast
// CHECK: arith.constant dense<0x7E> : tensor<16xf8E5M2>
// CHECK: tt.load {{.*}}cacheModifier = cg evictionPolicy = evict_first {isVolatile = true} : tensor<16x!tt.ptr<i8>>
// CHECK: tt.store {{.*}} : !tt.ptr<tensor<16xf16>>
// CHECK: tt.load %arg2 {{.*}} : !tt.ptr<tensor<16xf16>>
tt.func @mixed_f8E5M2(%soft: !tt.ptr<f8E5M2>, %native: !tt.ptr<f16>, %incoming: !tt.ptr<tensor<16xf16>>, %n: i64, %stride: i64, %offset: i32) -> (tensor<16xf8E5M2>, tensor<16xf16>) {
  %p = tt.make_tensor_ptr %soft, [%n], [%stride], [%offset] {order = array<i32: 0>} : !tt.ptr<tensor<16xf8E5M2>>
  %q = tt.make_tensor_ptr %native, [%n], [%stride], [%offset] {order = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
  %x = tt.load %p {boundaryCheck = array<i32: 0>, padding = 2 : i32, cache = 3 : i32, evict = 2 : i32, isVolatile = true} : !tt.ptr<tensor<16xf8E5M2>>
  %zero = arith.constant dense<0.0> : tensor<16xf16>
  tt.store %q, %zero {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
  %y = tt.load %incoming {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<16xf16>>
  tt.return %x, %y : tensor<16xf8E5M2>, tensor<16xf16>
}

// CHECK-LABEL: tt.func @mixed_f64
// CHECK-NOT: tt.make_tensor_ptr %arg0
// CHECK: tt.make_tensor_ptr %arg1, [%arg3], [%arg4], [%arg5] {order = array<i32: 0>} : <tensor<16xi8>>
// CHECK: arith.constant dense<0x7FF8000000000000> : tensor<16xf64>
// CHECK: tt.load {{.*}}cacheModifier = cg evictionPolicy = evict_first {isVolatile = true} : tensor<16x!tt.ptr<i64>>
// CHECK: tt.store {{.*}} : !tt.ptr<tensor<16xi8>>
// CHECK: tt.load %arg2 {{.*}} : !tt.ptr<tensor<16xi8>>
tt.func @mixed_f64(%soft: !tt.ptr<f64>, %native: !tt.ptr<i8>, %incoming: !tt.ptr<tensor<16xi8>>, %n: i64, %stride: i64, %offset: i32) -> (tensor<16xf64>, tensor<16xi8>) {
  %p = tt.make_tensor_ptr %soft, [%n], [%stride], [%offset] {order = array<i32: 0>} : !tt.ptr<tensor<16xf64>>
  %q = tt.make_tensor_ptr %native, [%n], [%stride], [%offset] {order = array<i32: 0>} : !tt.ptr<tensor<16xi8>>
  %x = tt.load %p {boundaryCheck = array<i32: 0>, padding = 2 : i32, cache = 3 : i32, evict = 2 : i32, isVolatile = true} : !tt.ptr<tensor<16xf64>>
  %zero = arith.constant dense<0> : tensor<16xi8>
  tt.store %q, %zero {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<16xi8>>
  %y = tt.load %incoming {boundaryCheck = array<i32: 0>} : !tt.ptr<tensor<16xi8>>
  tt.return %x, %y : tensor<16xf64>, tensor<16xi8>
}

// CHECK-LABEL: tt.func @mixed_loop
// CHECK: scf.for
// CHECK-SAME: !tt.ptr<tensor<16xf16>>
// CHECK: tt.load {{.*}} : tensor<16x!tt.ptr<i8>>
// CHECK: tt.advance {{.*}} : <tensor<16xf16>>
// CHECK: scf.yield
// CHECK: tt.load {{.*}} : tensor<16x!tt.ptr<i8>>
tt.func @mixed_loop(%src: !tt.ptr<f8E5M2>, %native: !tt.ptr<tensor<16xf16>>, %n: i64, %end: index) -> tensor<16xf8E5M2> {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %stride = arith.constant 1 : i64
  %offset = arith.constant 0 : i32
  %step = arith.constant 16 : i32
  %src_ptr = tt.make_tensor_ptr %src, [%n], [%stride], [%offset] {order = array<i32: 0>} : !tt.ptr<tensor<16xf8E5M2>>
  %out:2 = scf.for %i = %zero to %end step %one iter_args(%p = %src_ptr, %q = %native) -> (!tt.ptr<tensor<16xf8E5M2>>, !tt.ptr<tensor<16xf16>>) {
    %v = tt.load %p {isVolatile = true, boundaryCheck = array<i32: 0>, padding = 1 : i32} : !tt.ptr<tensor<16xf8E5M2>>
    %next = tt.advance %p, [%step] : !tt.ptr<tensor<16xf8E5M2>>
    %native_next = tt.advance %q, [%step] : !tt.ptr<tensor<16xf16>>
    scf.yield %next, %native_next : !tt.ptr<tensor<16xf8E5M2>>, !tt.ptr<tensor<16xf16>>
  }
  %v = tt.load %out#0 : !tt.ptr<tensor<16xf8E5M2>>
  tt.return %v : tensor<16xf8E5M2>
}

// CHECK-LABEL: tt.func @tile_2d
// CHECK: tt.expand_dims {{.*}}axis = 1
// CHECK: tt.broadcast {{.*}} : tensor<8x1xi64> -> tensor<8x16xi64>
// CHECK: %[[ROW_MASK:.*]] = tt.broadcast {{.*}} : tensor<8x1xi1> -> tensor<8x16xi1>
// CHECK: tt.expand_dims {{.*}}axis = 0
// CHECK: tt.broadcast {{.*}} : tensor<1x16xi64> -> tensor<8x16xi64>
// CHECK: %[[COL_MASK:.*]] = tt.broadcast {{.*}} : tensor<1x16xi1> -> tensor<8x16xi1>
// CHECK: %[[MASK:.*]] = arith.andi %[[ROW_MASK]], %[[COL_MASK]]
// CHECK: tt.load {{%[^,]+}}, %[[MASK]], {{.*}} : tensor<8x16x!tt.ptr<i8>>
// CHECK: tt.store {{%[^,]+}}, {{%[a-zA-Z0-9_]+}} : tensor<8x16x!tt.ptr<i8>>
tt.func @tile_2d(%src: !tt.ptr<f8E5M2>, %dst: !tt.ptr<f8E5M2>, %rows: i64, %cols: i64, %row_stride: i64, %col_stride: i64, %i: i32, %j: i32) {
  %x = tt.make_tensor_ptr %src, [%rows, %cols], [%row_stride, %col_stride], [%i, %j] {order = array<i32: 1, 0>} : !tt.ptr<tensor<8x16xf8E5M2>>
  %y = tt.make_tensor_ptr %dst, [%rows, %cols], [%row_stride, %col_stride], [%i, %j] {order = array<i32: 1, 0>} : !tt.ptr<tensor<8x16xf8E5M2>>
  %v = tt.load %x {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<8x16xf8E5M2>>
  tt.store %y, %v : !tt.ptr<tensor<8x16xf8E5M2>>
  tt.return
}

// CHECK-LABEL: tt.func @choose_fp8
// CHECK: %[[PTR:.*]]:4 = scf.if {{.*}} -> (!tt.ptr<f8E5M2>, i64, i64, i64)
// CHECK: scf.yield %arg1, %arg3, %arg4,
// CHECK: scf.yield %arg2, %arg4, %arg3,
// CHECK: tt.splat %[[PTR]]#0
// CHECK: tt.splat %[[PTR]]#3
// CHECK: tt.splat %[[PTR]]#2
// CHECK: tt.splat %[[PTR]]#1
// CHECK: tt.load {{.*}} : tensor<16x!tt.ptr<i8>>
tt.func @choose_fp8(%cond: i1, %lhs: !tt.ptr<f8E5M2>, %rhs: !tt.ptr<f8E5M2>, %n: i64, %stride: i64, %i: i32, %j: i32) -> tensor<16xf8E5M2> {
  %p = scf.if %cond -> (!tt.ptr<tensor<16xf8E5M2>>) {
    %a = tt.make_tensor_ptr %lhs, [%n], [%stride], [%i] {order = array<i32: 0>} : !tt.ptr<tensor<16xf8E5M2>>
    scf.yield %a : !tt.ptr<tensor<16xf8E5M2>>
  } else {
    %b = tt.make_tensor_ptr %rhs, [%stride], [%n], [%j] {order = array<i32: 0>} : !tt.ptr<tensor<16xf8E5M2>>
    scf.yield %b : !tt.ptr<tensor<16xf8E5M2>>
  }
  %v = tt.load %p {boundaryCheck = array<i32: 0>, padding = 2 : i32} : !tt.ptr<tensor<16xf8E5M2>>
  tt.return %v : tensor<16xf8E5M2>
}
