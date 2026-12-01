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
