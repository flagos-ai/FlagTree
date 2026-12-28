// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas --split-input-file %s | FileCheck %s --implicit-check-not=affine.load --implicit-check-not=affine.store

// CHECK-LABEL: @scalar_masked(
// CHECK: %[[LOADED:.*]] = scf.if %arg2 -> (f32) {
// CHECK: memref.copy
// CHECK: emitc.call_opaque "__evas_read_local_scalar"
// CHECK: scf.yield
// CHECK: } else {
// CHECK: scf.yield {{.*}} : f32
// CHECK: emitc.call_opaque "__evas_write_local_scalar"
// CHECK: memref.copy
// CHECK: emitc.call_opaque "FENCE_TE"
module {
  tt.func @scalar_masked(%input: !tt.ptr<f32>, %out: !tt.ptr<f32>, %active: i1) {
    %other = arith.constant -1.0 : f32
    %value = tt.load %input, %active, %other : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: @scalar_masked_store(
// CHECK: scf.if %arg2 {
// CHECK: emitc.call_opaque "__evas_write_local_scalar"
// CHECK: memref.copy
// CHECK: emitc.call_opaque "FENCE_TE"
module {
  tt.func @scalar_masked_store(%out: !tt.ptr<f32>, %value: f32, %active: i1) {
    tt.store %out, %value, %active : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: @false_load(
// CHECK-NOT: __evas_read_local_scalar
// CHECK: emitc.call_opaque "__evas_write_local_scalar"
// CHECK: memref.copy
// CHECK: emitc.call_opaque "FENCE_TE"
module {
  tt.func @false_load(%input: !tt.ptr<f32>, %out: !tt.ptr<f32>, %active: i1) {
    %false = arith.constant false
    %other = arith.constant -1.0 : f32
    %value = tt.load %input, %false, %other : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: @false_store(
// CHECK-NOT: __evas_write_local_scalar
// CHECK: return
module {
  tt.func @false_store(%out: !tt.ptr<f32>, %value: f32, %active: i1) {
    %false = arith.constant false
    tt.store %out, %value, %false : !tt.ptr<f32>
    tt.return
  }
}
