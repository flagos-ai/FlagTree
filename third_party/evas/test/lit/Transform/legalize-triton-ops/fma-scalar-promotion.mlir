// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --expand-tt-ops %s | FileCheck %s
module {
  // CHECK-LABEL: tt.func @fma_loads_f16(
  // CHECK: math.fma {{.*}} : tensor<1xf32>
  // CHECK: tt.store {{.*}} : tensor<1x!tt.ptr<f32>>
  tt.func @fma_loads_f16(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>, %out: !tt.ptr<f32>) {
    %pid = tt.get_program_id x : i32
    %pa = tt.addptr %a, %pid : !tt.ptr<f16>, i32
    %va = tt.load %pa : !tt.ptr<f16>
    %ea = arith.extf %va : f16 to f32
    %pb = tt.addptr %b, %pid : !tt.ptr<f16>, i32
    %vb = tt.load %pb : !tt.ptr<f16>
    %eb = arith.extf %vb : f16 to f32
    %pc = tt.addptr %c, %pid : !tt.ptr<f16>, i32
    %vc = tt.load %pc : !tt.ptr<f16>
    %ec = arith.extf %vc : f16 to f32
    %value = math.fma %ea, %eb, %ec : f32
    %dst = tt.addptr %out, %pid : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
    tt.return
  }
  // CHECK-LABEL: tt.func @fma_loads_f32(
  // CHECK: math.fma {{.*}} : tensor<1xf32>
  // CHECK: tt.store {{.*}} : tensor<1x!tt.ptr<f32>>
  tt.func @fma_loads_f32(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %c: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %pid = tt.get_program_id x : i32
    %pa = tt.addptr %a, %pid : !tt.ptr<f32>, i32
    %va = tt.load %pa : !tt.ptr<f32>
    %pb = tt.addptr %b, %pid : !tt.ptr<f32>, i32
    %vb = tt.load %pb : !tt.ptr<f32>
    %pc = tt.addptr %c, %pid : !tt.ptr<f32>, i32
    %vc = tt.load %pc : !tt.ptr<f32>
    %value = math.fma %va, %vb, %vc : f32
    %dst = tt.addptr %out, %pid : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
    tt.return
  }
  // CHECK-LABEL: tt.func @fma_loads_bf16(
  // CHECK: math.fma {{.*}} : tensor<1xf32>
  // CHECK: tt.store {{.*}} : tensor<1x!tt.ptr<f32>>
  tt.func @fma_loads_bf16(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %c: !tt.ptr<bf16>, %out: !tt.ptr<f32>) {
    %pid = tt.get_program_id x : i32
    %pa = tt.addptr %a, %pid : !tt.ptr<bf16>, i32
    %va = tt.load %pa : !tt.ptr<bf16>
    %ea = arith.extf %va : bf16 to f32
    %pb = tt.addptr %b, %pid : !tt.ptr<bf16>, i32
    %vb = tt.load %pb : !tt.ptr<bf16>
    %eb = arith.extf %vb : bf16 to f32
    %pc = tt.addptr %c, %pid : !tt.ptr<bf16>, i32
    %vc = tt.load %pc : !tt.ptr<bf16>
    %ec = arith.extf %vc : bf16 to f32
    %value = math.fma %ea, %eb, %ec : f32
    %dst = tt.addptr %out, %pid : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
    tt.return
  }
}
