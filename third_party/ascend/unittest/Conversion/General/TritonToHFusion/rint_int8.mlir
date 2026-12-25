// SPDX-License-Identifier: MIT
// RUN: triton-opt %s -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9391/' %s | triton-opt -triton-to-hfusion | FileCheck %s

// RUN: triton-opt %s -triton-to-hfusion --bubble-up-operation | FileCheck %s --check-prefix=STORE
// RUN: sed 's/Ascend910B4/Ascend910_9391/' %s | triton-opt -triton-to-hfusion --bubble-up-operation | FileCheck %s --check-prefix=STORE

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  // STORE-LABEL: tt.func @saturating_extract
  // STORE: %[[BYTES:.*]] = arith.fptosi {{.*}} : tensor<32xf32> to tensor<32xi8>
  // STORE: annotation.mark %[[BYTES]] {overflow_mode = "saturate"}
  // STORE: tensor.extract %[[BYTES]]
  // STORE-NOT: arith.fptosi
  // STORE: tt.return
  tt.func @saturating_extract(%x: tensor<32xf32>, %i: index) -> i8 {
    %s = arith.fptosi %x : tensor<32xf32> to tensor<32xi8>
    annotation.mark %s {overflow_mode = "saturate"} : tensor<32xi8>
    %v = tensor.extract %s[%i] : tensor<32xi8>
    tt.return %v : i8
  }

  // STORE-LABEL: tt.func @saturating_extract_unsigned
  // STORE: %[[UBYTES:.*]] = arith.fptoui {{.*}} : tensor<32xf16> to tensor<32xi8>
  // STORE: annotation.mark %[[UBYTES]] {overflow_mode = "saturate"}
  // STORE: tensor.extract %[[UBYTES]]
  // STORE-NOT: arith.fptoui
  // STORE: tt.return
  tt.func @saturating_extract_unsigned(%x: tensor<32xf16>, %i: index) -> i8 {
    %s = arith.fptoui %x : tensor<32xf16> to tensor<32xi8>
    annotation.mark %s {overflow_mode = "saturate"} : tensor<32xi8>
    %v = tensor.extract %s[%i] : tensor<32xi8>
    tt.return %v : i8
  }

  // CHECK-LABEL: tt.func @uniform_signed
  // CHECK: arith.cmpf ord
  // CHECK: arith.select
  // CHECK: arith.maxnumf
  // CHECK: arith.minnumf
  // CHECK: arith.fptosi
  // CHECK: tt.splat
  // CHECK-NOT: annotation.mark
  // CHECK: tt.return
  tt.func @uniform_signed(%x: f32) -> tensor<32xi8> {
    %byte = arith.fptosi %x : f32 to i8
    %tile = tt.splat %byte : i8 -> tensor<32xi8>
    annotation.mark %tile {overflow_mode = "saturate"} : tensor<32xi8>
    tt.return %tile : tensor<32xi8>
  }

  // CHECK-LABEL: tt.func @uniform_unsigned
  // CHECK: arith.maxnumf
  // CHECK: arith.minnumf
  // CHECK: arith.fptoui
  // CHECK: tt.splat
  // CHECK-NOT: annotation.mark
  // CHECK: tt.return
  tt.func @uniform_unsigned(%x: f16) -> tensor<32xi8> {
    %byte = arith.fptoui %x : f16 to i8
    %tile = tt.splat %byte : i8 -> tensor<32xi8>
    annotation.mark %tile {overflow_mode = "saturate"} : tensor<32xi8>
    tt.return %tile : tensor<32xi8>
  }

  // CHECK-LABEL: tt.func @saturate
  // CHECK-NOT: math.roundeven
  // CHECK: hfusion.cast {{.*}}enable_overflow = false{{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-NOT: annotation.mark
  // CHECK: tt.return
  tt.func @saturate(%x: tensor<64xf16>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xf16>
    %y = arith.fptosi %r : tensor<64xf16> to tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate"} : tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate"} : tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @neutral_annotation_store
  // CHECK: %[[SAT:.*]] = hfusion.cast {{.*}}enable_overflow = false{{.*}}round_mode<rint>{{.*}}tensor<64xi8>
  // CHECK: annotation.mark %[[SAT]] {hivm.multi_buffer = 2 : i32}
  // CHECK: tt.store %arg1, %[[SAT]] : tensor<64x!tt.ptr<i8>>
  tt.func @neutral_annotation_store(%x: tensor<64xf16>, %dst: tensor<64x!tt.ptr<i8>>) {
    %r = math.roundeven %x : tensor<64xf16>
    %y = arith.fptosi %r {ascend.saturate} : tensor<64xf16> to tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate"} : tensor<64xi8>
    annotation.mark %y {hivm.multi_buffer = 2 : i32} : tensor<64xi8>
    tt.store %dst, %y : tensor<64x!tt.ptr<i8>>
    tt.return
  }

  // CHECK-LABEL: tt.func @explicit_mixed_stores
  // CHECK: %[[SAT:.*]] = hfusion.cast {{.*}}enable_overflow = false{{.*}}round_mode<rint>{{.*}}tensor<64xi8>
  // CHECK: %[[RAW:.*]] = arith.fptosi {{.*}} : tensor<64xf16> to tensor<64xi8>
  // CHECK: tt.store %arg1, %[[SAT]] {overflow_mode = "saturate"}
  // CHECK: tt.store %arg2, %[[RAW]] {overflow_mode = "trunc"}
  tt.func @explicit_mixed_stores(%x: tensor<64xf16>, %a: tensor<64x!tt.ptr<i8>>, %b: tensor<64x!tt.ptr<i8>>) {
    %r = math.roundeven %x : tensor<64xf16>
    %y = arith.fptosi %r : tensor<64xf16> to tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate"} : tensor<64xi8>
    tt.store %a, %y {overflow_mode = "saturate"} : tensor<64x!tt.ptr<i8>>
    tt.store %b, %y {overflow_mode = "trunc"} : tensor<64x!tt.ptr<i8>>
    tt.return
  }

  // An unmarked data use cannot be assigned to either conflicting marker.
  // CHECK-LABEL: tt.func @shared_round
  // CHECK: %[[RAW:.*]] = arith.fptosi {{.*}} : tensor<64xf16> to tensor<64xi8>
  // CHECK: annotation.mark %[[RAW]] {overflow_mode = "saturate", tag = "rounded"}
  // CHECK: annotation.mark %[[RAW]] {overflow_mode = "trunc"}
  // CHECK: tt.return %[[RAW]]
  tt.func @shared_round(%x: tensor<64xf16>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xf16>
    %y = arith.fptosi %r : tensor<64xf16> to tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate", tag = "rounded"} : tensor<64xi8>
    annotation.mark %y {overflow_mode = "trunc"} : tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @shared_splat
  // CHECK: %[[BYTE:.*]] = arith.fptosi %arg0 : f32 to i8
  // CHECK-NOT: arith.minnumf
  // CHECK: %[[RAWTILE:.*]] = tt.splat %[[BYTE]]
  // CHECK: annotation.mark %[[RAWTILE]] {overflow_mode = "saturate", tag = "bounded"}
  // CHECK: annotation.mark %[[RAWTILE]] {overflow_mode = "trunc"}
  // CHECK: tt.return %[[BYTE]], %[[RAWTILE]]
  tt.func @shared_splat(%x: f32) -> (i8, tensor<32xi8>) {
    %byte = arith.fptosi %x : f32 to i8
    %tile = tt.splat %byte : i8 -> tensor<32xi8>
    annotation.mark %tile {overflow_mode = "saturate", tag = "bounded"} : tensor<32xi8>
    annotation.mark %tile {overflow_mode = "trunc"} : tensor<32xi8>
    tt.return %byte, %tile : i8, tensor<32xi8>
  }

  // CHECK-LABEL: tt.func @explicit_bounds
  // CHECK: arith.maxnumf
  // CHECK: arith.minnumf
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: tt.return
  tt.func @explicit_bounds(%x: tensor<64xf16>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xf32>
    %hi = arith.constant dense<127.0> : tensor<64xf32>
    %w = arith.extf %x : tensor<64xf16> to tensor<64xf32>
    %r = math.roundeven %w : tensor<64xf32>
    %a = arith.maxnumf %lo, %r : tensor<64xf32>
    %b = arith.minnumf %hi, %a : tensor<64xf32>
    %mask = arith.constant dense<2147483647> : tensor<64xi32>
    %limit = arith.constant dense<1325400064> : tensor<64xi32>
    %zero = arith.constant dense<0.0> : tensor<64xf32>
    %bits = arith.bitcast %b : tensor<64xf32> to tensor<64xi32>
    %mag = arith.andi %mask, %bits : tensor<64xi32>
    %ok = arith.cmpi sgt, %limit, %mag : tensor<64xi32>
    %safe = arith.select %ok, %b, %zero : tensor<64xi1>, tensor<64xf32>
    %s = arith.fptosi %safe : tensor<64xf32> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @wrap
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf32>{{.*}}tensor<64xf32>
  // CHECK-NOT: arith.ori
  // CHECK: arith.fptosi
  // CHECK: arith.trunci
  tt.func @wrap(%x: tensor<64xf16>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xf16>
    %wide = arith.extf %r : tensor<64xf16> to tensor<64xf32>
    %mask = arith.constant dense<2147483647> : tensor<64xi32>
    %limit = arith.constant dense<1325400064> : tensor<64xi32>
    %zero = arith.constant dense<0.0> : tensor<64xf32>
    %bits = tt.bitcast %wide : tensor<64xf32> -> tensor<64xi32>
    %mag = arith.andi %bits, %mask : tensor<64xi32>
    %ok = arith.cmpi slt, %mag, %limit : tensor<64xi32>
    %safe = arith.select %ok, %wide, %zero : tensor<64xi1>, tensor<64xf32>
    %s = arith.fptosi %safe : tensor<64xf32> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @clamp_before_round
  // CHECK: %[[CLAMP:.*]] = tt.clampf
  // CHECK-NOT: arith.extf
  // CHECK-NOT: arith.truncf
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}ins(%[[CLAMP]] : tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: tt.return
  tt.func @clamp_before_round(%x: tensor<64xf16>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xf16>
    %hi = arith.constant dense<127.0> : tensor<64xf16>
    %c = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<64xf16>
    %r = math.roundeven %c : tensor<64xf16>
    %wide = arith.extf %r : tensor<64xf16> to tensor<64xf32>
    %mask = arith.constant dense<2147483647> : tensor<64xi32>
    %limit = arith.constant dense<1325400064> : tensor<64xi32>
    %zero = arith.constant dense<0.0> : tensor<64xf32>
    %bits = tt.bitcast %wide : tensor<64xf32> -> tensor<64xi32>
    %mag = arith.andi %bits, %mask : tensor<64xi32>
    %ok = arith.cmpi slt, %mag, %limit : tensor<64xi32>
    %safe = arith.select %ok, %wide, %zero : tensor<64xi1>, tensor<64xf32>
    %s = arith.fptosi %safe : tensor<64xf32> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @clamp_before_bf16_round
  // CHECK: tt.clampf
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-NOT: arith.select
  // CHECK-NOT: arith.fptosi
  // CHECK: tt.return
  tt.func @clamp_before_bf16_round(%x: tensor<64xbf16>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xbf16>
    %hi = arith.constant dense<127.0> : tensor<64xbf16>
    %c = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<64xbf16>
    %r = math.roundeven %c : tensor<64xbf16>
    %wide = arith.extf %r : tensor<64xbf16> to tensor<64xf32>
    %mask_scalar = arith.constant 2147483647 : i32
    %limit_scalar = arith.constant 1325400064 : i32
    %mask = tt.splat %mask_scalar : i32 -> tensor<64xi32>
    %limit = tt.splat %limit_scalar : i32 -> tensor<64xi32>
    %zero = arith.constant dense<0.0> : tensor<64xf32>
    %bits = tt.bitcast %wide : tensor<64xf32> -> tensor<64xi32>
    %mag = arith.andi %bits, %mask : tensor<64xi32>
    %ok = arith.cmpi slt, %mag, %limit : tensor<64xi32>
    %safe = arith.select %ok, %wide, %zero : tensor<64xi1>, tensor<64xf32>
    %s = arith.fptosi %safe : tensor<64xf32> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @different_guard_operand
  // CHECK: arith.select
  // CHECK: arith.fptosi
  // CHECK: arith.trunci
  tt.func @different_guard_operand(%x: tensor<64xf16>, %other: tensor<64xf32>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xf16>
    %hi = arith.constant dense<127.0> : tensor<64xf16>
    %c = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<64xf16>
    %r = math.roundeven %c : tensor<64xf16>
    %wide = arith.extf %r : tensor<64xf16> to tensor<64xf32>
    %mask = arith.constant dense<2147483647> : tensor<64xi32>
    %limit = arith.constant dense<1325400064> : tensor<64xi32>
    %zero = arith.constant dense<0.0> : tensor<64xf32>
    %bits = tt.bitcast %other : tensor<64xf32> -> tensor<64xi32>
    %mag = arith.andi %bits, %mask : tensor<64xi32>
    %ok = arith.cmpi slt, %mag, %limit : tensor<64xi32>
    %safe = arith.select %ok, %wide, %zero : tensor<64xi1>, tensor<64xf32>
    %s = arith.fptosi %safe : tensor<64xf32> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @saturate_bf16
  // CHECK: arith.extf {{.*}} : tensor<64xbf16> to tensor<64xf32>
  // CHECK: arith.truncf {{.*}} : tensor<64xf32> to tensor<64xf16>
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-NOT: annotation.mark
  // CHECK: tt.return
  tt.func @saturate_bf16(%x: tensor<64xbf16>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xbf16>
    %w = arith.extf %r : tensor<64xbf16> to tensor<64xf32>
    %q = arith.fptosi %w : tensor<64xf32> to tensor<64xi8>
    annotation.mark %q {overflow_mode = "saturate"} : tensor<64xi8>
    tt.return %q : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @fp16_rounding_modes
  // CHECK-DAG: hfusion.cast {{.*}}round_mode<floor>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-DAG: hfusion.cast {{.*}}round_mode<ceil>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  // CHECK-DAG: hfusion.cast {{.*}}round_mode<round>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  tt.func @fp16_rounding_modes(%x: tensor<64xf16>) -> (tensor<64xi8>, tensor<64xi8>, tensor<64xi8>) {
    %f = math.floor %x : tensor<64xf16>
    %c = math.ceil %x : tensor<64xf16>
    %w = arith.extf %x : tensor<64xf16> to tensor<64xf32>
    %a = tt.extern_elementwise %w {libname = "", libpath = "", pure = true, symbol = "__hmf_roundf"} : (tensor<64xf32>) -> tensor<64xf32>
    %qf = arith.fptosi %f : tensor<64xf16> to tensor<64xi8>
    %qc = arith.fptosi %c : tensor<64xf16> to tensor<64xi8>
    %qa = arith.fptosi %a : tensor<64xf32> to tensor<64xi8>
    annotation.mark %qf {overflow_mode = "saturate"} : tensor<64xi8>
    annotation.mark %qc {overflow_mode = "saturate"} : tensor<64xi8>
    annotation.mark %qa {overflow_mode = "saturate"} : tensor<64xi8>
    tt.return %qf, %qc, %qa : tensor<64xi8>, tensor<64xi8>, tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @true_fp32
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf32>{{.*}}tensor<64xf32>
  // CHECK-NOT: arith.ori
  // CHECK: arith.fptosi
  tt.func @true_fp32(%x: tensor<64xf32>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xf32>
    %y = arith.fptosi %r : tensor<64xf32> to tensor<64xi8>
    annotation.mark %y {overflow_mode = "saturate"} : tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @pack_word
  // CHECK: hfusion.cast {{.*}}tensor<64xi32>{{.*}}tensor<64xf32>
  // CHECK: arith.mulf
  // CHECK: hfusion.cast {{.*}}tensor<64xf32>{{.*}}tensor<64xi64>
  tt.func @pack_word(%x: tensor<64xi32>) -> tensor<64xi64> {
    %wide = arith.extui %x : tensor<64xi32> to tensor<64xi64>
    %shift = arith.constant dense<32> : tensor<64xi64>
    %bits = arith.shli %wide, %shift {ascend.exact_fp32_high_word} : tensor<64xi64>
    tt.return %bits : tensor<64xi64>
  }

  // CHECK-LABEL: tt.func @unmatched_shift
  // CHECK: arith.shli %arg0, %arg1 : i64
  // CHECK-NOT: ascend.exact_fp32_high_word
  // CHECK: tt.return
  tt.func @unmatched_shift(%x: i64, %shift: i64) -> i64 {
    %bits = arith.shli %x, %shift {ascend.exact_fp32_high_word} : i64
    tt.return %bits : i64
  }

  // CHECK-LABEL: tt.func @ext_to_f64
  // CHECK: arith.extf {{.*}} to tensor<64xf64>
  // CHECK-NOT: arith.truncf
  // CHECK: arith.fptosi {{.*}} : tensor<64xf64>
  tt.func @ext_to_f64(%x: tensor<64xf16>) -> tensor<64xi8> {
    %r = math.roundeven %x : tensor<64xf16>
    %wide = arith.extf %r : tensor<64xf16> to tensor<64xf64>
    %byte = arith.fptosi %wide : tensor<64xf64> to tensor<64xi8>
    annotation.mark %byte {overflow_mode = "saturate"} : tensor<64xi8>
    tt.return %byte : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @scalar_f16
  // CHECK: arith.constant 0x4B000000 : f32
  // CHECK: arith.addf
  // CHECK: arith.subf
  // CHECK: arith.ori
  // CHECK: tt.return
  tt.func @scalar_f16(%x: f16) -> f16 {
    %r = math.roundeven %x : f16
    tt.return %r : f16
  }

  // CHECK-LABEL: tt.func @scalar_bf16
  // CHECK: arith.constant 0x4B000000 : f32
  // CHECK: arith.addf
  // CHECK: arith.subf
  // CHECK: arith.ori
  // CHECK: tt.return
  tt.func @scalar_bf16(%x: bf16) -> bf16 {
    %r = math.roundeven %x : bf16
    tt.return %r : bf16
  }

  // CHECK-LABEL: tt.func @scalar_f32
  // CHECK: arith.constant 0x4B000000 : f32
  // CHECK: arith.addf
  // CHECK: arith.subf
  // CHECK: arith.ori
  // CHECK: tt.return
  tt.func @scalar_f32(%x: f32) -> f32 {
    %r = math.roundeven %x : f32
    tt.return %r : f32
  }
}
