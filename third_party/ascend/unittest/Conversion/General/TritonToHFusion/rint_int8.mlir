// RUN: triton-opt %s -triton-to-hfusion | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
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

  // CHECK-LABEL: tt.func @explicit_bounds
  // CHECK: arith.maxnumf
  // CHECK: arith.minnumf
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  tt.func @explicit_bounds(%x: tensor<64xf16>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xf32>
    %hi = arith.constant dense<127.0> : tensor<64xf32>
    %w = arith.extf %x : tensor<64xf16> to tensor<64xf32>
    %r = math.roundeven %w : tensor<64xf32>
    %a = arith.maxnumf %lo, %r : tensor<64xf32>
    %b = arith.minnumf %hi, %a : tensor<64xf32>
    %s = arith.fptosi %b : tensor<64xf32> to tensor<64xi32>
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
    %s = arith.fptosi %r : tensor<64xf16> to tensor<64xi32>
    %y = arith.trunci %s : tensor<64xi32> to tensor<64xi8>
    tt.return %y : tensor<64xi8>
  }

  // CHECK-LABEL: tt.func @clamp_before_round
  // CHECK: tt.clampf
  // CHECK: hfusion.cast {{.*}}round_mode<rint>{{.*}}tensor<64xf16>{{.*}}tensor<64xi8>
  tt.func @clamp_before_round(%x: tensor<64xf16>) -> tensor<64xi8> {
    %lo = arith.constant dense<-128.0> : tensor<64xf16>
    %hi = arith.constant dense<127.0> : tensor<64xf16>
    %c = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<64xf16>
    %r = math.roundeven %c : tensor<64xf16>
    %s = arith.fptosi %r : tensor<64xf16> to tensor<64xi32>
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
}
