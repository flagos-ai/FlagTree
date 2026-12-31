// RUN: triton-opt %s -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9391/' %s | triton-opt -triton-to-hfusion | FileCheck %s
// RUN: sed 's/Ascend910B4/Ascend910_9579/' %s | triton-opt -triton-to-hfusion | FileCheck %s --check-prefix=NATIVE

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  // NATIVE-LABEL: tt.func @test_fp32_to_fp16_rtz(
  // NATIVE-NOT: hfusion.cast
  // NATIVE: %[[FP16:.*]] = tt.fp_to_fp %arg0, rounding = rtz : tensor<1024xf32> -> tensor<1024xf16>
  // NATIVE: tt.return %[[FP16]]
  // CHECK-LABEL: tt.func @test_fp32_to_fp16_rtz
  tt.func @test_fp32_to_fp16_rtz(%arg0: tensor<1024xf32>) -> tensor<1024xf16> {
    // CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1024xf16>
    // CHECK-NOT: {mode = #hfusion.round_mode
    // CHECK: %[[RESULT:.*]] = hfusion.cast {{.*}}round_mode = #hfusion.round_mode<trunc>{{.*}} ins(%arg0 : tensor<1024xf32>) outs(%[[EMPTY]] : tensor<1024xf16>) -> tensor<1024xf16>
    %0 = tt.fp_to_fp %arg0, rounding = rtz : tensor<1024xf32> -> tensor<1024xf16>
    // CHECK: tt.return %[[RESULT]]
    tt.return %0 : tensor<1024xf16>
  }

  // NATIVE-LABEL: tt.func @test_fp32_to_bf16_rtz(
  // NATIVE-NOT: hfusion.cast
  // NATIVE: %[[BF16:.*]] = tt.fp_to_fp %arg0, rounding = rtz : tensor<1024xf32> -> tensor<1024xbf16>
  // NATIVE: tt.return %[[BF16]]
  // CHECK-LABEL: tt.func @test_fp32_to_bf16_rtz
  tt.func @test_fp32_to_bf16_rtz(%arg0: tensor<1024xf32>) -> tensor<1024xbf16> {
    // CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1024xbf16>
    // CHECK-NOT: {mode = #hfusion.round_mode
    // CHECK: %[[RESULT:.*]] = hfusion.cast {{.*}}round_mode = #hfusion.round_mode<trunc>{{.*}} ins(%arg0 : tensor<1024xf32>) outs(%[[EMPTY]] : tensor<1024xbf16>) -> tensor<1024xbf16>
    %0 = tt.fp_to_fp %arg0, rounding = rtz : tensor<1024xf32> -> tensor<1024xbf16>
    // CHECK: tt.return %[[RESULT]]
    tt.return %0 : tensor<1024xbf16>
  }

  // NATIVE-LABEL: tt.func @test_fp32_to_fp16_rtz_scalar
  // NATIVE: tt.fp_to_fp %arg0, rounding = rtz : f32 -> f16
  // CHECK-LABEL: tt.func @test_fp32_to_fp16_rtz_scalar
  tt.func @test_fp32_to_fp16_rtz_scalar(%arg0: f32) -> f16 {
    // CHECK-NOT: tt.fp_to_fp
    // CHECK: %[[RESULT:.*]] = arith.bitcast {{.*}} : i16 to f16
    %0 = tt.fp_to_fp %arg0, rounding = rtz : f32 -> f16
    // CHECK: tt.return %[[RESULT]]
    tt.return %0 : f16
  }

  // NATIVE-LABEL: tt.func @test_fp32_to_bf16_rtz_scalar
  // NATIVE: tt.fp_to_fp %arg0, rounding = rtz : f32 -> bf16
  // CHECK-LABEL: tt.func @test_fp32_to_bf16_rtz_scalar
  tt.func @test_fp32_to_bf16_rtz_scalar(%arg0: f32) -> bf16 {
    // CHECK-NOT: tt.fp_to_fp
    // CHECK: %[[RESULT:.*]] = arith.bitcast {{.*}} : i16 to bf16
    %0 = tt.fp_to_fp %arg0, rounding = rtz : f32 -> bf16
    // CHECK: tt.return %[[RESULT]]
    tt.return %0 : bf16
  }

  // CHECK-LABEL: tt.func @test_fp32_to_fp16_rtz_fail
  tt.func @test_fp32_to_fp16_rtz_fail(%arg0: tensor<1024xf32>) -> tensor<1024xf16> {
    %0 = tt.fp_to_fp %arg0, rounding = rtne : tensor<1024xf32> -> tensor<1024xf16>
    // CHECK: %{{.*}} = tt.fp_to_fp %arg0, rounding = rtne : tensor<1024xf32> -> tensor<1024xf16>
    tt.return %0 : tensor<1024xf16>
  }
}
