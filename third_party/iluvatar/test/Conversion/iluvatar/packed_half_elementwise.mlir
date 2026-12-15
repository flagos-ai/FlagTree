// RUN: triton-opt %s '--convert-triton-iluvatargpu-to-llvm=arch=ivcore11' | FileCheck %s --check-prefix=PACKED
// RUN: triton-opt %s '--convert-triton-iluvatargpu-to-llvm=arch=ivcore20' | FileCheck %s --check-prefix=PACKED

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#scalar_blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.dot.num-stages" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // PACKED-LABEL: llvm.func @packed_f16_add
  // PACKED-NOT: llvm.fadd {{.*}} : vector<2xf16>
  // PACKED-COUNT-2: llvm.fadd {{.*}} : f16
  // PACKED-NOT: llvm.fadd {{.*}} : f32
  tt.func public @packed_f16_add(
      %lhs: tensor<128xf16, #blocked>,
      %rhs: tensor<128xf16, #blocked>) {
    %result = arith.addf %lhs, %rhs : tensor<128xf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @packed_f16_sub
  // PACKED-NOT: llvm.fsub {{.*}} : vector<2xf16>
  // PACKED-COUNT-2: llvm.fsub {{.*}} : f16
  // PACKED-NOT: llvm.fsub {{.*}} : f32
  tt.func public @packed_f16_sub(
      %lhs: tensor<128xf16, #blocked>,
      %rhs: tensor<128xf16, #blocked>) {
    %result = arith.subf %lhs, %rhs : tensor<128xf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @packed_f16_mul
  // PACKED-NOT: llvm.fmul {{.*}} : vector<2xf16>
  // PACKED-COUNT-2: llvm.fmul {{.*}} : f16
  // PACKED-NOT: llvm.fmul {{.*}} : f32
  tt.func public @packed_f16_mul(
      %lhs: tensor<128xf16, #blocked>,
      %rhs: tensor<128xf16, #blocked>) {
    %result = arith.mulf %lhs, %rhs : tensor<128xf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @packed_bf16_add
  // PACKED-NOT: llvm.fadd {{.*}} : vector<2xbf16>
  // PACKED-COUNT-2: llvm.fadd {{.*}} : bf16
  // PACKED-NOT: llvm.fadd {{.*}} : f32
  tt.func public @packed_bf16_add(
      %lhs: tensor<128xbf16, #blocked>,
      %rhs: tensor<128xbf16, #blocked>) {
    %result = arith.addf %lhs, %rhs : tensor<128xbf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @packed_bf16_sub
  // PACKED-NOT: llvm.fsub {{.*}} : vector<2xbf16>
  // PACKED-COUNT-2: llvm.fsub {{.*}} : bf16
  // PACKED-NOT: llvm.fsub {{.*}} : f32
  tt.func public @packed_bf16_sub(
      %lhs: tensor<128xbf16, #blocked>,
      %rhs: tensor<128xbf16, #blocked>) {
    %result = arith.subf %lhs, %rhs : tensor<128xbf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @packed_bf16_mul
  // PACKED-NOT: llvm.fmul {{.*}} : vector<2xbf16>
  // PACKED-COUNT-2: llvm.fmul {{.*}} : bf16
  // PACKED-NOT: llvm.fmul {{.*}} : f32
  tt.func public @packed_bf16_mul(
      %lhs: tensor<128xbf16, #blocked>,
      %rhs: tensor<128xbf16, #blocked>) {
    %result = arith.mulf %lhs, %rhs : tensor<128xbf16, #blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_f16_add
  // PACKED-NOT: llvm.fadd {{.*}} : vector<2xf16>
  // PACKED-COUNT-1: llvm.fadd {{.*}} : f16
  // PACKED-NOT: llvm.fadd {{.*}} : f32
  tt.func public @scalar_f16_add(
      %lhs: tensor<64xf16, #scalar_blocked>,
      %rhs: tensor<64xf16, #scalar_blocked>) {
    %result = arith.addf %lhs, %rhs : tensor<64xf16, #scalar_blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_f16_sub
  // PACKED-NOT: llvm.fsub {{.*}} : vector<2xf16>
  // PACKED-COUNT-1: llvm.fsub {{.*}} : f16
  // PACKED-NOT: llvm.fsub {{.*}} : f32
  tt.func public @scalar_f16_sub(
      %lhs: tensor<64xf16, #scalar_blocked>,
      %rhs: tensor<64xf16, #scalar_blocked>) {
    %result = arith.subf %lhs, %rhs : tensor<64xf16, #scalar_blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_f16_mul
  // PACKED-NOT: llvm.fmul {{.*}} : vector<2xf16>
  // PACKED-COUNT-1: llvm.fmul {{.*}} : f16
  // PACKED-NOT: llvm.fmul {{.*}} : f32
  tt.func public @scalar_f16_mul(
      %lhs: tensor<64xf16, #scalar_blocked>,
      %rhs: tensor<64xf16, #scalar_blocked>) {
    %result = arith.mulf %lhs, %rhs : tensor<64xf16, #scalar_blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_bf16_add
  // PACKED-NOT: llvm.fadd {{.*}} : vector<2xbf16>
  // PACKED-COUNT-1: llvm.fadd {{.*}} : bf16
  // PACKED-NOT: llvm.fadd {{.*}} : f32
  tt.func public @scalar_bf16_add(
      %lhs: tensor<64xbf16, #scalar_blocked>,
      %rhs: tensor<64xbf16, #scalar_blocked>) {
    %result = arith.addf %lhs, %rhs : tensor<64xbf16, #scalar_blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_bf16_sub
  // PACKED-NOT: llvm.fsub {{.*}} : vector<2xbf16>
  // PACKED-COUNT-1: llvm.fsub {{.*}} : bf16
  // PACKED-NOT: llvm.fsub {{.*}} : f32
  tt.func public @scalar_bf16_sub(
      %lhs: tensor<64xbf16, #scalar_blocked>,
      %rhs: tensor<64xbf16, #scalar_blocked>) {
    %result = arith.subf %lhs, %rhs : tensor<64xbf16, #scalar_blocked>
    tt.return
  }

  // PACKED-LABEL: llvm.func @scalar_bf16_mul
  // PACKED-NOT: llvm.fmul {{.*}} : vector<2xbf16>
  // PACKED-COUNT-1: llvm.fmul {{.*}} : bf16
  // PACKED-NOT: llvm.fmul {{.*}} : f32
  tt.func public @scalar_bf16_mul(
      %lhs: tensor<64xbf16, #scalar_blocked>,
      %rhs: tensor<64xbf16, #scalar_blocked>) {
    %result = arith.mulf %lhs, %rhs : tensor<64xbf16, #scalar_blocked>
    tt.return
  }
}
