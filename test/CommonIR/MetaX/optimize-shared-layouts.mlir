// REQUIRES: flagtree-common-ir, metax
// RUN: triton-opt %s --commonir-optimize-shared-layouts | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
#initial = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], elementsMNK = [1, 1, 8], colMajor = 1, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma}>
!buf = !ttg.memdesc<128x32xf16, #initial, #ttg.shared_memory, mutable>

// CHECK-DAG: #[[$OPT:[a-zA-Z0-9_]+]] = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
// CHECK-DAG: #[[$FIXED:[a-zA-Z0-9_]+]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
  // CHECK-LABEL: tt.func @inferred_layout(
  // CHECK: %[[BUF:[^ ]+]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<128x32xf16, #[[$OPT]],
  // CHECK: ttg.local_load %[[BUF]] : !ttg.memdesc<128x32xf16, #[[$OPT]],
  tt.func @inferred_layout(%src: tensor<128x32xf16, #blocked>, %b: tensor<32x64xf16, #rhs>,
                          %acc: tensor<128x64xf32, #mma>) -> tensor<128x64xf32, #mma> {
    %buf = ttg.local_alloc %src : (tensor<128x32xf16, #blocked>) -> !buf
    %a = ttg.local_load %buf : !buf -> tensor<128x32xf16, #lhs>
    %result = tt.dot %a, %b, %acc : tensor<128x32xf16, #lhs> * tensor<32x64xf16, #rhs> -> tensor<128x64xf32, #mma>
    tt.return %result : tensor<128x64xf32, #mma>
  }

  // CHECK-LABEL: tt.func @explicit_layout(
  // CHECK: %[[FIXED_BUF:[^ ]+]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<128x32xf16, #[[$FIXED]],
  // CHECK: ttg.local_load %[[FIXED_BUF]] : !ttg.memdesc<128x32xf16, #[[$FIXED]],
  tt.func @explicit_layout(%src: tensor<128x32xf16, #blocked>, %b: tensor<32x64xf16, #rhs>,
                          %acc: tensor<128x64xf32, #mma>) -> tensor<128x64xf32, #mma> {
    %buf = ttg.local_alloc %src {tle.gpu_layout = #initial} : (tensor<128x32xf16, #blocked>) -> !buf
    %a = ttg.local_load %buf : !buf -> tensor<128x32xf16, #lhs>
    %result = tt.dot %a, %b, %acc : tensor<128x32xf16, #lhs> * tensor<32x64xf16, #rhs> -> tensor<128x64xf32, #mma>
    tt.return %result : tensor<128x64xf32, #mma>
  }
}
