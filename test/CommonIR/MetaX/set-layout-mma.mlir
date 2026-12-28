// REQUIRES: flagtree-common-ir, metax
// RUN: split-file %s %t
// RUN: triton-opt %t/fp64.mlir --split-input-file --convert-triton-to-tritongpu='target=cuda:80 num-warps=4 threads-per-warp=64' --verify-diagnostics | FileCheck %s --check-prefix=FP64
// RUN: triton-opt %t/mixed-invalid.mlir --convert-triton-to-tritongpu='target=cuda:86 num-warps=4 threads-per-warp=64' --verify-diagnostics
// RUN: triton-opt %t/mixed-accumulator.mlir --convert-triton-to-tritongpu='target=cuda:86 num-warps=4 threads-per-warp=64' | FileCheck %s

//--- fp64.mlir
// FP64: #[[$LEGAL:[a-zA-Z0-9_]+]] = #ttg.maca_mma<{{.*}}elementsMNK = [1, 1, 1]
// FP64-LABEL: tt.func @valid_group(
// FP64: tt.dot {{.*}} -> tensor<64x64xf64, #[[$LEGAL]]>
#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], elementsMNK = [1, 1, 1], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
tt.func @valid_group(%a0: f64, %b0: f64, %out: !tt.ptr<f64>) {
  %a = tt.splat %a0 : f64 -> tensor<64x32xf64>
  %b = tt.splat %b0 : f64 -> tensor<32x64xf64>
  %acc = arith.constant dense<0.0> : tensor<64x64xf64>
  %lhs = tile.set_layout %a {layout = #ttg.dot_op<{opIdx = 0, parent = #mma}>} : tensor<64x32xf64> -> tensor<64x32xf64>
  %rhs = tile.set_layout %b {layout = #ttg.dot_op<{opIdx = 1, parent = #mma}>} : tensor<32x64xf64> -> tensor<32x64xf64>
  %d = tt.dot %lhs, %rhs, %acc : tensor<64x32xf64> * tensor<32x64xf64> -> tensor<64x64xf64>
  %fixed = tile.set_layout %d {layout = #mma} : tensor<64x64xf64> -> tensor<64x64xf64>
  %ptrs = tt.splat %out : !tt.ptr<f64> -> tensor<64x64x!tt.ptr<f64>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f64>>
  tt.return
}

// -----

#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], elementsMNK = [2, 1, 1], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
tt.func @invalid_m(%a0: f64, %b0: f64, %out: !tt.ptr<f64>) {
  %a = tt.splat %a0 : f64 -> tensor<64x32xf64>
  %b = tt.splat %b0 : f64 -> tensor<32x64xf64>
  %acc = arith.constant dense<0.0> : tensor<64x64xf64>
  %lhs = tile.set_layout %a {layout = #ttg.dot_op<{opIdx = 0, parent = #mma}>} : tensor<64x32xf64> -> tensor<64x32xf64>
  %rhs = tile.set_layout %b {layout = #ttg.dot_op<{opIdx = 1, parent = #mma}>} : tensor<32x64xf64> -> tensor<32x64xf64>
  // expected-error@+1 {{FP64 MACA MMA requires elementsMNK = [1, 1, 1]}}
  %d = tt.dot %lhs, %rhs, %acc : tensor<64x32xf64> * tensor<32x64xf64> -> tensor<64x64xf64>
  %fixed = tile.set_layout %d {layout = #mma} : tensor<64x64xf64> -> tensor<64x64xf64>
  %ptrs = tt.splat %out : !tt.ptr<f64> -> tensor<64x64x!tt.ptr<f64>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f64>>
  tt.return
}

// -----

#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], elementsMNK = [1, 2, 1], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
tt.func @invalid_n(%a0: f64, %b0: f64, %out: !tt.ptr<f64>) {
  %a = tt.splat %a0 : f64 -> tensor<64x32xf64>
  %b = tt.splat %b0 : f64 -> tensor<32x64xf64>
  %acc = arith.constant dense<0.0> : tensor<64x64xf64>
  %lhs = tile.set_layout %a {layout = #ttg.dot_op<{opIdx = 0, parent = #mma}>} : tensor<64x32xf64> -> tensor<64x32xf64>
  %rhs = tile.set_layout %b {layout = #ttg.dot_op<{opIdx = 1, parent = #mma}>} : tensor<32x64xf64> -> tensor<32x64xf64>
  // expected-error@+1 {{FP64 MACA MMA requires elementsMNK = [1, 1, 1]}}
  %d = tt.dot %lhs, %rhs, %acc : tensor<64x32xf64> * tensor<32x64xf64> -> tensor<64x64xf64>
  %fixed = tile.set_layout %d {layout = #mma} : tensor<64x64xf64> -> tensor<64x64xf64>
  %ptrs = tt.splat %out : !tt.ptr<f64> -> tensor<64x64x!tt.ptr<f64>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f64>>
  tt.return
}

// -----

#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], elementsMNK = [1, 1, 2], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
tt.func @invalid_k(%a0: f64, %b0: f64, %out: !tt.ptr<f64>) {
  %a = tt.splat %a0 : f64 -> tensor<64x32xf64>
  %b = tt.splat %b0 : f64 -> tensor<32x64xf64>
  %acc = arith.constant dense<0.0> : tensor<64x64xf64>
  %lhs = tile.set_layout %a {layout = #ttg.dot_op<{opIdx = 0, parent = #mma}>} : tensor<64x32xf64> -> tensor<64x32xf64>
  %rhs = tile.set_layout %b {layout = #ttg.dot_op<{opIdx = 1, parent = #mma}>} : tensor<32x64xf64> -> tensor<32x64xf64>
  // expected-error@+1 {{FP64 MACA MMA requires elementsMNK = [1, 1, 1]}}
  %d = tt.dot %lhs, %rhs, %acc : tensor<64x32xf64> * tensor<32x64xf64> -> tensor<64x64xf64>
  %fixed = tile.set_layout %d {layout = #mma} : tensor<64x64xf64> -> tensor<64x64xf64>
  %ptrs = tt.splat %out : !tt.ptr<f64> -> tensor<64x64x!tt.ptr<f64>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f64>>
  tt.return
}

//--- mixed-invalid.mlir
#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 6, warpsPerCTA = [2, 2], elementsMNK = [1, 1, 8], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
tt.func @explicit_mixed_fp8(%a0: f8E4M3FN, %b0: f8E5M2, %out: !tt.ptr<f32>) {
  %a = tt.splat %a0 : f8E4M3FN -> tensor<64x32xf8E4M3FN>
  %b = tt.splat %b0 : f8E5M2 -> tensor<32x64xf8E5M2>
  %acc = arith.constant dense<0.0> : tensor<64x64xf32>
  %lhs = tile.set_layout %a {layout = #ttg.dot_op<{opIdx = 0, parent = #mma}>} : tensor<64x32xf8E4M3FN> -> tensor<64x32xf8E4M3FN>
  %rhs = tile.set_layout %b {layout = #ttg.dot_op<{opIdx = 1, parent = #mma}>} : tensor<32x64xf8E5M2> -> tensor<32x64xf8E5M2>
  // expected-error@+1 {{native FP8 MACA MMA requires matching FP8 formats}}
  %d = tt.dot %lhs, %rhs, %acc : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E5M2> -> tensor<64x64xf32>
  %fixed = tile.set_layout %d {layout = #mma} : tensor<64x64xf32> -> tensor<64x64xf32>
  %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f32>>
  tt.return
}

//--- mixed-accumulator.mlir
#mma = #ttg.maca_mma<{versionMajor = 2, versionMinor = 6, warpsPerCTA = [2, 2], elementsMNK = [1, 1, 8], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma}>

// Only the second dot has MMA hints. Its accumulator comes from a mixed-FP8 dot.
// CHECK: #[[$MMA:[a-zA-Z0-9_]+]] = #ttg.maca_mma<
// CHECK-LABEL: tt.func @mixed_accumulator(
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #blocked{{[0-9]*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$MMA]]>
tt.func @mixed_accumulator(%a0: !tt.ptr<f8E4M3FN>, %b0: f8E5M2, %out: !tt.ptr<f32>) {
  %src = tt.splat %a0 : !tt.ptr<f8E4M3FN> -> tensor<64x32x!tt.ptr<f8E4M3FN>>
  %a = tt.load %src : tensor<64x32x!tt.ptr<f8E4M3FN>>
  %b = tt.splat %b0 : f8E5M2 -> tensor<32x64xf8E5M2>
  %c = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x32xf8E4M3FN> -> tensor<32x64xf8E4M3FN>
  %acc = arith.constant dense<0.0> : tensor<64x64xf32>
  %mixed = tt.dot %a, %b, %acc : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E5M2> -> tensor<64x64xf32>
  %lhs = tile.set_layout %a {layout = #lhs} : tensor<64x32xf8E4M3FN> -> tensor<64x32xf8E4M3FN>
  %rhs = tile.set_layout %c {layout = #rhs} : tensor<32x64xf8E4M3FN> -> tensor<32x64xf8E4M3FN>
  %native = tt.dot %lhs, %rhs, %mixed : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E4M3FN> -> tensor<64x64xf32>
  %fixed = tile.set_layout %native {layout = #mma} : tensor<64x64xf32> -> tensor<64x64xf32>
  %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f32>>
  tt.return
}

// A scalar broadcast feeds both dots. Only the native dot requests an MMA layout.
// CHECK-LABEL: tt.func @shared_splat(
// CHECK: %[[A:[a-zA-Z0-9_]+]] = tt.splat {{.*}} : f8E4M3FN ->
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #blocked{{[0-9]*}}>
// CHECK: %[[LHS:[a-zA-Z0-9_]+]] = ttg.convert_layout %[[A]] {{.*}} -> tensor<64x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #[[$MMA]]}>>
// CHECK: tt.dot %[[LHS]], {{.*}} -> tensor<64x64xf32, #[[$MMA]]>
tt.func @shared_splat(%a0: f8E4M3FN, %b0: f8E5M2, %out: !tt.ptr<f32>) {
  %a = tt.splat %a0 : f8E4M3FN -> tensor<64x32xf8E4M3FN>
  %b = tt.splat %b0 : f8E5M2 -> tensor<32x64xf8E5M2>
  %acc = arith.constant dense<0.0> : tensor<64x64xf32>
  %mixed = tt.dot %a, %b, %acc : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E5M2> -> tensor<64x64xf32>
  %c = tt.trans %a {order = array<i32: 1, 0>} : tensor<64x32xf8E4M3FN> -> tensor<32x64xf8E4M3FN>
  %lhs = tile.set_layout %a {layout = #lhs} : tensor<64x32xf8E4M3FN> -> tensor<64x32xf8E4M3FN>
  %rhs = tile.set_layout %c {layout = #rhs} : tensor<32x64xf8E4M3FN> -> tensor<32x64xf8E4M3FN>
  %native = tt.dot %lhs, %rhs, %mixed : tensor<64x32xf8E4M3FN> * tensor<32x64xf8E4M3FN> -> tensor<64x64xf32>
  %fixed = tile.set_layout %native {layout = #mma} : tensor<64x64xf32> -> tensor<64x64xf32>
  %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
  tt.store %ptrs, %fixed : tensor<64x64x!tt.ptr<f32>>
  tt.return
}
