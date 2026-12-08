// RUN: triton-opt %s --allocate-shared-memory --split-input-file | FileCheck %s --check-prefix=ALLOC
// RUN: triton-opt %s --allocate-shared-memory --convert-triton-iluvatargpu-to-llvm="arch=ivcore11" --split-input-file | FileCheck %s

// Fallback must retain generic scratch allocation and lowering.
// ALLOC: ttg.shared = 2048 : i32
// ALLOC-LABEL: @col_major_m16
// CHECK-LABEL: llvm.func @col_major_m16
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"
// CHECK: llvm.return
#linear = #ttg.linear<{register = [[1, 0], [0, 8]], lane = [[2, 0], [4, 0], [8, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 16], [0, 32]], block = []}>
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @col_major_m16(%arg0: tensor<16x64xbf16, #mma>, %out: tensor<16x64x!tt.ptr<bf16>, #linear> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<16x64xbf16, #mma> -> tensor<16x64xbf16, #linear>
    tt.store %out, %0 : tensor<16x64x!tt.ptr<bf16>, #linear>
    tt.return
  }
}

// -----

// Generic planning uses 32-bit accesses and reuses scratch across four rounds.
// ALLOC: ttg.shared = 4096 : i32
// ALLOC-LABEL: @col_major_warps_m2
// CHECK-LABEL: llvm.func @col_major_warps_m2
// CHECK: llvm.store {{.*}} : vector<2xbf16>, !llvm.ptr<3>
// CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xbf16>
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"
// CHECK: llvm.return
#linear = #ttg.linear<{register = [[1, 0], [0, 8], [0, 16], [32, 0], [64, 0]], lane = [[2, 0], [4, 0], [8, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 32], [16, 0]], block = []}>
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @col_major_warps_m2(%arg0: tensor<128x64xbf16, #mma>, %out: tensor<128x64x!tt.ptr<bf16>, #linear> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<128x64xbf16, #mma> -> tensor<128x64xbf16, #linear>
    tt.store %out, %0 : tensor<128x64x!tt.ptr<bf16>, #linear>
    tt.return
  }
}
