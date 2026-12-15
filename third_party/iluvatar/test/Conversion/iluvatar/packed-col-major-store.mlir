// RUN: triton-opt %s --allocate-shared-memory --split-input-file | FileCheck %s --check-prefix=ALLOC
// RUN: triton-opt %s --allocate-shared-memory --convert-triton-iluvatargpu-to-llvm="arch=ivcore11" --split-input-file | FileCheck %s
// SmallM retains generic conversion coverage without a dedicated packing path.
// ALLOC: ttg.shared = 4096 : i32
// ALLOC-LABEL: @packed_v1_m32
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m32
// CHECK: llvm.store
// CHECK: llvm.load
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m32(%arg0: tensor<32x64xbf16, #mma>, %out: tensor<32x64x!tt.ptr<bf16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<32x64xbf16, #mma> -> tensor<32x64xbf16, #store>
    tt.store %out, %0 : tensor<32x64x!tt.ptr<bf16>, #store>
    tt.return
  }
}

// -----

// ALLOC: ttg.shared = 8192 : i32
// ALLOC-LABEL: @packed_v1_m128
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m128
// CHECK: llvm.store {{.*}} : vector<2x{{bf16|f16}}>, !llvm.ptr<3>
// CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2x{{bf16|f16}}>
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8], [32, 0], [64, 0]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m128(%arg0: tensor<128x64xbf16, #mma>, %out: tensor<128x64x!tt.ptr<bf16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<128x64xbf16, #mma> -> tensor<128x64xbf16, #store>
    tt.store %out, %0 : tensor<128x64x!tt.ptr<bf16>, #store>
    tt.return
  }
}

// -----
// ALLOC: ttg.shared = 8192 : i32
// ALLOC-LABEL: @packed_v1_m32_nreps
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m32_nreps
// CHECK: llvm.store
// CHECK: llvm.load
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8], [0, 16], [0, 128]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 32], [0, 64]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m32_nreps(%arg0: tensor<32x256xf16, #mma>, %out: tensor<32x256x!tt.ptr<f16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<32x256xf16, #mma> -> tensor<32x256xf16, #store>
    tt.store %out, %0 : tensor<32x256x!tt.ptr<f16>, #store>
    tt.return
  }
}

// -----
// ALLOC: ttg.shared = 8192 : i32
// ALLOC-LABEL: @packed_v1_m128_nreps
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m128_nreps
// CHECK: llvm.store {{.*}} : vector<2x{{bf16|f16}}>, !llvm.ptr<3>
// CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2x{{bf16|f16}}>
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 16]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8], [0, 16], [32, 0], [64, 0], [0, 128]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 32], [0, 64]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m128_nreps(%arg0: tensor<128x256xf16, #mma>, %out: tensor<128x256x!tt.ptr<f16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #store>
    tt.store %out, %0 : tensor<128x256x!tt.ptr<f16>, #store>
    tt.return
  }
}

// -----
// K does not change the minor=0 accumulator result layout.
// ALLOC: ttg.shared = 4096 : i32
// ALLOC-LABEL: @packed_v1_m32_k32
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m32_k32
// CHECK: llvm.store
// CHECK: llvm.load
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 32]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m32_k32(%arg0: tensor<32x64xbf16, #mma>, %out: tensor<32x64x!tt.ptr<bf16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<32x64xbf16, #mma> -> tensor<32x64xbf16, #store>
    tt.store %out, %0 : tensor<32x64x!tt.ptr<bf16>, #store>
    tt.return
  }
}

// -----
// K does not change the minor=0 accumulator result layout.

// ALLOC: ttg.shared = 8192 : i32
// ALLOC-LABEL: @packed_v1_m128_k32
// ALLOC: allocation.offset = 0 : i32
// CHECK-LABEL: llvm.func @packed_v1_m128_k32
// CHECK: llvm.store {{.*}} : vector<2x{{bf16|f16}}>, !llvm.ptr<3>
// CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2x{{bf16|f16}}>
// CHECK: llvm.call_intrinsic "llvm.bi.store.kop"{{.*}}vector<2x{{bf16|f16}}>
// CHECK: llvm.return
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 16, 32]}>
#store = #ttg.linear<{register = [[1, 0], [0, 4], [0, 8], [32, 0], [64, 0]], lane = [[2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 2]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "cuda:71"} {
  tt.func @packed_v1_m128_k32(%arg0: tensor<128x64xbf16, #mma>, %out: tensor<128x64x!tt.ptr<bf16>, #store> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[2, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %0 = ttg.convert_layout %arg0 : tensor<128x64xbf16, #mma> -> tensor<128x64xbf16, #store>
    tt.store %out, %0 : tensor<128x64x!tt.ptr<bf16>, #store>
    tt.return
  }
}
