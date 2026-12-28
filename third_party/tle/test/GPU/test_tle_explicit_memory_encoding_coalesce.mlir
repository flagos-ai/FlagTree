// RUN: triton-opt %s -split-input-file -tritongpu-coalesce | FileCheck %s
// RUN: triton-opt %s -tritongpu-remove-layout-conversions -tritongpu-coalesce | FileCheck %s
// RUN: triton-opt %s -tritongpu-remove-layout-conversions=enable-rlc-enhance=true -tritongpu-coalesce | FileCheck %s

#parent = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 8], order = [1, 0]}>
#store_layout = #ttg.slice<{dim = 0, parent = #parent}>

#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// CHECK-DAG: #[[$A:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// CHECK-DAG: #[[$B:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @explicit_store_memory_encoding
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.store
  // CHECK-SAME: tle.explicit_memory_encoding = #ttg.slice
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.return
  tt.func @explicit_store_memory_encoding(%base: !tt.ptr<f32>) {
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #store_layout>
    %values = arith.constant dense<0.000000e+00> : tensor<64xf32, #store_layout>
    tt.store %ptrs, %values {tle.explicit_memory_encoding = #store_layout} : tensor<64x!tt.ptr<f32>, #store_layout>
    tt.return
  }

  // A memory encoding already present on a load remains a fixed access layout,
  // even when every consumer requests B and its address can be rebuilt in B.
  // CHECK-LABEL: tt.func @authored_load
  tt.func @authored_load(%input: !tt.ptr<i32>) -> tensor<64xi32, #b> {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #a>
    %p = tt.splat %input : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #a>
    %addr = tt.addptr %p, %r : tensor<64x!tt.ptr<i32>, #a>, tensor<64xi32, #a>
    // CHECK: %[[FIXED:.*]] = tt.load {{.*}} {tle.explicit_memory_encoding = #[[$A]]} : tensor<64x!tt.ptr<i32>, #[[$A]]>
    %x = tt.load %addr {tle.explicit_memory_encoding = #a} : tensor<64x!tt.ptr<i32>, #a>
    // CHECK-NEXT: %[[CONVERTED:.*]] = ttg.convert_layout %[[FIXED]] : tensor<64xi32, #[[$A]]> -> tensor<64xi32, #[[$B]]>
    %y = ttg.convert_layout %x : tensor<64xi32, #a> -> tensor<64xi32, #b>
    // CHECK-NEXT: tt.return %[[CONVERTED]]
    tt.return %y : tensor<64xi32, #b>
  }
}
