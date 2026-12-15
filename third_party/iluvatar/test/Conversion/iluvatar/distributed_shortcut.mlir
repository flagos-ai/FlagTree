// RUN: triton-opt %s --allocate-shared-memory --convert-triton-iluvatargpu-to-llvm -split-input-file | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#one_d_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @shortcut_scalar_trunc
  tt.func public @shortcut_scalar_trunc() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    // CHECK: llvm.add
    %0 = arith.constant dense<0> : tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = ttg.convert_layout %0 : tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1xi32, #one_d_layout>
    %2 = arith.addi %1, %1 : tensor<1xi32, #one_d_layout>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#one_d_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @shortcut_scalar_broadcast
  tt.func public @shortcut_scalar_broadcast() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    // CHECK: llvm.add
    %0 = arith.constant dense<0> : tensor<1xi32, #one_d_layout>
    %1 = ttg.convert_layout %0 : tensor<1xi32, #one_d_layout> -> tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = arith.addi %1, %1 : tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @equivalent_convert_blocked_to_slice
  tt.func public @equivalent_convert_blocked_to_slice() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked1>
    %1 = ttg.convert_layout %0 : tensor<512xi32, #blocked1> -> tensor<512xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %1 {axis = 0 : i32} : tensor<512xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x512xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @equivalent_convert_slice_to_blocked
  tt.func public @equivalent_convert_slice_to_blocked() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    // CHECK: llvm.trunc
    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = ttg.convert_layout %0 : tensor<512xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<512xi32, #blocked1>
    %2 = arith.trunci %1 : tensor<512xi32, #blocked1> to tensor<512xi16, #blocked1>
    tt.return
  }
}


// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @equivalent_convert_with_scalar
  tt.func public @equivalent_convert_with_scalar() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    // CHECK: llvm.fptrunc
    %0 = arith.constant dense<0.000000e+00> : tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = ttg.convert_layout %0 : tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<1xf32, #blocked2>
    %2 = arith.truncf %1 : tensor<1xf32, #blocked2> to tensor<1xf16, #blocked2>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [2, 4], order = [0, 1]}>
module attributes {"ttg.num-warps" = 8 : i32, ttg.target = "cuda:71", "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @equivalent_convert_transposed_slices
  tt.func public @equivalent_convert_transposed_slices() {
    // CHECK-NOT: store
    // CHECK-NOT: load
    // CHECK-NOT: builtin.unrealized_conversion_cast
    // CHECK: llvm.fptrunc
    %0 = arith.constant dense<0.000000e+00> : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = ttg.convert_layout %0 : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8xf32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %2 = arith.truncf %1 : tensor<8xf32, #ttg.slice<{dim = 0, parent = #blocked1}>> to tensor<8xf16, #ttg.slice<{dim = 0, parent = #blocked1}>>
    tt.return
  }
}
