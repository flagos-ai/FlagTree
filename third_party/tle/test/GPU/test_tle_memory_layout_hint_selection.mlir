// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' | FileCheck %s
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-coalesce -tritongpu-remove-layout-conversions | FileCheck %s
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-remove-layout-conversions -tritongpu-coalesce | FileCheck %s --check-prefixes=CHECK,CLONE
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -tritongpu-coalesce | FileCheck %s --check-prefixes=CHECK,CLONE

// With no explicit result/data or pointer layout, preserve a mask/fallback
// hint when selecting the memory access layout. Its full access tuple must
// become consistent before coalescing and RLC inspect explicit attributes.
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// CLONE-DAG: #[[$A:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// CHECK-DAG: [[$B:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

module {
  // CHECK-LABEL: tt.func @fallback_layout
  tt.func @fallback_layout(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %limit = arith.constant dense<512> : tensor<1024xi32>
    %mask = arith.cmpi slt, %range, %limit : tensor<1024xi32>
    %fallback = arith.constant dense<1.0> : tensor<1024xf32>
    %encoded_fallback = tle.gpu.set_layout %fallback {target_encoding = #b} : tensor<1024xf32> -> tensor<1024xf32>
    %input_base = tt.splat %input : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %input_ptr = tt.addptr %input_base, %range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // CHECK: tt.load {{.*}}tle.inferred_encoding.0{{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    // CHECK-NOT: tt.load
    %loaded = tt.load %input_ptr, %mask, %encoded_fallback {isVolatile = true} : tensor<1024x!tt.ptr<f32>>
    %output_base = tt.splat %output : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_base, %range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // CHECK: tt.store
    tt.store %output_ptr, %loaded : tensor<1024x!tt.ptr<f32>>
    tt.return
  }

  // CHECK-LABEL: tt.func @mask_layout
  tt.func @mask_layout(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %limit = arith.constant dense<512> : tensor<1024xi32>
    %mask = arith.cmpi slt, %range, %limit : tensor<1024xi32>
    %encoded_mask = tle.gpu.set_layout %mask {target_encoding = #b} : tensor<1024xi1> -> tensor<1024xi1>
    %fallback = arith.constant dense<1.0> : tensor<1024xf32>
    %input_base = tt.splat %input : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %input_ptr = tt.addptr %input_base, %range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // CHECK: tt.load {{.*}}tle.inferred_encoding.0{{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    // CHECK-NOT: tt.load
    %loaded = tt.load %input_ptr, %encoded_mask, %fallback {isVolatile = true} : tensor<1024x!tt.ptr<f32>>
    %output_base = tt.splat %output : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_base, %range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // CHECK: tt.store
    tt.store %output_ptr, %loaded : tensor<1024x!tt.ptr<f32>>
    tt.return
  }

  // The index feeds both arithmetic in A and an address in B. Each
  // rematerialized load carries the layout of its own result.
  // CLONE-LABEL: tt.func @shared_index
  tt.func @shared_index(%data: !tt.ptr<i32>, %out_a: !tt.ptr<i32>, %out_b: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %p = tt.splat %data : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %addr = tt.addptr %p, %r : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    // CLONE-DAG: %[[XA:[a-zA-Z0-9_]+]] = tt.load {{.*}} {tle.inferred_encoding.0} : tensor<64x!tt.ptr<i32>, #[[$A]]>
    // CLONE-DAG: %[[XB:[a-zA-Z0-9_]+]] = tt.load {{.*}} {tle.inferred_encoding.0} : tensor<64x!tt.ptr<i32>, [[$B]]>
    %x = tt.load %addr : tensor<64x!tt.ptr<i32>>
    // CLONE: arith.addi %[[XA]], %[[XA]]
    %sum = arith.addi %x, %x : tensor<64xi32>
    %a = tle.gpu.set_layout %sum {target_encoding = #a} : tensor<64xi32> -> tensor<64xi32>
    %pa = tt.splat %out_a : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %dst_a = tt.addptr %pa, %r : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    tt.store %dst_a, %a : tensor<64x!tt.ptr<i32>>
    %five = arith.constant dense<5> : tensor<64xi32>
    %b = tle.gpu.set_layout %five {target_encoding = #b} : tensor<64xi32> -> tensor<64xi32>
    %pb = tt.splat %out_b : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    // CLONE: tt.addptr {{.*}}, %[[XB]]
    %dst_b = tt.addptr %pb, %x : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    tt.store %dst_b, %b : tensor<64x!tt.ptr<i32>>
    tt.return
  }
}
