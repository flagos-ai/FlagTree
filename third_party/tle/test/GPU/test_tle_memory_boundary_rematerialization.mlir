// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' | FileCheck %s --check-prefix=LEGAL
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-remove-layout-conversions -cse | FileCheck %s --check-prefix=RLC
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-coalesce -tritongpu-remove-layout-conversions -tritongpu-coalesce -tritongpu-reduce-data-duplication | FileCheck %s --check-prefix=RDD
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=8' -tritongpu-coalesce -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -tritongpu-coalesce -tritongpu-reduce-data-duplication | FileCheck %s --check-prefix=RDD

// Layout selection must not recursively clone a shared address/mask DAG.
// Conversion legalizes each memory access with explicit layout conversions;
// RLC rematerializes the pure indices only where different layouts require it.
// The volatile load makes duplication/deletion of the memory effect observable.
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 8], instrShape = [16, 8]}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>

// LEGAL-DAG: [[$A:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// LEGAL-DAG: [[$B:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// RLC-DAG: [[$A:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
// RLC-DAG: [[$B:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

module {
  // LEGAL-LABEL: tt.func @shared_mask_and_address
  // RLC-LABEL: tt.func @shared_mask_and_address
  // RLC-DAG: %[[OFFSET_B:.*]] = arith.muli {{.*}} : tensor<1024xi32, [[$B]]>
  // RLC-DAG: %[[MASK_B:.*]] = arith.cmpi {{.*}} : tensor<1024xi32, [[$B]]>
  tt.func @shared_mask_and_address(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>, %stride: i32) {
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %strides = tt.splat %stride : i32 -> tensor<1024xi32>
    // LEGAL: %[[OFFSET:.*]] = arith.muli
    %offset = arith.muli %range, %strides : tensor<1024xi32>
    %limit = arith.constant dense<1024> : tensor<1024xi32>
    // LEGAL: %[[MASK:.*]] = arith.cmpi
    %mask = arith.cmpi slt, %offset, %limit : tensor<1024xi32>
    %zero = arith.constant dense<0.0> : tensor<1024xf32>
    %input_base = tt.splat %input : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %input_ptr = tt.addptr %input_base, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL-NOT: arith.muli
    // LEGAL-NOT: arith.cmpi
    // LEGAL: tt.load {{.*}} %[[MASK]]{{.*}} : tensor<1024x!tt.ptr<f32>, [[$A]]>
    // RLC: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>, [[$A]]>
    // RLC-NOT: tt.load
    %loaded = tt.load %input_ptr, %mask, %zero {isVolatile = true} : tensor<1024x!tt.ptr<f32>>
    %value_a = tle.gpu.set_layout %loaded {target_encoding = #a} : tensor<1024xf32> -> tensor<1024xf32>
    // LEGAL: ttg.convert_layout %{{[^ ]+}} {tle.explicit_encoding.0 = [[$B]]} : tensor<1024xf32, [[$A]]> -> tensor<1024xf32, [[$B]]>
    %value_b = tle.gpu.set_layout %value_a {target_encoding = #b} : tensor<1024xf32> -> tensor<1024xf32>
    %output_base = tt.splat %output : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    // LEGAL: %[[OUTPUT_PTR:.*]] = tt.addptr
    %output_ptr = tt.addptr %output_base, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL-NOT: arith.muli
    // LEGAL-NOT: arith.cmpi
    // LEGAL: ttg.convert_layout %[[OUTPUT_PTR]] {tle.inferred_encoding.0} : tensor<1024x!tt.ptr<f32>, [[$A]]> -> tensor<1024x!tt.ptr<f32>, [[$B]]>
    // LEGAL: ttg.convert_layout %[[MASK]] {tle.inferred_encoding.0} : tensor<1024xi1, [[$A]]> -> tensor<1024xi1, [[$B]]>
    // LEGAL: tt.store {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    // RLC: %[[VALUE_B:.*]] = ttg.convert_layout {{.*}} -> tensor<1024xf32, [[$B]]>
    // RLC-NEXT: %[[BASE_B:.*]] = tt.splat
    // RLC-NEXT: %[[PTR_B:.*]] = tt.addptr %[[BASE_B]], %[[OFFSET_B]]
    // RLC-NEXT: tt.store %[[PTR_B]], %[[VALUE_B]], %[[MASK_B]] {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    tt.store %output_ptr, %value_b, %mask : tensor<1024x!tt.ptr<f32>>
    // LEGAL-NOT: arith.muli
    // LEGAL-NOT: arith.cmpi
    // RLC-NOT: tt.load
    // RLC-NOT: tt.store
    tt.return
  }

  // Pointer and loaded value may each have an explicit (different) layout.
  // Neither set_layout is a demand to retag the other side of the access.
  // LEGAL-LABEL: tt.func @explicit_pointer_and_value
  // RLC-LABEL: tt.func @explicit_pointer_and_value
  tt.func @explicit_pointer_and_value(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %encoded_range = tle.gpu.set_layout %range {target_encoding = #a} : tensor<1024xi32> -> tensor<1024xi32>
    %input_base = tt.splat %input : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %input_ptr = tt.addptr %input_base, %encoded_range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL: ttg.convert_layout {{.*}} -> tensor<1024x!tt.ptr<f32>, [[$B]]>
    // LEGAL: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    // RLC: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    %loaded = tt.load %input_ptr {isVolatile = true} : tensor<1024x!tt.ptr<f32>>
    %encoded_value = tle.gpu.set_layout %loaded {target_encoding = #b} : tensor<1024xf32> -> tensor<1024xf32>
    %output_base = tt.splat %output : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %output_ptr = tt.addptr %output_base, %encoded_range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL: tt.store {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    // RLC-NOT: tt.load
    // RLC: tt.store {{.*}} : tensor<1024x!tt.ptr<f32>, [[$B]]>
    tt.store %output_ptr, %encoded_value : tensor<1024x!tt.ptr<f32>>
    tt.return
  }

  // Matching access layouts keep the same mask and address arithmetic.
  // LEGAL-LABEL: tt.func @same_layout_reuses_mask
  // RLC-LABEL: tt.func @same_layout_reuses_mask
  tt.func @same_layout_reuses_mask(%first: !tt.ptr<f32>, %second: !tt.ptr<f32>, %stride: i32) {
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %strides = tt.splat %stride : i32 -> tensor<1024xi32>
    // LEGAL: %[[SHARED_OFFSET:.*]] = arith.muli
    // RLC: %[[SHARED_OFFSET:.*]] = arith.muli
    %offset = arith.muli %range, %strides : tensor<1024xi32>
    %limit = arith.constant dense<1024> : tensor<1024xi32>
    // LEGAL: %[[SHARED_MASK:.*]] = arith.cmpi
    // RLC: %[[SHARED_MASK:.*]] = arith.cmpi
    %mask = arith.cmpi slt, %offset, %limit : tensor<1024xi32>
    %one = arith.constant dense<1.0> : tensor<1024xf32>
    %value = tle.gpu.set_layout %one {target_encoding = #a} : tensor<1024xf32> -> tensor<1024xf32>
    %first_base = tt.splat %first : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %first_ptr = tt.addptr %first_base, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL-NOT: arith.muli
    // LEGAL-NOT: arith.cmpi
    // RLC-NOT: arith.muli
    // RLC-NOT: arith.cmpi
    // LEGAL: tt.store %{{.*}}, %{{.*}}, %[[SHARED_MASK]]
    // RLC: tt.store %{{.*}}, %{{.*}}, %[[SHARED_MASK]]
    tt.store %first_ptr, %value, %mask : tensor<1024x!tt.ptr<f32>>
    %second_base = tt.splat %second : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    // LEGAL-NOT: arith.muli
    // LEGAL-NOT: arith.cmpi
    // RLC-NOT: arith.muli
    // RLC-NOT: arith.cmpi
    // LEGAL: tt.addptr %{{.*}}, %[[SHARED_OFFSET]]
    // RLC: tt.addptr %{{.*}}, %[[SHARED_OFFSET]]
    %second_ptr = tt.addptr %second_base, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // LEGAL: tt.store %{{.*}}, %{{.*}}, %[[SHARED_MASK]]
    // RLC: tt.store %{{.*}}, %{{.*}}, %[[SHARED_MASK]]
    tt.store %second_ptr, %value, %mask : tensor<1024x!tt.ptr<f32>>
    tt.return
  }


  // Two set_layout users choose different layouts for the same sum.
  // RLC-LABEL: tt.func @shared_pointwise_result
  tt.func @shared_pointwise_result(%input: !tt.ptr<f32>, %out_a: !tt.ptr<f32>, %out_b: !tt.ptr<f32>) {
    %ptr = tt.splat %input : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %x = tt.load %ptr : tensor<256x!tt.ptr<f32>>
    // RLC: %[[SUM:.*]] = arith.addf {{.*}} {tle.inferred_encoding.0} : tensor<256xf32, [[$A]]>
    %sum = arith.addf %x, %x : tensor<256xf32>
    // RLC: %[[A_SUM:.*]] = ttg.convert_layout %[[SUM]] {tle.explicit_encoding.0 = [[$A]]}
    %a = tle.gpu.set_layout %sum {target_encoding = #a} : tensor<256xf32> -> tensor<256xf32>
    // RLC: %[[B_SUM:.*]] = ttg.convert_layout %[[SUM]] {tle.explicit_encoding.0 = [[$B]]}
    %b = tle.gpu.set_layout %sum {target_encoding = #b} : tensor<256xf32> -> tensor<256xf32>
    // RLC: %[[EXP_A:.*]] = math.exp %[[A_SUM]] {{.*}}tensor<256xf32, [[$A]]>
    // RLC: %[[EXP_B:.*]] = math.exp %[[B_SUM]] {{.*}}tensor<256xf32, [[$B]]>
    %ea = math.exp %a : tensor<256xf32>
    %eb = math.exp %b : tensor<256xf32>
    %pa = tt.splat %out_a : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %pb = tt.splat %out_b : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    // RLC: tt.store {{.*}}, %[[EXP_A]]
    // RLC: tt.store {{.*}}, %[[EXP_B]]
    tt.store %pa, %ea : tensor<256x!tt.ptr<f32>>
    tt.store %pb, %eb : tensor<256x!tt.ptr<f32>>
    tt.return
  }

  // A loaded index cannot be rematerialized in the dot layout. Convert the
  // payload at the load and store boundaries while keeping both addresses in
  // the index domain.
  // RLC-LABEL: tt.func @indirect_dot_load
  // RDD-LABEL: tt.func @indirect_dot_load
  tt.func @indirect_dot_load(%base: !tt.ptr<bf16>, %idx: !tt.ptr<i32>, %out: !tt.ptr<bf16>, %a: !tt.ptr<bf16>, %product: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %offsets = tt.reshape %range : tensor<4096xi32> -> tensor<64x64xi32>
    %index_base = tt.splat %idx : !tt.ptr<i32> -> tensor<64x64x!tt.ptr<i32>>
    %index = tt.addptr %index_base, %offsets : tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>
    %indices = tt.load %index : tensor<64x64x!tt.ptr<i32>>
    %bases = tt.splat %base : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>>
    // RLC: %[[SRC:.*]] = tt.addptr {{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[BLOCKED:blocked[0-9]*]]>
    %addresses = tt.addptr %bases, %indices : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
    %zero = arith.constant dense<0> : tensor<64x64xi32>
    %mask = arith.cmpi sge, %indices, %zero : tensor<64x64xi32>
    %other = arith.constant dense<0.0> : tensor<64x64xbf16>
    // RLC: %[[VALUE:.*]] = tt.load %[[SRC]], %{{.*}}, %{{.*}} {{.*}}isVolatile = true{{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[BLOCKED]]>
    // RDD: %[[DATA:.*]] = tt.load {{.*}}isVolatile = true
    // RDD: %[[ALLOC:.*]] = ttg.local_alloc %[[DATA]]
    // RDD: %[[B:.*]] = ttg.local_load %[[ALLOC]] {{.*}} -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1,
    %value = tt.load %addresses, %mask, %other {isVolatile = true} : tensor<64x64x!tt.ptr<bf16>>
    // RLC: ttg.convert_layout %[[VALUE]] {tle.explicit_encoding.0 = #ttg.dot_op<{opIdx = 1,{{.*}} -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1,
    %rhs = tle.gpu.set_layout %value {target_encoding = #rhs} : tensor<64x64xbf16> -> tensor<64x64xbf16>
    %outputs = tt.splat %out : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>>
    // RLC: %[[DST:.*]] = tt.addptr {{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[BLOCKED]]>
    %dst = tt.addptr %outputs, %indices : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
    // RLC: tt.store %[[DST]], %{{.*}}, %{{.*}} evictionPolicy = evict_last {{.*}}tensor<64x64x!tt.ptr<bf16>, #[[BLOCKED]]>
    tt.store %dst, %rhs, %mask evictionPolicy = evict_last : tensor<64x64x!tt.ptr<bf16>>

    // The direct address can be rebuilt in the requested layout, so the other
    // dot operand needs no shared-memory staging.
    %a_base = tt.splat %a : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>>
    %a_ptr = tt.addptr %a_base, %offsets : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
    // RDD: %[[A:.*]] = tt.load {{.*}} : tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 0,
    %direct = tt.load %a_ptr : tensor<64x64x!tt.ptr<bf16>>
    %lhs = tle.gpu.set_layout %direct {target_encoding = #lhs} : tensor<64x64xbf16> -> tensor<64x64xbf16>
    %z = arith.constant dense<0.0> : tensor<64x64xf32>
    %acc = tle.gpu.set_layout %z {target_encoding = #mma} : tensor<64x64xf32> -> tensor<64x64xf32>
    // RDD: tt.dot %[[A]], %[[B]],
    %result = tt.dot %lhs, %rhs, %acc : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %out_base = tt.splat %product : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_base, %offsets : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
    tt.store %out_ptrs, %result : tensor<64x64x!tt.ptr<f32>>
    tt.return
  }

  // A loaded index in one branch prevents rematerialization of the whole
  // address. Stage the payload after the merge, keeping both branches blocked.
  // RDD-LABEL: tt.func @conditional_address
  tt.func @conditional_address(%base: !tt.ptr<bf16>, %index: !tt.ptr<i32>, %out: !tt.ptr<bf16>, %n: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %range = tt.make_range {start = 0 : i32, end = 4096 : i32} : tensor<4096xi32>
    %offsets = tt.reshape %range : tensor<4096xi32> -> tensor<64x64xi32>
    %index_base = tt.splat %index : !tt.ptr<i32> -> tensor<64x64x!tt.ptr<i32>>
    %index_ptr = tt.addptr %index_base, %offsets : tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>
    %bases = tt.splat %base : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>>
    %out_base = tt.splat %out : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>>
    %out_ptr = tt.addptr %out_base, %offsets : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
    // RDD: scf.for
    scf.for %i = %zero to %n step %one : i32 {
      %cond = arith.cmpi eq, %i, %zero : i32
      // RDD: scf.if {{.*}} -> (tensor<64x64x!tt.ptr<bf16>, #[[LAYOUT:blocked[0-9]*]]>)
      %ptr = scf.if %cond -> (tensor<64x64x!tt.ptr<bf16>>) {
        %indices = tt.load %index_ptr : tensor<64x64x!tt.ptr<i32>>
        %indirect = tt.addptr %bases, %indices : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
        scf.yield %indirect : tensor<64x64x!tt.ptr<bf16>>
      } else {
        %direct = tt.addptr %bases, %offsets : tensor<64x64x!tt.ptr<bf16>>, tensor<64x64xi32>
        scf.yield %direct : tensor<64x64x!tt.ptr<bf16>>
      }
      // RDD: %[[DATA:.*]] = tt.load {{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[LAYOUT]]>
      // RDD: ttg.local_alloc %[[DATA]] : (tensor<64x64xbf16, #[[LAYOUT]]>)
      %v = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>>
      %enc = tle.gpu.set_layout %v {target_encoding = #rhs} : tensor<64x64xbf16> -> tensor<64x64xbf16>
      tt.store %out_ptr, %enc : tensor<64x64x!tt.ptr<bf16>>
    }
    tt.return
  }
}
