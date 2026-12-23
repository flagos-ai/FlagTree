// RUN: triton-opt %s -split-input-file --tritonhcugpu-in-thread-transpose -verify-each | FileCheck %s
// RUN: sed 's/hip:gfx936"/hip:gfx936:xnack-"/g' %s | triton-opt -split-input-file --tritonhcugpu-in-thread-transpose -verify-each | FileCheck %s

// 1. bf16 operand B with maxK=4 (64-bit ds_write_b64) and single dot_op<1> reader: transforms.
// CHECK: [[$ROT:#.*]] = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
// CHECK-LABEL: tt.func public @itt_bf16_maxk4_transforms
// CHECK: hcug.in_thread_transpose
// CHECK: ttg.local_alloc {{.*}}[[$ROT]]
// CHECK: ttg.local_load {{.*}}dot_op<{opIdx = 1
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_bf16_maxk4_transforms(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %lhs: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #mma>
    %val = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %rhs = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x128xf32, #mma>
    tt.return
  }
}

// -----

// 2. Shared KV buffer read by both dot_op<1> and non-dot #blocked (sparse_attn / flash_mla pattern): skipped.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_shared_buffer_mixed_consumers_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_shared_buffer_mixed_consumers_skipped(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %lhs: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>) -> tensor<64x128xbf16, #blocked> {
    %acc = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #mma>
    %val = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %other = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #blocked>
    %rhs = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x128xf32, #mma>
    tt.return %other : tensor<64x128xbf16, #blocked>
  }
}

// -----

// 3. 32-bit f32 tensor (e.g. chunk_fwd_kernel_h b_gk): skipped (already 32-bit ds_read_b32).
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_f32_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_f32_skipped(%ptr: tensor<64x64x!tt.ptr<f32>, #blocked>) -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> {
    %val = tt.load %ptr : tensor<64x64x!tt.ptr<f32>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x64xf32, #blocked>) -> !ttg.memdesc<64x64xf32, #shared, #smem>
    %res = ttg.local_load %alloc : !ttg.memdesc<64x64xf32, #shared, #smem> -> tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    tt.return %res : tensor<64x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
  }
}

// -----

// 4. bf16 K tile with maxK=2 (32-bit ds_write_b32 >= 32b, e.g. NN 256x128x64 nw8 & chunk_h): transforms.
// CHECK: [[$ROT2:#.*]] = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
// CHECK-LABEL: tt.func public @itt_bf16_maxk2_transforms
// CHECK: hcug.in_thread_transpose
// CHECK: ttg.local_alloc {{.*}}[[$ROT2]]
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_bf16_maxk2_transforms(%ptr: tensor<64x64x!tt.ptr<bf16>, #blocked>) -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> {
    %val = tt.load %ptr : tensor<64x64x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    %res = ttg.local_load %alloc : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    tt.return %res : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
  }
}

// -----

// 5. Narrow i8 K tile (maxK=2 -> 16-bit ds_write_b16 < 32b, hygon_scaled_mm_i8 pattern): skipped.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_narrow_i8_maxk2_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 32], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_narrow_i8_maxk2_skipped(%ptr: tensor<64x128x!tt.ptr<i8>, #blocked>) -> tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> {
    %val = tt.load %ptr : tensor<64x128x!tt.ptr<i8>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x128xi8, #blocked>) -> !ttg.memdesc<64x128xi8, #shared, #smem>
    %res = ttg.local_load %alloc : !ttg.memdesc<64x128xi8, #shared, #smem> -> tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    tt.return %res : tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
  }
}

// -----

// 6. Mixed control-flow producer (one branch tt.load, other branch arith.constant): strict check skips.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_mixed_producer_arith_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_mixed_producer_arith_skipped(%cond: i1, %ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>) -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> {
    %zero = arith.constant dense<0.000000e+00> : tensor<64x128xbf16, #blocked>
    %val = scf.if %cond -> (tensor<64x128xbf16, #blocked>) {
      %ld = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
      scf.yield %ld : tensor<64x128xbf16, #blocked>
    } else {
      scf.yield %zero : tensor<64x128xbf16, #blocked>
    }
    %alloc = ttg.local_alloc %val : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %res = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    tt.return %res : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
  }
}

// -----

// 7. Unsupported shared-memory user (memdesc_subslice): cleanly skipped without asserting.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_memdesc_subslice_no_crash
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_memdesc_subslice_no_crash(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>) -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> {
    %val = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %sub = ttg.memdesc_subslice %alloc[0, 0] : !ttg.memdesc<64x128xbf16, #shared, #smem> -> !ttg.memdesc<32x128xbf16, #shared, #smem, 64x128>
    %res = ttg.local_load %sub : !ttg.memdesc<32x128xbf16, #shared, #smem, 64x128> -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    tt.return %res : tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
  }
}

// -----

// 8. Large 256x256x64 dot on gfx936 (224 VGPRs/thread > 192 budget): skipped to avoid scratch spills.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_large_dot_reg_budget_gfx936_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 2], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_large_dot_reg_budget_gfx936_skipped(%ptr: tensor<64x256x!tt.ptr<bf16>, #blocked>, %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #mma>
    %val = tt.load %ptr : tensor<64x256x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x256xbf16, #blocked>) -> !ttg.memdesc<64x256xbf16, #shared, #smem>
    %rhs = ttg.local_load %alloc : !ttg.memdesc<64x256xbf16, #shared, #smem> -> tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x256xf32, #mma>
    tt.return
  }
}

// -----

// 9. Same 256x256x64 dot on gfx942 (separate AccVGPR file): still transforms.
// CHECK: [[$ROT942:#.*]] = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
// CHECK-LABEL: tt.func public @itt_large_dot_gfx942_transforms
// CHECK: hcug.in_thread_transpose
// CHECK: ttg.local_alloc {{.*}}[[$ROT942]]
// CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 2], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_large_dot_gfx942_transforms(%ptr: tensor<64x256x!tt.ptr<bf16>, #blocked>, %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #mma>
    %val = tt.load %ptr : tensor<64x256x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x256xbf16, #blocked>) -> !ttg.memdesc<64x256xbf16, #shared, #smem>
    %rhs = ttg.local_load %alloc : !ttg.memdesc<64x256xbf16, #shared, #smem> -> tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x256xf32, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
!tile = tensor<64x128xbf16, #blocked>
!buf = !ttg.memdesc<64x128xbf16, #shared, #ttg.shared_memory>
!rhs = tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-NOT: amd_rotating_shared
  // CHECK-LABEL: tt.func @itt_zero_trip_init
  // CHECK-NOT: hcug.in_thread_transpose
  // CHECK: ttg.local_load
  tt.func @itt_zero_trip_init(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %n: index) -> !rhs {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : !tile
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %zero) -> (!tile) {
      %ld = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
      scf.yield %ld : !tile
    }
    %buf = ttg.local_alloc %v : (!tile) -> !buf
    %rhs = ttg.local_load %buf : !buf -> !rhs
    tt.return %rhs : !rhs
  }

  // The direct reader makes the init a transpose candidate independently of
  // the result reader. The latter can also see the unsupported subslice.
  // CHECK-LABEL: tt.func @itt_zero_trip_for_result_memdesc
  // CHECK-NOT: hcug.in_thread_transpose
  // CHECK: %[[INIT:.*]] = ttg.local_alloc
  // CHECK: ttg.local_load %[[INIT]]
  // CHECK: %[[R:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[INIT]])
  // CHECK: ttg.memdesc_subslice
  // CHECK: ttg.local_load %[[R]]
  tt.func @itt_zero_trip_for_result_memdesc(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %other: !buf, %n: index) -> (!rhs, !rhs) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ld = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %init = ttg.local_alloc %ld : (!tile) -> !buf
    %direct = ttg.local_load %init : !buf -> !rhs
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%unused = %init) -> (!buf) {
      %view = ttg.memdesc_subslice %other[0, 0] : !buf -> !buf
      scf.yield %view : !buf
    }
    %rhs = ttg.local_load %r : !buf -> !rhs
    tt.return %direct, %rhs : !rhs, !rhs
  }

  // Even when the loop result has no users, its yielded subslice must still
  // block rewriting the init allocation's shared layout.
  // CHECK-LABEL: tt.func @itt_zero_trip_for_unused_result_memdesc
  // CHECK-NOT: hcug.in_thread_transpose
  // CHECK: %[[INIT:.*]] = ttg.local_alloc
  // CHECK: ttg.local_load %[[INIT]]
  // CHECK: scf.for {{.*}} iter_args({{.*}} = %[[INIT]])
  // CHECK: ttg.memdesc_subslice
  tt.func @itt_zero_trip_for_unused_result_memdesc(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %other: !buf, %n: index) -> !rhs {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ld = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %init = ttg.local_alloc %ld : (!tile) -> !buf
    %direct = ttg.local_load %init : !buf -> !rhs
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%unused = %init) -> (!buf) {
      %view = ttg.memdesc_subslice %other[0, 0] : !buf -> !buf
      scf.yield %view : !buf
    }
    tt.return %direct : !rhs
  }

  // The condition forwards more values than the backedge.
  // CHECK-LABEL: tt.func @itt_while_condition
  // CHECK-NOT: hcug.in_thread_transpose
  // CHECK: ttg.local_load
  tt.func @itt_while_condition(%cond: i1) -> !rhs {
    %zero = arith.constant dense<0.0> : !tile
    %false = arith.constant false
    %r:2 = scf.while (%again = %cond) : (i1) -> (i1, !tile) {
      scf.condition(%again) %again, %zero : i1, !tile
    } do {
    ^bb0(%run: i1, %v: !tile):
      scf.yield %false : i1
    }
    %buf = ttg.local_alloc %r#1 : (!tile) -> !buf
    %rhs = ttg.local_load %buf : !buf -> !rhs
    tt.return %rhs : !rhs
  }

  // A same-shape subslice keeps the branch types identical before rewriting.
  // CHECK-LABEL: tt.func @itt_mixed_memdesc_defs
  // CHECK-NOT: hcug.in_thread_transpose
  // CHECK: ttg.local_alloc
  // CHECK: ttg.memdesc_subslice
  // CHECK: ttg.local_load
  tt.func @itt_mixed_memdesc_defs(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>, %other: !buf, %cond: i1) -> !rhs {
    %v = scf.if %cond -> (!buf) {
      %ld = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
      %buf = ttg.local_alloc %ld : (!tile) -> !buf
      scf.yield %buf : !buf
    } else {
      %view = ttg.memdesc_subslice %other[0, 0] : !buf -> !buf
      scf.yield %view : !buf
    }
    %rhs = ttg.local_load %v : !buf -> !rhs
    tt.return %rhs : !rhs
  }
}

// -----

// 10. Multi-hop dequant chain (local_load -> extf -> mulf -> truncf -> tt.dot)
// on a large 256x256x64 gfx936 dot must still hit the VGPR budget guard.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_large_dot_multihop_dequant_gfx936_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 2], instrShape = [16, 16, 16], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_large_dot_multihop_dequant_gfx936_skipped(
      %ptr: tensor<64x256x!tt.ptr<bf16>, #blocked>,
      %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>,
      %scale: tensor<64x256xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #mma>
    %val = tt.load %ptr : tensor<64x256x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x256xbf16, #blocked>) -> !ttg.memdesc<64x256xbf16, #shared, #smem>
    %rhs_raw = ttg.local_load %alloc : !ttg.memdesc<64x256xbf16, #shared, #smem> -> tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %rhs_f32 = arith.extf %rhs_raw : tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> to tensor<64x256xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %rhs_scaled = arith.mulf %rhs_f32, %scale : tensor<64x256xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %rhs = arith.truncf %rhs_scaled : tensor<64x256xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> to tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x256xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x256xf32, #mma>
    tt.return
  }
}

// -----

// 11. Shared buffer read by two dot_op<1> local_loads with incompatible MFMA
// rotating shared layouts (different instrShape/kWidth): skipped.
// CHECK-NOT: amd_rotating_shared
// CHECK-LABEL: tt.func public @itt_shared_buffer_incompatible_mfma_consumers_skipped
// CHECK-NOT: hcug.in_thread_transpose
// CHECK: ttg.local_load
// CHECK: ttg.local_load
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma16 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false}>
#mma32 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = false}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @itt_shared_buffer_incompatible_mfma_consumers_skipped(%ptr: tensor<64x128x!tt.ptr<bf16>, #blocked>)
      -> (tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma16, kWidth = 4}>>,
          tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma32, kWidth = 8}>>) {
    %val = tt.load %ptr : tensor<64x128x!tt.ptr<bf16>, #blocked>
    %alloc = ttg.local_alloc %val : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    %r0 = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma16, kWidth = 4}>>
    %r1 = ttg.local_load %alloc : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma32, kWidth = 8}>>
    tt.return %r0, %r1 : tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma16, kWidth = 4}>>, tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma32, kWidth = 8}>>
  }
}
