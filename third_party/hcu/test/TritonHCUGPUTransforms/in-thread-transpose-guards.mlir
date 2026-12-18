// RUN: triton-opt %s -split-input-file --tritonhcugpu-in-thread-transpose | FileCheck %s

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
