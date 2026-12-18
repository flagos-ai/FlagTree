// RUN: triton-opt %s -split-input-file --tritonhcugpu-block-pingpong="num-stages=2" | FileCheck %s --check-prefix=NS2
// RUN: triton-opt %s -split-input-file --tritonhcugpu-block-pingpong="num-stages=4" | FileCheck %s --check-prefix=NS4

// 1. gfx936 nw=4 small tile (128x128x64 f16): transformOnePPClusters fires.
// NS2-LABEL: tt.func public @pingpong_small_gfx936
// NS2: ttg.local_load
// NS2: rocdl.s.setprio 1
// NS2: tt.load
// NS2: rocdl.sched.barrier 0
// NS2: ttg.local_load
// NS2: rocdl.s.setprio 0
// NS2: tt.load
// NS2: rocdl.sched.barrier 1
// NS2: rocdl.s.setprio 1
// NS2: tt.dot
// NS2: rocdl.s.setprio 0
// NS4-LABEL: tt.func public @pingpong_small_gfx936
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @pingpong_small_gfx936(%arg0: tensor<128x64x!tt.ptr<f16>, #blocked1>, %arg1: tensor<64x128x!tt.ptr<f16>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %21 = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %22 = ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    %25:4 = scf.for %iv = %c0_i32 to %arg2 step %c1_i32 iter_args(%acc = %cst, %idx = %c0_i32, %sa = %23, %sb = %24) -> (tensor<128x128xf32, #mma>, i32, !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<128x64x!tt.ptr<f16>, #blocked1>
      %gb = tt.load %arg1 : tensor<64x128x!tt.ptr<f16>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<64x128xf16, #shared1, #smem, mutable> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %dot = tt.dot %la, %lb, %acc : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<128x128xf32, #mma>
      %nsa = ttg.memdesc_index %21[%idx] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<128x64xf16, #blocked1> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %nsb = ttg.memdesc_index %22[%idx] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<128x128xf32, #mma>, i32, !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    }
    tt.return
  }
}

// -----

// 2. gfx936 nw=8 medium tile (256x128x64 f16): transformTwoPPClusters is skipped.
// NS2-LABEL: tt.func public @pingpong_medium_gfx936_skipped
// NS2-NOT: hcug.cond_barrier
// NS2-NOT: rocdl.s.setprio
// NS4-LABEL: tt.func public @pingpong_medium_gfx936_skipped
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @pingpong_medium_gfx936_skipped(%arg0: tensor<256x64x!tt.ptr<f16>, #blocked1>, %arg1: tensor<64x128x!tt.ptr<f16>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %21 = ttg.local_alloc : () -> !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable>
    %22 = ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    %25:4 = scf.for %iv = %c0_i32 to %arg2 step %c1_i32 iter_args(%acc = %cst, %idx = %c0_i32, %sa = %23, %sb = %24) -> (tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<256x64x!tt.ptr<f16>, #blocked1>
      %gb = tt.load %arg1 : tensor<64x128x!tt.ptr<f16>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<256x64xf16, #shared, #smem, mutable> -> tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<64x128xf16, #shared1, #smem, mutable> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %dot = tt.dot %la, %lb, %acc : tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x128xf32, #mma>
      %nsa = ttg.memdesc_index %21[%idx] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<256x64xf16, #blocked1> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      %nsb = ttg.memdesc_index %22[%idx] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    }
    tt.return
  }
}

// -----

// 2b. gfx936 nw=8 large tile (256x256x64 f16): transformFourPPClusters is skipped.
// NS2-LABEL: tt.func public @pingpong_large_gfx936_skipped
// NS2-NOT: hcug.cond_barrier
// NS2-NOT: rocdl.s.setprio
// NS4-LABEL: tt.func public @pingpong_large_gfx936_skipped
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @pingpong_large_gfx936_skipped(%arg0: tensor<256x64x!tt.ptr<f16>, #blocked1>, %arg1: tensor<64x256x!tt.ptr<f16>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %21 = ttg.local_alloc : () -> !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable>
    %22 = ttg.local_alloc : () -> !ttg.memdesc<1x64x256xf16, #shared1, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<1x64x256xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>
    %25:4 = scf.for %iv = %c0_i32 to %arg2 step %c1_i32 iter_args(%acc = %cst, %idx = %c0_i32, %sa = %23, %sb = %24) -> (tensor<256x256xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<256x64x!tt.ptr<f16>, #blocked1>
      %gb = tt.load %arg1 : tensor<64x256x!tt.ptr<f16>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<256x64xf16, #shared, #smem, mutable> -> tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<64x256xf16, #shared1, #smem, mutable> -> tensor<64x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %dot = tt.dot %la, %lb, %acc : tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x256xf32, #mma>
      %nsa = ttg.memdesc_index %21[%idx] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<256x64xf16, #blocked1> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      %nsb = ttg.memdesc_index %22[%idx] : !ttg.memdesc<1x64x256xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<64x256xf16, #blocked> -> !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<256x256xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>
    }
    tt.return
  }
}

// -----

// 3. gfx942 nw=8 medium tile (256x128x64 f16): transformTwoPPClusters stays enabled.
// NS2-LABEL: tt.func public @pingpong_medium_gfx942_enabled
// NS2: %[[IDX:.+]] = rocdl.workitem.id.x
// NS2: %[[C256:.+]] = arith.constant 256 : i32
// NS2: %[[DIV:.+]] = arith.divsi %[[IDX]], %[[C256]]
// NS2: hcug.cond_barrier
// NS2: rocdl.s.setprio 1
// NS2: hcug.cond_barrier
// NS4-LABEL: tt.func public @pingpong_medium_gfx942_enabled
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @pingpong_medium_gfx942_enabled(%arg0: tensor<256x64x!tt.ptr<f16>, #blocked1>, %arg1: tensor<64x128x!tt.ptr<f16>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %21 = ttg.local_alloc : () -> !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable>
    %22 = ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    %25:4 = scf.for %iv = %c0_i32 to %arg2 step %c1_i32 iter_args(%acc = %cst, %idx = %c0_i32, %sa = %23, %sb = %24) -> (tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<256x64x!tt.ptr<f16>, #blocked1>
      %gb = tt.load %arg1 : tensor<64x128x!tt.ptr<f16>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<256x64xf16, #shared, #smem, mutable> -> tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<64x128xf16, #shared1, #smem, mutable> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %dot = tt.dot %la, %lb, %acc : tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x128xf32, #mma>
      %nsa = ttg.memdesc_index %21[%idx] : !ttg.memdesc<1x256x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<256x64xf16, #blocked1> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
      %nsb = ttg.memdesc_index %22[%idx] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    }
    tt.return
  }
}

// -----

// 4. gfx936 nw=4 ns=4 ChainedDot: addAsymmetricSyncToLoop uses halfThreads=128.
// NS2-LABEL: tt.func @chained_dots_nw4_gfx936
// NS4-LABEL: tt.func @chained_dots_nw4_gfx936
// NS4: gpu.barrier
// NS4: %[[TID:.+]] = rocdl.workitem.id.x
// NS4: %[[C128:.+]] = arith.constant 128 : i32
// NS4: %[[DIV:.+]] = arith.divsi %[[TID]], %[[C128]]
// NS4: %[[LOW:.+]] = arith.cmpi eq, %[[DIV]]
// NS4: %[[HIGH:.+]] = arith.cmpi ne, %[[DIV]]
// NS4: hcug.cond_barrier %[[HIGH]]
// NS4: scf.for
// NS4: rocdl.s.barrier
// NS4: tt.dot
// NS4: rocdl.s.setprio 1
// NS4: ttg.local_store
// NS4: rocdl.s.setprio 0
// NS4: hcug.memory_counter_wait ds(0)
// NS4: tt.dot
// NS4: rocdl.s.setprio 1
// NS4: ttg.local_store
// NS4: rocdl.s.setprio 0
// NS4: hcug.memory_counter_wait ds(0)
// NS4: scf.yield
// NS4: hcug.cond_barrier %[[LOW]]
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @chained_dots_nw4_gfx936(%ptr: tensor<64x16x!tt.ptr<f16>, #blocked>, %ub: i32, %acc0: tensor<64x16xf32, #mma>, %q: tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %k0: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %g0: tensor<64x16xf16, #blocked>) -> tensor<64x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %alloc0 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %alloc1 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %s0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %s1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %res:5 = scf.for %iv = %c0 to %ub step %c1 iter_args(%a0 = %acc0, %a1 = %acc0, %k = %k0, %gk = %g0, %gv = %g0) -> (tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>) : i32 {
      %d0 = tt.dot %q, %k, %a0 : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x16xf32, #mma>
      ttg.local_store %gk, %s0 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lv = ttg.local_load %s1 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngk = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      %d1 = tt.dot %q, %lv, %a1 : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x16xf32, #mma>
      ttg.local_store %gv, %s1 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lk = ttg.local_load %s0 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngv = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      scf.yield %d1, %d0, %lk, %ngk, %ngv : tensor<64x16xf32, #mma>, tensor<64x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>
    }
    tt.return %res#0 : tensor<64x16xf32, #mma>
  }
}

// -----

// 5. gfx936 nw=8 ns=4 ChainedDot: addAsymmetricSyncToLoop preserves halfThreads=256.
// NS2-LABEL: tt.func @chained_dots_nw8_gfx936
// NS4-LABEL: tt.func @chained_dots_nw8_gfx936
// NS4: %[[TID:.+]] = rocdl.workitem.id.x
// NS4: %[[C256:.+]] = arith.constant 256 : i32
// NS4: arith.divsi %[[TID]], %[[C256]]
// NS4: hcug.cond_barrier
// NS4: scf.for
// NS4: hcug.cond_barrier
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [8, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @chained_dots_nw8_gfx936(%ptr: tensor<64x16x!tt.ptr<f16>, #blocked>, %ub: i32, %acc0: tensor<128x16xf32, #mma>, %q: tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %k0: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %g0: tensor<64x16xf16, #blocked>) -> tensor<128x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %alloc0 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %alloc1 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %s0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %s1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %res:5 = scf.for %iv = %c0 to %ub step %c1 iter_args(%a0 = %acc0, %a1 = %acc0, %k = %k0, %gk = %g0, %gv = %g0) -> (tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>) : i32 {
      %d0 = tt.dot %q, %k, %a0 : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<128x16xf32, #mma>
      ttg.local_store %gk, %s0 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lv = ttg.local_load %s1 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngk = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      %d1 = tt.dot %q, %lv, %a1 : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<128x16xf32, #mma>
      ttg.local_store %gv, %s1 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lk = ttg.local_load %s0 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngv = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      scf.yield %d1, %d0, %lk, %ngk, %ngv : tensor<128x16xf32, #mma>, tensor<128x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>
    }
    tt.return %res#0 : tensor<128x16xf32, #mma>
  }
}

// -----

// 6. nw=1 ns=4 ChainedDot: cluster schedule runs, but asymmetric sync is skipped
// so a single wave64 is never split across cond_barrier.
// NS2-LABEL: tt.func @chained_dots_nw1_no_asym_sync
// NS4-LABEL: tt.func @chained_dots_nw1_no_asym_sync
// NS4-NOT: hcug.cond_barrier
// NS4: scf.for
// NS4: rocdl.s.barrier
// NS4: rocdl.s.setprio 1
// NS4: rocdl.s.setprio 0
// NS4-NOT: hcug.cond_barrier
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @chained_dots_nw1_no_asym_sync(%ptr: tensor<64x16x!tt.ptr<f16>, #blocked>, %ub: i32, %acc0: tensor<16x16xf32, #mma>, %q: tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %k0: tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %g0: tensor<64x16xf16, #blocked>) -> tensor<16x16xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %alloc0 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %alloc1 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %s0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %s1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
    %res:5 = scf.for %iv = %c0 to %ub step %c1 iter_args(%a0 = %acc0, %a1 = %acc0, %k = %k0, %gk = %g0, %gv = %g0) -> (tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>) : i32 {
      %d0 = tt.dot %q, %k, %a0 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<16x16xf32, #mma>
      ttg.local_store %gk, %s0 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lv = ttg.local_load %s1 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngk = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      %d1 = tt.dot %q, %lv, %a1 : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<16x16xf32, #mma>
      ttg.local_store %gv, %s1 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %lk = ttg.local_load %s0 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable> -> tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngv = tt.load %ptr : tensor<64x16x!tt.ptr<f16>, #blocked>
      scf.yield %d1, %d0, %lk, %ngk, %ngv : tensor<16x16xf32, #mma>, tensor<16x16xf32, #mma>, tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x16xf16, #blocked>, tensor<64x16xf16, #blocked>
    }
    tt.return %res#0 : tensor<16x16xf32, #mma>
  }
}

// -----

// 7. ChainedDot with cross-warp tt.reduce (warpsPerCTA=[2,2], axis=1):
// symmetric cluster schedule still runs, while asymmetric sync is skipped.
// NS2-LABEL: tt.func @chained_dots_cross_warp_reduce_no_asym_sync
// NS4-LABEL: tt.func @chained_dots_cross_warp_reduce_no_asym_sync
// NS4-NOT: hcug.cond_barrier
// NS4: scf.for
// NS4: rocdl.s.barrier
// NS4: tt.dot
// NS4: "tt.reduce"
// NS4: rocdl.s.setprio 1
// NS4: rocdl.s.setprio 0
// NS4: tt.dot
// NS4-NOT: hcug.cond_barrier
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @chained_dots_cross_warp_reduce_no_asym_sync(%ptr: tensor<64x32x!tt.ptr<f16>, #blocked>, %ub: i32, %acc0: tensor<32x32xf32, #mma>, %q: tensor<32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %k0: tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %g0: tensor<64x32xf16, #blocked>) -> tensor<32x32xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %alloc0 = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>
    %alloc1 = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>
    %s0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %s1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %res:5 = scf.for %iv = %c0 to %ub step %c1 iter_args(%a0 = %acc0, %a1 = %acc0, %k = %k0, %gk = %g0, %gv = %g0) -> (tensor<32x32xf32, #mma>, tensor<32x32xf32, #mma>, tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>) : i32 {
      %d0 = tt.dot %q, %k, %a0 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf32, #mma>
      %rmax = "tt.reduce"(%d0) <{axis = 1 : i32}> ({
      ^bb0(%lhs: f32, %rhs: f32):
        %m = arith.maximumf %lhs, %rhs : f32
        tt.reduce.return %m : f32
      }) : (tensor<32x32xf32, #mma>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %exp = tt.expand_dims %rmax {axis = 1 : i32} : tensor<32xf32, #ttg.slice<{dim = 1, parent = #mma}>> -> tensor<32x1xf32, #mma>
      %bcast = tt.broadcast %exp : tensor<32x1xf32, #mma> -> tensor<32x32xf32, #mma>
      %d0_adj = arith.addf %d0, %bcast : tensor<32x32xf32, #mma>
      ttg.local_store %gk, %s0 : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %lv = ttg.local_load %s1 : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngk = tt.load %ptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      %d1 = tt.dot %q, %lv, %a1 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf32, #mma>
      ttg.local_store %gv, %s1 : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
      %lk = ttg.local_load %s0 : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %ngv = tt.load %ptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      scf.yield %d1, %d0_adj, %lk, %ngk, %ngv : tensor<32x32xf32, #mma>, tensor<32x32xf32, #mma>, tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<64x32xf16, #blocked>, tensor<64x32xf16, #blocked>
    }
    tt.return %res#0 : tensor<32x32xf32, #mma>
  }
}

// -----

// 8. Non-MFMA dot (e.g. FMA fallback with blocked operand layouts): must not crash.
// NS2-LABEL: tt.func public @non_mfma_dot_no_crash
// NS2-NOT: rocdl.s.setprio
// NS2: tt.dot
// NS4-LABEL: tt.func public @non_mfma_dot_no_crash
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @non_mfma_dot_no_crash(%arg0: tensor<64x32x!tt.ptr<f32>, #blocked>, %arg1: tensor<32x64x!tt.ptr<f32>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf32, #shared, #smem, mutable>
    %sa0 = ttg.memdesc_index %a[%c0] : !ttg.memdesc<1x64x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
    %sb0 = ttg.memdesc_index %b[%c0] : !ttg.memdesc<1x32x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable>
    %res:3 = scf.for %iv = %c0 to %arg2 step %c1 iter_args(%acc = %cst, %sa = %sa0, %sb = %sb0) -> (tensor<64x64xf32, #blocked>, !ttg.memdesc<64x32xf32, #shared, #smem, mutable>, !ttg.memdesc<32x64xf32, #shared, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<64x32x!tt.ptr<f32>, #blocked>
      %gb = tt.load %arg1 : tensor<32x64x!tt.ptr<f32>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<64x32xf32, #shared, #smem, mutable> -> tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<32x64xf32, #shared, #smem, mutable> -> tensor<32x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %dot = tt.dot %la, %lb, %acc : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<32x64xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<64x64xf32, #blocked>
      ttg.local_store %ga, %sa : tensor<64x32xf32, #blocked> -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
      ttg.local_store %gb, %sb : tensor<32x64xf32, #blocked> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable>
      scf.yield %dot, %sa, %sb : tensor<64x64xf32, #blocked>, !ttg.memdesc<64x32xf32, #shared, #smem, mutable>, !ttg.memdesc<32x64xf32, #shared, #smem, mutable>
    }
    tt.return
  }
}
