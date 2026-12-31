// RUN: triton-opt %s -split-input-file --tritonhcugpu-block-pingpong="num-stages=2" -verify-each | FileCheck %s --check-prefix=NS2
// RUN: triton-opt %s -split-input-file --tritonhcugpu-block-pingpong="num-stages=4" -verify-each | FileCheck %s --check-prefix=NS4
// RUN: sed 's/hip:gfx942"/hip:gfx936"/g' %s | triton-opt -split-input-file --tritonhcugpu-block-pingpong="num-stages=4" -verify-each | FileCheck %s --check-prefix=ASYNC936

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
// NS4: rocdl.s.setprio 1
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
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936:xnack-", "ttg.threads-per-warp" = 64 : i32} {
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
// NS2: hcug.cond_barrier
// NS2: scf.for
// NS2: hcug.cond_barrier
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
    } {tt.num_stages = 4 : i32}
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

// 6. nw=1 ns=4 ChainedDot: asymmetric sync cannot split a single wave64, so
// transformChainedDotSchedule bails out without inserting extra barriers.
// NS2-LABEL: tt.func @chained_dots_nw1_no_asym_sync
// NS4-LABEL: tt.func @chained_dots_nw1_no_asym_sync
// NS4-NOT: hcug.cond_barrier
// NS4: scf.for
// NS4-NOT: rocdl.s.barrier
// NS4-NOT: rocdl.s.setprio
// NS4-NOT: hcug.cond_barrier
// NS4: tt.return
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
// asymmetric sync is unsafe, so transformChainedDotSchedule leaves the loop untouched.
// NS2-LABEL: tt.func @chained_dots_cross_warp_reduce_no_asym_sync
// NS4-LABEL: tt.func @chained_dots_cross_warp_reduce_no_asym_sync
// NS4-NOT: hcug.cond_barrier
// NS4: scf.for
// NS4-NOT: rocdl.s.barrier
// NS4: tt.dot
// NS4: "tt.reduce"
// NS4-NOT: rocdl.s.setprio
// NS4: tt.dot
// NS4-NOT: hcug.cond_barrier
// NS4: tt.return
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

// -----

#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
!tile = tensor<64x16xf16, #src>
!buf = !ttg.memdesc<64x16xf16, #shared, #ttg.shared_memory, mutable>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x16xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Warps keep the same 16x16 tiles, but two register/lane bit exchanges need scratch.
  // NS4-LABEL: tt.func @chained_scratch_convert
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.barrier
  // NS4: ttg.convert_layout
  // NS4-NOT: rocdl.s.setprio
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @chained_scratch_convert(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %x = ttg.convert_layout %v : !tile -> tensor<64x16xf16, #dst>
      ttg.local_store %x, %s0 : tensor<64x16xf16, #dst> -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_same_slot_raw
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: ttg.local_load
  // NS4-NOT: rocdl.s.barrier
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @chained_same_slot_raw(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %x = ttg.local_load %s0 : !buf -> !b
      %d1 = tt.dot %a, %x, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_compute_to_mem_war
  // NS4-NOT: hcug.cond_barrier
  // NS4: ttg.local_load
  // NS4-NOT: rocdl.s.setprio
  // NS4: ttg.local_store
  // NS4-NOT: rocdl.s.barrier
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @chained_compute_to_mem_war(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %x = ttg.local_load %s0 : !buf -> !b
      ttg.local_store %v, %s0 : !tile -> !buf
      %d1 = tt.dot %a, %x, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // Both operations introduce local barriers during lowering.
  // NS4-LABEL: tt.func @chained_implicit_barriers
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: tt.return
  tt.func @chained_implicit_barriers(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %x = ttg.local_load %s1 {tle.explicit_async_loop_load} : !buf -> !b
      %d1 = tt.dot %a, %x, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %w = hcug.async_wait {num_inst = 0 : i32}
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_lds_pointers
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: tt.return
  tt.func @chained_lds_pointers(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile,
                                %p: !tt.ptr<f16, 3>, %ps: tensor<64x16x!tt.ptr<f16, 3>, #src>) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %x = tt.load %p : !tt.ptr<f16, 3>
      tt.store %p, %x : !tt.ptr<f16, 3>
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      tt.store %ps, %v : tensor<64x16x!tt.ptr<f16, 3>, #src>
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // The next iteration reads the previous segment's write before its first store.
  // NS4-LABEL: tt.func @chained_backedge_raw
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4-NOT: rocdl.s.barrier
  // NS4: tt.return
  tt.func @chained_backedge_raw(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %x = ttg.local_load %s1 : !buf -> !b
      %d0 = tt.dot %a, %x, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_unsafe_writes
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: tt.return
  tt.func @chained_unsafe_writes(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile, %cond: i1, %unknown: !buf) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    %s2 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      ttg.local_store %v, %s0 : !tile -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      scf.if %cond {
        ttg.local_store %v, %s2 : !tile -> !buf
      }
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %unknown : !tile -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_scalar_atomic
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.atomic_rmw
  // NS4-NOT: rocdl.s.setprio
  // NS4-NOT: rocdl.s.barrier
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @chained_scalar_atomic(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile, %p: !tt.ptr<i32>) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    %one = arith.constant 1 : i32
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %old = tt.atomic_rmw add, relaxed, gpu, %p, %one : (!tt.ptr<i32>, i32) -> i32
      ttg.local_store %v, %s0 : !tile -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @chained_one_stage
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: tt.return
  tt.func @chained_one_stage(%lo: index, %hi: index, %step: index, %a: !a, %b: !b, %c: !acc, %v: !tile) {
    %s0 = ttg.local_alloc : () -> !buf
    %s1 = ttg.local_alloc : () -> !buf
    scf.for %i = %lo to %hi step %step {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      ttg.local_store %v, %s0 : !tile -> !buf
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      ttg.local_store %v, %s1 : !tile -> !buf
    } {tt.num_stages = 1 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
!ptrs = tensor<64x64x!tt.ptr<f16>, #blocked>
!tile = tensor<64x64xf16, #blocked>
!bank = !ttg.memdesc<1x64x64xf16, #shared, #ttg.shared_memory, mutable>
!buf = !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x64xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // NS2-LABEL: tt.func @nested_dot
  // NS2-NOT: rocdl.s.setprio
  // NS2: scf.if
  // NS2: tt.dot
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.return
  tt.func @nested_dot(%pa: !ptrs, %pb: !ptrs, %ba: !bank, %bb: !bank, %c: !acc, %n: i32, %cond: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.memdesc_index %ba[%c0] : !bank -> !buf
    %b0 = ttg.memdesc_index %bb[%c0] : !bank -> !buf
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) : i32 {
      %ga = tt.load %pa : !ptrs
      %gb = tt.load %pb : !ptrs
      %la = ttg.local_load %sa : !buf -> !a
      %lb = ttg.local_load %sb : !buf -> !b
      scf.if %cond {
        %d = tt.dot %la, %lb, %c : !a * !b -> !acc
      }
      %na = ttg.memdesc_index %ba[%c0] : !bank -> !buf
      %nb = ttg.memdesc_index %bb[%c0] : !bank -> !buf
      ttg.local_store %ga, %na : !tile -> !buf
      ttg.local_store %gb, %nb : !tile -> !buf
      scf.yield %na, %nb : !buf, !buf
    }
    tt.return
  }

  // NS2-LABEL: tt.func @intervening_store
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.load
  // NS2-NEXT: tt.store
  // NS2-NEXT: {{.*}}tt.load
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.return
  tt.func @intervening_store(%pa: !ptrs, %pb: !ptrs, %ba: !bank, %bb: !bank, %c: !acc, %n: i32, %v: !tile) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.memdesc_index %ba[%c0] : !bank -> !buf
    %b0 = ttg.memdesc_index %bb[%c0] : !bank -> !buf
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) : i32 {
      %ga = tt.load %pa : !ptrs
      tt.store %pa, %v : !ptrs
      %gb = tt.load %pb : !ptrs
      %la = ttg.local_load %sa : !buf -> !a
      %lb = ttg.local_load %sb : !buf -> !b
      %d = tt.dot %la, %lb, %c : !a * !b -> !acc
      %na = ttg.memdesc_index %ba[%c0] : !bank -> !buf
      %nb = ttg.memdesc_index %bb[%c0] : !bank -> !buf
      ttg.local_store %ga, %na : !tile -> !buf
      ttg.local_store %gb, %nb : !tile -> !buf
      scf.yield %na, %nb : !buf, !buf
    }
    tt.return
  }

  // NS2-LABEL: tt.func @cyclic_memdescs
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.dot
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.return
  tt.func @cyclic_memdescs(%pa: !ptrs, %pb: !ptrs, %ba: !bank, %bb: !bank, %c: !acc, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a0 = ttg.memdesc_index %ba[%c0] : !bank -> !buf
    %b0 = ttg.memdesc_index %bb[%c0] : !bank -> !buf
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) : i32 {
      %ga = tt.load %pa : !ptrs
      %gb = tt.load %pb : !ptrs
      %la = ttg.local_load %sa : !buf -> !a
      %lb = ttg.local_load %sb : !buf -> !b
      %d = tt.dot %la, %lb, %c : !a * !b -> !acc
      scf.yield %sa, %sb : !buf, !buf
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
!ptrs = tensor<64x16x!tt.ptr<f16>, #blocked>
!bank = !ttg.memdesc<2x64x16xf16, #shared, #smem, mutable>
!buf = !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x16xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // ASYNC936-LABEL: tt.func @async_chained_nw4
  // ASYNC936-NOT: hcug.cond_barrier
  // ASYNC936-NOT: rocdl.s.setprio
  // ASYNC936-COUNT-2: ttg.async_wait %{{[^, ]+}} {num = 0 : i32}
  // ASYNC936-NOT: rocdl.s.setprio
  // ASYNC936-NOT: hcug.cond_barrier
  // ASYNC936: tt.return
  // NS4-LABEL: tt.func @async_chained_nw4
  // NS4: hcug.cond_barrier
  // NS4: scf.for {{.*}} iter_args(%[[TK:[^ ]+]] = %{{[^,]+}}, %[[TV:[^ ]+]] =
  // NS4: ttg.async_wait %[[TV]], %[[TK]] {num = 0 : i32}
  // NS4: ttg.async_wait %[[TK]], %[[TV]] {num = 0 : i32}
  // NS4: hcug.cond_barrier
  tt.func @async_chained_nw4(%p: !ptrs, %n: i32, %token: !ttg.async.token, %a: !a, %b: !b, %init: !acc) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = ttg.local_alloc : () -> !bank
    %v = ttg.local_alloc : () -> !bank
    %k0 = ttg.memdesc_index %k[%c0] : !bank -> !buf
    %v0 = ttg.memdesc_index %v[%c0] : !bank -> !buf
    %r:7 = scf.for %i = %c0 to %n step %c1 iter_args(%tk = %token, %tv = %token, %sk = %k0, %sv = %v0, %slot = %c0, %c = %init, %prev = %b)
        -> (!ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b) : i32 {
      %d0 = tt.dot %a, %prev, %c : !a * !b -> !acc
      %wv = ttg.async_wait %tv {num = 0 : i32}
      %lv = ttg.local_load %sv token %wv : !buf -> !b
      %inc = arith.addi %slot, %c1 : i32
      %lt = arith.cmpi slt, %inc, %c2 : i32
      %next_slot = arith.select %lt, %inc, %c0 : i32
      %kn = ttg.memdesc_index %k[%next_slot] : !bank -> !buf
      %ck = ttg.async_copy_global_to_local %p, %kn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %lv, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait %tk {num = 0 : i32}
      %lk = ttg.local_load %sk token %wk : !buf -> !b
      %vn = ttg.memdesc_index %v[%next_slot] : !bank -> !buf
      %cv = ttg.async_copy_global_to_local %p, %vn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv, %kn, %vn, %next_slot, %d1, %lk : !ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b
    }
    tt.return %r#5 : !acc
  }

  // Constant-slot memdesc_index %k[%c1] aliases on iteration 2 when %sk yields %kn.
  // NS4-LABEL: tt.func @async_chained_const_slot_aliasing_skipped
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: scf.for
  // NS4: tt.return
  tt.func @async_chained_const_slot_aliasing_skipped(%p: !ptrs, %n: i32, %token: !ttg.async.token, %a: !a, %b: !b, %init: !acc) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %k = ttg.local_alloc : () -> !bank
    %v = ttg.local_alloc : () -> !bank
    %k0 = ttg.memdesc_index %k[%c0] : !bank -> !buf
    %v0 = ttg.memdesc_index %v[%c0] : !bank -> !buf
    %r:6 = scf.for %i = %c0 to %n step %c1 iter_args(%tk = %token, %tv = %token, %sk = %k0, %sv = %v0, %c = %init, %prev = %b)
        -> (!ttg.async.token, !ttg.async.token, !buf, !buf, !acc, !b) : i32 {
      %d0 = tt.dot %a, %prev, %c : !a * !b -> !acc
      %wv = ttg.async_wait %tv {num = 0 : i32}
      %lv = ttg.local_load %sv token %wv : !buf -> !b
      %kn = ttg.memdesc_index %k[%c1] : !bank -> !buf
      %ck = ttg.async_copy_global_to_local %p, %kn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %lv, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait %tk {num = 0 : i32}
      %lk = ttg.local_load %sk token %wk : !buf -> !b
      %vn = ttg.memdesc_index %v[%c1] : !bank -> !buf
      %cv = ttg.async_copy_global_to_local %p, %vn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv, %kn, %vn, %d1, %lk : !ttg.async.token, !ttg.async.token, !buf, !buf, !acc, !b
    }
    tt.return %r#4 : !acc
  }

  // Rotating ring slots without matching commit->wait token provenance must be skipped.
  // NS4-LABEL: tt.func @async_chained_unmatched_token_skipped
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: scf.for
  // NS4: tt.return
  tt.func @async_chained_unmatched_token_skipped(%p: !ptrs, %n: i32, %token: !ttg.async.token, %a: !a, %b: !b, %init: !acc) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = ttg.local_alloc : () -> !bank
    %v = ttg.local_alloc : () -> !bank
    %k0 = ttg.memdesc_index %k[%c0] : !bank -> !buf
    %v0 = ttg.memdesc_index %v[%c0] : !bank -> !buf
    %r:7 = scf.for %i = %c0 to %n step %c1 iter_args(%tk = %token, %tv = %token, %sk = %k0, %sv = %v0, %slot = %c0, %c = %init, %prev = %b)
        -> (!ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b) : i32 {
      %d0 = tt.dot %a, %prev, %c : !a * !b -> !acc
      %wv = ttg.async_wait %tk {num = 0 : i32}
      %lv = ttg.local_load %sv token %wv : !buf -> !b
      %inc = arith.addi %slot, %c1 : i32
      %lt = arith.cmpi slt, %inc, %c2 : i32
      %next_slot = arith.select %lt, %inc, %c0 : i32
      %kn = ttg.memdesc_index %k[%next_slot] : !bank -> !buf
      %ck = ttg.async_copy_global_to_local %p, %kn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %lv, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait %tv {num = 0 : i32}
      %lk = ttg.local_load %sk token %wk : !buf -> !b
      %vn = ttg.memdesc_index %v[%next_slot] : !bank -> !buf
      %cv = ttg.async_copy_global_to_local %p, %vn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv, %kn, %vn, %next_slot, %d1, %lk : !ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b
    }
    tt.return %r#5 : !acc
  }

  // NS4-LABEL: tt.func @async_chained_wait_all
  // NS4: hcug.cond_barrier
  // NS4-COUNT-2: ttg.async_wait {num = 0 : i32}
  // NS4: hcug.cond_barrier
  tt.func @async_chained_wait_all(%p: !ptrs, %n: index, %token: !ttg.async.token, %a: !a, %b: !b, %c: !acc) {
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    %k = ttg.local_alloc : () -> !buf
    %v = ttg.local_alloc : () -> !buf
    %r:2 = scf.for %i = %lo to %n step %step iter_args(%tk = %token, %tv = %token) -> (!ttg.async.token, !ttg.async.token) {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %wv = ttg.async_wait {num = 0 : i32}
      %ck = ttg.async_copy_global_to_local %p, %k : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait {num = 0 : i32}
      %cv = ttg.async_copy_global_to_local %p, %v : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv : !ttg.async.token, !ttg.async.token
    }
    tt.return
  }

  // A failure in the second cluster must leave the first wait and loop unchanged.
  // NS4-LABEL: tt.func @async_chained_preflight
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: ttg.async_wait %{{[^, ]+}} {num = 0 : i32}
  // NS4-NOT: rocdl.s.setprio
  // NS4: ttg.async_wait {num = 1 : i32}
  // NS4-NOT: hcug.cond_barrier
  // NS4: scf.for
  // NS4-NOT: rocdl.s.setprio
  // NS4-COUNT-2: ttg.async_wait %{{[^, ]+}} {num = 0 : i32}
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @async_chained_preflight(%p: !ptrs, %n: index, %token: !ttg.async.token, %a: !a, %b: !b, %c: !acc) {
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    %k = ttg.local_alloc : () -> !buf
    %v = ttg.local_alloc : () -> !buf
    %r:2 = scf.for %i = %lo to %n step %step iter_args(%tk = %token, %tv = %token) -> (!ttg.async.token, !ttg.async.token) {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %wv = ttg.async_wait %tv {num = 0 : i32}
      %ck = ttg.async_copy_global_to_local %p, %k : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait {num = 1 : i32}
      %cv = ttg.async_copy_global_to_local %p, %v : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv : !ttg.async.token, !ttg.async.token
    }
    %s = scf.for %i = %lo to %n step %step iter_args(%tk = %token) -> (!ttg.async.token) {
      %d0 = tt.dot %a, %b, %c : !a * !b -> !acc
      %wv = ttg.async_wait %token {num = 0 : i32}
      %ck = ttg.async_copy_global_to_local %p, %k : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %b, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait %tk {num = 0 : i32}
      %cv = ttg.async_copy_global_to_local %p, %v : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk : !ttg.async.token
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [8, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
!ptrs = tensor<64x16x!tt.ptr<f16>, #blocked>
!bank = !ttg.memdesc<2x64x16xf16, #shared, #smem, mutable>
!buf = !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
!a = tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<128x16xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // ASYNC936-LABEL: tt.func @async_chained_nw8
  // ASYNC936-NOT: hcug.cond_barrier
  // ASYNC936-NOT: rocdl.s.setprio
  // ASYNC936-COUNT-2: ttg.async_wait %{{[^, ]+}} {num = 0 : i32}
  // ASYNC936-NOT: rocdl.s.setprio
  // ASYNC936-NOT: hcug.cond_barrier
  // ASYNC936: tt.return
  // NS4-LABEL: tt.func @async_chained_nw8
  // NS4: hcug.cond_barrier
  // NS4: scf.for {{.*}} iter_args(%[[TK:[^ ]+]] = %{{[^,]+}}, %[[TV:[^ ]+]] =
  // NS4: ttg.async_wait %[[TV]], %[[TK]] {num = 0 : i32}
  // NS4: ttg.async_wait %[[TK]], %[[TV]] {num = 0 : i32}
  // NS4: hcug.cond_barrier
  tt.func @async_chained_nw8(%p: !ptrs, %n: i32, %token: !ttg.async.token, %a: !a, %b: !b, %init: !acc) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = ttg.local_alloc : () -> !bank
    %v = ttg.local_alloc : () -> !bank
    %k0 = ttg.memdesc_index %k[%c0] : !bank -> !buf
    %v0 = ttg.memdesc_index %v[%c0] : !bank -> !buf
    %r:7 = scf.for %i = %c0 to %n step %c1 iter_args(%tk = %token, %tv = %token, %sk = %k0, %sv = %v0, %slot = %c0, %c = %init, %prev = %b)
        -> (!ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b) : i32 {
      %d0 = tt.dot %a, %prev, %c : !a * !b -> !acc
      %wv = ttg.async_wait %tv {num = 0 : i32}
      %lv = ttg.local_load %sv token %wv : !buf -> !b
      %inc = arith.addi %slot, %c1 : i32
      %lt = arith.cmpi slt, %inc, %c2 : i32
      %next_slot = arith.select %lt, %inc, %c0 : i32
      %kn = ttg.memdesc_index %k[%next_slot] : !bank -> !buf
      %ck = ttg.async_copy_global_to_local %p, %kn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gk = ttg.async_commit_group tokens %ck
      %d1 = tt.dot %a, %lv, %d0 : !a * !b -> !acc
      %wk = ttg.async_wait %tk {num = 0 : i32}
      %lk = ttg.local_load %sk token %wk : !buf -> !b
      %vn = ttg.memdesc_index %v[%next_slot] : !bank -> !buf
      %cv = ttg.async_copy_global_to_local %p, %vn : !ptrs -> <64x16xf16, #shared, #smem, mutable>
      %gv = ttg.async_commit_group tokens %cv
      scf.yield %gk, %gv, %kn, %vn, %next_slot, %d1, %lk : !ttg.async.token, !ttg.async.token, !buf, !buf, i32, !acc, !b
    }
    tt.return %r#5 : !acc
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
!ptrs = tensor<128x128x!tt.ptr<f16>, #blocked>
!ring = !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>
!buf = !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
!a = tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<128x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<128x128xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // ASYNC936-LABEL: tt.func @async_single
  // ASYNC936-NOT: hcug.cond_barrier
  // ASYNC936-NOT: rocdl.sched.barrier
  // ASYNC936: tt.return
  // NS4-LABEL: tt.func @async_single(
  // NS4: hcug.cond_barrier
  // NS4: scf.for
  // NS4-COUNT-2: ttg.local_load
  // NS4: ttg.async_copy_global_to_local
  // NS4: ttg.async_commit_group
  // NS4: %[[MERGED:[^ ]+]] = ttg.async_wait %{{[^, ]+}}, %{{[^, ]+}} {num = 0 : i32}
  // NS4: ttg.async_copy_global_to_local
  // NS4: ttg.async_commit_group
  // NS4: tt.dot
  // NS4-NOT: ttg.async_wait
  // NS4: rocdl.s.barrier
  // NS4: scf.yield {{.*}}%[[MERGED]], {{.*}}%[[MERGED]],
  // NS4: hcug.cond_barrier
  tt.func @async_single(%p: !ptrs, %init: !acc, %n: i32, %tok: !ttg.async.token) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %ra = ttg.local_alloc : () -> !ring
    %rb = ttg.local_alloc : () -> !ring
    %a0 = ttg.memdesc_index %ra[%c0] : !ring -> !buf
    %a1 = ttg.memdesc_index %ra[%c1] : !ring -> !buf
    %b0 = ttg.memdesc_index %rb[%c0] : !ring -> !buf
    %b1 = ttg.memdesc_index %rb[%c1] : !ring -> !buf
    %r:10 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init, %idx = %c1, %sa = %a0, %na = %a1, %ta = %tok,
        %sb = %b0, %nb = %b1, %tb = %tok, %pa = %tok, %pb = %tok)
        -> (!acc, i32, !buf, !buf, !ttg.async.token, !buf, !buf, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %inc = arith.addi %idx, %c1 : i32
      %inRange = arith.cmpi slt, %inc, %c3 : i32
      %next = arith.select %inRange, %inc, %c0 : i32
      %dstA = ttg.memdesc_index %ra[%next] : !ring -> !buf
      %ca = ttg.async_copy_global_to_local %p, %dstA : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %a = ttg.local_load %sa token %ta : !buf -> !a
      %dstB = ttg.memdesc_index %rb[%next] : !ring -> !buf
      %cb = ttg.async_copy_global_to_local %p, %dstB : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %b = ttg.local_load %sb token %tb : !buf -> !b
      %d = tt.dot %a, %b, %acc : !a * !b -> !acc
      %wa = ttg.async_wait %pa {num = 0 : i32}
      %wb = ttg.async_wait %pb {num = 0 : i32}
      scf.yield %d, %next, %na, %dstA, %wa, %nb, %dstB, %wb, %ga, %gb :
          !acc, i32, !buf, !buf, !ttg.async.token, !buf, !buf, !ttg.async.token, !ttg.async.token, !ttg.async.token
    } {tt.num_stages = 3 : i32}
    tt.return %r#0 : !acc
  }

  // NS4-LABEL: tt.func @async_single_mixed_waits
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.sched.barrier
  // NS4: ttg.async_wait %{{[^, ]+}} {num = 0 : i32}
  // NS4: ttg.async_wait {num = 0 : i32}
  // NS4-NOT: hcug.cond_barrier
  // NS4: tt.return
  tt.func @async_single_mixed_waits(%p: !ptrs, %a0: !buf, %b0: !buf, %init: !acc, %lo: index, %hi: index, %step: index, %tok: !ttg.async.token) {
    %dstA = ttg.local_alloc : () -> !buf
    %dstB = ttg.local_alloc : () -> !buf
    %r:3 = scf.for %i = %lo to %hi step %step iter_args(%sa = %a0, %sb = %b0, %t = %tok) -> (!buf, !buf, !ttg.async.token) {
      %a = ttg.local_load %sa : !buf -> !a
      %b = ttg.local_load %sb : !buf -> !b
      %ca = ttg.async_copy_global_to_local %p, %dstA : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %w = ttg.async_wait %t {num = 0 : i32}
      %all = ttg.async_wait {num = 0 : i32}
      %cb = ttg.async_copy_global_to_local %p, %dstB : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %d = tt.dot %a, %b, %init : !a * !b -> !acc
      scf.yield %sa, %sb, %gb : !buf, !buf, !ttg.async.token
    }
    tt.return
  }

  // Neither an aliased destination nor an unscheduled third group is safe.
  // NS4-LABEL: tt.func @async_single_unsafe
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.sched.barrier
  // NS4: tt.return
  tt.func @async_single_unsafe(%p: !ptrs, %a0: !buf, %b0: !buf, %init: !acc, %lo: index, %hi: index, %step: index, %tok: !ttg.async.token) {
    %dstA = ttg.local_alloc : () -> !buf
    %dstB = ttg.local_alloc : () -> !buf
    %dstC = ttg.local_alloc : () -> !buf
    %r:2 = scf.for %i = %lo to %hi step %step iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) {
      %a = ttg.local_load %sa : !buf -> !a
      %b = ttg.local_load %sb : !buf -> !b
      %ca = ttg.async_copy_global_to_local %p, %sa : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %w = ttg.async_wait %tok {num = 0 : i32}
      %cb = ttg.async_copy_global_to_local %p, %dstB : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %d = tt.dot %a, %b, %init : !a * !b -> !acc
      scf.yield %sa, %sb : !buf, !buf
    }
    %s:2 = scf.for %i = %lo to %hi step %step iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) {
      %a = ttg.local_load %sa : !buf -> !a
      %b = ttg.local_load %sb : !buf -> !b
      %ca = ttg.async_copy_global_to_local %p, %dstA : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %w = ttg.async_wait %tok {num = 0 : i32}
      %cb = ttg.async_copy_global_to_local %p, %dstB : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %d = tt.dot %a, %b, %init : !a * !b -> !acc
      %cc = ttg.async_copy_global_to_local %p, %dstC : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gc = ttg.async_commit_group tokens %cc
      scf.yield %sa, %sb : !buf, !buf
    }
    tt.return
  }

  // NS4-LABEL: tt.func @async_single_incomplete
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.sched.barrier
  // NS4: tt.return
  tt.func @async_single_incomplete(%p: !ptrs, %a0: !buf, %b0: !buf, %init: !acc, %lo: index, %hi: index, %step: index) {
    %r:2 = scf.for %i = %lo to %hi step %step iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) {
      %ca = ttg.async_copy_global_to_local %p, %sa : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %cb = ttg.async_copy_global_to_local %p, %sb : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %a = ttg.local_load %sa : !buf -> !a
      %b = ttg.local_load %sb : !buf -> !b
      %d = tt.dot %a, %b, %init : !a * !b -> !acc
      scf.yield %sa, %sb : !buf, !buf
    }
    %s:2 = scf.for %i = %lo to %hi step %step iter_args(%sa = %a0, %sb = %b0) -> (!buf, !buf) {
      %ca = ttg.async_copy_global_to_local %p, %sa : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %cb = ttg.async_copy_global_to_local %p, %sb : !ptrs -> <128x128xf16, #shared, #smem, mutable>
      %w = ttg.async_wait %ca, %cb {num = 0 : i32}
      %a = ttg.local_load %sa token %w : !buf -> !a
      %b = ttg.local_load %sb token %w : !buf -> !b
      %d = tt.dot %a, %b, %init : !a * !b -> !acc
      scf.yield %sa, %sb : !buf, !buf
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 4], instrShape = [16, 16, 32], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
!pa = tensor<256x128x!tt.ptr<i8>, #blocked>
!pb = tensor<128x256x!tt.ptr<i8>, #blocked>
!ma = !ttg.memdesc<256x128xi8, #shared, #smem, mutable>
!mb = !ttg.memdesc<128x256xi8, #shared, #smem, mutable>
!ra = !ttg.memdesc<2x256x128xi8, #shared, #smem, mutable>
!rb = !ttg.memdesc<2x128x256xi8, #shared, #smem, mutable>
!a = tensor<256x128xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
!b = tensor<128x256xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
!acc = tensor<256x256xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Only the first loop has a single wait at the cluster boundary.
  // NS2-LABEL: tt.func @async_scaled_waits
  // NS2: hcug.cond_barrier
  // NS2: ttg.async_wait
  // NS2-COUNT-2: ttg.async_copy_global_to_local
  // NS2: rocdl.s.barrier
  // NS2-COUNT-2: ttg.local_load
  // NS2: tt.dot_scaled {{.*}}pingpong_2step
  // NS2: hcug.cond_barrier
  // NS2-NOT: hcug.cond_barrier
  // NS2-NOT: pingpong_2step
  // NS2: tt.return
  tt.func @async_scaled_waits(%pa: !pa, %pb: !pb, %a0: !ma, %b0: !mb, %init: !acc, %tok: !ttg.async.token, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ra = ttg.local_alloc : () -> !ra
    %rb = ttg.local_alloc : () -> !rb
    %r:5 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0, %ta = %tok, %tb = %tok, %idx = %c0)
        -> (!ma, !mb, !ttg.async.token, !ttg.async.token, i32) : i32 {
      %w = ttg.async_wait %ta, %tb {num = 0 : i32}
      %next = arith.xori %idx, %c1 : i32
      %da = ttg.memdesc_index %ra[%next] : !ra -> !ma
      %ca = ttg.async_copy_global_to_local %pa, %da : !pa -> <256x128xi8, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %a = ttg.local_load %sa token %w : !ma -> !a
      %db = ttg.memdesc_index %rb[%next] : !rb -> !mb
      %cb = ttg.async_copy_global_to_local %pb, %db : !pb -> <128x256xi8, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %b = ttg.local_load %sb token %w : !mb -> !b
      %d = tt.dot_scaled %a, %b, %init lhs = e2m1 rhs = e2m1 {fastMath = false} : !a * !b -> !acc
      scf.yield %da, %db, %ga, %gb, %next : !ma, !mb, !ttg.async.token, !ttg.async.token, i32
    }
    %s:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0) -> (!ma, !mb) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %ca = ttg.async_copy_global_to_local %pa, %a0 : !pa -> <256x128xi8, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %cb = ttg.async_copy_global_to_local %pb, %b0 : !pb -> <128x256xi8, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %a = ttg.local_load %sa token %w : !ma -> !a
      %b = ttg.local_load %sb token %w : !mb -> !b
      %d = tt.dot_scaled %a, %b, %init lhs = e2m1 rhs = e2m1 {fastMath = false} : !a * !b -> !acc
      %extra = ttg.async_wait %ga, %gb {num = 0 : i32}
      scf.yield %sa, %sb : !ma, !mb
    }
    // Hoisting a copy before a read on the same ring would create a WAR hazard.
    %t:3 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %a0, %sb = %b0, %idx = %c0) -> (!ma, !mb, i32) : i32 {
      %w = ttg.async_wait %tok {num = 0 : i32}
      %a = ttg.local_load %sa token %w : !ma -> !a
      %da = ttg.memdesc_index %ra[%idx] : !ra -> !ma
      %ca = ttg.async_copy_global_to_local %pa, %da : !pa -> <256x128xi8, #shared, #smem, mutable>
      %ga = ttg.async_commit_group tokens %ca
      %db = ttg.memdesc_index %rb[%idx] : !rb -> !mb
      %cb = ttg.async_copy_global_to_local %pb, %db : !pb -> <128x256xi8, #shared, #smem, mutable>
      %gb = ttg.async_commit_group tokens %cb
      %b = ttg.local_load %sb token %w : !mb -> !b
      %d = tt.dot_scaled %a, %b, %init lhs = e2m1 rhs = e2m1 {fastMath = false} : !a * !b -> !acc
      scf.yield %da, %db, %idx : !ma, !mb, i32
    }
    tt.return
  }
}

// -----

// Cross-segment async RAW on the same single-buffered LDS allocation with
// count-only async_wait {num = 0} must not enable asymmetric sync on gfx942.
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
!ptrs = tensor<64x16x!tt.ptr<f16>, #blocked>
!buf = !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x16xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // NS4-LABEL: tt.func @async_chained_same_slot_cross_segment_raw_skipped
  // NS4-NOT: hcug.cond_barrier
  // NS4-NOT: rocdl.s.setprio
  // NS4: scf.for
  // NS4-NOT: rocdl.s.barrier
  // NS4: tt.return
  tt.func @async_chained_same_slot_cross_segment_raw_skipped(%p: !ptrs, %n: i32, %a: !a, %b: !b, %init: !acc) -> !acc {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !buf
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%c = %init, %prev = %b) -> (!acc, !b) : i32 {
      %d0 = tt.dot %a, %prev, %c : !a * !b -> !acc
      %w0 = ttg.async_wait {num = 0 : i32}
      %cp = ttg.async_copy_global_to_local %p, %buf : !ptrs -> !buf
      %g = ttg.async_commit_group tokens %cp
      %d1 = tt.dot %a, %prev, %d0 : !a * !b -> !acc
      %w1 = ttg.async_wait {num = 0 : i32}
      %x = ttg.local_load %buf token %w1 : !buf -> !b
      scf.yield %d1, %x : !acc, !b
    }
    tt.return %r#0 : !acc
  }
}

// -----

// 4-slice dot on gfx942 where dot.getC() depends on gLoadOps[1] must bail out
// cleanly instead of emitting dotSlice[0] before gLoadOps[1].
#blockedA = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blockedB = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma4 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 4], isTransposed = true}>
#sharedA = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#sharedB = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // NS2-LABEL: tt.func public @pingpong_four_slice_acc_depends_on_gload1_skipped
  // NS2-NOT: hcug.cond_barrier
  // NS2-NOT: ttg.memdesc_subslice
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.dot
  tt.func public @pingpong_four_slice_acc_depends_on_gload1_skipped(
      %arg0: tensor<128x128x!tt.ptr<f32>, #blockedA>,
      %arg1: tensor<128x128x!tt.ptr<f32>, #mma4>,
      %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma4>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a_ring = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf32, #sharedA, #smem, mutable>
    %b_ring = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf32, #sharedB, #smem, mutable>
    %a0 = ttg.memdesc_index %a_ring[%c0] : !ttg.memdesc<1x128x128xf32, #sharedA, #smem, mutable> -> !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable>
    %b0 = ttg.memdesc_index %b_ring[%c0] : !ttg.memdesc<1x128x128xf32, #sharedB, #smem, mutable> -> !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable>
    %r:4 = scf.for %iv = %c0 to %arg2 step %c1 iter_args(%acc = %cst, %idx = %c0, %sa = %a0, %sb = %b0)
        -> (tensor<128x128xf32, #mma4>, i32, !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable>, !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<128x128x!tt.ptr<f32>, #blockedA>
      %gb = tt.load %arg1 : tensor<128x128x!tt.ptr<f32>, #mma4>
      %la = ttg.local_load %sa : !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable> -> tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable> -> tensor<128x128xf32, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 1}>>
      %dot = tt.dot %la, %lb, %gb : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 1}>> * tensor<128x128xf32, #ttg.dot_op<{opIdx = 1, parent = #mma4, kWidth = 1}>> -> tensor<128x128xf32, #mma4>
      %nsa = ttg.memdesc_index %a_ring[%idx] : !ttg.memdesc<1x128x128xf32, #sharedA, #smem, mutable> -> !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<128x128xf32, #blockedA> -> !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable>
      %nsb = ttg.memdesc_index %b_ring[%idx] : !ttg.memdesc<1x128x128xf32, #sharedB, #smem, mutable> -> !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<128x128xf32, #mma4> -> !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<128x128xf32, #mma4>, i32, !ttg.memdesc<128x128xf32, #sharedA, #smem, mutable>, !ttg.memdesc<128x128xf32, #sharedB, #smem, mutable>
    }
    tt.return
  }
}

// -----

// 2-slice dot on gfx942 whose A shared layout cannot be split along K without
// violating MemDescSubsliceOp swizzle rules must bail out cleanly.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 16], isTransposed = true}>
#shared_nosplit = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 16, order = [0, 1]}>
#shared1 = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // NS2-LABEL: tt.func public @pingpong_unsplittable_swizzle_skipped
  // NS2-NOT: hcug.cond_barrier
  // NS2-NOT: ttg.memdesc_subslice
  // NS2-NOT: rocdl.s.setprio
  // NS2: tt.dot
  tt.func public @pingpong_unsplittable_swizzle_skipped(%arg0: tensor<256x64x!tt.ptr<f16>, #blocked1>, %arg1: tensor<64x128x!tt.ptr<f16>, #blocked>, %arg2: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf32, #mma>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %21 = ttg.local_alloc : () -> !ttg.memdesc<1x256x64xf16, #shared_nosplit, #smem, mutable>
    %22 = ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<1x256x64xf16, #shared_nosplit, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    %25:4 = scf.for %iv = %c0_i32 to %arg2 step %c1_i32 iter_args(%acc = %cst, %idx = %c0_i32, %sa = %23, %sb = %24) -> (tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>) : i32 {
      %ga = tt.load %arg0 : tensor<256x64x!tt.ptr<f16>, #blocked1>
      %gb = tt.load %arg1 : tensor<64x128x!tt.ptr<f16>, #blocked>
      %la = ttg.local_load %sa : !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable> -> tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %lb = ttg.local_load %sb : !ttg.memdesc<64x128xf16, #shared1, #smem, mutable> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %dot = tt.dot %la, %lb, %acc : tensor<256x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<256x128xf32, #mma>
      %nsa = ttg.memdesc_index %21[%idx] : !ttg.memdesc<1x256x64xf16, #shared_nosplit, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable>
      ttg.local_store %ga, %nsa : tensor<256x64xf16, #blocked1> -> !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable>
      %nsb = ttg.memdesc_index %22[%idx] : !ttg.memdesc<1x64x128xf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      ttg.local_store %gb, %nsb : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
      scf.yield %dot, %idx, %nsa, %nsb : tensor<256x128xf32, #mma>, i32, !ttg.memdesc<256x64xf16, #shared_nosplit, #smem, mutable>, !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
    }
    tt.return
  }
}
