// RUN: triton-opt %s -split-input-file -tritonhcugpu-merge-duplicate-loads="mode=all" | FileCheck %s --check-prefixes=COMMON,ALL
// RUN: triton-opt %s -split-input-file -tritonhcugpu-merge-duplicate-loads="mode=any" | FileCheck %s --check-prefixes=COMMON,ANY
// RUN: triton-opt %s -split-input-file -tritonhcugpu-merge-duplicate-loads="mode=any" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefix=PIPE

#S0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#S1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Both copies scheduled at different indirection distances (diamond dependency):
  // merge keeps earliest stage (0) and max dist (1), and pipeline does not drop it.
  // COMMON-LABEL: tt.func @diamond_both_scheduled
  // COMMON: scf.for
  // COMMON: %[[KEEP:.*]] = tt.load {{.*}} {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // COMMON-NOT: tt.load
  // COMMON: ttg.convert_layout %[[KEEP]]
  // COMMON: scf.yield
  // PIPE-LABEL: tt.func @diamond_both_scheduled
  // PIPE: scf.for
  // PIPE-NOT: hcug.pipelined_load_dist
  // PIPE-NOT: hcug.has_scheduled_loads
  tt.func @diamond_both_scheduled(%lb : i32, %ub : i32, %step : i32, %base : !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) {
    %c64 = arith.constant 64 : i32
    %z0 = arith.constant dense<0> : tensor<64xi32, #S0>
    %z1 = arith.constant dense<0> : tensor<64xi32, #S1>
    %loop:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %z0, %acc1 = %z1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %v0 = tt.load %p0 {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %n0 = arith.addi %acc0, %v0 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %v1 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %loop#0, %loop#1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
  }

  // Only the second copy is scheduled: mode=all keeps both; mode=any hoists & merges.
  // COMMON-LABEL: tt.func @one_scheduled_one_sync
  // COMMON: scf.for
  // ALL: tt.load {{.*}} : tensor<64x!tt.ptr<i32>, #{{.*}}>
  // ALL: tt.load {{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // ALL-NOT: ttg.convert_layout
  // ANY: %[[KEEP2:.*]] = tt.load {{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // ANY-NOT: tt.load
  // ANY: ttg.convert_layout %[[KEEP2]]
  // COMMON: scf.yield
  // PIPE-LABEL: tt.func @one_scheduled_one_sync
  // PIPE: scf.for
  // PIPE-NOT: hcug.pipelined_load_dist
  tt.func @one_scheduled_one_sync(%lb : i32, %ub : i32, %step : i32, %base : !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) {
    %c64 = arith.constant 64 : i32
    %z0 = arith.constant dense<0> : tensor<64xi32, #S0>
    %z1 = arith.constant dense<0> : tensor<64xi32, #S1>
    %loop:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %z0, %acc1 = %z1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %v0 = tt.load %p0 : tensor<64x!tt.ptr<i32>, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %n0 = arith.addi %acc0, %v0 : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %v1 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %loop#0, %loop#1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
  }

  // Global store between duplicates prevents merging.
  // COMMON-LABEL: tt.func @store_between
  // COMMON: scf.for
  // COMMON: tt.load
  // COMMON: tt.store
  // COMMON: tt.load
  // COMMON-NOT: ttg.convert_layout
  // COMMON: scf.yield
  tt.func @store_between(%lb : i32, %ub : i32, %step : i32, %base : !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out : tensor<64x!tt.ptr<i32>, #S0>) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) {
    %c64 = arith.constant 64 : i32
    %z0 = arith.constant dense<0> : tensor<64xi32, #S0>
    %z1 = arith.constant dense<0> : tensor<64xi32, #S1>
    %loop:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %z0, %acc1 = %z1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %v0 = tt.load %p0 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S0>
      tt.store %out, %v0 : tensor<64x!tt.ptr<i32>, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %n0 = arith.addi %acc0, %v0 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %v1 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %loop#0, %loop#1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
  }
}

// -----

#B0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#B1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Dot-operand loads must not be merged so LowerLoops preserves LDS staging.
  // COMMON-LABEL: tt.func @dot_operand_loads_not_merged
  // COMMON: scf.for
  // COMMON: tt.load {{.*}} : tensor<64x32x!tt.ptr<f16>, #blocked>
  // COMMON: tt.load {{.*}} : tensor<64x32x!tt.ptr<f16>, #blocked1>
  // COMMON: scf.yield
  // PIPE-LABEL: tt.func @dot_operand_loads_not_merged
  // PIPE: ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16
  // PIPE: ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16
  tt.func @dot_operand_loads_not_merged(
      %lb : i32, %ub : i32, %step : i32,
      %p0 : tensor<64x32x!tt.ptr<f16>, #B0> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %b_arg : tensor<32x64xf16, #dot_b>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %p1 = ttg.convert_layout %p0 : tensor<64x32x!tt.ptr<f16>, #B0> -> tensor<64x32x!tt.ptr<f16>, #B1>
    %res = scf.for %iv = %lb to %ub step %step iter_args(%acc = %c_init) -> (tensor<64x64xf32, #mma>) : i32 {
      %a0 = tt.load %p0 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<f16>, #B0>
      %d0 = ttg.convert_layout %a0 : tensor<64x32xf16, #B0> -> tensor<64x32xf16, #dot_a>
      %a1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<f16>, #B1>
      %d1 = ttg.convert_layout %a1 : tensor<64x32xf16, #B1> -> tensor<64x32xf16, #dot_a>
      %sum = arith.addf %d0, %d1 : tensor<64x32xf16, #dot_a>
      %new_acc = tt.dot %sum, %b_arg, %acc {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %new_acc : tensor<64x64xf32, #mma>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %res : tensor<64x64xf32, #mma>
  }
}

// -----

#S0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#S1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Volatile loads and hcug.bypass_lds_load loads must never be merged.
  // COMMON-LABEL: tt.func @volatile_and_bypass_lds_not_merged
  // COMMON: scf.for
  // COMMON-COUNT-4: tt.load
  // COMMON-NOT: ttg.convert_layout
  // COMMON: scf.yield
  tt.func @volatile_and_bypass_lds_not_merged(%lb : i32, %ub : i32, %step : i32, %base : !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) {
    %c64 = arith.constant 64 : i32
    %z0 = arith.constant dense<0> : tensor<64xi32, #S0>
    %z1 = arith.constant dense<0> : tensor<64xi32, #S1>
    %loop:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %z0, %acc1 = %z1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %v0 = tt.load %p0 {hcug.pipelined_load_dist = 0 : i32, isVolatile = true, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S0>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, isVolatile = true, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %w0 = tt.load %p0 {hcug.bypass_lds_load = true, hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S0>
      %w1 = tt.load %p1 {hcug.bypass_lds_load = true, hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %s0 = arith.addi %v0, %w0 : tensor<64xi32, #S0>
      %s1 = arith.addi %v1, %w1 : tensor<64xi32, #S1>
      %n0 = arith.addi %acc0, %s0 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %s1 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %loop#0, %loop#1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
  }

  // In mode=any, an unscheduled index load feeding a scheduled tt.load
  // (e.g. from pipeline_index_prefetch=False) must not be merged into a
  // scheduled duplicate, nor may an unscheduled copy feeding an earlier stage.
  // COMMON-LABEL: tt.func @unscheduled_index_and_earlier_stage_not_merged
  // COMMON: scf.for
  // COMMON-COUNT-3: tt.load
  // COMMON-NOT: ttg.convert_layout
  // COMMON: scf.yield
  // COMMON: scf.for
  // COMMON-COUNT-2: tt.load
  // COMMON-NOT: ttg.convert_layout
  // COMMON: scf.yield
  tt.func @unscheduled_index_and_earlier_stage_not_merged(
      %lb : i32, %ub : i32, %step : i32,
      %idx_base : !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %data_base : !tt.ptr<i32> {tt.divisibility = 16 : i32}) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) {
    %c64 = arith.constant 64 : i32
    %z0 = arith.constant dense<0> : tensor<64xi32, #S0>
    %z1 = arith.constant dense<0> : tensor<64xi32, #S1>
    %l0:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %z0, %acc1 = %z1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %idx_base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %idx = tt.load %p0 : tensor<64x!tt.ptr<i32>, #S0>
      %db0 = tt.splat %data_base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %dp0 = tt.addptr %db0, %idx : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %data = tt.load %dp0 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %idx_base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %dup = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %n0 = arith.addi %acc0, %data {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %dup {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    %l1:2 = scf.for %iv = %lb to %ub step %step iter_args(%acc0 = %l0#0, %acc1 = %l0#1) -> (tensor<64xi32, #S0>, tensor<64xi32, #S1>) : i32 {
      %k = arith.muli %iv, %c64 : i32
      %r0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S0>
      %k0 = tt.splat %k : i32 -> tensor<64xi32, #S0>
      %o0 = arith.addi %k0, %r0 : tensor<64xi32, #S0>
      %b0 = tt.splat %idx_base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S0>
      %p0 = tt.addptr %b0, %o0 : tensor<64x!tt.ptr<i32>, #S0>, tensor<64xi32, #S0>
      %v0 = tt.load %p0 : tensor<64x!tt.ptr<i32>, #S0>
      %early = arith.addi %v0, %r0 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64xi32, #S0>
      %r1 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #S1>
      %k1 = tt.splat %k : i32 -> tensor<64xi32, #S1>
      %o1 = arith.addi %k1, %r1 : tensor<64xi32, #S1>
      %b1 = tt.splat %idx_base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #S1>
      %p1 = tt.addptr %b1, %o1 : tensor<64x!tt.ptr<i32>, #S1>, tensor<64xi32, #S1>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<64x!tt.ptr<i32>, #S1>
      %n0 = arith.addi %acc0, %early {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S0>
      %n1 = arith.addi %acc1, %v1 {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<64xi32, #S1>
      scf.yield %n0, %n1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %l1#0, %l1#1 : tensor<64xi32, #S0>, tensor<64xi32, #S1>
  }
}

// -----

#P0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#P1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#DEC0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#DEC1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x64xf32, #mma>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // FP4 decode loads must not be merged so LowerLoops preserves per-operand decoded LDS staging.
  // COMMON-LABEL: tt.func @fp4_decode_loads_not_merged
  // COMMON: scf.for
  // COMMON-COUNT-2: tt.load {{.*}}hcug.fp4_decode_load
  // COMMON-NOT: ttg.convert_layout %{{.*}} : tensor<64x32xi8
  // COMMON: scf.yield
  tt.func @fp4_decode_loads_not_merged(
      %lb : index, %ub : index, %step : index,
      %p0 : tensor<64x32x!tt.ptr<i8>, #P0>,
      %init : !acc) -> !acc {
    %p1 = ttg.convert_layout %p0 : tensor<64x32x!tt.ptr<i8>, #P0> -> tensor<64x32x!tt.ptr<i8>, #P1>
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %x = tt.load %p0 {hcug.fp4_decode_load, hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<i8>, #P0>
      %y = tt.load %p1 {hcug.fp4_decode_load, hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x32x!tt.ptr<i8>, #P1>
      %fa = ttg.fp4_to_fp %x {axis = 1 : i32} : tensor<64x32xi8, #P0> -> tensor<64x64xf16, #DEC0>
      %fb = ttg.fp4_to_fp %y {axis = 1 : i32} : tensor<64x32xi8, #P1> -> tensor<64x64xf16, #DEC1>
      %a = ttg.convert_layout %fa : tensor<64x64xf16, #DEC0> -> !a
      %b = ttg.convert_layout %fb : tensor<64x64xf16, #DEC1> -> !b
      %d = tt.dot %a, %b, %c {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !a * !b -> !acc
      scf.yield %d : !acc
    } {hcug.fp4_dot_loop, hcug.has_scheduled_loads, tt.scheduled_max_stage = 1 : i32}
    tt.return %res : !acc
  }
}

// -----

#C0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#C1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#R0 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#R1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#SH = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#SM = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Layout-dependent tt.cat and reordering tt.reshape produce different logical
  // element orders under different encodings and must not be treated as equivalent.
  // COMMON-LABEL: tt.func @cat_and_reorder_reshape_not_merged
  // COMMON: scf.for
  // COMMON-COUNT-2: tt.load
  // COMMON-NOT: ttg.convert_layout %{{.*}} : tensor<256xi32
  // COMMON: scf.yield
  // COMMON: scf.for
  // COMMON-COUNT-2: tt.load
  // COMMON-NOT: ttg.convert_layout %{{.*}} : tensor<16x16xi32
  // COMMON: scf.yield
  tt.func @cat_and_reorder_reshape_not_merged(
      %lb : i32, %ub : i32, %step : i32,
      %base : !tt.ptr<i32>,
      %x : tensor<128xi32, #C0>,
      %y : tensor<128xi32, #C0>) -> (tensor<256xi32, #C0>, tensor<256xi32, #C1>, tensor<16x16xi32, #R0>, tensor<16x16xi32, #R1>) {
    %z0 = arith.constant dense<0> : tensor<256xi32, #C0>
    %z1 = arith.constant dense<0> : tensor<256xi32, #C1>
    %zr0 = arith.constant dense<0> : tensor<16x16xi32, #R0>
    %zr1 = arith.constant dense<0> : tensor<16x16xi32, #R1>
    %l0:2 = scf.for %iv = %lb to %ub step %step iter_args(%a0 = %z0, %a1 = %z1) -> (tensor<256xi32, #C0>, tensor<256xi32, #C1>) : i32 {
      %cat0 = tt.cat %x, %y : tensor<128xi32, #C0> -> tensor<256xi32, #C0>
      %cat1 = tt.cat %x, %y : tensor<128xi32, #C0> -> tensor<256xi32, #C1>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #C0>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #C1>
      %p0 = tt.addptr %b0, %cat0 : tensor<256x!tt.ptr<i32>, #C0>, tensor<256xi32, #C0>
      %p1 = tt.addptr %b1, %cat1 : tensor<256x!tt.ptr<i32>, #C1>, tensor<256xi32, #C1>
      %v0 = tt.load %p0 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<256x!tt.ptr<i32>, #C0>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<256x!tt.ptr<i32>, #C1>
      %n0 = arith.addi %a0, %v0 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256xi32, #C0>
      %n1 = arith.addi %a1, %v1 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256xi32, #C1>
      scf.yield %n0, %n1 : tensor<256xi32, #C0>, tensor<256xi32, #C1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 1 : i32}
    %flat = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #C0>
    %l1:2 = scf.for %iv = %lb to %ub step %step iter_args(%a0 = %zr0, %a1 = %zr1) -> (tensor<16x16xi32, #R0>, tensor<16x16xi32, #R1>) : i32 {
      %rs0 = tt.reshape %flat allow_reorder : tensor<256xi32, #C0> -> tensor<16x16xi32, #R0>
      %rs1 = tt.reshape %flat allow_reorder : tensor<256xi32, #C0> -> tensor<16x16xi32, #R1>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #R0>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #R1>
      %p0 = tt.addptr %b0, %rs0 : tensor<16x16x!tt.ptr<i32>, #R0>, tensor<16x16xi32, #R0>
      %p1 = tt.addptr %b1, %rs1 : tensor<16x16x!tt.ptr<i32>, #R1>, tensor<16x16xi32, #R1>
      %v0 = tt.load %p0 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<16x16x!tt.ptr<i32>, #R0>
      %v1 = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<16x16x!tt.ptr<i32>, #R1>
      %n0 = arith.addi %a0, %v0 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<16x16xi32, #R0>
      %n1 = arith.addi %a1, %v1 {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<16x16xi32, #R1>
      scf.yield %n0, %n1 : tensor<16x16xi32, #R0>, tensor<16x16xi32, #R1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 1 : i32}
    tt.return %l0#0, %l0#1, %l1#0, %l1#1 : tensor<256xi32, #C0>, tensor<256xi32, #C1>, tensor<16x16xi32, #R0>, tensor<16x16xi32, #R1>
  }

  // Non-global (address space 3 / LDS) loads around ttg.local_store must not merge.
  // COMMON-LABEL: tt.func @lds_as3_loads_around_local_store_not_merged
  // COMMON: scf.for
  // COMMON: tt.load %{{.*}} : tensor<256x!tt.ptr<i32, 3>, #{{.*}}>
  // COMMON: ttg.local_store
  // COMMON: tt.load %{{.*}} : tensor<256x!tt.ptr<i32, 3>, #{{.*}}>
  // COMMON: scf.yield
  tt.func @lds_as3_loads_around_local_store_not_merged(
      %lb : i32, %ub : i32, %step : i32,
      %p_lds : tensor<256x!tt.ptr<i32, 3>, #C0>,
      %new_val : tensor<256xi32, #C0>) -> tensor<256xi32, #C0> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<256xi32, #SH, #SM, mutable>
    %z0 = arith.constant dense<0> : tensor<256xi32, #C0>
    %res = scf.for %iv = %lb to %ub step %step iter_args(%a0 = %z0) -> (tensor<256xi32, #C0>) : i32 {
      %x = tt.load %p_lds {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256x!tt.ptr<i32, 3>, #C0>
      ttg.local_store %new_val, %buf : tensor<256xi32, #C0> -> !ttg.memdesc<256xi32, #SH, #SM, mutable>
      %y = tt.load %p_lds {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256x!tt.ptr<i32, 3>, #C0>
      %sum = arith.addi %x, %y {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256xi32, #C0>
      %n = arith.addi %a0, %sum {loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<256xi32, #C0>
      scf.yield %n : tensor<256xi32, #C0>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 1 : i32}
    tt.return %res : tensor<256xi32, #C0>
  }

  // In mode="any", an unscheduled duplicate escaping via scf.yield must not be
  // pulled into a later-stage scheduled copy.
  // COMMON-LABEL: tt.func @unscheduled_yield_backedge_not_merged
  // COMMON: scf.for
  // COMMON-COUNT-2: tt.load
  // COMMON-NOT: ttg.convert_layout %{{.*}} : tensor<256xi32
  // COMMON: scf.yield
  tt.func @unscheduled_yield_backedge_not_merged(
      %lb : i32, %ub : i32, %step : i32,
      %base : !tt.ptr<i32>) -> (tensor<256xi32, #C0>, tensor<256xi32, #C1>) {
    %c256 = arith.constant 256 : i32
    %z0 = arith.constant dense<0> : tensor<256xi32, #C0>
    %z1 = arith.constant dense<0> : tensor<256xi32, #C1>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%prev = %z0, %acc = %z1) -> (tensor<256xi32, #C0>, tensor<256xi32, #C1>) : i32 {
      %k = arith.muli %iv, %c256 : i32
      %r0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #C0>
      %k0 = tt.splat %k : i32 -> tensor<256xi32, #C0>
      %o0 = arith.addi %k0, %r0 : tensor<256xi32, #C0>
      %b0 = tt.splat %base : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #C0>
      %p0 = tt.addptr %b0, %o0 : tensor<256x!tt.ptr<i32>, #C0>, tensor<256xi32, #C0>
      %sync = tt.load %p0 : tensor<256x!tt.ptr<i32>, #C0>
      %r1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #C1>
      %k1 = tt.splat %k : i32 -> tensor<256xi32, #C1>
      %o1 = arith.addi %k1, %r1 : tensor<256xi32, #C1>
      %b1 = tt.splat %base : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #C1>
      %p1 = tt.addptr %b1, %o1 : tensor<256x!tt.ptr<i32>, #C1>, tensor<256xi32, #C1>
      %kept = tt.load %p1 {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<256x!tt.ptr<i32>, #C1>
      %n = arith.addi %acc, %kept {loop.cluster = 1 : i32, loop.stage = 2 : i32} : tensor<256xi32, #C1>
      scf.yield %sync, %n : tensor<256xi32, #C0>, tensor<256xi32, #C1>
    } {hcug.has_scheduled_loads, tt.scheduled_max_stage = 2 : i32}
    tt.return %res#0, %res#1 : tensor<256xi32, #C0>, tensor<256xi32, #C1>
  }
}
