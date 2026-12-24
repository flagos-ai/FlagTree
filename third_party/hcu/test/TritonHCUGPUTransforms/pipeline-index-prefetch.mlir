// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=3 prefetch_index_loads=true" | FileCheck %s --check-prefixes=SCHED,PREF3
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=3 prefetch_index_loads=false" | FileCheck %s --check-prefixes=SCHED,NOPREF3
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=5 prefetch_index_loads=true" | FileCheck %s --check-prefixes=SCHED,PREF5
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=5 prefetch_index_loads=false" | FileCheck %s --check-prefixes=SCHED,NOPREF5
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=5 prefetch_index_loads=true" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefixes=PIPE,PIPE5_PREF
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=5 prefetch_index_loads=false" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefixes=PIPE,PIPE5_NOPREF
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=4 prefetch_index_loads=true" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefixes=PIPE,PIPE4_PREF
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=4 prefetch_index_loads=false" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefixes=PIPE,PIPE4_NOPREF
// RUN: triton-opt %s -split-input-file -tritonhcugpu-schedule-loops="num_stages=4 prefetch_index_loads=false" -tritonhcugpu-pipeline="use_async_copy=1" -verify-each | FileCheck %s --check-prefixes=PIPE,PIPE4_ASYNC

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // SCHED-LABEL: tt.func @single_dot_indirect_load
  // PIPE-LABEL: tt.func @single_dot_indirect_load
  // PREF3: tt.load %{{.*}} {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // PREF3: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32}
  // PREF3: tt.dot {{.*}} {loop.cluster = 1 : i32, loop.stage = 2 : i32}
  // NOPREF3-NOT: hcug.pipelined_load_dist = 1
  // NOPREF3: tt.load %{{.*}} : tensor<64x32x!tt.ptr<i32>
  // NOPREF3: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // NOPREF3: tt.dot {{.*}} {loop.cluster = 1 : i32, loop.stage = 2 : i32}
  // At num_stages=5, maxDist=1, data load must get stage=2 (not stages[2]=4).
  // PREF5: tt.load %{{.*}} {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // PREF5: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32}
  // PREF5: tt.dot {{.*}} {loop.cluster = 1 : i32, loop.stage = 4 : i32}
  // NOPREF5-NOT: hcug.pipelined_load_dist = 1
  // NOPREF5: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // NOPREF5: tt.dot {{.*}} {loop.cluster = 1 : i32, loop.stage = 4 : i32}
  // PIPE5_PREF: ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16
  // PIPE5_NOPREF: ttg.local_alloc : () -> !ttg.memdesc<4x64x32xf16
  // PIPE-NOT: hcug.pipelined_load_dist
  // PIPE-NOT: hcug.has_scheduled_loads
  tt.func @single_dot_indirect_load(
      %lb : index, %ub : index, %step : index,
      %idx_ptr_init : tensor<64x32x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %a_ptr_init : tensor<64x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %b_arg : tensor<32x64xf16, #dot_b>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %idx_step = arith.constant dense<32> : tensor<64x32xi32, #blocked>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%idx_ptr = %idx_ptr_init, %acc = %c_init)
        -> (tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>) {
      %off = tt.load %idx_ptr : tensor<64x32x!tt.ptr<i32>, #blocked>
      %next_idx_ptr = tt.addptr %idx_ptr, %idx_step : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x32xi32, #blocked>
      %a_ptr = tt.addptr %a_ptr_init, %off {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %a_val = tt.load %a_ptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      %a_dot = ttg.convert_layout %a_val : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot_a>
      %new_acc = tt.dot %a_dot, %b_arg, %acc : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %next_idx_ptr, %new_acc : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>
    }
    tt.return %res#1 : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Verify double indirection (maxDist=2) at num_stages=4 lowers cleanly instead of indexing stages[2]=3.
  // SCHED-LABEL: tt.func @double_indirect_load
  // PIPE-LABEL: tt.func @double_indirect_load
  // PIPE4_PREF: ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16
  // PIPE4_NOPREF: ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf16
  // PIPE-NOT: hcug.pipelined_load_dist
  tt.func @double_indirect_load(
      %lb : index, %ub : index, %step : index,
      %p0_init : tensor<64x32x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %p1_base : tensor<64x32x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %a_base : tensor<64x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %b_arg : tensor<32x64xf16, #dot_b>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %c32 = arith.constant dense<32> : tensor<64x32xi32, #blocked>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%p0 = %p0_init, %acc = %c_init)
        -> (tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>) {
      %i0 = tt.load %p0 : tensor<64x32x!tt.ptr<i32>, #blocked>
      %next_p0 = tt.addptr %p0, %c32 : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x32xi32, #blocked>
      %p1 = tt.addptr %p1_base, %i0 {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x32xi32, #blocked>
      %i1 = tt.load %p1 : tensor<64x32x!tt.ptr<i32>, #blocked>
      %a_ptr = tt.addptr %a_base, %i1 {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %a_val = tt.load %a_ptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      %a_dot = ttg.convert_layout %a_val : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot_a>
      %new_acc = tt.dot %a_dot, %b_arg, %acc : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %next_p0, %new_acc : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>
    }
    tt.return %res#1 : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Single shared index load feeding both K (dot0) and V (dot1).
  // At num_stages=4 with prefetch_index_loads=false, ChainedDotSchedule unlocks
  // and lowers cleanly for both use_async_copy=0 (1 buffer) and use_async_copy=1 (2 buffers).
  // SCHED-LABEL: tt.func @chained_dots_shared_indirect_index
  // PIPE-LABEL: tt.func @chained_dots_shared_indirect_index
  // PIPE4_PREF: ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16
  // PIPE4_NOPREF: ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16
  // PIPE4_NOPREF: ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16
  // PIPE4_NOPREF: scf.for
  // PIPE4_NOPREF: tt.dot
  // PIPE4_NOPREF: tt.dot
  // PIPE4_ASYNC: ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16
  // PIPE4_ASYNC: ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16
  // PIPE4_ASYNC: scf.for
  // PIPE4_ASYNC: tt.dot
  // PIPE4_ASYNC: tt.dot
  // PIPE-NOT: hcug.pipelined_load_dist
  // PIPE-NOT: hcug.has_scheduled_loads
  tt.func @chained_dots_shared_indirect_index(
      %lb : i32, %ub : i32, %step : i32,
      %page_ptr_init : tensor<32x64x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %k_base : tensor<32x64x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %v_base : tensor<32x64x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %q : tensor<64x32xf16, #dot_a>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %p_step = arith.constant dense<64> : tensor<32x64xi32, #blocked>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%p_ptr = %page_ptr_init, %acc = %c_init)
        -> (tensor<32x64x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>) : i32 {
      %page_id = tt.load %p_ptr : tensor<32x64x!tt.ptr<i32>, #blocked>
      %next_p = tt.addptr %p_ptr, %p_step : tensor<32x64x!tt.ptr<i32>, #blocked>, tensor<32x64xi32, #blocked>
      %k_ptr = tt.addptr %k_base, %page_id {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %v_ptr = tt.addptr %v_base, %page_id {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %k_val = tt.load %k_ptr : tensor<32x64x!tt.ptr<f16>, #blocked>
      %k_dot = ttg.convert_layout %k_val : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #dot_b>
      %v_val = tt.load %v_ptr : tensor<32x64x!tt.ptr<f16>, #blocked>
      %v_dot = ttg.convert_layout %v_val : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #dot_b>
      %s = tt.dot %q, %k_dot, %c_init : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      %o = tt.dot %q, %v_dot, %s : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %next_p, %o : tensor<32x64x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>
    }
    tt.return %res#1 : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Diamond dependency through dot-layout conversion: %a feeds both dot operand A
  // (distance 0) and %b's `other` operand (distance 1). Load %a must be excluded
  // from conflicting-distance pipelining and must not be staged into LDS with a
  // local_load pulled before its local_store.
  // SCHED-LABEL: tt.func @single_dot_diamond_through_convert
  // SCHED: scf.for
  // SCHED: %{{.*}} = tt.load %{{[^ ]+}} : tensor<64x64x!tt.ptr<f16>, #blocked>
  // SCHED: tt.load %{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} {hcug.pipelined_load_dist = 0 : i32
  // PIPE-LABEL: tt.func @single_dot_diamond_through_convert
  // PIPE-COUNT-1: ttg.local_alloc
  // PIPE-NOT: ttg.local_alloc
  // PIPE: scf.for
  // PIPE: tt.dot
  tt.func @single_dot_diamond_through_convert(
      %lb : i32, %ub : i32, %step : i32,
      %pa : tensor<64x64x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %pb : tensor<64x64x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %mask : tensor<64x64xi1, #blocked> {tt.constancy = dense<[1, 64]> : tensor<2xi32>}) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %res = scf.for %iv = %lb to %ub step %step iter_args(%acc = %c_init)
        -> (tensor<64x64xf32, #mma>) : i32 {
      %a = tt.load %pa : tensor<64x64x!tt.ptr<f16>, #blocked>
      %ad = ttg.convert_layout %a : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_a>
      %neg = arith.negf %ad : tensor<64x64xf16, #dot_a>
      %other = ttg.convert_layout %neg : tensor<64x64xf16, #dot_a> -> tensor<64x64xf16, #blocked>
      %b = tt.load %pb, %mask, %other : tensor<64x64x!tt.ptr<f16>, #blocked>
      %bd = ttg.convert_layout %b : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_b>
      %d = tt.dot %ad, %bd, %acc : tensor<64x64xf16, #dot_a> * tensor<64x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %d : tensor<64x64xf32, #mma>
    }
    tt.return %res : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Explicit tt.num_stages on scf.for enables the secondary pipelineWithoutDot
  // pass; dot-reachable address ops must not be re-walked at distance 0 and
  // exclude legitimate indirect index loads.
  // PREF3-LABEL: tt.func @explicit_num_stages_indirect_load_preserved
  // PREF3: tt.load %{{.*}} {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // PREF3: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32}
  // PIPE-LABEL: tt.func @explicit_num_stages_indirect_load_preserved
  // PIPE: scf.for
  // PIPE: tt.dot
  tt.func @explicit_num_stages_indirect_load_preserved(
      %lb : i32, %ub : i32, %step : i32,
      %p_idx : tensor<64x32x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %data_base : tensor<64x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %b : tensor<32x64xf16, #dot_b>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %c1 = arith.constant dense<1> : tensor<64x32xi32, #blocked>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%p = %p_idx, %acc = %c_init)
        -> (tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>) : i32 {
      %next_p = tt.addptr %p, %c1 : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x32xi32, #blocked>
      %idx = tt.load %p : tensor<64x32x!tt.ptr<i32>, #blocked>
      %dptr = tt.addptr %data_base, %idx {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %val = tt.load %dptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      %val_dot = ttg.convert_layout %val : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot_a>
      %d = tt.dot %val_dot, %b, %acc : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %next_p, %d : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>
    } {tt.num_stages = 4 : i32}
    tt.return %res#1 : tensor<64x64xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // Independent LowerLoops test for feedsNonDotLoadInLoop through an immediate
  // ttg.local_alloc -> ttg.local_load -> tt.addptr -> tt.load -> tt.dot chain:
  // %idx is scheduled at dist 1 and must stay register-pipelined rather than
  // being LDS-staged as a dot operand (which would pull local_load before
  // local_store).
  // PREF5-LABEL: tt.func @lower_loops_local_alloc_feeds_load_not_staged
  // PREF5: tt.load %{{.*}} {hcug.pipelined_load_dist = 1 : i32, loop.cluster = 0 : i32, loop.stage = 0 : i32}
  // PREF5: tt.load %{{.*}} {hcug.pipelined_load_dist = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32}
  // PIPE5_PREF-LABEL: tt.func @lower_loops_local_alloc_feeds_load_not_staged
  // PIPE5_PREF-NOT: ttg.local_alloc : () -> !ttg.memdesc<{{[0-9]+}}x64x32xi32
  // PIPE5_PREF: ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16
  // PIPE5_PREF: scf.for
  // PIPE5_PREF: tt.dot
  tt.func @lower_loops_local_alloc_feeds_load_not_staged(
      %lb : i32, %ub : i32, %step : i32,
      %p_idx : tensor<64x32x!tt.ptr<i32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %data_base : tensor<64x32x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>},
      %b : tensor<32x64xf16, #dot_b>) -> tensor<64x64xf32, #mma> {
    %c_init = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %c1 = arith.constant dense<1> : tensor<64x32xi32, #blocked>
    %res:2 = scf.for %iv = %lb to %ub step %step iter_args(%p = %p_idx, %acc = %c_init)
        -> (tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>) : i32 {
      %next_p = tt.addptr %p, %c1 : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x32xi32, #blocked>
      %idx = tt.load %p : tensor<64x32x!tt.ptr<i32>, #blocked>
      %idx_smem = ttg.local_alloc %idx : (tensor<64x32xi32, #blocked>) -> !ttg.memdesc<64x32xi32, #shared, #smem>
      %idx_ld = ttg.local_load %idx_smem : !ttg.memdesc<64x32xi32, #shared, #smem> -> tensor<64x32xi32, #blocked>
      %dptr = tt.addptr %data_base, %idx_ld {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 32]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>} : tensor<64x32x!tt.ptr<f16>, #blocked>, tensor<64x32xi32, #blocked>
      %val = tt.load %dptr : tensor<64x32x!tt.ptr<f16>, #blocked>
      %val_dot = ttg.convert_layout %val : tensor<64x32xf16, #blocked> -> tensor<64x32xf16, #dot_a>
      %d = tt.dot %val_dot, %b, %acc : tensor<64x32xf16, #dot_a> * tensor<32x64xf16, #dot_b> -> tensor<64x64xf32, #mma>
      scf.yield %next_p, %d : tensor<64x32x!tt.ptr<i32>, #blocked>, tensor<64x64xf32, #mma>
    }
    tt.return %res#1 : tensor<64x64xf32, #mma>
  }
}
