// RUN: triton-opt %s -split-input-file --tritonppu-tle-lower-pipe | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonppu-tle-lower-pipe -verify-diagnostics

// The FIFO schedule emits no remark; the pipes that keep the stage queue
// say why (checked by the second run).
// CHECK-LABEL: tt.func @signed_fifo
// CHECK: arith.constant 2147483645 : i32
// CHECK: arith.cmpi sle
// CHECK: scf.if
// CHECK: } else {
// CHECK: iter_args
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#stage = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @signed_fifo(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %phase = arith.constant false
    %ring = ttg.local_alloc : () -> !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    %ring_pipe = tle.pipe.create %ring {capacity = 3 : i32, field_names = ["data"], readers = ["local", "remote"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    ttg.warp_specialize(%ring, %n, %ring_pipe)
    default {
      %end = arith.minsi %n, %c2 : i32

      scf.for %i = %c0 to %end step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        tle.pipe.writer_acquire %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %tile = ttg.memdesc_index %ring[%s] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
        %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
        tle.pipe.writer_commit %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      scf.for %i = %c0 to %n step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %next = arith.addi %i, %c2 : i32
        %refill = arith.cmpi slt, %next, %n : i32
        scf.if %refill {
          %ns = arith.remsi %next, %c3 : i32
          tle.pipe.writer_acquire %ring_pipe, %ring[%ns, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
          %tile = ttg.memdesc_index %ring[%ns] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
          %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
          tle.pipe.writer_commit %ring_pipe, %ring[%ns] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        }
      }
      ttg.warp_yield
    }
    partition0(%remote: !ttg.memdesc<3x128xf32, #shared, #smem, mutable>, %count: i32, %ring_pipe_p: i32) num_warps(4) {
      %r0 = arith.constant 0 : i32
      %r1 = arith.constant 1 : i32
      %r3 = arith.constant 3 : i32
      %rphase = arith.constant false
      scf.for %i = %r0 to %count step %r1 : i32 {
        %s = arith.remsi %i, %r3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe_p, %remote[%s, %rphase] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe_p, %remote[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      ttg.warp_return
    } : (!ttg.memdesc<3x128xf32, #shared, #smem, mutable>, i32, i32) -> ()
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @unsigned_fifo
// CHECK-NOT: 2147483645
// CHECK: scf.for unsigned
// CHECK: iter_args
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#stage = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @unsigned_fifo(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %phase = arith.constant false
    %ring = ttg.local_alloc : () -> !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    // expected-remark @below {{pipe '<unnamed>' tracks its pending stages in a queue: the prefetch loop must run min(n, depth) signed iterations}}
    %ring_pipe = tle.pipe.create %ring {capacity = 3 : i32, field_names = ["data"], readers = ["local", "remote"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    ttg.warp_specialize(%ring, %n, %ring_pipe)
    default {
      %end = arith.minsi %n, %c2 : i32

      scf.for unsigned %i = %c0 to %end step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        tle.pipe.writer_acquire %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %tile = ttg.memdesc_index %ring[%s] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
        %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
        tle.pipe.writer_commit %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      scf.for unsigned %i = %c0 to %n step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %next = arith.addi %i, %c2 : i32
        %refill = arith.cmpi slt, %next, %n : i32
        scf.if %refill {
          %ns = arith.remsi %next, %c3 : i32
          tle.pipe.writer_acquire %ring_pipe, %ring[%ns, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
          %tile = ttg.memdesc_index %ring[%ns] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
          %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
          tle.pipe.writer_commit %ring_pipe, %ring[%ns] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        }
      }
      ttg.warp_yield
    }
    partition0(%remote: !ttg.memdesc<3x128xf32, #shared, #smem, mutable>, %count: i32, %ring_pipe_p: i32) num_warps(4) {
      %r0 = arith.constant 0 : i32
      %r1 = arith.constant 1 : i32
      %r3 = arith.constant 3 : i32
      %rphase = arith.constant false
      scf.for %i = %r0 to %count step %r1 : i32 {
        %s = arith.remsi %i, %r3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe_p, %remote[%s, %rphase] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe_p, %remote[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      ttg.warp_return
    } : (!ttg.memdesc<3x128xf32, #shared, #smem, mutable>, i32, i32) -> ()
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @copy_outside_commit
// CHECK-NOT: 2147483645
// CHECK: scf.for
// CHECK: iter_args
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#stage = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @copy_outside_commit(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %phase = arith.constant false
    %ring = ttg.local_alloc : () -> !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    // expected-remark @below {{pipe '<unnamed>' tracks its pending stages in a queue: the writer region contains ttg.async_copy_global_to_local outside the schedule's acquire..commit ranges}}
    %ring_pipe = tle.pipe.create %ring {capacity = 3 : i32, field_names = ["data"], readers = ["local", "remote"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
    ttg.warp_specialize(%ring, %n, %ring_pipe)
    default {
      %end = arith.minsi %n, %c2 : i32
      %tile0 = ttg.memdesc_index %ring[%c0] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
      %untracked = ttg.async_copy_global_to_local %ptrs, %tile0 : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
      scf.for %i = %c0 to %end step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        tle.pipe.writer_acquire %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %tile = ttg.memdesc_index %ring[%s] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
        %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
        tle.pipe.writer_commit %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      scf.for %i = %c0 to %n step %c1 : i32 {
        %s = arith.remsi %i, %c3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe, %ring[%s, %phase] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe, %ring[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "local", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        %next = arith.addi %i, %c2 : i32
        %refill = arith.cmpi slt, %next, %n : i32
        scf.if %refill {
          %ns = arith.remsi %next, %c3 : i32
          tle.pipe.writer_acquire %ring_pipe, %ring[%ns, %phase] {capacity = 3 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
          %tile = ttg.memdesc_index %ring[%ns] : !ttg.memdesc<3x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #stage, #smem, mutable>
          %copy = ttg.async_copy_global_to_local %ptrs, %tile : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #stage, #smem, mutable>
          tle.pipe.writer_commit %ring_pipe, %ring[%ns] {capacity = 3 : i32, field_names = ["data"], scope = "cta", tle.pipe_commit_cp_async} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        }
      }
      ttg.warp_yield
    }
    partition0(%remote: !ttg.memdesc<3x128xf32, #shared, #smem, mutable>, %count: i32, %ring_pipe_p: i32) num_warps(4) {
      %r0 = arith.constant 0 : i32
      %r1 = arith.constant 1 : i32
      %r3 = arith.constant 3 : i32
      %rphase = arith.constant false
      scf.for %i = %r0 to %count step %r1 : i32 {
        %s = arith.remsi %i, %r3 : i32
        %closed = tle.pipe.reader_wait %ring_pipe_p, %remote[%s, %rphase] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
        tle.pipe.reader_release %ring_pipe_p, %remote[%s] {capacity = 3 : i32, field_names = ["data"], reader_name = "remote", scope = "cta"} : !ttg.memdesc<3x128xf32, #shared, #smem, mutable>
      }
      ttg.warp_return
    } : (!ttg.memdesc<3x128xf32, #shared, #smem, mutable>, i32, i32) -> ()
    tt.return
  }
}

// -----

// Two unnamed pipes of one capacity ring through different stages of one
// allocation: the offsets of their views tell them apart, and each takes its
// own barriers (full 16-17 and empty 18-19, then full 20-21 and empty 22-23).
// CHECK-LABEL: tt.func @two_pipes_one_allocation
// CHECK: default {
// CHECK: %[[EMPTY_LO:.*]] = arith.constant 18 : i32
// CHECK: ttng.wait_barrier_named %[[EMPTY_LO]]
// CHECK: %[[FULL_LO:.*]] = arith.constant 16 : i32
// CHECK: ttng.arrive_barrier_named %[[FULL_LO]]
// CHECK: %[[EMPTY_HI:.*]] = arith.constant 22 : i32
// CHECK: ttng.wait_barrier_named %[[EMPTY_HI]]
// CHECK: %[[FULL_HI:.*]] = arith.constant 20 : i32
// CHECK: ttng.arrive_barrier_named %[[FULL_HI]]
// CHECK: partition0
// CHECK-NOT: tle.pipe
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @two_pipes_one_allocation() {
    %c0 = arith.constant 0 : i32
    %phase = arith.constant false
    %ring = ttg.local_alloc : () -> !ttg.memdesc<4x128xf32, #shared, #smem, mutable>
    %lo = ttg.memdesc_subslice %ring [0, 0] : !ttg.memdesc<4x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
    %hi = ttg.memdesc_subslice %ring [2, 0] : !ttg.memdesc<4x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
    %lo_pipe = tle.pipe.create %lo {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
    %hi_pipe = tle.pipe.create %hi {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
    ttg.warp_specialize(%lo, %hi, %lo_pipe, %hi_pipe)
    default {
      tle.pipe.writer_acquire %lo_pipe, %lo[%c0, %phase] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      tle.pipe.writer_commit %lo_pipe, %lo[%c0] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      tle.pipe.writer_acquire %hi_pipe, %hi[%c0, %phase] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      tle.pipe.writer_commit %hi_pipe, %hi[%c0] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      ttg.warp_yield
    }
    partition0(%rlo: !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>, %rhi: !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>, %lo_pipe_p: i32, %hi_pipe_p: i32) num_warps(4) {
      %stage = arith.constant 0 : i32
      %parity = arith.constant false
      %closed_lo = tle.pipe.reader_wait %lo_pipe_p, %rlo[%stage, %parity] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      tle.pipe.reader_release %lo_pipe_p, %rlo[%stage] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      %closed_hi = tle.pipe.reader_wait %hi_pipe_p, %rhi[%stage, %parity] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      tle.pipe.reader_release %hi_pipe_p, %rhi[%stage] {capacity = 2 : i32, field_names = ["data"], scope = "cta"} : !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>
      ttg.warp_return
    } : (!ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>, !ttg.memdesc<2x128xf32, #shared, #smem, mutable, 4x128>, i32, i32) -> ()
    tt.return
  }
}
