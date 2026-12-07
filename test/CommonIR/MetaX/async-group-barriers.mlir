// REQUIRES: flagtree-common-ir, metax
// RUN: triton-opt %s --commonir-lower-async-groups | FileCheck %s --implicit-check-not=ttg.barrier --implicit-check-not=ttg.async_wait --implicit-check-not=ttg.async_commit_group

#writer = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 32], warpsPerCTA = [2, 1], order = [1, 0]}>
#reader = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [2, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
!src = tensor<16x128x!tt.ptr<f32>, #writer>
!buf = !ttg.memdesc<16x128xf32, #shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
  // CHECK-LABEL: tt.func public @no_barrier(
  // CHECK: ttg.gvm_arrive {num = 0 : i32}
  // CHECK: ttg.local_load
  tt.func public @no_barrier(%src: !src) {
    %buf = ttg.local_alloc : () -> !buf
    %copy = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
    %group = ttg.async_commit_group {maca.explicit_async_group}
    %wait = ttg.async_wait {maca.explicit_async_group, num = 0 : i32}
    %read = ttg.local_load %buf : !buf -> tensor<16x128xf32, #reader>
    tt.return
  }

  // CHECK-LABEL: tt.func public @barrier_before_wait(
  // CHECK: ttg.barrier{{$}}
  // CHECK: ttg.gvm_arrive {num = 0 : i32}
  // CHECK: ttg.local_load
  tt.func public @barrier_before_wait(%src: !src) {
    %buf = ttg.local_alloc : () -> !buf
    %copy = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
    %group = ttg.async_commit_group {maca.explicit_async_group}
    ttg.barrier
    %wait = ttg.async_wait {maca.explicit_async_group, num = 0 : i32}
    %read = ttg.local_load %buf : !buf -> tensor<16x128xf32, #reader>
    tt.return
  }

  // CHECK-LABEL: tt.func public @barrier_after_wait(
  // CHECK: ttg.gvm_arrive {num = 0 : i32}
  // CHECK: ttg.barrier{{$}}
  // CHECK: ttg.local_load
  tt.func public @barrier_after_wait(%src: !src) {
    %buf = ttg.local_alloc : () -> !buf
    %copy = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
    %group = ttg.async_commit_group {maca.explicit_async_group}
    %wait = ttg.async_wait {maca.explicit_async_group, num = 0 : i32}
    ttg.barrier
    %read = ttg.local_load %buf : !buf -> tensor<16x128xf32, #reader>
    tt.return
  }
}
