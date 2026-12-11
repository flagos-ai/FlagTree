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

  // Each copy issues 16 requests. The last group has two copies on entry
  // and one on the outer backedge. Inner iterations do not commit a group.
  // CHECK-LABEL: tt.func public @nested_wait(
  // CHECK: ttg.gvm_arrive {num = 16 : i32}
  tt.func public @nested_wait(%src: !src, %n: index, %p: i1, %q: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %buf = ttg.local_alloc : () -> !buf
    %a = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
    %b = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
    %ab = ttg.async_commit_group {maca.explicit_async_group}
    scf.for %i = %c0 to %n step %c1 {
      scf.for %j = %c0 to %n step %c1 {
        scf.if %p {
          scf.if %q {
            %w = ttg.async_wait {maca.explicit_async_group, num = 1 : i32}
          }
        }
      }
      %c = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
      %cg = ttg.async_commit_group {maca.explicit_async_group}
    }
    tt.return
  }

  // The empty branch and a zero-trip loop both preserve the empty history.
  // CHECK-LABEL: tt.func public @conditional_group(
  // CHECK: ttg.gvm_arrive {num = 0 : i32}
  // CHECK: ttg.gvm_arrive {num = 0 : i32}
  tt.func public @conditional_group(%src: !src, %n: index, %p: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %buf = ttg.local_alloc : () -> !buf
    scf.for %i = %c0 to %n step %c1 {
      scf.if %p {
        %c = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
        %cg = ttg.async_commit_group {maca.explicit_async_group}
      }
      %inside = ttg.async_wait {maca.explicit_async_group, num = 1 : i32}
      %next = ttg.async_copy_global_to_local %src, %buf {intrinsic = true, maca.explicit_async_group} : !src -> !buf
      %group = ttg.async_commit_group {maca.explicit_async_group}
    }
    %w = ttg.async_wait {maca.explicit_async_group, num = 1 : i32}
    tt.return
  }
}
