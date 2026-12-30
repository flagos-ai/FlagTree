// RUN: triton-opt %s --nvidia-optimize-gather-rows | FileCheck %s
// RUN: triton-opt %s --nvidia-optimize-gather-rows --allocate-shared-memory-nv --convert-triton-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// Bit 0 belongs to a warp in #w, and to a register in #r.
#w = #ttg.linear<{register = [[128]], lane = [[2], [4], [8], [16], [32]], warp = [[1], [64]], block = []}>
#r = #ttg.linear<{register = [[1], [256]], lane = [[2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>
!v = tensor<1024xi32, #b>
!w = tensor<256xi32, #w>
!r = tensor<512xi32, #r>
!large = tensor<2048xi32, #b>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // Eight rows per lane, one shuffle per row. Also check reversed operands.
  // CHECK-LABEL: @outer_slots
  // CHECK: tt.reshape {{.*}} -> tensor<32x32xi32,
  // CHECK: tt.gather {{.*}} {axis = 1 : i32
  // LLVM-LABEL: @outer_slots
  // LLVM-NOT: nvvm.barrier
  // LLVM-COUNT-8: nvvm.shfl.sync idx
  // LLVM-NOT: nvvm.shfl
  // LLVM-NOT: nvvm.barrier
  // LLVM: llvm.return
  tt.func private @outer_slots(%x: !v) -> !v {
    %i = tt.make_range {start = 0 : i32, end = 1024 : i32} : !v
    %low = arith.constant dense<17> : !v
    %j = arith.xori %low, %i : !v
    %y = tt.gather %x[%j] {axis = 0 : i32} : (!v, !v) -> !v
    tt.return %y : !v
  }

  // CHECK-LABEL: @stay_flat
  // CHECK-NOT: tt.reshape
  // CHECK-COUNT-3: tt.gather {{.*}} {axis = 0 : i32}
  // CHECK: tt.return
  tt.func private @stay_flat(%x: !v, %mask: !v) -> (!v, !v, !v) {
    %i = tt.make_range {start = 0 : i32, end = 1024 : i32} : !v
    %warp = arith.constant dense<32> : !v
    %reg = arith.constant dense<128> : !v
    %low = arith.constant dense<31> : !v
    %p = arith.xori %i, %warp : !v
    %a = tt.gather %x[%p] {axis = 0 : i32} : (!v, !v) -> !v
    %q = arith.xori %i, %reg : !v
    %b = tt.gather %x[%q] {axis = 0 : i32} : (!v, !v) -> !v
    %m = arith.andi %mask, %low : !v
    %s = arith.xori %i, %m : !v
    %c = tt.gather %x[%s] {axis = 0 : i32} : (!v, !v) -> !v
    tt.return %a, %b, %c : !v, !v, !v
  }

  // CHECK-LABEL: @physical_owners
  // CHECK-COUNT-2: tt.gather {{.*}} {axis = 0 : i32}
  tt.func private @physical_owners(%x: !w, %y: !r) -> (!w, !r) {
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : !w
    %one = arith.constant dense<1> : !w
    %p = arith.xori %i, %one : !w
    %a = tt.gather %x[%p] {axis = 0 : i32} : (!w, !w) -> !w
    %j = tt.make_range {start = 0 : i32, end = 512 : i32} : !r
    %one_r = arith.constant dense<1> : !r
    %q = arith.xori %j, %one_r : !r
    %b = tt.gather %y[%q] {axis = 0 : i32} : (!r, !r) -> !r
    tt.return %a, %b : !w, !r
  }

  // The index and result would already consume the register budget.
  // CHECK-LABEL: @many_rows
  // CHECK: tt.gather {{.*}} {axis = 0 : i32}
  tt.func private @many_rows(%x: !large) -> !large {
    %i = tt.make_range {start = 0 : i32, end = 2048 : i32} : !large
    %one = arith.constant dense<1> : !large
    %p = arith.xori %i, %one : !large
    %a = tt.gather %x[%p] {axis = 0 : i32} : (!large, !large) -> !large
    tt.return %a : !large
  }
}
