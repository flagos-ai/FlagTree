// RUN: triton-opt %s --nvidia-optimize-gather-rows | FileCheck %s
// These are compile-only checks. The zero divisor must never be executed.

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
!vec = tensor<64xi32, #b>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @signed_modulus
  tt.func private @signed_modulus(%x: !vec, %raw: !vec, %d: !vec) -> (!vec, !vec, !vec, !vec, !vec, !vec) {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %low = arith.constant dense<31> : !vec
    %width = arith.constant dense<32> : !vec
    %negative = arith.constant dense<-13> : !vec
    %min = arith.constant dense<-2147483648> : !vec
    %max = arith.constant dense<2147483647> : !vec
    %zero = arith.constant dense<0> : !vec
    %lane = arith.andi %i, %low : !vec
    %base = arith.subi %i, %lane : !vec
    %v = arith.andi %raw, %max : !vec

    // The high bits cancel only after bounding the signed remainder.
    // CHECK: tt.gather {{.*}} {axis = 1 : i32
    %s = arith.remsi %v, %negative : !vec
    %delta = arith.subi %s, %lane : !vec
    %j = arith.addi %i, %delta : !vec
    %a = tt.gather %x[%j] {axis = 0 : i32} : (!vec, !vec) -> !vec

    // abs(INT_MIN) fits in the unsigned representation.
    // CHECK: tt.gather {{.*}} {axis = 1 : i32
    %small = arith.andi %raw, %low : !vec
    %r = arith.remsi %small, %min : !vec
    %k = arith.addi %base, %r : !vec
    %b = tt.gather %x[%k] {axis = 0 : i32} : (!vec, !vec) -> !vec

    // For v=14 the signed and unsigned results are 1 and 14. They must
    // not reuse the same abstract residue and discard the cross-warp arm.
    // CHECK: tt.gather {{.*}} {axis = 0 : i32}
    %u = arith.remui %v, %negative : !vec
    %same = arith.cmpi eq, %s, %u : !vec
    %peer = arith.xori %i, %width : !vec
    %q = arith.select %same, %i, %peer : tensor<64xi1, #b>, !vec
    %c = tt.gather %x[%q] {axis = 0 : i32} : (!vec, !vec) -> !vec

    // CHECK: tt.gather {{.*}} {axis = 0 : i32}
    %signed = arith.remsi %raw, %negative : !vec
    %m = arith.addi %base, %signed : !vec
    %e = tt.gather %x[%m] {axis = 0 : i32} : (!vec, !vec) -> !vec
    // CHECK: tt.gather {{.*}} {axis = 0 : i32}
    %dynamic = arith.remsi %v, %d : !vec
    %n = arith.addi %base, %dynamic : !vec
    %f = tt.gather %x[%n] {axis = 0 : i32} : (!vec, !vec) -> !vec
    // CHECK: tt.gather {{.*}} {axis = 0 : i32}
    %invalid = arith.remsi %v, %zero : !vec
    %o = arith.addi %base, %invalid : !vec
    %g = tt.gather %x[%o] {axis = 0 : i32} : (!vec, !vec) -> !vec
    tt.return %a, %b, %c, %e, %f, %g : !vec, !vec, !vec, !vec, !vec, !vec
  }
}
