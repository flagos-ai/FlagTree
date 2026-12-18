// RUN: triton-opt %s --convert-triton-hcugpu-to-llvm="arch=gfx936" | FileCheck %s

// CHECK-LABEL: llvm.func @cond_barrier_uses_readfirstlane
// CHECK: %[[TID:.+]] = rocdl.workitem.id.x : i32
// CHECK: %[[DIV:.+]] = llvm.sdiv %[[TID]]
// CHECK: %[[PRED:.+]] = llvm.icmp "ne" %[[DIV]]
// CHECK: %[[ZEXT:.+]] = llvm.zext %[[PRED]] : i1 to i32
// CHECK: %[[UNIFORM:.+]] = rocdl.readfirstlane %[[ZEXT]] : i32
// CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[UPRED:.+]] = llvm.icmp "ne" %[[UNIFORM]], %[[ZERO]] : i32
// CHECK: llvm.cond_br %[[UPRED]], ^[[BB_BAR:.+]], ^[[BB_DONE:.+]]
// CHECK: ^[[BB_BAR]]:
// CHECK-NEXT: rocdl.s.barrier
// CHECK-NEXT: llvm.br ^[[BB_DONE]]
// CHECK: ^[[BB_DONE]]:
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @cond_barrier_uses_readfirstlane() {
    %tid = rocdl.workitem.id.x : i32
    %c0 = arith.constant 0 : i32
    %c128 = arith.constant 128 : i32
    %div = arith.divsi %tid, %c128 : i32
    %high = arith.cmpi ne, %div, %c0 : i32
    hcug.cond_barrier %high
    tt.return
  }
}
