// RUN: triton-opt %s --convert-triton-iluvatargpu-to-llvm='arch=ivcore11' > %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=NO-UNIFORM < %t

// Check the whole output separately, including gaps between positive checks.
// NO-UNIFORM-NOT: llvm.bi.readfirstlane

// MR SME writes swizzled tiles to shared memory, but its MMA operands are
// read back through ordinary per-lane SLB loads. Even with useSme set, both
// address components must derive from the same tid, without readfirstlane.
#shared = #ttg.swizzled_shared<{vec = 32, perPhase = 1, maxPhase = 1, order = [1, 0], useTcu = true}>
#smem = #ttg.shared_memory
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [4, 4], instrShape = [16, 16, 16]}>
module attributes {"ttg.num-warps" = 16 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @gemm_a_fragment
  // CHECK: %[[TID:.*]] = llvm.and
  // CHECK: %[[WARP_SIZE:.*]] = llvm.mlir.constant(64 : i32)
  // CHECK: llvm.urem %[[TID]], %[[WARP_SIZE]]
  // CHECK: llvm.udiv %[[TID]], %[[WARP_SIZE]]
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK: llvm.inline_asm has_side_effects
  // CHECK: llvm.return
  tt.func public @gemm_a_fragment(%mem: !ttg.memdesc<256x32xf16, #shared, #smem>) {
    %a = ttg.local_load %mem : !ttg.memdesc<256x32xf16, #shared, #smem> -> tensor<256x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2, useSme = 4096}>>
    iluvatarg.empty_asm_reg_inputs %a : tensor<256x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2, useSme = 4096}>>
    tt.return
  }

  // CHECK-LABEL: llvm.func @gemm_b_fragment
  // CHECK: %[[TID:.*]] = llvm.and
  // CHECK: %[[WARP_SIZE:.*]] = llvm.mlir.constant(64 : i32)
  // CHECK: llvm.urem %[[TID]], %[[WARP_SIZE]]
  // CHECK: llvm.udiv %[[TID]], %[[WARP_SIZE]]
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK: llvm.inline_asm has_side_effects
  // CHECK: llvm.return
  tt.func public @gemm_b_fragment(%mem: !ttg.memdesc<32x256xf16, #shared, #smem>) {
    %b = ttg.local_load %mem : !ttg.memdesc<32x256xf16, #shared, #smem> -> tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2, useSme = 4096}>>
    iluvatarg.empty_asm_reg_inputs %b : tensor<32x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2, useSme = 4096}>>
    tt.return
  }
}
