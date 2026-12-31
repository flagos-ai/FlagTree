// RUN: triton-opt %s -verify-each --tritonhcugpu-optimize-fp8-staging="arch-generation-name=gfx938 buffer-mode=single num-stages=2" | FileCheck %s

// Both 16 KiB operands fit in one 32 KiB slot. Neither refill may overwrite
// its previous tile until every wave has consumed both reads.
// CHECK-LABEL: tt.func public @staging
// CHECK-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf8E4M3FN
// CHECK: scf.for
// CHECK: %[[WAIT:.*]] = hcug.async_wait {{.*}}num_inst = 0
// CHECK-NEXT: ttg.local_load {{.*}} token %[[WAIT]]
// CHECK-NEXT: ttg.local_load {{.*}} token %[[WAIT]]
// CHECK-NEXT: gpu.barrier
// CHECK-NOT: gpu.barrier
// CHECK: hcug.buffer_load_to_local
// CHECK-NOT: gpu.barrier
// CHECK: hcug.buffer_load_to_local
// CHECK-NOT: gpu.barrier
// CHECK: scf.yield

// KEEP-LABEL: tt.func public @staging
// KEEP-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<2x128x128xf8E4M3FN
// KEEP: scf.for
// KEEP-NOT: gpu.barrier
// KEEP: hcug.buffer_load_to_local
// KEEP: ttg.local_load
// KEEP-NOT: gpu.barrier
// KEEP: scf.yield

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 4], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 2}>
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
!ring = !ttg.memdesc<2x128x128xf8E4M3FN, #shared, #smem, mutable>
!tile = !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem, mutable>
!offsets = tensor<128x128xi32, #blocked>
!lhs = tensor<128x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
!rhs = tensor<128x128xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
!acc = tensor<128x128xf32, #mma>
!token = !ttg.async.token

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx938", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @staging(%a: !tt.ptr<f8E4M3FN>, %b: !tt.ptr<f8E4M3FN>, %n: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %offsets = arith.constant dense<0> : !offsets
    %init = arith.constant dense<0.0> : !acc
    %sa = ttg.local_alloc : () -> !ring
    %sb = ttg.local_alloc : () -> !ring
    %a0 = ttg.memdesc_index %sa[%zero] : !ring -> !tile
    %b0 = ttg.memdesc_index %sb[%zero] : !ring -> !tile
    %ca = hcug.buffer_load_to_local %a[%offsets] into %a0 {contiguity = 16 : i32} : <f8E4M3FN>[!offsets] -> <128x128xf8E4M3FN, #shared, #smem, mutable>
    %cb = hcug.buffer_load_to_local %b[%offsets] into %b0 {contiguity = 16 : i32} : <f8E4M3FN>[!offsets] -> <128x128xf8E4M3FN, #shared, #smem, mutable>
    %start = ttg.async_commit_group tokens %ca, %cb
    %last:4 = scf.for %i = %one to %n step %one iter_args(%ar = %a0, %br = %b0, %tok = %start, %acc = %init) -> (!tile, !tile, !token, !acc) : i32 {
      %wait = hcug.async_wait %tok {num_inst = 0 : i32}
      %slot = arith.andi %i, %one : i32
      %aw = ttg.memdesc_index %sa[%slot] : !ring -> !tile
      %bw = ttg.memdesc_index %sb[%slot] : !ring -> !tile
      %ra = hcug.buffer_load_to_local %a[%offsets] into %aw {contiguity = 16 : i32} : <f8E4M3FN>[!offsets] -> <128x128xf8E4M3FN, #shared, #smem, mutable>
      %rb = hcug.buffer_load_to_local %b[%offsets] into %bw {contiguity = 16 : i32} : <f8E4M3FN>[!offsets] -> <128x128xf8E4M3FN, #shared, #smem, mutable>
      %next = ttg.async_commit_group tokens %ra, %rb
      %x = ttg.local_load %ar token %wait : !tile -> !lhs
      %y = ttg.local_load %br token %wait : !tile -> !rhs
      %sum = tt.dot %x, %y, %acc : !lhs * !rhs -> !acc
      scf.yield %aw, %bw, %next, %sum : !tile, !tile, !token, !acc
    }
    %drain = hcug.async_wait %last#2 {num_inst = 0 : i32}
    %xa = ttg.local_load %last#0 token %drain : !tile -> !lhs
    %yb = ttg.local_load %last#1 token %drain : !tile -> !rhs
    tt.return
  }
}
