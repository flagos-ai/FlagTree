// Copyright 2025-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm -reconcile-unrealized-casts | FileCheck %s

#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#idx = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Each thread owns its entire row of four values. The dynamic index
  // selects a register in that row, not a different thread (Triton #10655).
  // CHECK-LABEL: @within_thread
  // CHECK-NOT: nvvm.shfl
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.select
  // CHECK-NOT: nvvm.shfl
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.return
  tt.func private @within_thread(%v: tensor<32x4xf32, #src>, %i: tensor<32x1xi32, #idx>) -> tensor<32x1xf32, #idx> {
    %0 = tt.gather %v[%i] {axis = 1 : i32} : (tensor<32x4xf32, #src>, tensor<32x1xi32, #idx>) -> tensor<32x1xf32, #idx>
    tt.return %0 : tensor<32x1xf32, #idx>
  }

  // Gathering along rows really does need the corresponding lane.
  // CHECK-LABEL: @between_threads
  // CHECK: nvvm.shfl.sync idx
  // CHECK: llvm.return
  tt.func private @between_threads(%v: tensor<32x4xf32, #src>, %i: tensor<32x4xi32, #src>) -> tensor<32x4xf32, #src> {
    %0 = tt.gather %v[%i] {axis = 0 : i32} : (tensor<32x4xf32, #src>, tensor<32x4xi32, #src>) -> tensor<32x4xf32, #src>
    tt.return %0 : tensor<32x4xf32, #src>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {

tt.func @remap_column(%arg0: tensor<16x4xi32, #blocked1>, %arg1: tensor<8x4xf32, #blocked>) {
  // CHECK-LABEL: remap_column

  // CHECK-NOT: @global_smem
  // CHECK-NOT: nvvm.barrier
  // CHECK-COUNT-2: nvvm.shfl.sync idx
  // CHECK-NOT: nvvm.shfl
  // CHECK: llvm.return
  %0 = tt.gather %arg1[%arg0] {axis = 0 : i32} : (tensor<8x4xf32, #blocked>, tensor<16x4xi32, #blocked1>) -> tensor<16x4xf32, #blocked1>
  tt.return
}

}

// -----

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A kernel parameter is uniform. Select one of four source registers
  // on the sending lane, then send just the selected value.
  // CHECK-LABEL: @uniform_column
  // CHECK: llvm.select
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: nvvm.shfl
  // CHECK: llvm.return
  tt.func @uniform_column(%v: tensor<128xi32, #b>, %k: i32) {
    %i = tt.splat %k : i32 -> tensor<32xi32, #b>
    %0 = tt.gather %v[%i] {axis = 0 : i32} : (tensor<128xi32, #b>, tensor<32xi32, #b>) -> tensor<32xi32, #b>
    tt.return
  }
  // CHECK-LABEL: @varying_column
  // CHECK-COUNT-4: nvvm.shfl.sync idx
  // CHECK-NOT: nvvm.shfl
  // CHECK: llvm.return
  tt.func private @varying_column(%v: tensor<128xi32, #b>, %i: tensor<32xi32, #b>) -> tensor<32xi32, #b> {
    %0 = tt.gather %v[%i] {axis = 0 : i32} : (tensor<128xi32, #b>, tensor<32xi32, #b>) -> tensor<32xi32, #b>
    tt.return %0 : tensor<32xi32, #b>
  }
}

// -----

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The 32 sources are replicated. Each warp consumes independent indices.
  // CHECK-LABEL: @distributed
  // CHECK-NOT: nvvm.barrier
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.return
  tt.func private @distributed(%v: tensor<32xf32, #b>, %i: tensor<64xi16, #b>) -> tensor<64xf32, #b> {
    %0 = tt.gather %v[%i] {axis = 0 : i32} : (tensor<32xf32, #b>, tensor<64xi16, #b>) -> tensor<64xf32, #b>
    tt.return %0 : tensor<64xf32, #b>
  }
  // A private scalar argument does not prove uniform participation.
  // CHECK-LABEL: @conditional
  // CHECK-NOT: nvvm.shfl
  // CHECK: nvvm.barrier0
  // CHECK-NOT: nvvm.shfl
  // CHECK: llvm.return
  tt.func private @conditional(%p: i1, %v: tensor<32xf32, #b>, %i: tensor<64xi16, #b>, %fallback: tensor<64xf32, #b>) -> tensor<64xf32, #b> {
    cf.cond_br %p, ^bb1, ^bb2
  ^bb1:
    %0 = tt.gather %v[%i] {axis = 0 : i32} : (tensor<32xf32, #b>, tensor<64xi16, #b>) -> tensor<64xf32, #b>
    tt.return %0 : tensor<64xf32, #b>
  ^bb2:
    tt.return %fallback : tensor<64xf32, #b>
  }
}

// -----

#strided = #ttg.linear<{register = [[1], [64]], lane = [[2], [4], [8], [16], [32]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Logical bit 6 is a register bit, despite being above all lane bits.
  // CHECK-LABEL: @register_bit
  // CHECK-NOT: nvvm.shfl
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.return
  tt.func private @register_bit(%v: tensor<128xi32, #strided>) -> tensor<128xi32, #strided> {
    %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #strided>
    %bit = arith.constant dense<64> : tensor<128xi32, #strided>
    %j = arith.xori %i, %bit : tensor<128xi32, #strided>
    %0 = tt.gather %v[%j] {axis = 0 : i32} : (tensor<128xi32, #strided>, tensor<128xi32, #strided>) -> tensor<128xi32, #strided>
    tt.return %0 : tensor<128xi32, #strided>
  }

  // Logical bit 5 changes the lane. Only one slot per query is reachable.
  // CHECK-LABEL: @lane_bit
  // CHECK-COUNT-4: nvvm.shfl.sync idx
  // CHECK-NOT: nvvm.shfl
  // CHECK: llvm.return
  tt.func private @lane_bit(%v: tensor<128xi32, #strided>) -> tensor<128xi32, #strided> {
    %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #strided>
    %bit = arith.constant dense<32> : tensor<128xi32, #strided>
    %j = arith.xori %i, %bit : tensor<128xi32, #strided>
    %0 = tt.gather %v[%j] {axis = 0 : i32} : (tensor<128xi32, #strided>, tensor<128xi32, #strided>) -> tensor<128xi32, #strided>
    tt.return %0 : tensor<128xi32, #strided>
  }
}
