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

// RUN: triton-opt %s --allocate-shared-memory-nv --convert-triton-gpu-to-llvm="compute-capability=90 ptx-version=80" -reconcile-unrealized-casts | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Exercise the post-pipelining IR directly, independently of scheduling heuristics.
  // CHECK-LABEL: llvm.func @remote_async
  // CHECK: %[[RO:.*]] = llvm.mlir.constant(2 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[RO]])
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  // CHECK: cp.async
  tt.func @remote_async(%mem: i64, %peer: i32, %offset: i64, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>, %active: i1) {
    %remote = "tle.remote_pointers"(%mem, %peer, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    %src = tt.splat %remote : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %mask = tt.splat %active : i1 -> tensor<256xi1, #blocked>
    %tok = ttg.async_copy_global_to_local %src, %dst mask %mask {contiguity = 1 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> <256xf32, #shared, #smem, mutable>
    tt.return
  }
}
