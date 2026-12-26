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

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The exit edge and inactive loads must not assert on an invalid mapping.
  // CHECK-LABEL: llvm.func @read_loop
  // CHECK: %[[RO:.*]] = llvm.mlir.constant(2 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[RO]])
  // CHECK-NOT: llvm.call @__assertfail
  // CHECK: llvm.cond_br
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  tt.func @read_loop(%mem: i64, %peer: i32, %offset: i64, %n: i32, %active: i1, %out: !tt.ptr<f32>) {
    %remote = "tle.remote_pointers"(%mem, %peer, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    cf.br ^header(%remote, %n : !tt.ptr<f32>, i32)
  ^header(%ptr: !tt.ptr<f32>, %remaining: i32):
    %more = arith.cmpi sgt, %remaining, %zero : i32
    cf.cond_br %more, ^body, ^exit
  ^body:
    %val = tt.load %ptr, %active : !tt.ptr<f32>
    tt.store %out, %val, %active : !tt.ptr<f32>
    %next = tt.addptr %ptr, %one : !tt.ptr<f32>, i32
    %left = arith.subi %remaining, %one : i32
    cf.br ^header(%next, %left : !tt.ptr<f32>, i32)
  ^exit:
    tt.return
  }

  // The same successor receives two different sources. Each base constrains
  // only its own edge, even when the branch operands share an argument index.
  // CHECK-LABEL: llvm.func @write_choice
  // CHECK: %[[WO:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[WO]])
  // CHECK: %[[WO2:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[WO2]])
  // CHECK-NOT: llvm.call @__assertfail
  // CHECK: llvm.cond_br
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  tt.func @write_choice(%mem: i64, %peer: i32, %other: i32, %offset: i64, %pick: i1, %active: i1, %value: f32) {
    %a = "tle.remote_pointers"(%mem, %peer, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    %b = "tle.remote_pointers"(%mem, %other, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    cf.cond_br %pick, ^join(%a : !tt.ptr<f32>), ^join(%b : !tt.ptr<f32>)
  ^join(%ptr: !tt.ptr<f32>):
    tt.store %ptr, %value, %active : !tt.ptr<f32>
    tt.return
  }

  // A loop-carried pointer switches from local to remote on the backedge.
  // CHECK-LABEL: llvm.func @switch_loop
  // CHECK: %[[RW:.*]] = llvm.mlir.constant(0 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[RW]])
  // CHECK-NOT: llvm.call @__assertfail
  // CHECK: llvm.br
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  // CHECK-NOT: llvm.call @__assertfail
  // CHECK: llvm.return
  tt.func @switch_loop(%mem: i64, %peer: i32, %offset: i64, %local: !tt.ptr<f32>, %again: i1, %active: i1) {
    %remote = "tle.remote_pointers"(%mem, %peer, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    cf.br ^loop(%local, %again : !tt.ptr<f32>, i1)
  ^loop(%ptr: !tt.ptr<f32>, %repeat: i1):
    %val = tt.load %ptr, %active : !tt.ptr<f32>
    tt.store %ptr, %val, %active : !tt.ptr<f32>
    %stop = arith.constant false
    cf.cond_br %repeat, ^loop(%remote, %stop : !tt.ptr<f32>, i1), ^done
  ^done:
    tt.return
  }

  // Zero active lanes must pass. With a partial mask only selected remote
  // lanes below the active bound depend on the remote mapping.
  // CHECK-LABEL: llvm.func @masked_choice
  // CHECK: %[[WO:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK: llvm.call @flagcxGetIntraPointerWithAccessC({{.*}}, %[[WO]])
  // CHECK-NOT: llvm.call @__assertfail
  // CHECK: llvm.cond_br
  // CHECK: llvm.select
  // CHECK: llvm.call @__assertfail
  tt.func @masked_choice(%mem: i64, %peer: i32, %offset: i64, %local: !tt.ptr<f32>, %pick: i1, %split: i32, %n: i32, %value: f32) {
    %remote = "tle.remote_pointers"(%mem, %peer, %offset) <{operandSegmentSizes = array<i32: 1, 0, 1, 1>, space = "device"}> : (i64, i32, i64) -> !tt.ptr<f32>
    %lane = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #blocked>
    %start = tt.splat %split : i32 -> tensor<128xi32, #blocked>
    %useRemote = arith.cmpi sge, %lane, %start : tensor<128xi32, #blocked>
    %r = tt.splat %remote : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %l = tt.splat %local : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %choice = arith.select %useRemote, %r, %l : tensor<128xi1, #blocked>, tensor<128x!tt.ptr<f32>, #blocked>
    cf.cond_br %pick, ^join(%choice : tensor<128x!tt.ptr<f32>, #blocked>), ^join(%l : tensor<128x!tt.ptr<f32>, #blocked>)
  ^join(%ptr: tensor<128x!tt.ptr<f32>, #blocked>):
    %end = tt.splat %n : i32 -> tensor<128xi32, #blocked>
    %active = arith.cmpi slt, %lane, %end : tensor<128xi32, #blocked>
    %vals = tt.splat %value : f32 -> tensor<128xf32, #blocked>
    %addr = tt.addptr %ptr, %lane : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    tt.store %addr, %vals, %active : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
