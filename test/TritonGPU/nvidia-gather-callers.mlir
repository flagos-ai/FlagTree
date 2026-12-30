// Static test only: the condition in the second branch diverges by lane.
// RUN: triton-opt %s --nvidia-optimize-gather-rows | FileCheck %s
// RUN: triton-opt %s --convert-scf-to-cf --nvidia-optimize-gather-rows | FileCheck %s

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
!vec = tensor<64xi32, #b>
!ptrs = tensor<64x!tt.ptr<i32>, #b>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @all_lanes
  // CHECK: tt.gather {{.*}} {axis = 1 : i32
  tt.func private @all_lanes(%x: !vec) -> !vec attributes {noinline = true} {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %k = arith.constant dense<1> : !vec
    %j = arith.xori %i, %k : !vec
    %y = tt.gather %x[%j] {axis = 0 : i32} : (!vec, !vec) -> !vec
    tt.return %y : !vec
  }

  // CHECK-LABEL: @uniform_call
  // CHECK: tt.gather {{.*}} {axis = 1 : i32
  tt.func private @uniform_call(%x: !vec) -> !vec attributes {noinline = true} {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %k = arith.constant dense<2> : !vec
    %j = arith.xori %i, %k : !vec
    %y = tt.gather %x[%j] {axis = 0 : i32} : (!vec, !vec) -> !vec
    tt.return %y : !vec
  }

  // CHECK-LABEL: @partial
  // CHECK: tt.gather {{.*}} {axis = 0 : i32}
  tt.func private @partial(%x: !vec) -> !vec attributes {noinline = true} {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %k = arith.constant dense<4> : !vec
    %j = arith.xori %i, %k : !vec
    %y = tt.gather %x[%j] {axis = 0 : i32} : (!vec, !vec) -> !vec
    tt.return %y : !vec
  }

  // CHECK-LABEL: @mixed
  // CHECK: tt.gather {{.*}} {axis = 0 : i32}
  tt.func private @mixed(%x: !vec) -> !vec attributes {noinline = true} {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %k = arith.constant dense<8> : !vec
    %j = arith.xori %i, %k : !vec
    %y = tt.gather %x[%j] {axis = 0 : i32} : (!vec, !vec) -> !vec
    tt.return %y : !vec
  }

  tt.func private @forward(%x: !vec) -> !vec attributes {noinline = true} {
    %y = tt.call @mixed(%x) : (!vec) -> !vec
    tt.return %y : !vec
  }

  tt.func public @caller(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %flag: i1) {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : !vec
    %ptr = tt.splat %src : !tt.ptr<i32> -> !ptrs
    %addr = tt.addptr %ptr, %i : !ptrs, !vec
    %x = tt.load %addr : !ptrs
    %a = tt.call @all_lanes(%x) : (!vec) -> !vec
    %b = scf.if %flag -> !vec {
      %v = tt.call @uniform_call(%a) : (!vec) -> !vec
      scf.yield %v : !vec
    } else {
      scf.yield %a : !vec
    }
    %c = tt.call @mixed(%b) : (!vec) -> !vec
    %zero = arith.constant 0 : i32
    %lane = tt.elementwise_inline_asm "mov.u32 $0, %laneid;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %zero : i32 -> i32
    %first = arith.cmpi eq, %lane, %zero : i32
    %d = scf.if %first -> !vec {
      %v = tt.call @partial(%c) : (!vec) -> !vec
      %w = tt.call @forward(%v) : (!vec) -> !vec
      scf.yield %w : !vec
    } else {
      scf.yield %c : !vec
    }
    %out = tt.splat %dst : !tt.ptr<i32> -> !ptrs
    %dest = tt.addptr %out, %i : !ptrs, !vec
    tt.store %dest, %d : !ptrs
    tt.return
  }
}
