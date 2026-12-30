// RUN: triton-opt %s -test-tritonhcugpu-membar -verify-each | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx942"} {
  // CHECK-LABEL: @forwarded_wait
  tt.func @forwarded_wait(%initial: !ttg.async.token) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    %wait = ttg.async_wait %initial {num = 0 : i32}
    cf.br ^read(%wait : !ttg.async.token)
  ^read(%token: !ttg.async.token):
    // CHECK: ttg.local_load {{.*}} {ttg.hcug.syncedViaAsyncWait = true}
    %tile = ttg.local_load %buf token %token : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @loop_and_mixed_tokens
  tt.func @loop_and_mixed_tokens(%initial: !ttg.async.token, %repeat: i1) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    %wait = ttg.async_wait %initial {num = 0 : i32}
    cf.cond_br %repeat, ^loop(%wait : !ttg.async.token), ^exit(%initial : !ttg.async.token)
  ^loop(%carried: !ttg.async.token):
    // CHECK: ttg.local_load {{.*}} {ttg.hcug.syncedViaAsyncWait = false}
    %tile = ttg.local_load %buf token %carried : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32, #blocked>
    cf.cond_br %repeat, ^loop(%carried : !ttg.async.token), ^exit(%wait : !ttg.async.token)
  ^exit(%token: !ttg.async.token):
    // CHECK: ttg.local_load {{.*}} {ttg.hcug.syncedViaAsyncWait = false}
    %last = ttg.local_load %buf token %token : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32, #blocked>
    tt.return
  }
}
