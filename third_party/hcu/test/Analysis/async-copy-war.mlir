// RUN: triton-opt %s -test-tritonhcugpu-membar | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
  // CHECK-LABEL: @reuse_after_async_wait
  tt.func @reuse_after_async_wait(%A: !tt.ptr<f32>, %offsets: tensor<16x64xi32, #blocked>, %out: tensor<16x64x!tt.ptr<f32>, #blocked>) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<16x64xf32, #shared, #smem, mutable>
    %copy = hcug.buffer_load_to_local %A[%offsets] into %buf {contiguity = 1 : i32} : <f32>[tensor<16x64xi32, #blocked>] -> <16x64xf32, #shared, #smem, mutable>
    %wait = hcug.async_wait %copy {num_inst = 0 : i32}
    ttg.local_barrier
    %value = ttg.local_load %buf token %wait : !ttg.memdesc<16x64xf32, #shared, #smem, mutable> -> tensor<16x64xf32, #blocked>
    tt.store %out, %value : tensor<16x64x!tt.ptr<f32>, #blocked>
    // The preceding wait protects RAW only. A second copy must wait for all
    // waves to finish reading the reused tile (WAR).
    // CHECK: ttg.local_load
    // CHECK: tt.store
    // CHECK-NEXT: ttg.local_barrier
    // CHECK-NEXT: {{.*}}hcug.buffer_load_to_local
    %copy2 = hcug.buffer_load_to_local %A[%offsets] into %buf {contiguity = 1 : i32} : <f32>[tensor<16x64xi32, #blocked>] -> <16x64xf32, #shared, #smem, mutable>
    %wait2 = hcug.async_wait %copy2 {num_inst = 0 : i32}
    ttg.local_barrier
    %value2 = ttg.local_load %buf token %wait2 : !ttg.memdesc<16x64xf32, #shared, #smem, mutable> -> tensor<16x64xf32, #blocked>
    tt.store %out, %value2 : tensor<16x64x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // CHECK-LABEL: @copy_next_before_read
  tt.func @copy_next_before_read(%A: !tt.ptr<f16>, %offsets: tensor<16x64xi32, #blocked>,
                                %out: tensor<16x64x!tt.ptr<f16>, #blocked>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x16x64xf16, #shared, #smem, mutable>
    %first = ttg.memdesc_index %buf[%zero] : !ttg.memdesc<2x16x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %init = hcug.buffer_load_to_local %A[%offsets] into %first {contiguity = 2 : i32} : <f16>[tensor<16x64xi32, #blocked>] -> <16x64xf16, #shared, #smem, mutable>
    %initial = ttg.async_commit_group tokens %init
    cf.br ^header(%zero, %zero, %first, %initial : i32, i32, !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, !ttg.async.token)
  ^header(%iv: i32, %slot: i32, %current: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, %token: !ttg.async.token):
    %keep_going = arith.cmpi slt, %iv, %two : i32
    cf.cond_br %keep_going, ^body, ^exit
  ^body:
    // CHECK: hcug.async_wait
    // CHECK-NEXT: ttg.local_barrier
    %wait = hcug.async_wait %token {num_inst = 0 : i32}
    %step = arith.addi %slot, %one : i32
    %fits = arith.cmpi slt, %step, %two : i32
    %next = arith.select %fits, %step, %zero : i32
    %dest = ttg.memdesc_index %buf[%next] : !ttg.memdesc<2x16x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    // CHECK: hcug.buffer_load_to_local
    // CHECK-NEXT: {{.*}}ttg.async_commit_group
    // CHECK-NEXT: {{.*}}ttg.local_load
    %copy = hcug.buffer_load_to_local %A[%offsets] into %dest {contiguity = 2 : i32} : <f16>[tensor<16x64xi32, #blocked>] -> <16x64xf16, #shared, #smem, mutable>
    %commit = ttg.async_commit_group tokens %copy
    %value = ttg.local_load %current token %wait : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.store %out, %value : tensor<16x64x!tt.ptr<f16>, #blocked>
    %iv_next = arith.addi %iv, %one : i32
    cf.br ^header(%iv_next, %next, %dest, %commit : i32, i32, !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, !ttg.async.token)
  ^exit:
    tt.return
  }

  // CHECK-LABEL: @copy_same_before_read
  tt.func @copy_same_before_read(%A: !tt.ptr<f16>, %offsets: tensor<16x64xi32, #blocked>,
                                %out: tensor<16x64x!tt.ptr<f16>, #blocked>) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %first = hcug.buffer_load_to_local %A[%offsets] into %buf {contiguity = 2 : i32} : <f16>[tensor<16x64xi32, #blocked>] -> <16x64xf16, #shared, #smem, mutable>
    %wait = hcug.async_wait %first {num_inst = 0 : i32}
    // CHECK: hcug.async_wait
    // CHECK-NEXT: ttg.local_barrier
    // CHECK-NEXT: {{.*}}hcug.buffer_load_to_local
    // CHECK-NEXT: ttg.local_barrier
    // CHECK-NEXT: {{.*}}ttg.local_load
    %second = hcug.buffer_load_to_local %A[%offsets] into %buf {contiguity = 2 : i32} : <f16>[tensor<16x64xi32, #blocked>] -> <16x64xf16, #shared, #smem, mutable>
    %value = ttg.local_load %buf token %wait : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.store %out, %value : tensor<16x64x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
