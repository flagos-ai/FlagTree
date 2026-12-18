// RUN: triton-opt %s -split-input-file -inline -canonicalize -verify-each | FileCheck %s
// RUN: triton-opt %s -split-input-file -test-print-alignment -verify-each | FileCheck %s --check-prefix=AXIS

module {
  // A callee promise belongs to each call operand, including when the caller
  // also reads the same pointer without that promise.
  // CHECK-LABEL: tt.func public @pointer_hints
  // CHECK-SAME: (%[[PTR:.*]]: !tt.ptr<i32>, %[[OTHER:.*]]: !tt.ptr<i32>)
  tt.func public @pointer_hints(%pointer: !tt.ptr<i32>, %other: !tt.ptr<i32>) {
    // CHECK: tt.load %[[PTR]]
    %unused = tt.load %pointer {isVolatile = true} : !tt.ptr<i32>
    // CHECK: %[[HINTED:.*]] = tt.bitcast %[[PTR]] {tt.divisibility = 256 : i32}
    // CHECK: tt.load %[[HINTED]]
    %first = tt.call @nested_pointer(%pointer) : (!tt.ptr<i32>) -> i32
    // CHECK: %[[OTHER_HINTED:.*]] = tt.bitcast %[[OTHER]] {tt.divisibility = 256 : i32}
    // CHECK: tt.load %[[OTHER_HINTED]]
    %second = tt.call @promised_pointer(%other) : (!tt.ptr<i32>) -> i32
    tt.return
  }
  tt.func private @nested_pointer(%pointer: !tt.ptr<i32>) -> i32 attributes {noinline = false} {
    %value = tt.call @promised_pointer(%pointer) : (!tt.ptr<i32>) -> i32
    tt.return %value : i32
  }
  tt.func private @promised_pointer(%pointer: !tt.ptr<i32> {tt.divisibility = 256 : i32}) -> i32 attributes {noinline = false} {
    %value = tt.load %pointer {isVolatile = true} : !tt.ptr<i32>
    tt.return %value : i32
  }
  // CHECK-NOT: tt.func private
}

// -----

module {
  // CHECK-LABEL: tt.func public @integer_hints
  // CHECK-SAME: (%[[VALUE:.*]]: i64, %[[OUTPUT:.*]]: !tt.ptr<i64>)
  tt.func public @integer_hints(%value: i64, %output: !tt.ptr<i64>) {
    // CHECK: %[[HINTED:.*]] = tt.bitcast %[[VALUE]] {tt.divisibility = 256 : i32}
    // CHECK: tt.store %[[OUTPUT]], %[[HINTED]]
    %result = tt.call @promised_integer(%value) : (i64) -> i64
    tt.store %output, %result : !tt.ptr<i64>
    tt.return
  }
  tt.func private @promised_integer(%value: i64 {tt.divisibility = 256 : i32}) -> i64 attributes {noinline = false} {
    tt.return %value : i64
  }
  // CHECK-NOT: tt.func private
}

// -----

module {
  // CHECK-LABEL: tt.func public @tensor_hints
  // CHECK-SAME: (%[[VALUE:.*]]: tensor<128xi32>, %[[OUTPUT:.*]]: tensor<128x!tt.ptr<i32>>)
  tt.func public @tensor_hints(%value: tensor<128xi32>, %output: tensor<128x!tt.ptr<i32>>) {
    // CHECK: %[[HINTED:.*]] = tt.bitcast %[[VALUE]] {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<8> : tensor<1xi32>, tt.divisibility = dense<8> : tensor<1xi32>}
    // CHECK: tt.store %[[OUTPUT]], %[[HINTED]]
    %result = tt.call @promised_tensor(%value) : (tensor<128xi32>) -> tensor<128xi32>
    tt.store %output, %result : tensor<128x!tt.ptr<i32>>
    tt.return
  }
  tt.func private @promised_tensor(%value: tensor<128xi32> {tt.divisibility = dense<8> : tensor<1xi32>, tt.contiguity = dense<8> : tensor<1xi32>, tt.constancy = dense<1> : tensor<1xi32>}) -> tensor<128xi32> attributes {noinline = false} {
    tt.return %value : tensor<128xi32>
  }
  // CHECK-NOT: tt.func private
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!buf = !ttg.memdesc<64xi32, #shared, #ttg.shared_memory, mutable>
module {
  tt.func public @forward(%buf: !buf, %stage: i32, %val: f32) {
    tt.call @consume(%buf, %stage, %val) : (!buf, i32, f32) -> ()
    tt.return
  }
  // AXIS-LABEL: tt.func private @consume(
  // AXIS-SAME: %{{.*}}: !ttg.memdesc<64xi32, #{{[^,]+}}, #{{[^,]+}}, mutable>,
  // AXIS-SAME: %{{[^:]+}}: i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64},
  // AXIS-SAME: %{{[^:]+}}: f32)
  tt.func private @consume(%buf: !buf, %stage: i32, %val: f32) {
    tt.return
  }
}

// -----

!block_ptr = !tt.ptr<tensor<8xi32>>
module {
  // CHECK-LABEL: tt.func public @block_pointer_hints
  // CHECK-SAME: (%[[BLOCK:.*]]: !tt.ptr<tensor<8xi32>>)
  // CHECK-NOT: tt.bitcast
  // CHECK: tt.return %[[BLOCK]]
  tt.func public @block_pointer_hints(%ptr: !block_ptr) -> !block_ptr {
    %result = tt.call @pass_block(%ptr) : (!block_ptr) -> !block_ptr
    tt.return %result : !block_ptr
  }
  tt.func private @pass_block(%ptr: !block_ptr {tt.divisibility = 16 : i64}) -> !block_ptr {
    tt.return %ptr : !block_ptr
  }
  // CHECK-NOT: tt.func private
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#slot = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
!buffer = !ttg.memdesc<2x64xi32, #shared, #smem, mutable>
!view = !ttg.memdesc<64xi32, #slot, #smem, mutable>

module {
  // CHECK-LABEL: tt.func public @memdesc_hints
  tt.func public @memdesc_hints(%stage: i32) -> !view {
    // CHECK: %[[BUF:.*]] = ttg.local_alloc
    // CHECK-NOT: tt.bitcast
    // CHECK: %[[SLOT:.*]] = ttg.memdesc_index %[[BUF]][
    // CHECK: tt.return %[[SLOT]]
    %buf = ttg.local_alloc : () -> !buffer
    %slot = tt.call @get_slot(%buf, %stage) : (!buffer, i32) -> !view
    tt.return %slot : !view
  }
  tt.func private @get_slot(%buf: !buffer {tt.divisibility = 1 : i64, tt.contiguity = 1 : i64, tt.constancy = 1 : i64}, %stage: i32) -> !view {
    %slot = ttg.memdesc_index %buf[%stage] : !buffer -> !view
    tt.return %slot : !view
  }
  // CHECK-NOT: tt.func private
}
