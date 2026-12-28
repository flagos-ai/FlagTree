// RUN: triton-opt %s --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The TLE frontend's own shape: tile.copy already in the IR, two block
// pointers carried by one loop, and a copy sitting inside the conditional
// branch that advances them. This is matmul_double_buffer reduced to its
// addressing.
//
// The copy inside the branch is the part the fixed-movement model could never
// serve. Its pointer is two advances off the loop argument, one of which only
// happens on some trips -- but with the offsets carried, that is just an add
// on top of a block argument, resolved where the copy sits.
module {
  tt.func public @double_buffer(%arg0: memref<?xf16, #hivm.address_space<gm>>, %flag: i1) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %lb = arith.constant 0 : i32
    %ub = arith.constant 4 : i32
    %st = arith.constant 1 : i32
    %buf0 = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %buf1 = tile.alloc {space = 1 : i64} : <[128, 128], f16, l1>
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %bp = tt.make_tensor_ptr %ptr, [%c1024_i64, %c1024_i64], [%c1024_i64, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %r = scf.for %i = %lb to %ub step %st iter_args(%p = %bp) -> (!tt.ptr<tensor<128x128xf16>>) : i32 {
      %next = tt.advance %p, [%c0_i32, %c128_i32] : <tensor<128x128xf16>>
      tile.copy %next -> %buf1 : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
      %maybe = scf.if %flag -> (!tt.ptr<tensor<128x128xf16>>) {
        %again = tt.advance %next, [%c0_i32, %c128_i32] : <tensor<128x128xf16>>
        tile.copy %again -> %buf0 : !tt.ptr<tensor<128x128xf16>>, !tile.buf<[128, 128], f16, l1>
        scf.yield %again : !tt.ptr<tensor<128x128xf16>>
      } else {
        scf.yield %next : !tt.ptr<tensor<128x128xf16>>
      }
      scf.yield %maybe : !tt.ptr<tensor<128x128xf16>>
    }
    tt.return
  }
}

// CHECK-LABEL: @double_buffer
// CHECK-DAG: %[[C0:[^ ]*]] = arith.constant 0 : i32
// CHECK-DAG: %[[C128:[^ ]*]] = arith.constant 128 : i32

// The pointer iter arg survives the rewrite as dead weight -- the canonicalizer
// that runs after this pass drops it -- but the offsets are what the reads use.
// CHECK: scf.for
// CHECK-SAME: %[[ROW:[^ ]*]] = %[[C0]], %[[COL:[^ ]*]] = %[[C0]]

// The unconditional step, and the view the first copy reads through.
// CHECK: %[[ONE:[^ ]*]] = arith.addi %[[COL]], %[[C128]]
// CHECK: memref.reinterpret_cast %arg0 to offset:
// CHECK: memref.copy

// Inside the branch: two steps along, resolved from the same carried offset.
// CHECK: scf.if
// CHECK: %[[TWO:[^ ]*]] = arith.addi %[[ONE]], %[[C128]]
// CHECK: memref.reinterpret_cast %arg0 to offset:
// CHECK: memref.copy

// CHECK-NOT: tile.copy
