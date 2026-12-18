// REQUIRES: flagtree-common-ir
// RUN: triton-opt %s --convert-common-ir-to-ttgir | FileCheck %s --implicit-check-not=tile. --implicit-check-not=builtin.unrealized_conversion_cast

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#shared2d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared_reshaped = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [1, 0]], block = []}, alignment = 16>

module {
  // CHECK-LABEL: tt.func private @read
  // CHECK-SAME: %[[ARG:.*]]: !ttg.memdesc<16xf32, #shared, #smem, mutable>
  // CHECK: ttg.local_load %[[ARG]]
  tt.func private @read(%buf: !tile.buf<[16], f32, shared>) -> tensor<16xf32> {
    %desc = builtin.unrealized_conversion_cast %buf : !tile.buf<[16], f32, shared> to !ttg.memdesc<16xf32, #shared, #smem, mutable>
    %value = ttg.local_load %desc : !ttg.memdesc<16xf32, #shared, #smem, mutable> -> tensor<16xf32>
    tt.return %value : tensor<16xf32>
  }

  // CHECK-LABEL: tt.func public @call_and_capture
  // CHECK: %[[BUF:.*]] = ttg.local_alloc
  // CHECK: tt.call @read(%[[BUF]]) : (!ttg.memdesc<16xf32, #shared, #smem, mutable>)
  // CHECK: ttg.warp_specialize(%[[BUF]])
  // CHECK: partition0(%[[PART:.*]]: !ttg.memdesc<16xf32, #shared, #smem, mutable>)
  // CHECK: ttg.local_load %[[PART]]
  tt.func public @call_and_capture() {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], f32, shared>
    %value = tt.call @read(%buf) : (!tile.buf<[16], f32, shared>) -> tensor<16xf32>
    ttg.warp_specialize(%buf)
    default {
      ttg.warp_yield
    }
    partition0(%arg: !tile.buf<[16], f32, shared>) num_warps(4) {
      %tensor = tile.to_tensor %arg : <[16], f32, shared> -> tensor<16xf32>
      ttg.warp_return
    } : (!tile.buf<[16], f32, shared>) -> ()
    tt.return
  }

  // CHECK-LABEL: tt.func private @consume_slot
  // CHECK-SAME: %{{[^:]+}}: !ttg.memdesc<16xf32, #shared, #smem, mutable>
  tt.func private @consume_slot(%slot: !tile.buf<[16], f32, shared>) attributes {noinline = true} {
    tt.return
  }

  // CHECK-LABEL: tt.func public @call_with_slot
  // CHECK: %[[SLOT:[^ ]+]] = ttg.memdesc_index
  // CHECK: tt.call @consume_slot(%[[SLOT]]) : (!ttg.memdesc<16xf32, #shared, #smem, mutable>) -> ()
  tt.func public @call_with_slot() {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared2d} : <[2, 16], f32, shared>
    %c0 = arith.constant 0 : index
    %slot = tile.subview %buf[%c0, %c0] [[16]] [[1]] {tle.gpu_layout = #shared}
      : <[2, 16], f32, shared> -> <[16], f32, shared>
    tt.call @consume_slot(%slot) : (!tile.buf<[16], f32, shared>) -> ()
    tt.return
  }

  // CHECK-LABEL: tt.func public @alias_view
  // CHECK: %[[BASE:.*]] = ttg.local_alloc
  // CHECK-NOT: ttg.local_alloc
  // CHECK: %[[VIEW:.*]] = tle.memdesc_alias %[[BASE]] {offset_bytes = 16 : i64}
  // CHECK-NOT: ttg.local_alloc
  // CHECK: ttg.local_load %[[VIEW]]
  tt.func public @alias_view() -> tensor<8xi16> {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[32], i8, shared>
    %base = tile.to_tensor %buf : <[32], i8, shared> -> !ttg.memdesc<32xi8, #shared, #smem, mutable>
    %view = tle.memdesc_alias %base {offset_bytes = 16 : i64} : !ttg.memdesc<32xi8, #shared, #smem, mutable> -> !ttg.memdesc<8xi16, #shared, #smem, mutable>
    %alias = builtin.unrealized_conversion_cast %view : !ttg.memdesc<8xi16, #shared, #smem, mutable> to !tile.buf<[8], i16, shared>
    %value = tile.to_tensor %alias : <[8], i16, shared> -> tensor<8xi16>
    tt.return %value : tensor<8xi16>
  }

  // CHECK-LABEL: tt.func public @reshape_view
  // CHECK: %[[BASE:.*]] = ttg.local_alloc
  // CHECK-NOT: ttg.local_alloc
  // CHECK: %[[VIEW:.*]] = ttg.memdesc_reshape %[[BASE]]
  // CHECK-NOT: ttg.local_alloc
  // CHECK: "tle.local_pointers"(%[[VIEW]])
  tt.func public @reshape_view() -> tensor<2x8xf32> {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], f32, shared>
    %reshaped = tile.reshape %buf {tle.gpu_layout = #shared_reshaped} : <[16], f32, shared> -> <[2, 8], f32, shared>
    %reshaped_desc = tile.to_tensor %reshaped : <[2, 8], f32, shared> -> !ttg.memdesc<2x8xf32, #shared_reshaped, #smem, mutable>
    %ptrs = "tle.local_pointers"(%reshaped_desc) : (!ttg.memdesc<2x8xf32, #shared_reshaped, #smem, mutable>) -> tensor<2x8x!tt.ptr<f32, 3>>
    %value = tt.load %ptrs : tensor<2x8x!tt.ptr<f32, 3>>
    tt.return %value : tensor<2x8xf32>
  }

  // CHECK-LABEL: tt.func private @consume_views
  // CHECK-SAME: !ttg.memdesc<2x8xf32, #[[LAYOUT:[^,]+]], #smem, mutable>
  // CHECK-SAME: !ttg.memdesc<8xf32, #shared, #smem, mutable>
  tt.func private @consume_views(%matrix: !tile.buf<[2, 8], f32, shared>, %row: !tile.buf<[8], f32, shared>) attributes {noinline = true} {
    tt.return
  }

  // CHECK-LABEL: tt.func private @consume_flat
  // CHECK-SAME: %[[ARG:.*]]: !ttg.memdesc<16xf32,
  // CHECK: ttg.local_load %[[ARG]]
  tt.func private @consume_flat(%flat: !tile.buf<[16], f32, shared>) attributes {noinline = true} {
    %value = tile.to_tensor %flat : <[16], f32, shared> -> tensor<16xf32>
    tt.return
  }

  // Infer the call operands before lowering the mixed chain, then map the
  // captured reshape before visiting the view inside the partition.
  // CHECK-LABEL: tt.func public @mixed_views
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc
  // CHECK: %[[STAGE:.*]] = ttg.memdesc_index %[[ALLOC]][
  // CHECK: %[[MATRIX:.*]] = ttg.memdesc_reshape %[[STAGE]]
  // CHECK-SAME: -> !ttg.memdesc<2x8xf32, #[[LAYOUT]], #smem, mutable>
  // CHECK: %[[ROW:.*]] = ttg.memdesc_index %[[MATRIX]][
  // CHECK: tt.call @consume_views(%[[MATRIX]], %[[ROW]])
  // CHECK: ttg.warp_specialize(%[[MATRIX]])
  // CHECK: partition0(%[[CAPTURE:.*]]: !ttg.memdesc<2x8xf32, #[[LAYOUT]], #smem, mutable>)
  // CHECK: %[[FLAT:.*]] = ttg.memdesc_reshape %[[CAPTURE]]
  // CHECK: tt.call @consume_flat(%[[FLAT]])
  tt.func public @mixed_views() {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared2d} : <[2, 16], f32, shared>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %stage = tile.subview %buf[%c1, %c0] [[16]] [[1]] {tle.gpu_layout = #shared}
      : <[2, 16], f32, shared> -> <[16], f32, shared>
    %matrix = tile.reshape %stage : <[16], f32, shared> -> <[2, 8], f32, shared>
    %row = tile.subview %matrix[%c1, %c0] [[8]] [[1]] {tle.gpu_layout = #shared}
      : <[2, 8], f32, shared> -> <[8], f32, shared>
    tt.call @consume_views(%matrix, %row) : (!tile.buf<[2, 8], f32, shared>, !tile.buf<[8], f32, shared>) -> ()
    ttg.warp_specialize(%matrix)
    default {
      ttg.warp_yield
    }
    partition0(%arg: !tile.buf<[2, 8], f32, shared>) num_warps(4) {
      %flat = tile.reshape %arg : <[2, 8], f32, shared> -> <[16], f32, shared>
      tt.call @consume_flat(%flat) : (!tile.buf<[16], f32, shared>) -> ()
      ttg.warp_return
    } : (!tile.buf<[2, 8], f32, shared>) -> ()
    tt.return
  }
}
