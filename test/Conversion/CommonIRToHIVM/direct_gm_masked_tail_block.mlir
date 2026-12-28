// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The real shape of a masked kernel: lane 0 of the tile sits at `pid * BLOCK`
// in the index space the bound `n` is written in, so the number of valid lanes
// is `n - pid * BLOCK`, not `n`. Clipping to `n` would be right only for the
// first block and would overrun every later one -- the tail block of a 4396
// element buffer at BLOCK=256 has 44 valid lanes, and `n` would say 4396.
module {
  // CHECK-LABEL: tt.func public @masked_tail
  // CHECK: %[[BOUND:.*]] = arith.index_cast %arg1 : i32 to index
  // CHECK: %[[REMAIN:.*]] = arith.subi %[[BOUND]], %{{.*}} : index
  // CHECK: %[[MIN:.*]] = arith.minsi %[[REMAIN]], %c256
  // CHECK: %[[LEN:.*]] = arith.maxsi %[[MIN]], %c0
  // CHECK: memref.reinterpret_cast %arg0 to offset: [%{{.*}}], sizes: [256], strides: [1]
  // CHECK: hivm.hir.vbrc
  // CHECK: memref.subview %{{.*}}[0] [%[[LEN]]] [1]
  // CHECK: memref.subview %{{.*}}[0] [%[[LEN]]] [1]
  // CHECK: memref.copy
  // CHECK-NOT: tt.load
  // CHECK-NOT: tile.
  tt.func public @masked_tail(%arg0: memref<?xf32, #hivm.address_space<gm>>, %n: i32) -> tensor<256xf32> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256xf32>
    %c256 = arith.constant 256 : i32
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf32, #hivm.address_space<gm>> to !tt.ptr<f32>
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %c256 : i32
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %startv = tt.splat %start : i32 -> tensor<256xi32>
    %offs = arith.addi %startv, %range : tensor<256xi32>
    %lim = tt.splat %n : i32 -> tensor<256xi32>
    %mask = arith.cmpi slt, %offs, %lim : tensor<256xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offs : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %v = tt.load %ptrs, %mask, %cst : tensor<256x!tt.ptr<f32>>
    tt.return %v : tensor<256xf32>
  }
}
