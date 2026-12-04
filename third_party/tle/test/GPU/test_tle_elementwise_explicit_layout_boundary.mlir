// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=4 enable-source-remat=false' | FileCheck %s
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize -tritongpu-remove-layout-conversions='enable-rlc-enhance=false' -canonicalize | FileCheck %s --check-prefix=PACKED
// RUN: triton-opt %s -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -canonicalize | FileCheck %s --check-prefix=PACKED
// RUN: triton-opt %S/Inputs/packed-transpose.ttir -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize | FileCheck %s --check-prefixes=VIEW,TRANSPOSE
// RUN: triton-opt %S/Inputs/packed-reshape.ttir -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize | FileCheck %s --check-prefixes=VIEW,RESHAPE
// RUN: triton-opt %S/Inputs/packed-reshape-two-requests.ttir -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize -tritongpu-remove-layout-conversions='enable-rlc-enhance=false' -canonicalize | FileCheck %s --check-prefix=TWO
// RUN: triton-opt %S/Inputs/packed-reshape-two-requests.ttir -convert-triton-to-tritongpu='target=cuda:90 num-warps=4' -canonicalize -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -canonicalize | FileCheck %s --check-prefix=TWO

// Keep the explicit pair layout on the SSA path from set_layout through the
// view to the packed asm. The store has a competing layout in both kernels.
// VIEW: [[PAIR2D:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
// VIEW: %[[INPUT:[a-zA-Z0-9_]+]] = {{.*}}tle.explicit_encoding.0 = [[PAIR2D]]
// TRANSPOSE: %[[RESULT:[a-zA-Z0-9_]+]] = tt.trans %[[INPUT]]
// RESHAPE: %[[RESULT:[a-zA-Z0-9_]+]] = tt.reshape %[[INPUT]]
// VIEW: tt.elementwise_inline_asm {{.*}}packed_element = 2 {{.*}} %[[RESULT]] :

// One reshape feeds both the scalar store and the packed asm. The packed
// request must survive canonicalization even when the store's request is first.
// TWO-DAG: [[$SINGLE:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// TWO-DAG: [[$PAIR:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// TWO-LABEL: tt.func public @two_requests
// TWO-DAG: %[[INPUT:[a-zA-Z0-9_]+]] = {{.*}}tle.explicit_encoding.0 = [[$PAIR]]
// TWO-DAG: tt.store {{.*}} {tle.explicit_memory_encoding = [[$SINGLE]]} : tensor<256x!tt.ptr<i32>, [[$SINGLE]]>
// TWO: tt.elementwise_inline_asm {{.*}}packed_element = 2 {{.*}} %[[INPUT]], {{.*}} : tensor<256xi32, [[$PAIR]]>, tensor<256xi32, [[$PAIR]]> -> tensor<256xi32, [[$PAIR]]>

// The transpose and pointer consumers constrain independent edges of one
// computed index. Encoded tensor types alone do not make addptr legal.
#source = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#transpose = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#single = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#pair = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module {
  // CHECK-LABEL: tt.func @shared_index_addptr
  tt.func @shared_index_addptr(%input: !tt.ptr<i32>, %out: !tt.ptr<i32>, %offset: i32) {
    %range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %row = tt.expand_dims %range {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %matrix = tt.broadcast %row : tensor<1x128xi32> -> tensor<2x128xi32>
    %base = tt.splat %offset : i32 -> tensor<2x128xi32>
    %index = arith.addi %matrix, %base : tensor<2x128xi32>
    %pointer = tt.splat %input : !tt.ptr<i32> -> tensor<2x128x!tt.ptr<i32>>
    %address = tt.addptr %pointer, %index : tensor<2x128x!tt.ptr<i32>>, tensor<2x128xi32>
    %hinted = tle.gpu.set_layout %address {target_encoding = #source} : tensor<2x128x!tt.ptr<i32>> -> tensor<2x128x!tt.ptr<i32>>
    %value = tt.load %hinted : tensor<2x128x!tt.ptr<i32>>
    %trans = tt.trans %index {order = array<i32: 1, 0>} : tensor<2x128xi32> -> tensor<128x2xi32>
    %other = tle.gpu.set_layout %trans {target_encoding = #transpose} : tensor<128x2xi32> -> tensor<128x2xi32>
    %op = tt.splat %out : !tt.ptr<i32> -> tensor<128x2x!tt.ptr<i32>>
    // CHECK: ttg.convert_layout
    // CHECK: tt.addptr
    // CHECK-NOT: unrealized_conversion_cast
    // CHECK: tt.store
    tt.store %op, %other : tensor<128x2x!tt.ptr<i32>>
    // Keep the pointer edge observable too.
    %outp = tt.splat %out : !tt.ptr<i32> -> tensor<2x128x!tt.ptr<i32>>
    tt.store %outp, %value : tensor<2x128x!tt.ptr<i32>>
    tt.return
  }

  // The assembly copies the second register into both outputs. With two
  // consecutive elements per thread, limit=2 and shift=0 select indices 0,1.
  // PACKED-DAG: [[$PAIR:#[a-zA-Z0-9_]+]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
  // PACKED-LABEL: tt.func @packed_layout
  tt.func @packed_layout(%out: !tt.ptr<i32>, %limit: i32, %shift: i32) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %s = tt.splat %shift : i32 -> tensor<256xi32>
    %sum = arith.addi %r, %s : tensor<256xi32>
    %input = tle.gpu.set_layout %sum {target_encoding = #pair} : tensor<256xi32> -> tensor<256xi32>
    // PACKED: tt.elementwise_inline_asm {{.*}} : tensor<256xi32, [[$PAIR]]> -> tensor<256xi32, [[$PAIR]]>
    %pair = tt.elementwise_inline_asm "mov.b32 $0, $3; mov.b32 $1, $3;" {constraints = "=r,=r,r,r", packed_element = 2 : i32, pure = true} %input : tensor<256xi32> -> tensor<256xi32>
    %bound = tt.splat %limit : i32 -> tensor<256xi32>
    %mask = arith.cmpi slt, %pair, %bound : tensor<256xi32>
    %value = arith.constant dense<5> : tensor<256xi32>
    %stored = tle.gpu.set_layout %value {target_encoding = #single} : tensor<256xi32> -> tensor<256xi32>
    %base = tt.splat %out : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %addr = tt.addptr %base, %r : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    tt.store %addr, %stored, %mask : tensor<256x!tt.ptr<i32>>
    tt.return
  }

  // Combining the conversions and folding the result into make_range must
  // carry the outer request through both rewrites.
  // PACKED-LABEL: tt.func @nested_packed_layout
  tt.func @nested_packed_layout(%out: !tt.ptr<i32>, %limit: i32) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %first = tle.gpu.set_layout %r {target_encoding = #single} : tensor<256xi32> -> tensor<256xi32>
    %input = tle.gpu.set_layout %first {target_encoding = #pair} : tensor<256xi32> -> tensor<256xi32>
    // PACKED: tt.elementwise_inline_asm {{.*}} : tensor<256xi32, [[$PAIR]]> -> tensor<256xi32, [[$PAIR]]>
    %pair = tt.elementwise_inline_asm "mov.b32 $0, $3; mov.b32 $1, $3;" {constraints = "=r,=r,r,r", packed_element = 2 : i32, pure = true} %input : tensor<256xi32> -> tensor<256xi32>
    %bound = tt.splat %limit : i32 -> tensor<256xi32>
    %mask = arith.cmpi slt, %pair, %bound : tensor<256xi32>
    %value = arith.constant dense<5> : tensor<256xi32>
    %stored = tle.gpu.set_layout %value {target_encoding = #single} : tensor<256xi32> -> tensor<256xi32>
    %base = tt.splat %out : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
    %addr = tt.addptr %base, %r : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    tt.store %addr, %stored, %mask : tensor<256x!tt.ptr<i32>>
    tt.return
  }
}
