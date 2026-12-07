// Copyright 2025-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.

// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions -tritongpu-reduce-data-duplication | FileCheck %s --check-prefixes=CHECK,LEGACY
// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -tritongpu-reduce-data-duplication | FileCheck %s --check-prefix=LEGACY
// RUN: triton-opt %s -split-input-file -tritongpu-coalesce -tritongpu-remove-layout-conversions -tritongpu-reduce-data-duplication | FileCheck %s --check-prefix=LEGACY
// RUN: triton-opt %s -split-input-file -tritongpu-coalesce -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -tritongpu-reduce-data-duplication | FileCheck %s --check-prefix=LEGACY
// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions -tritongpu-coalesce -o /dev/null
// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions='enable-rlc-enhance=true' -tritongpu-coalesce -o /dev/null
// RUN: triton-opt %s -split-input-file -canonicalize='top-down=false' | FileCheck %s --check-prefix=FOLD

// set_layout can lower to a marker on an existing producer without emitting
// a convert. That producer must be an anchor, and must not be rematerialized
// in its users' preferred layout with an obsolete explicit attribute.
// CHECK-DAG: #[[$INPUT_LAYOUT:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-DAG: #[[$POINTWISE_LAYOUT:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-LABEL: tt.func @explicit_pointwise
// CHECK: arith.addf {{.*}} {tle.explicit_encoding.0 = #[[$POINTWISE_LAYOUT]]} : tensor<256xf32, #[[$POINTWISE_LAYOUT]]>
// CHECK: tt.store
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#matrix = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @explicit_pointwise(%x: tensor<256xf32, #a>, %y: tensor<256xf32, #a>, %ptr: tensor<256x!tt.ptr<f32>, #a>) {
    %xb = ttg.convert_layout %x : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %yb = ttg.convert_layout %y : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %sum = arith.addf %xb, %yb {tle.explicit_encoding.0 = #b} : tensor<256xf32, #b>
    %out = ttg.convert_layout %sum : tensor<256xf32, #b> -> tensor<256xf32, #a>
    tt.store %ptr, %out : tensor<256x!tt.ptr<f32>, #a>
    tt.return
  }

  // An inferred result follows the inputs when RLC removes the round trip.
  // CHECK-LABEL: tt.func @inferred_pointwise
  // CHECK-NOT: ttg.convert_layout
  // CHECK: %[[INFERRED:.*]] = arith.addf %arg0, %arg1 {tle.inferred_encoding.0} : tensor<256xf32, #[[$INPUT_LAYOUT]]>
  // CHECK-NEXT: tt.store %arg2, %[[INFERRED]]
  tt.func @inferred_pointwise(%x: tensor<256xf32, #a>, %y: tensor<256xf32, #a>, %ptr: tensor<256x!tt.ptr<f32>, #a>) {
    %xb = ttg.convert_layout %x : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %yb = ttg.convert_layout %y : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %sum = arith.addf %xb, %yb {tle.inferred_encoding.0} : tensor<256xf32, #b>
    %out = ttg.convert_layout %sum : tensor<256xf32, #b> -> tensor<256xf32, #a>
    tt.store %ptr, %out : tensor<256x!tt.ptr<f32>, #a>
    tt.return
  }

  // The source already pins the same encoding, so the view can use it directly.
  // FOLD-LABEL: @redundant_explicit_layout
  // FOLD: %[[SUM:.*]] = arith.addf {{.*}} {tle.explicit_encoding.0 = #[[PAIR:blocked[0-9]*]]} : tensor<256xf32, #[[PAIR]]>
  // FOLD-NEXT: tt.reshape %[[SUM]]
  tt.func @redundant_explicit_layout(%x: tensor<256xf32, #b>, %y: tensor<256xf32, #b>) -> tensor<128x2xf32, #matrix> {
    %sum = arith.addf %x, %y {tle.explicit_encoding.0 = #b} : tensor<256xf32, #b>
    %again = ttg.convert_layout %sum {tle.explicit_encoding.0 = #b} : tensor<256xf32, #b> -> tensor<256xf32, #b>
    %view = tt.reshape %again : tensor<256xf32, #b> -> tensor<128x2xf32, #matrix>
    tt.return %view : tensor<128x2xf32, #matrix>
  }

  // Bottom-up folding first moves the output request onto the histogram.
  // Folding the unmarked input conversion must preserve that result layout.
  // FOLD-LABEL: @histogram_result_layout
  // FOLD-SAME: (%[[ARG:[a-zA-Z0-9_]+]]:
  // FOLD: %[[HIST:.*]] = tt.histogram %[[ARG]] {tle.explicit_encoding.0 = #[[PAIR:blocked[0-9]*]]} : {{.*}} -> tensor<256xi32, #[[PAIR]]>
  // FOLD-NEXT: tt.return %[[HIST]]
  tt.func @histogram_result_layout(%x: tensor<256xi32, #a>) -> tensor<256xi32, #b> {
    %input = ttg.convert_layout %x : tensor<256xi32, #a> -> tensor<256xi32, #b>
    %hist = tt.histogram %input : tensor<256xi32, #b> -> tensor<256xi32, #a>
    %pinned = ttg.convert_layout %hist {tle.explicit_encoding.0 = #b} : tensor<256xi32, #a> -> tensor<256xi32, #b>
    tt.return %pinned : tensor<256xi32, #b>
  }

  // FOLD-LABEL: @all_true_load
  // FOLD-SAME: (%[[PTR:[a-zA-Z0-9_]+]]:
  // FOLD: %[[LOAD:.*]] = tt.load %[[PTR]] {tle.explicit_encoding.0 = #[[PAIR:blocked[0-9]*]], tle.explicit_memory_encoding = #[[PAIR]]} : tensor<256x!tt.ptr<i32>, #[[PAIR]]>
  // FOLD-NEXT: tt.return %[[LOAD]]
  tt.func @all_true_load(%ptr: tensor<256x!tt.ptr<i32>, #b>, %other: tensor<256xi32, #b>) -> tensor<256xi32, #b> {
    %mask = arith.constant dense<true> : tensor<256xi1, #b>
    %v = tt.load %ptr, %mask, %other {tle.explicit_encoding.0 = #b, tle.explicit_memory_encoding = #b} : tensor<256x!tt.ptr<i32>, #b>
    tt.return %v : tensor<256xi32, #b>
  }

  // Only the folded load's users requested the pair layout.
  // FOLD-LABEL: @all_false_load_shared_other
  // FOLD-NEXT: %[[OTHER:.*]] = arith.addi %arg1, %arg2 : tensor<256xi32, #[[PAIR:blocked[0-9]*]]>
  // FOLD-NEXT: %[[PINNED:.*]] = ttg.convert_layout %[[OTHER]] {tle.explicit_encoding.0 = #[[PAIR]]} : tensor<256xi32, #[[PAIR]]> -> tensor<256xi32, #[[PAIR]]>
  // FOLD-NEXT: tt.return %[[PINNED]], %[[OTHER]]
  tt.func @all_false_load_shared_other(%ptr: tensor<256x!tt.ptr<i32>, #b>, %x: tensor<256xi32, #b>, %y: tensor<256xi32, #b>) -> (tensor<256xi32, #b>, tensor<256xi32, #b>) {
    %mask = arith.constant dense<false> : tensor<256xi1, #b>
    %other = arith.addi %x, %y : tensor<256xi32, #b>
    %v = tt.load %ptr, %mask, %other {tle.explicit_encoding.0 = #b, tle.explicit_memory_encoding = #b} : tensor<256x!tt.ptr<i32>, #b>
    tt.return %v, %other : tensor<256xi32, #b>, tensor<256xi32, #b>
  }
}

// -----

// The same rule applies to slice encodings, including when the competing
// blocked layout has the same logical tensor shape.
// CHECK-DAG: #[[$SLICE_PARENT:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
// CHECK-LABEL: tt.func @explicit_slice
// CHECK: arith.addf {{.*}} {tle.explicit_encoding.0 = #ttg.slice<{dim = 0, parent = #[[$SLICE_PARENT]]}>} : tensor<256xf32, #ttg.slice<{dim = 0, parent = #[[$SLICE_PARENT]]}>>
// CHECK: tt.store
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#parent = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 0, parent = #parent}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @explicit_slice(%x: tensor<256xf32, #a>, %y: tensor<256xf32, #a>, %ptr: tensor<256x!tt.ptr<f32>, #a>) {
    %xs = ttg.convert_layout %x : tensor<256xf32, #a> -> tensor<256xf32, #slice>
    %ys = ttg.convert_layout %y : tensor<256xf32, #a> -> tensor<256xf32, #slice>
    %sum = arith.addf %xs, %ys {tle.explicit_encoding.0 = #slice} : tensor<256xf32, #slice>
    %out = ttg.convert_layout %sum : tensor<256xf32, #slice> -> tensor<256xf32, #a>
    tt.store %ptr, %out : tensor<256x!tt.ptr<f32>, #a>
    tt.return
  }
}

// -----

// Ordinary pointwise code still has its redundant layout round trip removed.
// CHECK-LABEL: tt.func @ordinary_pointwise
// CHECK-NOT: ttg.convert_layout
// CHECK: %[[SUM:.*]] = arith.addf %arg0, %arg1
// CHECK-NEXT: tt.store %arg2, %[[SUM]]
// CHECK-NEXT: tt.return
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ordinary_pointwise(%x: tensor<256xf32, #a>, %y: tensor<256xf32, #a>, %ptr: tensor<256x!tt.ptr<f32>, #a>) {
    %xb = ttg.convert_layout %x : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %yb = ttg.convert_layout %y : tensor<256xf32, #a> -> tensor<256xf32, #b>
    %sum = arith.addf %xb, %yb : tensor<256xf32, #b>
    %out = ttg.convert_layout %sum : tensor<256xf32, #b> -> tensor<256xf32, #a>
    tt.store %ptr, %out : tensor<256x!tt.ptr<f32>, #a>
    tt.return
  }
}

// -----

// Different explicit layouts on successive values are legal. A hard layout
// propagated from %sum must not override the explicit target of %out.
// CHECK-DAG: #[[$FIRST:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-DAG: #[[$SECOND:blocked[0-9]*]] = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-LABEL: tt.func @successive_explicit_layouts
// CHECK: %[[FIRST_VALUE:.*]] = arith.addf {{.*}} {tle.explicit_encoding.0 = #[[$FIRST]]} : tensor<256xf32, #[[$FIRST]]>
// CHECK: %[[SECOND_VALUE:.*]] = ttg.convert_layout %[[FIRST_VALUE]] {tle.explicit_encoding.0 = #[[$SECOND]]} : tensor<256xf32, #[[$FIRST]]> -> tensor<256xf32, #[[$SECOND]]>
// CHECK: tt.store {{.*}}, %[[FIRST_VALUE]] : tensor<256x!tt.ptr<f32>, #[[$FIRST]]>
// CHECK: tt.store {{.*}}, %[[SECOND_VALUE]] : tensor<256x!tt.ptr<f32>, #[[$SECOND]]>
#a = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @successive_explicit_layouts(%x: tensor<256xf32, #a>, %y: tensor<256xf32, #a>, %pa: tensor<256x!tt.ptr<f32>, #a>, %pb: tensor<256x!tt.ptr<f32>, #b>) {
    %sum = arith.addf %x, %y {tle.explicit_encoding.0 = #a} : tensor<256xf32, #a>
    %out = ttg.convert_layout %sum {tle.explicit_encoding.0 = #b} : tensor<256xf32, #a> -> tensor<256xf32, #b>
    tt.store %pa, %sum : tensor<256x!tt.ptr<f32>, #a>
    tt.store %pb, %out : tensor<256x!tt.ptr<f32>, #b>
    tt.return
  }
}

// -----

// Older TTGIR marked both the pointer conversion and the access as explicit.
// The direct address can be rebuilt in the layout required by the access.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 8], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 8], instrShape = [16, 8]}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#slice = #ttg.slice<{dim = 0, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // LEGACY-LABEL: tt.func @explicit_dot_operand_load
  // LEGACY: %[[PTR:.*]] = tt.addptr
  // LEGACY: tt.load %[[PTR]] {{.*}} : tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<
  tt.func @explicit_dot_operand_load(%base: !tt.ptr<bf16>) -> tensor<64x64xbf16, #dot> {
    %columns = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #slice>
    %row = tt.expand_dims %columns {axis = 0 : i32} : tensor<64xi32, #slice> -> tensor<1x64xi32, #blocked>
    %offsets = tt.broadcast %row : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %bases = tt.splat %base : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %addresses = tt.addptr %bases, %offsets : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    %ptrs = ttg.convert_layout %addresses {tle.explicit_encoding.0 = #dot} : tensor<64x64x!tt.ptr<bf16>, #blocked> -> tensor<64x64x!tt.ptr<bf16>, #dot>
    %rhs = tt.load %ptrs {tle.explicit_encoding.0 = #dot, tle.explicit_memory_encoding = #dot} : tensor<64x64x!tt.ptr<bf16>, #dot>
    tt.return %rhs : tensor<64x64xbf16, #dot>
  }

  // A second user can observe the pointer layout independently of the load.
  // LEGACY-LABEL: tt.func @shared_explicit_dot_pointer
  // LEGACY: %[[PTR:.*]] = ttg.convert_layout {{.*}} {tle.explicit_encoding.0 = #ttg.dot_op<
  // LEGACY: %[[V:.*]] = tt.load %[[PTR]]
  // LEGACY: tt.return %[[PTR]], %[[V]]
  tt.func @shared_explicit_dot_pointer(%base: !tt.ptr<bf16>, %offset: i32) -> (tensor<64x64x!tt.ptr<bf16>, #dot>, tensor<64x64xbf16, #dot>) {
    %bases = tt.splat %base : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %offsets = tt.splat %offset : i32 -> tensor<64x64xi32, #blocked>
    %addresses = tt.addptr %bases, %offsets : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    %ptrs = ttg.convert_layout %addresses {tle.explicit_encoding.0 = #dot} : tensor<64x64x!tt.ptr<bf16>, #blocked> -> tensor<64x64x!tt.ptr<bf16>, #dot>
    %values = tt.load %ptrs {tle.explicit_encoding.0 = #dot, tle.explicit_memory_encoding = #dot} : tensor<64x64x!tt.ptr<bf16>, #dot>
    tt.return %ptrs, %values : tensor<64x64x!tt.ptr<bf16>, #dot>, tensor<64x64xbf16, #dot>
  }
}
