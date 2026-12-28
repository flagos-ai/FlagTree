// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis --canonicalize -split-input-file %s | FileCheck %s --check-prefix=FOLD

// One signed i32 offset stays i32 when converting bytes to f32 elements.
// CHECK-LABEL: tt.func public @single_i32
// CHECK-NOT: arith.extsi
// CHECK: arith.divsi {{.*}} : tensor<4xi32>
// CHECK: tt.addptr {{.*}} : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
// FOLD-LABEL: tt.func public @single_i32
module {
  tt.func public @single_i32(%base: !tt.ptr<i8>, %bytes: tensor<4xi32> {tt.divisibility = 4 : i32}) -> tensor<4xf32> {
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %bytep = tt.addptr %p, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %fp = tt.bitcast %bytep : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %fp : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }
}

// -----

// Signed boundary values and negative offsets divide with truncation to zero.
// CHECK-LABEL: tt.func public @signed_boundaries
// CHECK: arith.divsi {{.*}} : tensor<4xi32>
// FOLD-LABEL: tt.func public @signed_boundaries
// FOLD: arith.constant dense<[-536870912, -1, 0, 536870911]> : tensor<4xi32>
module {
  tt.func public @signed_boundaries(%base: !tt.ptr<i8>) -> tensor<4xf32> {
    %bytes = arith.constant dense<[-2147483648, -4, 0, 2147483644]> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %bytep = tt.addptr %p, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %fp = tt.bitcast %bytep : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %fp : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }
}

// -----

// Two i32 additions may form a byte displacement outside the i32 range.
// CHECK-LABEL: tt.func public @wide_sum
// CHECK: arith.addi {{.*}} : tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
// FOLD-LABEL: tt.func public @wide_sum
// FOLD: arith.constant dense<[536870912, -536870912, 536870912, -536870913]> : tensor<4xi64>
module {
  tt.func public @wide_sum(%base: !tt.ptr<i8>) -> tensor<4xf32> {
    %a = arith.constant dense<[1073741824, -1073741824, 2147483644, -2147483648]> : tensor<4xi32>
    %b = arith.constant dense<[1073741824, -1073741824, 4, -4]> : tensor<4xi32>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %pa = tt.addptr %p, %a : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %pb = tt.addptr %pa, %b : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %fp = tt.bitcast %pb : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %fp : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }
}

// -----

// An original i64 offset must retain its high bits.
// CHECK-LABEL: tt.func public @wide_input
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
// FOLD-LABEL: tt.func public @wide_input
// FOLD: arith.constant dense<[274877906944, -274877906944, 536870912, -536870912]> : tensor<4xi64>
module {
  tt.func public @wide_input(%base: !tt.ptr<i8>) -> tensor<4xf32> {
    %bytes = arith.constant dense<[1099511627776, -1099511627776, 2147483648, -2147483648]> : tensor<4xi64>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %bytep = tt.addptr %p, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi64>
    %fp = tt.bitcast %bytep : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %fp : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }
}

// -----

// Unsigned extensions can exceed signed i32 even before byte scaling.
// CHECK-LABEL: tt.func public @unsigned_extension
// CHECK: arith.extui {{.*}} : tensor<4xi32> to tensor<4xi64>
// CHECK: arith.divsi {{.*}} : tensor<4xi64>
// FOLD-LABEL: tt.func public @unsigned_extension
// FOLD: arith.constant dense<[4294967295, 2147483648, 0, 2147483647]> : tensor<4xi64>
module {
  tt.func public @unsigned_extension(%base: !tt.ptr<i8>) -> tensor<4xf32> {
    %bits = arith.constant dense<[-1, -2147483648, 0, 2147483647]> : tensor<4xi32>
    %wide = arith.extui %bits : tensor<4xi32> to tensor<4xi64>
    %four = arith.constant dense<4> : tensor<4xi64>
    %bytes = arith.muli %wide, %four : tensor<4xi64>
    %p = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %bytep = tt.addptr %p, %bytes : tensor<4x!tt.ptr<i8>>, tensor<4xi64>
    %fp = tt.bitcast %bytep : tensor<4x!tt.ptr<i8>> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %fp : tensor<4x!tt.ptr<f32>>
    tt.return %v : tensor<4xf32>
  }
}
