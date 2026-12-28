// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-fix-bitcast-ptr-analysis -split-input-file %s | FileCheck %s

// Byte-only ABI arguments retain alignment and byte offsets, including stores.
// CHECK-LABEL: tt.func public @bytes_f16(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i8> {tt.divisibility = 16 : i32}
// CHECK-NOT: tt.bitcast
// CHECK: tt.addptr %[[BASE]], {{.*}} : !tt.ptr<i8>, i32
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
module {
  tt.func public @bytes_f16(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: i32, %value: i8) -> i8 {
    %read = tt.bitcast %base : !tt.ptr<f16> -> !tt.ptr<i8>
    %write = tt.bitcast %base : !tt.ptr<f16> -> !tt.ptr<i8>
    %p = tt.addptr %read, %offset : !tt.ptr<i8>, i32
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %write, %value : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Byte-only ABI arguments retain alignment and byte offsets, including stores.
// CHECK-LABEL: tt.func public @bytes_bf16(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i8> {tt.divisibility = 16 : i32}
// CHECK-NOT: tt.bitcast
// CHECK: tt.addptr %[[BASE]], {{.*}} : !tt.ptr<i8>, i32
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
module {
  tt.func public @bytes_bf16(%base: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %offset: i32, %value: i8) -> i8 {
    %read = tt.bitcast %base : !tt.ptr<bf16> -> !tt.ptr<i8>
    %write = tt.bitcast %base : !tt.ptr<bf16> -> !tt.ptr<i8>
    %p = tt.addptr %read, %offset : !tt.ptr<i8>, i32
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %write, %value : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Byte-only ABI arguments retain alignment and byte offsets, including stores.
// CHECK-LABEL: tt.func public @bytes_f32(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i8> {tt.divisibility = 16 : i32}
// CHECK-NOT: tt.bitcast
// CHECK: tt.addptr %[[BASE]], {{.*}} : !tt.ptr<i8>, i32
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
module {
  tt.func public @bytes_f32(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset: i32, %value: i8) -> i8 {
    %read = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i8>
    %write = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i8>
    %p = tt.addptr %read, %offset : !tt.ptr<i8>, i32
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %write, %value : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Byte-only ABI arguments retain alignment and byte offsets, including stores.
// CHECK-LABEL: tt.func public @bytes_i16(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i8> {tt.divisibility = 16 : i32}
// CHECK-NOT: tt.bitcast
// CHECK: tt.addptr %[[BASE]], {{.*}} : !tt.ptr<i8>, i32
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
module {
  tt.func public @bytes_i16(%base: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %offset: i32, %value: i8) -> i8 {
    %read = tt.bitcast %base : !tt.ptr<i16> -> !tt.ptr<i8>
    %write = tt.bitcast %base : !tt.ptr<i16> -> !tt.ptr<i8>
    %p = tt.addptr %read, %offset : !tt.ptr<i8>, i32
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %write, %value : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Byte-only ABI arguments retain alignment and byte offsets, including stores.
// CHECK-LABEL: tt.func public @bytes_i32(
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i8> {tt.divisibility = 16 : i32}
// CHECK-NOT: tt.bitcast
// CHECK: tt.addptr %[[BASE]], {{.*}} : !tt.ptr<i8>, i32
// CHECK: tt.store {{.*}} : !tt.ptr<i8>
module {
  tt.func public @bytes_i32(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offset: i32, %value: i8) -> i8 {
    %read = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<i8>
    %write = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<i8>
    %p = tt.addptr %read, %offset : !tt.ptr<i8>, i32
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %write, %value : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Mixed typed/byte access must preserve the original typed argument.
// CHECK-LABEL: tt.func public @mixed(%{{.*}}: !tt.ptr<f32>)
// CHECK: tt.bitcast {{.*}} : !tt.ptr<f32> -> !tt.ptr<i8>
// CHECK: tt.load {{.*}} : !tt.ptr<f32>
module {
  tt.func public @mixed(%base: !tt.ptr<f32>) -> f32 {
    %bytes = tt.bitcast %base : !tt.ptr<f32> -> !tt.ptr<i8>
    %v = tt.load %base : !tt.ptr<f32>
    %b = tt.load %bytes : !tt.ptr<i8>
    tt.return %v : f32
  }
}

// -----

// Arithmetic before the cast uses typed elements and cannot be retagged.
// CHECK-LABEL: tt.func public @typed_offset(%{{.*}}: !tt.ptr<bf16>,
// CHECK: tt.addptr {{.*}} : !tt.ptr<bf16>, i64
// CHECK: tt.bitcast {{.*}} : !tt.ptr<bf16> -> !tt.ptr<i8>
module {
  tt.func public @typed_offset(%base: !tt.ptr<bf16>, %offset: i64) -> i8 {
    %p = tt.addptr %base, %offset : !tt.ptr<bf16>, i64
    %bytes = tt.bitcast %p : !tt.ptr<bf16> -> !tt.ptr<i8>
    %b = tt.load %bytes : !tt.ptr<i8>
    tt.return %b : i8
  }
}

// -----

// Internal function signatures remain unchanged.
// CHECK-LABEL: tt.func private @helper(%{{.*}}: !tt.ptr<i32>)
// CHECK: tt.bitcast {{.*}} : !tt.ptr<i32> -> !tt.ptr<i8>
module {
  tt.func private @helper(%base: !tt.ptr<i32>) -> i8 {
    %bytes = tt.bitcast %base : !tt.ptr<i32> -> !tt.ptr<i8>
    %v = tt.load %bytes : !tt.ptr<i8>
    tt.return %v : i8
  }
}

// -----

// Even a public function with module-local callers keeps its declared ABI.
// CHECK-LABEL: tt.func public @called(%{{.*}}: !tt.ptr<f16>)
// CHECK: tt.bitcast {{.*}} : !tt.ptr<f16> -> !tt.ptr<i8>
// CHECK-LABEL: tt.func public @caller(%{{.*}}: !tt.ptr<f16>)
// CHECK: tt.call @called
module {
  tt.func public @called(%base: !tt.ptr<f16>) -> i8 {
    %bytes = tt.bitcast %base : !tt.ptr<f16> -> !tt.ptr<i8>
    %v = tt.load %bytes : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @caller(%base: !tt.ptr<f16>) -> i8 {
    %v = tt.call @called(%base) : (!tt.ptr<f16>) -> i8
    tt.return %v : i8
  }
}

// -----

// Non-default address spaces are preserved when normalizing byte storage.
// CHECK-LABEL: tt.func public @same_space(%{{.*}}: !tt.ptr<i8, 3>)
// CHECK-NOT: tt.bitcast
// CHECK: tt.return %{{.*}} : !tt.ptr<i8, 3>
module {
  tt.func public @same_space(%base: !tt.ptr<f32, 3>) -> !tt.ptr<i8, 3> {
    %bytes = tt.bitcast %base : !tt.ptr<f32, 3> -> !tt.ptr<i8, 3>
    tt.return %bytes : !tt.ptr<i8, 3>
  }
}
