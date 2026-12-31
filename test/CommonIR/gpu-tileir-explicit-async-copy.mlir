// REQUIRES: flagtree-common-ir
// RUN: triton-opt %s --convert-common-ir-to-ttgir='enable-async-copy=true' | FileCheck %s --implicit-check-not=tile. --implicit-check-not=ttg.async_commit_group --implicit-check-not=ttg.async_wait

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module {
  // Only the caller may commit or wait for these copies.
  // CHECK-LABEL: @explicit_copies(
  // CHECK-SAME: %[[SRC:[^:]+]]: tensor<16x!tt.ptr<i32>>, %[[MASK:[^:]+]]: tensor<16xi1>
  // CHECK: %[[FILL:.*]] = arith.constant dense<7> : tensor<16xi32>
  // CHECK: ttg.async_copy_global_to_local %[[SRC]], %{{[^ ]+}} {tle.required_async_copy}
  // CHECK: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16xi32>
  // CHECK: ttg.async_copy_global_to_local %[[SRC]], %{{[^ ]+}} mask %[[MASK]] other %[[ZERO]] {tle.required_async_copy}
  // CHECK: ttg.async_copy_global_to_local %[[SRC]], %{{[^ ]+}} mask %[[MASK]] other %[[FILL]] evictionPolicy = evict_last {tle.required_async_copy}
  // CHECK: tt.return
  tt.func @explicit_copies(%src: tensor<16x!tt.ptr<i32>>, %mask: tensor<16xi1>) {
    %fill = arith.constant dense<7> : tensor<16xi32>
    %a = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    %b = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    %c = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    tile.copy %src -> %a {tle.async} : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tile.copy %src -> %b mask %mask : tensor<16xi1> {tle.async}
      : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tile.copy %src -> %c mask %mask : tensor<16xi1> other %fill : tensor<16xi32>
      {tle.async, tle.eviction_policy = "evict_last"} : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tt.return
  }

  // Independent synchronous copies must not be grouped across an explicit copy.
  // CHECK-LABEL: @interleaved(
  // CHECK: %[[A:.*]] = ttg.async_copy_global_to_local {{.*}} evictionPolicy = evict_first
  // CHECK-NEXT: %[[CA:.*]] = ttg.async_commit_group tokens %[[A]]
  // CHECK-NEXT: ttg.async_wait %[[CA]] {num = 0 : i32}
  // CHECK-NEXT: ttg.async_copy_global_to_local {{.*}} {tle.required_async_copy}
  // CHECK-NEXT: %[[C:.*]] = ttg.async_copy_global_to_local
  // CHECK-NEXT: %[[CC:.*]] = ttg.async_commit_group tokens %[[C]]
  // CHECK-NEXT: ttg.async_wait %[[CC]] {num = 0 : i32}
  // CHECK-NEXT: tt.return
  tt.func @interleaved(%src: tensor<16x!tt.ptr<i32>>) {
    %a = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    %b = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    %c = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    tile.copy %src -> %a {tle.eviction_policy = "evict_first"} : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tile.copy %src -> %b {tle.async} : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tile.copy %src -> %c : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tt.return
  }

  // CHECK-LABEL: @synchronous_eviction(
  // CHECK: tt.load {{.*}} evictionPolicy = evict_first
  // CHECK: ttg.local_store
  // CHECK: ttg.local_load
  // CHECK: tt.store {{.*}} evictionPolicy = evict_last
  tt.func @synchronous_eviction(%src: tensor<16x!tt.ptr<i32>>, %dst: tensor<16x!tt.ptr<i32>>,
                                %mask: tensor<16xi1>, %fill: tensor<16xi32>) {
    %buf = tile.alloc {space = 7 : i64, tle.gpu_layout = #shared} : <[16], i32, shared>
    tile.copy %src -> %buf mask %mask : tensor<16xi1> other %fill : tensor<16xi32>
      {tle.eviction_policy = "evict_first"} : tensor<16x!tt.ptr<i32>>, !tile.buf<[16], i32, shared>
    tile.copy %buf -> %dst {tle.eviction_policy = "evict_last"} : !tile.buf<[16], i32, shared>, tensor<16x!tt.ptr<i32>>
    tt.return
  }
}
