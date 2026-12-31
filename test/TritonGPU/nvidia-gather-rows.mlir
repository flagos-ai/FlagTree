// RUN: triton-opt %s --nvidia-optimize-gather-rows | FileCheck %s
// RUN: triton-opt %s --nvidia-optimize-gather-rows --nvidia-optimize-gather-rows | FileCheck %s

#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // A direct index proof allows the two queries to share the row offsets.
  // CHECK-LABEL: @shared_offsets
  // CHECK: %[[WIDE:.*]] = arith.extui {{.*}} : tensor<64xi16, {{.*}}> to tensor<64xi32,
  // CHECK: %[[MASK:.*]] = arith.constant dense<31>
  // CHECK: %[[OFFSETS:.*]] = arith.andi %[[WIDE]], %[[MASK]]
  // CHECK: %[[ROW:.*]] = tt.reshape %[[OFFSETS]] {{.*}} -> tensor<2x32xi32,
  // CHECK: tt.gather {{.*}}[%[[ROW]]] {axis = 1 : i32
  // CHECK-NOT: arith.extui
  // CHECK: tt.gather {{.*}}[%[[ROW]]] {axis = 1 : i32
  // CHECK-NOT: tt.gather
  // CHECK: tt.return
  tt.func private @shared_offsets(%x: tensor<64xf32, #b>, %y: tensor<64xf32, #b>, %keys: tensor<64xi32, #b>) -> (tensor<64xf32, #b>, tensor<64xf32, #b>) {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #b>
    %high = arith.constant dense<-32> : tensor<64xi32, #b>
    %low = arith.constant dense<31> : tensor<64xi32, #b>
    %base = arith.andi %i, %high : tensor<64xi32, #b>
    %lane = arith.andi %keys, %low : tensor<64xi32, #b>
    %index = arith.ori %base, %lane : tensor<64xi32, #b>
    %narrow = arith.trunci %index : tensor<64xi32, #b> to tensor<64xi16, #b>
    %a = tt.gather %x[%narrow] {axis = 0 : i32} : (tensor<64xf32, #b>, tensor<64xi16, #b>) -> tensor<64xf32, #b>
    %b = tt.gather %y[%narrow] {axis = 0 : i32} : (tensor<64xf32, #b>, tensor<64xi16, #b>) -> tensor<64xf32, #b>
    tt.return %a, %b : tensor<64xf32, #b>, tensor<64xf32, #b>
  }

  // A guard on the first query must not license the second one.
  // CHECK-LABEL: @guarded_neighbor
  // CHECK: %[[INDEX:.*]] = arith.andi
  // CHECK: tt.gather {{.*}} {axis = 1 : i32
  // CHECK: tt.gather {{.*}}[%[[INDEX]]] {axis = 0 : i32}
  // CHECK: arith.select
  // CHECK: tt.return
  tt.func private @guarded_neighbor(%x: tensor<64xf32, #b>, %y: tensor<64xf32, #b>) -> (tensor<64xf32, #b>, tensor<64xf32, #b>) {
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #b>
    %one = arith.constant dense<1> : tensor<64xi32, #b>
    %last = arith.constant dense<63> : tensor<64xi32, #b>
    %mask = arith.constant dense<31> : tensor<64xi32, #b>
    %next = arith.addi %i, %one : tensor<64xi32, #b>
    %index = arith.andi %next, %last : tensor<64xi32, #b>
    %lane = arith.andi %i, %mask : tensor<64xi32, #b>
    %local = arith.cmpi ne, %lane, %mask : tensor<64xi32, #b>
    %a = tt.gather %x[%index] {axis = 0 : i32} : (tensor<64xf32, #b>, tensor<64xi32, #b>) -> tensor<64xf32, #b>
    %b = tt.gather %y[%index] {axis = 0 : i32} : (tensor<64xf32, #b>, tensor<64xi32, #b>) -> tensor<64xf32, #b>
    %masked = arith.select %local, %a, %x : tensor<64xi1, #b>, tensor<64xf32, #b>
    tt.return %masked, %b : tensor<64xf32, #b>, tensor<64xf32, #b>
  }

  // The two pairs have the same recurrence except for the last arm of
  // the select. Assuming a is local makes b look local. That fact must be
  // forgotten if the backedge for a fails. For m=false, count=2 and i=0,
  // the second query reads element 33 in the other warp.
  // CHECK-LABEL: @loop_carried_indices
  // CHECK: tt.gather {{.*}} {axis = 1 : i32
  // CHECK: tt.gather {{.*}} {axis = 0 : i32}
  // CHECK: tt.return
  tt.func private @loop_carried_indices(%x: tensor<64xi32, #b>, %m: tensor<64xi1, #b>, %count: index) -> (tensor<64xi32, #b>, tensor<64xi32, #b>) {
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #b>
    %one = arith.constant dense<1> : tensor<64xi32, #b>
    %width = arith.constant dense<32> : tensor<64xi32, #b>
    %near = arith.xori %i, %one : tensor<64xi32, #b>
    %far = arith.xori %i, %width : tensor<64xi32, #b>
    %r:4 = scf.for %iv = %zero to %count step %step iter_args(
        %p = %i, %q = %near, %a = %i, %b = %near
    ) -> (tensor<64xi32, #b>, tensor<64xi32, #b>, tensor<64xi32, #b>, tensor<64xi32, #b>) {
      %pn = arith.select %m, %q, %near : tensor<64xi1, #b>, tensor<64xi32, #b>
      %qn = arith.xori %p, %one : tensor<64xi32, #b>
      %an = arith.select %m, %b, %far : tensor<64xi1, #b>, tensor<64xi32, #b>
      %bn = arith.xori %a, %one : tensor<64xi32, #b>
      scf.yield %pn, %qn, %an, %bn : tensor<64xi32, #b>, tensor<64xi32, #b>, tensor<64xi32, #b>, tensor<64xi32, #b>
    }
    %lo = arith.minsi %r#2, %i : tensor<64xi32, #b>
    %j = arith.maxsi %lo, %r#3 : tensor<64xi32, #b>
    %local = tt.gather %x[%r#0] {axis = 0 : i32} : (tensor<64xi32, #b>, tensor<64xi32, #b>) -> tensor<64xi32, #b>
    %mixed = tt.gather %x[%j] {axis = 0 : i32} : (tensor<64xi32, #b>, tensor<64xi32, #b>) -> tensor<64xi32, #b>
    tt.return %local, %mixed : tensor<64xi32, #b>, tensor<64xi32, #b>
  }
}
