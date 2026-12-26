// RUN: triton-opt %s -tritonhcugpu-schedule-loops="num_stages=2" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefix=PIPE
// RUN: triton-opt %s -tritonhcugpu-schedule-loops="num_stages=3" -verify-each | FileCheck %s --check-prefix=SCHED
// RUN: triton-opt %s -tritonhcugpu-schedule-loops="num_stages=4" -verify-each | FileCheck %s --check-prefix=SCHED4
// RUN: triton-opt %s -tritonhcugpu-mls-stream-pipeline="num_stages=2" -tritonhcugpu-schedule-loops="num_stages=2" -tritonhcugpu-pipeline="use_async_copy=0" -verify-each | FileCheck %s --check-prefix=MLS

#packed = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#decoded = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}>
!a = tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
!b = tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
!acc = tensor<64x64xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // The shared buffers contain decoded f16 tiles. The packed loads still feed the decoders.
  // PIPE-LABEL: tt.func @fp4_decode
  // PIPE-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<1x64x64xf16
  // PIPE: %[[PACKED:.*]] = tt.load
  // PIPE: %[[DECODED:.*]] = ttg.fp4_to_fp %[[PACKED]]
  // PIPE: ttg.local_store %[[DECODED]]
  // PIPE: ttg.local_load
  // PIPE: tt.dot
  // SCHED-LABEL: tt.func @fp4_decode
  // SCHED-COUNT-2: tt.load {{.*}}hcug.fp4_decode_load{{.*}}loop.stage = 0
  tt.func @fp4_decode(%pa: tensor<64x32x!tt.ptr<i8>, #packed>, %pb: tensor<64x32x!tt.ptr<i8>, #packed>,
                      %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %x = tt.load %pa {hcug.fp4_decode_load} : tensor<64x32x!tt.ptr<i8>, #packed>
      %y = tt.load %pb {hcug.fp4_decode_load} : tensor<64x32x!tt.ptr<i8>, #packed>
      %fa = ttg.fp4_to_fp %x {axis = 1 : i32} : tensor<64x32xi8, #packed> -> tensor<64x64xf16, #decoded>
      %fb = ttg.fp4_to_fp %y {axis = 1 : i32} : tensor<64x32xi8, #packed> -> tensor<64x64xf16, #decoded>
      %a = ttg.convert_layout %fa : tensor<64x64xf16, #decoded> -> !a
      %b = ttg.convert_layout %fb : tensor<64x64xf16, #decoded> -> !b
      %d = tt.dot %a, %b, %c : !a * !b -> !acc
      scf.yield %d : !acc
    } {hcug.fp4_dot_loop}
    tt.return %res : !acc
  }

  // SCHED-LABEL: tt.func @volatile_dot
  // SCHED: scf.for
  // SCHED-NOT: loop.stage
  // SCHED: tt.load %{{[^ ]+}} {isVolatile = true} :
  // SCHED-NOT: loop.stage
  // SCHED: tt.dot
  tt.func @volatile_dot(%ptr: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
                        %b: !b, %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %x = tt.load %ptr {isVolatile = true} : tensor<64x64x!tt.ptr<f16>, #decoded>
      %a = ttg.convert_layout %x : tensor<64x64xf16, #decoded> -> !a
      %d = tt.dot %a, %b, %c : !a * !b -> !acc
      scf.yield %d : !acc
    }
    tt.return %res : !acc
  }

  // SCHED-LABEL: tt.func @volatile_dot_mask
  // SCHED: scf.for
  // SCHED-NOT: loop.stage
  // SCHED: tt.load %{{[^ ]+}} {isVolatile = true} :
  // SCHED-NOT: loop.stage
  // SCHED: tt.load %{{[^, ]+}}, %{{[^ ]+}} :
  // SCHED-NOT: loop.stage
  // SCHED: tt.dot
  tt.func @volatile_dot_mask(%ptr: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
                             %flag: !tt.ptr<i32>, %b: !b, %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %zero = arith.constant 0 : i32
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %v = tt.load %flag {isVolatile = true} : !tt.ptr<i32>
      %enabled = arith.cmpi ne, %v, %zero : i32
      %mask = tt.splat %enabled : i1 -> tensor<64x64xi1, #decoded>
      %x = tt.load %ptr, %mask : tensor<64x64x!tt.ptr<f16>, #decoded>
      %a = ttg.convert_layout %x : tensor<64x64xf16, #decoded> -> !a
      %d = tt.dot %a, %b, %c : !a * !b -> !acc
      scf.yield %d : !acc
    }
    tt.return %res : !acc
  }

  // SCHED-LABEL: tt.func @volatile_dot_carried_mask
  // SCHED: scf.for
  // SCHED-NOT: loop.stage
  // SCHED: tt.load %{{[^, ]+}}, %{{[^ ]+}} :
  // SCHED-NOT: loop.stage
  // SCHED: tt.load %{{[^ ]+}} {isVolatile = true} :
  // SCHED-NOT: loop.stage
  // SCHED: tt.dot
  tt.func @volatile_dot_carried_mask(%ptr: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
                                     %flag: !tt.ptr<i32>, %b: !b, %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %zero = arith.constant 0 : i32
    %res:2 = scf.for %i = %lb to %ub step %step iter_args(%c = %init, %prev = %zero) -> (!acc, i32) {
      %enabled = arith.cmpi ne, %prev, %zero : i32
      %mask = tt.splat %enabled : i1 -> tensor<64x64xi1, #decoded>
      %x = tt.load %ptr, %mask : tensor<64x64x!tt.ptr<f16>, #decoded>
      %v = tt.load %flag {isVolatile = true} : !tt.ptr<i32>
      %a = ttg.convert_layout %x : tensor<64x64xf16, #decoded> -> !a
      %d = tt.dot %a, %b, %c : !a * !b -> !acc
      scf.yield %d, %v : !acc, i32
    }
    tt.return %res#0 : !acc
  }

  // Volatile loads mixed with a normal load in a 2-dot loop must not unlock
  // ChainedDotSchedule (which would hoist dot0 to stage 2 ahead of dot1's
  // volatile operand); SingleDotSchedule schedules dot0 in stage 3 and leaves
  // dot1 unscheduled until LowerLoops places remaining ops in stage 3.
  // SCHED4-LABEL: tt.func @volatile_mixed_chained_dots
  // SCHED4: scf.for
  // SCHED4: tt.load %{{[^ ]+}} {isVolatile = true} :
  // SCHED4: tt.load %{{[^ ]+}} {isVolatile = true} :
  // SCHED4: tt.dot {{.*}}loop.stage = 3 : i32
  // SCHED4-NOT: loop.stage
  // SCHED4: tt.dot %{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
  tt.func @volatile_mixed_chained_dots(
      %pva: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %pvb: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %pn: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %q: !b, %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %vb = tt.load %pvb {isVolatile = true} : tensor<64x64x!tt.ptr<f16>, #decoded>
      %va = tt.load %pva {isVolatile = true} : tensor<64x64x!tt.ptr<f16>, #decoded>
      %n = tt.load %pn : tensor<64x64x!tt.ptr<f16>, #decoded>
      %va_a = ttg.convert_layout %va : tensor<64x64xf16, #decoded> -> !a
      %n_b = ttg.convert_layout %n : tensor<64x64xf16, #decoded> -> !b
      %d0 = tt.dot %va_a, %n_b, %c : !a * !b -> !acc
      %vb_a = ttg.convert_layout %vb : tensor<64x64xf16, #decoded> -> !a
      %d1 = tt.dot %vb_a, %q, %d0 : !a * !b -> !acc
      scf.yield %d1 : !acc
    }
    tt.return %res : !acc
  }

  // A loop with a volatile tt.matrix_load and an independent normal tt.load
  // must be skipped by both MlsStreamPipeline and ScheduleLoops so Pipeline's
  // generic predication never tries to mask tt.matrix_load.
  // MLS-LABEL: tt.func @volatile_matrix_load_with_normal_load
  // MLS-NOT: ttg.local_alloc
  // MLS: scf.for
  // MLS-NOT: loop.stage
  // MLS: tt.matrix_load {{.*}}isVolatile = true
  // MLS-NOT: loop.stage
  // MLS: tt.load
  // MLS: tt.dot
  tt.func @volatile_matrix_load_with_normal_load(
      %base: !tt.ptr<f16>,
      %pn: tensor<64x64x!tt.ptr<f16>, #decoded> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 64]> : tensor<2xi32>},
      %m: i32, %k: i32, %sk: i64, %lb: index, %ub: index, %step: index, %init: !acc) -> !acc {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %res = scf.for %i = %lb to %ub step %step iter_args(%c = %init) -> (!acc) {
      %mv = tt.matrix_load %base, shape = [%m, %k], strides = [%sk, %c1_i64], tensorShape = [64, 64], indices = [%c0_i32, %c0_i32] {isVolatile = true} : !tt.ptr<f16> -> tensor<64x64xf16, #decoded>
      %n = tt.load %pn : tensor<64x64x!tt.ptr<f16>, #decoded>
      %a = ttg.convert_layout %mv : tensor<64x64xf16, #decoded> -> !a
      %b = ttg.convert_layout %n : tensor<64x64xf16, #decoded> -> !b
      %d = tt.dot %a, %b, %c : !a * !b -> !acc
      scf.yield %d : !acc
    }
    tt.return %res : !acc
  }
}
