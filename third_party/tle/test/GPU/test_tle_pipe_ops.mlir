// Copyright 2025-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

// RUN: triton-opt %s -split-input-file -verify-diagnostics | FileCheck %s

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tt.func @valid_pipe_ops
  tt.func @valid_pipe_ops(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %false = arith.constant false
    // CHECK: tle.pipe.create
    %pipe_identity_0 = tle.pipe.create %a {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.writer_acquire
    tle.pipe.writer_acquire %pipe_identity_0, %a[%c0, %false] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.writer_commit
    tle.pipe.writer_commit %pipe_identity_0, %a[%c0] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.writer_close
    tle.pipe.writer_close %pipe_identity_0, %a[%c0, %false] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.reader_wait
    %closed = tle.pipe.reader_wait %pipe_identity_0, %a[%c0, %false] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.reader_release
    tle.pipe.reader_release %pipe_identity_0, %a[%c0] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.drain
    tle.pipe.drain %pipe_identity_0, %a {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tt.func @valid_multi_reader_pipe_ops
  tt.func @valid_multi_reader_pipe_ops(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %false = arith.constant false
    // CHECK: tle.pipe.create
    // CHECK-SAME: readers = ["left", "right"]
    %pipe_identity_1 = tle.pipe.create %a {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], readers = ["left", "right"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.reader_wait
    // CHECK-SAME: reader_name = "left"
    %closed = tle.pipe.reader_wait %pipe_identity_1, %a[%c0, %false] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], reader_name = "left", scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    // CHECK: tle.pipe.reader_release
    // CHECK-SAME: reader_name = "left"
    tle.pipe.reader_release %pipe_identity_1, %a[%c0] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], reader_name = "left", scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_non_cta_scope(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{MVP supports only scope 'cta' or 'cluster'}}
    %pipe_identity_2 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["a"], scope = "device"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_duplicate_reader_name(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{expects unique pipe reader names}}
    %pipe_identity_3 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["a"], readers = ["left", "left"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_empty_readers(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{expects reader to contain at least one name}}
    %pipe_identity_4 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["a"], readers = [], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_reserved_reader_name(%pipe_argument_5: i32, %a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %false = arith.constant false
    // expected-error @+1 {{expects valid public pipe reader_name}}
    %closed = tle.pipe.reader_wait %pipe_argument_5, %a[%c0, %false] {capacity = 4 : i32, field_names = ["a"], reader_name = "readers", scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_capacity_mismatch(%a: !ttg.memdesc<2x16xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{expects field leading dimension to equal pipe capacity}}
    %pipe_identity_6 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["a"], scope = "cta"} : !ttg.memdesc<2x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared1d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_rank_one_field(%a: !ttg.memdesc<4xf16, #shared1d, #smem, mutable>) {
    // expected-error @+1 {{expects pipe fields to have rank >= 2}}
    %pipe_identity_7 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["a"], scope = "cta"} : !ttg.memdesc<4xf16, #shared1d, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @reject_reserved_field_name(%a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{expects valid public pipe field names}}
    %pipe_identity_8 = tle.pipe.create %a {capacity = 4 : i32, field_names = ["fields"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tt.func @valid_close_result_use
  tt.func @valid_close_result_use(%pipe_argument_9: i32, %a: !ttg.memdesc<4x16xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %false = arith.constant false
    // CHECK: tle.pipe.reader_wait
    %closed = tle.pipe.reader_wait %pipe_argument_9, %a[%c0, %false] {capacity = 4 : i32, pipe_name = "a", field_names = ["a"], scope = "cta"} : !ttg.memdesc<4x16xf16, #shared, #smem, mutable>
    scf.if %closed {
    }
    tt.return
  }
}
