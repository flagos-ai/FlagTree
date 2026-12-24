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

// RUN: triton-opt -split-input-file -verify-diagnostics %s

// Each operand fits a byte conversion, but their sum does not.
tt.func @source_overflow(%mem: i64, %comm: i64, %peer: i32, %dst: i64) {
  %off = arith.constant 4611686018427387903 : i64
  %n = arith.constant 2 : i64
  // expected-error @+1 {{src_offset plus nelems exceeds the FlagCX byte range}}
  "tle.remote_put"(%mem, %mem, %comm, %peer, %off, %dst, %n) {context_id = 0 : i32, elem_bytes = 4 : i64, coop_kind = 2 : i32} : (i64, i64, i64, i32, i64, i64, i64) -> ()
  tt.return
}

// -----

tt.func @destination_overflow(%mem: i64, %comm: i64, %peer: i32, %src: i64) {
  %off = arith.constant 4611686018427387902 : i64
  %n = arith.constant 2 : i64
  // expected-error @+1 {{dst_offset plus nelems exceeds the FlagCX byte range}}
  "tle.remote_get"(%mem, %mem, %comm, %peer, %src, %off, %n) {context_id = 0 : i32, elem_bytes = 4 : i64, coop_kind = 2 : i32} : (i64, i64, i64, i32, i64, i64, i64) -> ()
  tt.return
}

// -----

tt.func @last_whole_element(%mem: i64, %comm: i64, %peer: i32) {
  %off = arith.constant 4611686018427387901 : i64
  %n = arith.constant 2 : i64
  "tle.remote_put"(%mem, %mem, %comm, %peer, %off, %off, %n) {context_id = 0 : i32, elem_bytes = 4 : i64, coop_kind = 2 : i32} : (i64, i64, i64, i32, i64, i64, i64) -> ()
  tt.return
}
