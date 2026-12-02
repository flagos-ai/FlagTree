# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""
User-Defined Struct Types
=========================

In this tutorial, you will pass a C struct to a Triton kernel by reference.

A ``ctypes.Structure`` decorated with ``tl.struct_type`` is uploaded to device
memory with its ``to_device`` method and handed to the kernel as a pointer.  The
host and the kernel share the *same* C definition, so the bytes line up exactly:
no manual packing, no offset arithmetic on the host side.

This is handy whenever a kernel needs a small bundle of related arguments -- a
data pointer together with its metadata, a descriptor, a workspace, a set of
counters -- and you would rather pass one handle than a long argument list.  It
also lets the kernel update that state in place, so the host can read it back
after the launch.

In doing so, you will learn about:

* Defining a ``@tl.struct_type`` from a ``ctypes.Structure``.

* Giving it an ordinary ``__init__`` so the host can build one from a tensor.

* Reading scalar fields, nested struct fields, and fixed-size array fields.

* Dereferencing a pointer field to load a whole block of data.

* Writing a dynamically indexed array element back, and reading the updated
  struct from the host.
"""

# %%
# The struct
# ----------
#
# The kernel receives a device pointer to this struct.  ``ctypes`` describes the
# layout once; ``@tl.struct_type`` teaches Triton the same layout.  The
# ``__init__`` is ordinary Python that fills the fields in, so the host can
# build one straight from a tensor instead of poking at raw C fields.

import ctypes

import torch
import torch_npu

import triton
import triton.language as tl

DEVICE = "npu"

MAX_BLOCKS = 8


class Bounds(ctypes.Structure):
    """Half-open element range inside the data tensor."""

    _fields_ = [
        ("start", ctypes.c_int32),
        ("stop", ctypes.c_int32),
    ]


@tl.struct_type
class TensorMeta(ctypes.Structure):
    """A minimal device-side description of an input tensor."""

    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),  # pointer to the elements
        ("bounds", Bounds),  # [start, stop) range processed by the kernel
        # Elements handled by each program, written by the kernel.
        ("stats", ctypes.c_int32 * MAX_BLOCKS),
    ]

    def __init__(self, tensor=None, start=0, stop=None):
        """Describe ``tensor``: anything with ``data_ptr()`` and ``numel()``.

        Called with no arguments the fields are left zeroed for manual filling;
        ``stop`` overrides the element count taken from ``tensor``.
        """
        super().__init__()
        if tensor is not None:
            self.data = ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_float))
            self.bounds.start = start
            self.bounds.stop = tensor.numel() if stop is None else stop
        elif stop is not None:
            self.bounds.start = start
            self.bounds.stop = stop
        for i in range(MAX_BLOCKS):
            self.stats[i] = 0


# %%
# The kernel
# ----------
#
# Fields are read like attributes (``meta.bounds.start``) and array fields are
# indexed like arrays (``meta.stats[pid]``).  ``meta.data`` is a pointer field:
# adding the offsets to it and loading yields the input block.
#
# Note the parameter is deliberately left unannotated: ``meta: TensorMeta`` does
# not work.  Triton evaluates an annotation as an expression, and a bare class
# name is a global variable, which kernels are not allowed to read.  Quoting it
# (``meta: "TensorMeta"``) is accepted but inert -- the parameter type comes
# from the value passed in (the ``StructView``), never from the annotation, so
# it would be documentation only.


@triton.jit
def scale_kernel(meta, out_ptr, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = meta.bounds.start
    stop = meta.bounds.stop
    n = stop - start

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(meta.data + start + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, values * alpha, mask=mask)

    # Each program records how many elements it handled.  The index is
    # dynamic, so this exercises a runtime array_gep.
    remaining = n - pid * BLOCK
    meta.stats[pid] = tl.maximum(0, tl.minimum(BLOCK, remaining))


# %%
# Running it
# ----------
#
# The struct lives in device memory, so the fields the kernel writes are
# visible to the host once it copies the struct back.  The grid has several
# programs; each writes its own ``stats`` slot.


def main():
    total = 40
    start, stop = 3, 37
    n = stop - start
    alpha = 2.0
    BLOCK = 16

    # Build on the host: some backends do not implement every device arange
    # dtype, and the copy is negligible for a tutorial-sized tensor.
    input_tensor = torch.arange(1, total + 1, dtype=torch.float32).to(DEVICE)
    output_tensor = torch.empty(n, dtype=torch.float32).to(DEVICE)

    # 1. Describe the input range (the constructor fills in the fields).
    meta = TensorMeta(input_tensor, start=start, stop=stop)

    # 2. Upload the struct and pass it to the kernel by reference.
    meta_dev = meta.to_device(DEVICE)
    num_blocks = triton.cdiv(n, BLOCK)
    scale_kernel[(num_blocks, )](meta_dev, output_tensor, alpha, BLOCK=BLOCK)
    torch.npu.synchronize()

    # 3. Copy the struct back and decode it with the same ctypes type.
    meta_back = TensorMeta.from_buffer(bytearray(meta_dev.buffer.cpu().numpy().tobytes()))
    expected = input_tensor[start:stop] * alpha
    expected_counts = [min(BLOCK, max(0, n - pid * BLOCK)) for pid in range(num_blocks)]

    torch.testing.assert_close(output_tensor.cpu(), expected.cpu())
    assert meta_back.bounds.start == start
    assert meta_back.bounds.stop == stop
    assert list(meta_back.stats[:num_blocks]) == expected_counts
    assert all(meta_back.stats[i] == 0 for i in range(num_blocks, MAX_BLOCKS))

    print(f"input range     : [{start}, {stop})")
    print(f"output (x{alpha})   : {output_tensor.cpu().tolist()}")
    print(f"meta.bounds     : [{meta_back.bounds.start}, {meta_back.bounds.stop})")
    print(f"meta.stats      : {list(meta_back.stats)}")
    print("OK")


if __name__ == "__main__":
    main()
