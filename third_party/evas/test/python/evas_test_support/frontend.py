# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Ordinary JIT kernels and a reusable frontend compile helper; no tests live here."""

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler
from triton.compiler import ASTSource
from triton.language.extra.evas import libdevice, topk


@triton.jit
def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + offsets, offsets < n, other=0)
    b = tl.load(y + offsets, offsets < n, other=0)
    tl.store(out + offsets, a + b, offsets < n)


@triton.jit
def descriptor_copy_kernel(x, out):
    source = tl.make_tensor_descriptor(x, shape=[16], strides=[1], block_shape=[16])
    destination = tl.make_tensor_descriptor(out, shape=[16], strides=[1], block_shape=[16])
    destination.store([0], source.load([0]))


@triton.jit
def modular_pointer_kernel(x, out, n, columns, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + offsets % columns, offsets < n, other=0)
    tl.store(out + offsets, value, offsets < n)


@triton.jit
def scalar_bitcast_kernel(out, value):
    tl.store(out, value.to(out.dtype.element_ty, bitcast=True))


@triton.jit
def scalar_masked_access_kernel(source, out, active):
    value = tl.load(source, mask=active, other=-1.0)
    tl.store(out, value, mask=active)


@triton.jit
def inclusive_select_kernel(x, y, out):
    offsets = tl.arange(0, 16)
    a = tl.load(x + offsets)
    b = tl.load(y + offsets)
    tl.store(out + offsets, tl.where(a >= b, a, b))


@triton.jit
def sum_kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, offsets < n, other=0)
    tl.store(out + tl.program_id(0), tl.sum(values, axis=0))


@triton.jit
def integer_scan_kernel(x, out, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets)
    tl.store(out + offsets, tl.cumsum(values, 0))


@triton.jit
def reduction_select_kernel(x, out, mode):
    values = tl.load(x + tl.arange(0, 32))
    total = tl.sum(values, axis=0)
    tl.store(out, tl.where(mode > 0, total, 0.0))


@triton.jit
def matmul_kernel(a, b, out, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    lhs = tl.load(a + rows[:, None] * BLOCK + cols[None, :])
    rhs = tl.load(b + rows[:, None] * BLOCK + cols[None, :])
    result = tl.dot(lhs, rhs)
    tl.store(out + rows[:, None] * BLOCK + cols[None, :], result)


@triton.jit
def topk_kernel(x, out):
    values = tl.load(x + tl.arange(0, 16))
    selected, _ = topk(values, 4)
    tl.store(out + tl.arange(0, 4), selected)


@triton.jit
def nested_loop_kernel(out, outer, inner):
    ptr = out + tl.program_id(0) * outer * inner
    for i in range(outer):
        for j in range(inner):
            tl.store(ptr, (i * inner + j).to(tl.float32))
            ptr += 1


@triton.jit
def atomic_kernel(out):
    tl.atomic_add(out, 1.0)


@triton.jit
def reduction_condition_kernel(x, out):
    values = tl.load(x + tl.arange(0, 32))
    if tl.max(values, axis=0) > 0:
        tl.store(out, 1)


@triton.jit
def boolean_any_kernel(x, out):
    values = tl.load(x + tl.arange(0, 32))
    result = tl.reduce(values != 0, 0, _boolean_or)
    tl.store(out, result)


@triton.jit
def _boolean_or(a, b):
    return a | b


@triton.jit
def _boolean_and(a, b):
    return a & b


@triton.jit
def boolean_all_kernel(x, out):
    values = tl.load(x + tl.arange(0, 32))
    result = tl.reduce(values != 0, 0, _boolean_and)
    tl.store(out, result)


@triton.jit
def integer_equal_kernel(x, y, out):
    offsets = tl.arange(0, 32)
    tl.store(out + offsets, tl.load(x + offsets) == tl.load(y + offsets))


@triton.jit
def unsigned_multiply_high_kernel(x, y, out):
    offsets = tl.arange(0, 32)
    lhs = tl.load(x + offsets).to(tl.uint32)
    rhs = tl.load(y + offsets).to(tl.uint32)
    tl.store(out + offsets, tl.umulhi(lhs, rhs))


@triton.jit
def unsigned_remainder_kernel(x, y, out):
    offsets = tl.arange(0, 32)
    lhs = tl.load(x + offsets).to(tl.uint32)
    rhs = tl.load(y + offsets).to(tl.uint32)
    tl.store(out + offsets, lhs % rhs)


@triton.jit
def early_return_kernel(x, out, n):
    pid = tl.program_id(0)
    if pid >= n:
        return
    tl.store(out + pid, tl.load(x + pid))


@triton.jit
def named_math_kernel(x, y, out):
    offsets = tl.arange(0, 32)
    values = tl.load(x + offsets)
    exponent = tl.load(y + offsets)
    result = tl.sin(values) + tl.cos(values) + tl.erf(values) + libdevice.pow(values, exponent)
    result += libdevice.pow(values, 3)
    tl.store(out + offsets, result)


@triton.jit
def extern_math_kernel(x, out):
    offsets = tl.arange(0, 32)
    values = tl.load(x + offsets)
    result = libdevice.tan(values) + libdevice.asin(values) + libdevice.log10(values)
    tl.store(out + offsets, result)


@triton.jit
def cast_semantics_kernel(x, out):
    offsets = tl.arange(0, 32)
    values = tl.load(x + offsets)
    unsigned = values.to(tl.uint32, bitcast=True).to(tl.float32)
    truncated = values.to(tl.int32).to(tl.float32)
    tl.store(out + offsets, unsigned)
    tl.store(out + 32 + offsets, truncated)


@triton.jit
def reduction_extern_math_kernel(x, out):
    values = tl.load(x + tl.arange(0, 32))
    total = tl.sum(values)
    tl.store(out, libdevice.pow(total, 1.5) + libdevice.log10(total))


@triton.jit
def reduction_branch_result_kernel(x, out, mode):
    values = tl.load(x + tl.arange(0, 32))
    total = tl.sum(values)
    if mode == 2:
        result = tl.sqrt(total)
    else:
        result = libdevice.pow(total, 0.5)
    tl.store(out, result)


@triton.jit
def scalar_load_condition_kernel(x, out, limit):
    value = tl.load(x)
    if value <= limit:
        tl.store(out + tl.arange(0, 32), value)
    else:
        tl.store(out + tl.arange(0, 32), limit)


def compile_frontend(fn, signature, constexprs, tmp_path, *, attrs=None):
    target = GPUTarget("evaca", "epoch100", 0)
    backend = compiler.EvasBackend(target)
    # Only frontend stages run here. Do not resolve/hash the SDK's fc tools.
    options = compiler.EvasOptions()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(fn, signature, constexprs=constexprs, attrs=attrs)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    metadata = {"hash": source.hash()}
    ttir = compiler._optimize_ttir(module, metadata, options)
    (tmp_path / f"{fn.__name__}.ttir").write_text(ttir)
    lowered = compiler._lower_ttir_to_linalg(ttir, metadata)
    (tmp_path / f"{fn.__name__}.ttsharedir").write_text(lowered)
    return ttir, lowered, metadata


FRONTEND_CASES = [
    (scalar_bitcast_kernel, {"out": "*i32", "value": "fp32"}, {}, "__evas_bitcast_f32_i32"),
    (scalar_bitcast_kernel, {"out": "*fp32", "value": "i32"}, {}, "__evas_bitcast_i32_f32"),
    (integer_scan_kernel, {"x": "*i32", "out": "*i32"}, {"BLOCK": 64}, "kernel.shift_right_logical"),
    (reduction_select_kernel, {"x": "*fp32", "out": "*fp32", "mode": "i32"}, {}, "kernel.where"),
    (modular_pointer_kernel, {"x": "*fp32", "out": "*fp32", "n": "i32", "columns": "i32"}, {"BLOCK":
                                                                                            64}, "kernel.take"),
    (add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"}, {"BLOCK": 64}, "linalg.add"),
    (sum_kernel, {"x": "*fp32", "out": "*fp32", "n": "i32"}, {"BLOCK": 64}, "linalg.reduce"),
    (matmul_kernel, {"a": "*fp16", "b": "*fp16", "out": "*fp32"}, {"BLOCK": 16}, "linalg.matmul"),
    (topk_kernel, {"x": "*fp32", "out": "*fp32"}, {}, "kernel.topk"),
    (nested_loop_kernel, {"out": "*fp32", "outer": "i32", "inner": "i32"}, {}, "scf.for"),
    (reduction_condition_kernel, {"x": "*i32", "out": "*i32"}, {}, "scf.if"),
    (boolean_any_kernel, {"x": "*i32", "out": "*i1"}, {}, "arith.maximumf"),
    (boolean_all_kernel, {"x": "*i32", "out": "*i1"}, {}, "arith.minimumf"),
    (integer_equal_kernel, {"x": "*i32", "y": "*i32", "out": "*i1"}, {}, "kernel.bitwise_xor"),
    (unsigned_multiply_high_kernel, {"x": "*u32", "y": "*u32", "out": "*u32"}, {}, "kernel.shift_right_logical"),
    (unsigned_remainder_kernel, {"x": "*u32", "y": "*u32", "out": "*u32"}, {}, "kernel.mod"),
    (named_math_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32"}, {}, "kernel.cos"),
    (extern_math_kernel, {"x": "*fp32", "out": "*fp32"}, {}, "kernel.arc_sin"),
    (cast_semantics_kernel, {"x": "*fp32", "out": "*fp32"}, {}, "tensor<32xui32>"),
    (reduction_extern_math_kernel, {"x": "*fp32", "out": "*fp32"}, {}, "linalg.powf"),
    (reduction_branch_result_kernel, {"x": "*fp32", "out": "*fp32", "mode": "i32"}, {}, "linalg.powf"),
    (scalar_load_condition_kernel, {"x": "*fp32", "out": "*fp32", "limit": "fp32"}, {}, "scf.if"),
]
