# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

import pytest
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.experimental.tle as tle
from triton.backends.ascend.utils import is_ascend_910b_arch
import torch
import torch_npu
import test_common


@triton.jit
def triton_load_store(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    for xoffset_sub in range(0, XBLOCK, XBLOCK_SUB):
        x_index = xoffset + xoffset_sub + tl.arange(0, XBLOCK_SUB)[:]
        xmask = x_index < xnumel
        tmp0 = tl.load(in_ptr0 + x_index, xmask)
        tmp2 = tmp0
        tl.store(out_ptr0 + x_index, tmp2, xmask)


# require: all data (4d and 5d) can be placed into but without ub overflow
@triton.jit
def triton_load_store_multi_d(in_ptr0, out_ptr0, BLOCK_0: tl.constexpr, BLOCK_1: tl.constexpr, BLOCK_2: tl.constexpr,
                              BLOCK_3: tl.constexpr, BLOCK_4: tl.constexpr, SHAPE_0: tl.constexpr,
                              SHAPE_1: tl.constexpr, SHAPE_2: tl.constexpr, SHAPE_3: tl.constexpr,
                              SHAPE_4: tl.constexpr, STRIDE_0: tl.constexpr, STRIDE_1: tl.constexpr,
                              STRIDE_2: tl.constexpr, STRIDE_3: tl.constexpr, STRIDE_4: tl.constexpr):
    offsets = tl.program_id(0)

    offsets = offsets + tl.arange(0, BLOCK_0) * STRIDE_0
    masks = tl.arange(0, BLOCK_0) < SHAPE_0
    if (BLOCK_1 * BLOCK_2 * BLOCK_3 * BLOCK_4) > 1:
        offsets = offsets[:, None] + tl.arange(0, BLOCK_1)[None, :] * STRIDE_1
        masks = masks[:, None] & (tl.arange(0, BLOCK_1)[None, :] < SHAPE_1)
    if (BLOCK_2 * BLOCK_3 * BLOCK_4) > 1:
        offsets = offsets[:, :, None] + tl.arange(0, BLOCK_2)[None, None, :] * STRIDE_2
        masks = masks[:, :, None] & (tl.arange(0, BLOCK_2)[None, None, :] < SHAPE_2)
    if (BLOCK_3 * BLOCK_4) > 1:
        offsets = offsets[:, :, :, None] + tl.arange(0, BLOCK_3)[None, None, None, :] * STRIDE_3
        masks = masks[:, :, :, None] & (tl.arange(0, BLOCK_3)[None, None, None, :] < SHAPE_3)
    if BLOCK_4 > 1:
        offsets = offsets[:, :, :, :, None] + tl.arange(0, BLOCK_4)[None, None, None, None, :] * STRIDE_4
        masks = masks[:, :, :, :, None] & (tl.arange(0, BLOCK_4)[None, None, None, None, :] < SHAPE_4)

    tmp_in = tl.load(in_ptr0 + offsets, masks)
    tmp_out = tmp_in
    tl.store(out_ptr0 + offsets, tmp_out, masks)


@triton.jit
def triton_load_store_sle_mask(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    for xoffset_sub in range(0, XBLOCK, XBLOCK_SUB):
        x_index = xoffset + xoffset_sub + tl.arange(0, XBLOCK_SUB)[:]
        xmask = x_index <= xnumel
        tmp0 = tl.load(in_ptr0 + x_index, xmask)
        tmp2 = tmp0
        tl.store(out_ptr0 + x_index, tmp2, xmask)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
    ['float16', (2, 4096, 8), 2, 32768, 1024],
    ['int8', (2, 4096, 8), 2, 32768, 1024],
    ['float32', (8, 8, 4), 2, 128, 64],
    ['float16', (8, 8, 4), 2, 128, 64],
    ['int8', (8, 8, 4), 2, 128, 64],
])
def test_load_store(param_list):
    # 生成数据
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x0 = test_common.generate_tensor(shape, dtype).npu()
    # torch结果
    y_ref = x0
    # triton结果
    y_cal = test_common.generate_tensor(shape, dtype).npu()
    triton_load_store[(ncore, )](x0, y_cal, x0.numel(), xblock, xblock_sub)
    # 比较结果
    test_common.validate_cmp(dtype, y_cal, y_ref)


@pytest.mark.parametrize("out_dtype", [torch.int8, torch.int16])
def test_load_store_int8_storage(out_dtype):
    # The last element starts a partial tile after all 256 byte encodings.
    raw = torch.arange(257, dtype=torch.int32).to(torch.uint8)
    src = raw.view(torch.int8).npu()
    # Widening on store also checks the signed interpretation of each byte.
    block = 64
    blocks = triton.cdiv(raw.numel(), block)
    guard = 32
    expected = torch.full((guard + blocks * block, ), -91, dtype=out_dtype)
    out = expected.npu()
    expected[guard:guard + raw.numel()] = raw.view(torch.int8)

    triton_load_store[(blocks, )](src, out[guard:], raw.numel(), block, block)
    assert torch.equal(out.cpu(), expected)


def test_load_store_int8_ub_strided():

    @triton.jit
    def kernel(src, dst, ROWS: tl.constexpr, COLS: tl.constexpr):
        src_block = tl.make_block_ptr(src, (ROWS, COLS), (COLS, 1), (0, 0), (ROWS, COLS), (1, 0))
        tile = tle.dsa.alloc([ROWS, COLS], tl.int8, tle.dsa.ascend.UB)
        tle.dsa.copy(src_block, tile, [ROWS, COLS])
        offsets = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
        tle.dsa.copy(tile, dst + 2 * offsets, [ROWS, COLS])

    rows, cols = 8, 32
    src = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8)
    guard = 32
    expected = torch.full((guard + 2 * src.numel() + guard, ), 85, dtype=torch.int8)
    actual = expected.npu()
    expected[guard:-guard:2] = src
    kernel[(1, )](src.npu(), actual[guard:], rows, cols)
    assert torch.equal(actual.cpu(), expected)


@triton.jit
def _indexed_byte_copy(src, idx, dst, OP: tl.constexpr, PITCH: tl.constexpr):
    row, col = tl.arange(0, 8), tl.arange(0, 32)
    lanes = row[:, None] * 32 + col[None, :]
    if OP == "put":
        rows = tl.load(idx + row)
        values = tl.load(src + lanes)
        al.index_put(dst, rows, values, 0, 8, (8, 33), (0, 2), (PITCH, 2))
    elif OP == "select":
        rows = tl.load(idx + row)
        values = al.index_select_simd(src, 0, rows, (8, 32), (-1, 0), (-1, 32))
        tl.store(dst + lanes, values)
    else:
        indices = tl.load(idx + lanes)
        if OP == "gather":
            values = al.gather_out_to_ub(src, indices, 8, 0, (PITCH, 2), (9, 33), (1, 2), other=-91)
            tl.store(dst + lanes, values)
        elif OP == "scatter":
            values = tl.load(src + lanes)
            al.scatter_ub_to_out(dst, values, indices, 8, 0, (PITCH, 2), (9, 33), (1, 2))
        else:
            al.scatter_ub_to_out(dst, -127, indices, 32, 1, (PITCH, 2), (9, 34), (1, 2))


@pytest.mark.parametrize("op", ["gather", "scatter", "put", "select", "scatter_scalar"])
def test_load_store_int8_indexed(op):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 indexed memory operations")
    pitch, guard = 83, 32
    packed = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8).reshape(8, 32)
    storage = torch.full((guard + 10 * pitch + guard, ), 85, dtype=torch.int8)
    rows = torch.tensor([7, 0, 4, 2, 5, 6, 1, 3], dtype=torch.int32)
    idx = rows
    if op == "select":
        expected, src = packed[rows.long()], packed
    else:
        if op == "put":
            idx = rows.clone()
            idx[1:3] = torch.tensor([-1, 8])
            target_rows = idx.long()[:, None].expand(8, 32)
            target_cols = torch.arange(32)[None, :].expand(8, 32)
        elif op == "scatter_scalar":
            idx = torch.arange(31, -1, -1).repeat(8, 1)
            target_rows = torch.arange(8)[:, None].expand(8, 32)
            target_cols = idx
        else:
            idx = (rows[:, None] + torch.arange(32, dtype=torch.int32)) % 8
            idx[1, 2], idx[2, 3] = -1, 8
            target_rows, target_cols = idx.long(), torch.arange(32)[None, :].expand(8, 32)
        offset = 0 if op == "put" else 1
        address = guard + (target_rows + offset) * pitch + (target_cols + 2) * 2
        valid = (target_rows >= 0) & (target_rows < 8)
        if op != "scatter_scalar":
            valid &= target_cols < 31
        if op == "gather":
            src = torch.arange(storage.numel(), dtype=torch.int32).to(torch.int8)
            expected = torch.full_like(packed, -91)
            expected[valid] = src[address[valid]]
            src = src[guard:]
        else:
            src, expected = packed, storage
            expected[address[valid]] = -127 if op == "scatter_scalar" else src[valid]

    result = torch.full_like(expected, 85, device="npu")
    output = result if op in ("gather", "select") else result[guard:]
    _indexed_byte_copy[(1, )](src.npu(), idx.npu(), output, op, pitch, num_warps=1)
    assert torch.equal(result.cpu(), expected)


def test_load_store_int8_index_put_3d():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 indexed memory operations")

    @triton.jit
    def kernel(src, idx, dst, pitch):
        i, j, k = tl.arange(0, 2), tl.arange(0, 4), tl.arange(0, 32)
        values = tl.load(src + i[:, None, None] * 128 + j[None, :, None] * 32 + k[None, None, :])
        indices = tl.load(idx + tl.reshape(j, (2, 2)))
        al.index_put(dst, indices, values, 1, 4, (2, 4, 32), (0, 0, 0), (4 * pitch, pitch, 1))

    src = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8).reshape(2, 4, 32)
    indices = torch.tensor([2, 3, 1, 0], dtype=torch.int64)
    expected = torch.full((2, 4, 39), 85, dtype=torch.int8)
    out = expected.npu()
    expected[:, indices, :32] = src
    kernel[(1, )](src.npu(), indices.npu(), out, 39, num_warps=1)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize('param_list', [
    ['float32', (8, 4, 16, 16)],
    ['float16', (8, 4, 16, 16)],
    ['int8', (8, 4, 16, 16)],
    ['float32', (8, 8, 4, 4)],
    ['float16', (8, 8, 4, 4)],
    ['int8', (8, 8, 4, 4)],
    ['float32', (3, 8, 2, 16, 16)],
    ['float16', (3, 8, 2, 16, 16)],
    ['int8', (9, 8, 8, 16, 16)],
    ['float32', (11, 8, 8, 4, 4)],
    ['float16', (11, 8, 8, 4, 4)],
    ['int8', (11, 8, 8, 4, 4)],
])
def test_load_store_multi_d(param_list):
    # 生成数据
    dtype, shape = param_list
    x0 = test_common.generate_tensor(shape, dtype).npu()
    # torch结果
    y_expect = x0
    y_actual = test_common.generate_tensor(shape, dtype).npu()
    # triton结果
    blocks = list(x0.size())
    shapes = list(x0.stride())
    while len(blocks) < 5:
        blocks.append(1)
        shapes.append(1)
    triton_load_store_multi_d[(1, )](x0, y_actual, *blocks, *blocks, *shapes)
    # 比较结果
    test_common.validate_cmp(dtype, y_actual, y_expect)


@pytest.mark.parametrize('param_list', [
    ['float32', (2, 4096, 8), 2, 32768, 1024],
    ['float16', (2, 4096, 8), 2, 32768, 1024],
    ['int8', (2, 4096, 8), 2, 32768, 1024],
    ['float32', (8, 8, 4), 2, 128, 64],
    ['float16', (8, 8, 4), 2, 128, 64],
    ['int8', (8, 8, 4), 2, 128, 64],
])
def test_load_store_sle_mask(param_list):
    # 生成数据
    dtype, shape, ncore, xblock, xblock_sub = param_list
    x0 = test_common.generate_tensor(shape, dtype).npu()
    # torch结果
    y_ref = x0
    # triton结果
    y_cal = test_common.generate_tensor(shape, dtype).npu()
    triton_load_store_sle_mask[(ncore, )](x0, y_cal, x0.numel() - 1, xblock, xblock_sub)
    # 比较结果
    test_common.validate_cmp(dtype, y_cal, y_ref)
