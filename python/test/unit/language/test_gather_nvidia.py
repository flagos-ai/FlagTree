import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_cuda, is_interpreter
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

pytestmark = pytest.mark.skipif(not is_cuda() or is_interpreter(), reason="NVIDIA gather lowering")


@triton.jit
def _lookup(x, keys, y, T: tl.constexpr, AXIS: tl.constexpr, CROSS: tl.constexpr):
    i = tl.arange(0, 128)
    data = tl.load(x + i)
    # A data-dependent offset and a correlated subtraction. T is the final
    # index type, so no high bit may be dropped before the locality proof.
    k = tl.load(keys + i) & 65535
    off = k - (k // 23) * 23
    j = i + (off - (i & 31))
    if CROSS:
        j = j ^ 32
    j = j.to(T)
    if AXIS == -1:
        r = tl.gather(data, j, axis=0)
    elif AXIS == 0:
        r = tl.gather(data[:, None], j[:, None], axis=0)
    else:
        r = tl.gather(data[None, :], j[None, :], axis=1)
    tl.store(y + i, tl.reshape(r, (128, )))


@pytest.mark.parametrize("dtype", [tl.uint8, tl.int16, tl.int32, tl.int64])
@pytest.mark.parametrize("axis", [-1, 0, 1])
@pytest.mark.parametrize("cross", [False, True])
def test_warp_rows(device, dtype, axis, cross):
    x = torch.arange(128, dtype=torch.int32, device=device)
    y = torch.empty_like(x)
    keys = 3571 * x + 13
    kernel = _lookup[(1, )](x, keys, y, dtype, axis, cross, num_warps=4)
    index = (x & -32) + ((keys & 65535) % 23)
    if cross:
        index = index ^ 32
    torch.testing.assert_close(y, x[index.long()], rtol=0, atol=0)
    if not cross:
        assert kernel.metadata.shared == 0
        assert "shfl.sync.idx" in kernel.asm["ptx"]


@triton.jit
def _long_index(x, keys, y, CROSS: tl.constexpr):
    i = tl.arange(0, 64)
    # The value graph exceeds the bit proof's visit budget. A fresh
    # unknown at the frontier suffices for the masked relative offset.
    value = tl.full((64, ), 0, tl.int32)
    for k in tl.static_range(128):
        value = value ^ tl.load(keys + k * 64 + i)
    j = i + ((value & 31) - (i & 31))
    if CROSS:
        j = j ^ tl.where(value == 17, 32, 0)
    tl.store(y + i, tl.gather(tl.load(x + i), j, axis=0))


@pytest.mark.parametrize("cross", [False, True])
def test_long_index_frontier(device, cross):
    x = torch.arange(64, dtype=torch.int32, device=device)
    # The first 126 rows cancel in pairs. Exactly one lane requests
    # the other warp in the negative case.
    keys = x.repeat(128, 1)
    keys[-2].zero_()
    keys[-1].bitwise_xor_(7)
    y = torch.empty_like(x)
    kernel = _long_index[(1, )](x, keys, y, cross, num_warps=2)
    ref = x ^ 7
    if cross:
        ref[22] = 49
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    assert (kernel.metadata.shared == 0) == (not cross)


@triton.jit
def _masked_neighbor(x, y, masked, unmasked):
    i = tl.arange(0, 128)
    j = (i + 1) & 127
    # The first result is discarded at the end of each warp. The second
    # uses the exact same SSA index but observes the next warp's first value.
    a = tl.gather(tl.load(x + i), j, axis=0)
    b = tl.gather(tl.load(y + i), j, axis=0)
    tl.store(masked + i, tl.where((i & 31) != 31, a + 3, -1))
    tl.store(unmasked + i, b)


def test_guard_is_per_use(device):
    x = torch.arange(128, dtype=torch.int32, device=device)
    y = x + 200
    a, b = torch.empty_like(x), torch.empty_like(x)
    _masked_neighbor[(1, )](x, y, a, b, num_warps=4)
    ref = x.roll(-1) + 3
    ref[31::32] = -1
    torch.testing.assert_close(a, ref, rtol=0, atol=0)
    torch.testing.assert_close(b, y.roll(-1), rtol=0, atol=0)


@gluon.jit
def _linear_gather(x, index, output, SRC: gl.constexpr, DST: gl.constexpr, S: gl.constexpr, Q: gl.constexpr):
    src = gl.arange(0, 2 * S, layout=SRC)
    dst = gl.arange(0, 2 * Q, layout=DST)
    values = gl.load(x + src).reshape((2, S))
    indices = gl.load(index + dst).reshape((2, Q))
    gl.store(output + dst, gl.gather(values, indices, axis=1).reshape((2 * Q, )))


def test_replicated_row_bit(device):
    # Both a register and a lane bit can select row 1. The source inverse
    # uses the register even though the query has the same lane bases.
    lanes = [[1], [2], [4], [8], [16]]
    src = gl.DistributedLinearLayout([[16]], lanes, [], [], [32])
    dst = gl.DistributedLinearLayout([], lanes, [], [], [32])
    x = torch.arange(32, dtype=torch.int32, device=device)
    index = (x * 7 + 1) & 15
    out = torch.empty_like(x)
    kernel = _linear_gather[(1, )](x, index, out, src, dst, 16, 16, num_warps=1)
    ref = torch.gather(x.reshape(2, 16), 1, index.reshape(2, 16).long())
    torch.testing.assert_close(out, ref.flatten(), rtol=0, atol=0)
    assert kernel.metadata.shared == 0


@pytest.mark.parametrize("warp_bit", [1, 16])
def test_permuted_warp_replica(device, warp_bit):
    # In warp 1, source lanes exchange either adjacent columns or whole
    # rows. The query layout assigns one full row to each warp.
    lanes = [[1], [2], [4], [8], [16]]
    src = gl.DistributedLinearLayout([], lanes, [[warp_bit]], [], [32])
    dst = gl.DistributedLinearLayout([], lanes, [[32]], [], [64])
    x = torch.arange(32, dtype=torch.int32, device=device)
    index = (torch.arange(64, dtype=torch.int32, device=device) * 7 + 1) & 15
    out = torch.empty_like(index)
    kernel = _linear_gather[(1, )](x, index, out, src, dst, 16, 32, num_warps=2)
    ref = torch.gather(x.reshape(2, 16), 1, index.reshape(2, 32).long())
    torch.testing.assert_close(out, ref.flatten(), rtol=0, atol=0)
    assert kernel.metadata.shared == 0


@pytest.mark.parametrize("sliced", [False, True])
def test_misaligned_replica(device, sliced):
    # Warp 1 XORs the low register bit. A vector load starting at
    # x[2*i + 1] would be misaligned and would fetch the wrong neighbor.
    bits = [2, 4, 8, 16, 32]
    if sliced:
        parent = gl.DistributedLinearLayout([[1, 0], [0, 1]], [[0, bit] for bit in bits], [[0, 1]], [], [2, 64])
        src = gl.SliceLayout(0, parent)
    else:
        src = gl.DistributedLinearLayout([[1]], [[bit] for bit in bits], [[1]], [], [64])
    dst = gl.DistributedLinearLayout([], [[1], [2], [4], [8], [16]], [[32]], [], [64])
    x = torch.arange(64, dtype=torch.int32, device=device)
    index = (x * 7 + 1) & 31
    out = torch.empty_like(x)
    kernel = _linear_gather[(1, )](x, index, out, src, dst, 32, 32, num_warps=2)
    ref = torch.gather(x.reshape(2, 32), 1, index.reshape(2, 32).long())
    torch.testing.assert_close(out, ref.flatten(), rtol=0, atol=0)
    assert kernel.metadata.shared == 0


@triton.jit
def _read_twice(x, indices, y, INTERVENING_STORE: tl.constexpr):
    i = tl.arange(0, 128)
    values = tl.load(x + i)
    first = tl.load(indices + i)
    second = tl.load(indices + i + 128)
    a = tl.gather(values, first, axis=0)
    if INTERVENING_STORE:
        tl.store(y + i, a)
    b = tl.gather(values, second, axis=0)
    if not INTERVENING_STORE:
        tl.store(y + i, a)
    tl.store(y + i + 128, b)


@pytest.mark.parametrize("intervening_store", [False, True])
def test_shared_source(device, intervening_store):
    x = torch.arange(128, dtype=torch.int32, device=device)
    indices = (torch.arange(256, dtype=torch.int32, device=device) * 13 + 17) % 127
    y = torch.empty_like(indices)
    kernel = _read_twice[(1, )](x, indices, y, intervening_store, num_warps=4)
    torch.testing.assert_close(y, x[indices.long()], rtol=0, atol=0)
    assert kernel.asm["ttgir"].count("tt.gather ") == (2 if intervening_store else 1)


@triton.jit
def _dynamic_slots(x, indices, y, FIX_SLOT: tl.constexpr):
    i = tl.arange(0, 256)
    j = tl.load(indices + i)
    if FIX_SLOT:
        j = (j & 124) | (i & 3)
    else:
        j = j & 127
    y_i = tl.gather(tl.load(x + i), (i & -128) | j, axis=0)
    tl.store(y + i, y_i)


@pytest.mark.parametrize("fix_slot", [False, True])
def test_dynamic_register_budget(device, fix_slot):
    # Both queries stay in the warp. Keeping the register bit pair fixed
    # reduces the upper bound from sixteen shuffles to four.
    x = torch.arange(256, dtype=torch.int32, device=device)
    indices = x * 13 + 37
    y = torch.empty_like(x)
    kernel = _dynamic_slots[(1, )](x, indices, y, fix_slot, num_warps=2)
    j = ((indices & 124) | (x & 3)) if fix_slot else (indices & 127)
    torch.testing.assert_close(y, x[((x & -128) | j).long()], rtol=0, atol=0)
    assert (kernel.metadata.shared == 0) == fix_slot
