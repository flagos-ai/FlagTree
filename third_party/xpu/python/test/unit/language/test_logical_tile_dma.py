"""Check global-memory ownership of narrow row/column tiles on P800."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _add(a, b):
    return a + b


@triton.jit
def _scan_vectors(x, y, length, stride, AXIS: tl.constexpr, TILE: tl.constexpr,
                  HOLES: tl.constexpr):
    line = tl.program_id(0)
    lane = tl.arange(0, TILE)
    if AXIS == 1:
        at = line * stride + lane[None, :] + tl.arange(0, 1)[:, None]
        valid = lane[None, :] < length
        if HOLES:
            valid = valid & (lane[None, :] % 3 != 1)
    else:
        at = line * stride + lane[:, None] + tl.arange(0, 1)[None, :]
        valid = lane[:, None] < length
        if HOLES:
            valid = valid & (lane[:, None] % 3 != 1)
    value = tl.load(x + at, valid, other=0)
    result = tl.associative_scan(value, AXIS, _add)
    tl.store(y + at, result, valid)


@triton.jit
def _narrow_copy(x, y, TILE: tl.constexpr):
    at = tl.program_id(0) * TILE + tl.arange(0, TILE)
    tl.store(y + at, tl.load(x + at) + 1)


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_unmasked_narrow_global_tile(width):
    guard, lines = 128, 3
    data = torch.arange(guard * 2 + lines * width, dtype=torch.int64)
    src = data.cuda()
    dest = torch.full_like(src, -109)
    _narrow_copy[(lines,)](src[guard:], dest[guard:], width)
    expected = torch.full_like(data, -109)
    expected[guard:-guard] = data[guard:-guard] + 1
    torch.testing.assert_close(dest.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("tile,length,holes,alias", [
    (8, 8, False, False), (16, 13, True, False),
    (32, 29, True, True), (64, 64, False, True)])
def test_narrow_scan_lines_and_guards(axis, tile, length, holes, alias):
    guard, lines, stride = 128, 3, tile
    data = torch.arange(guard * 2 + lines * stride, dtype=torch.int64) % 17 - 8
    src = data.cuda()
    dest = src if alias else torch.full_like(src, -109)
    expected = data.clone() if alias else torch.full_like(data, -109)
    valid = torch.arange(tile) < length
    if holes:
        valid &= torch.arange(tile) % 3 != 1
    body = data[guard:-guard].view(lines, tile)
    expected[guard:-guard].view(lines, tile)[:, valid] = torch.where(valid, body, 0).cumsum(1)[:, valid]
    _scan_vectors[(lines,)](src[guard:], dest[guard:], length, stride, axis, tile, holes)
    observed = dest.cpu()
    differs = observed != expected
    guard_errors = int(differs[:guard].sum() + differs[-guard:].sum())
    body_errors = int(differs[guard:-guard].sum())
    assert guard_errors == 0, (f"{guard_errors} modified guard entries; "
                               f"{body_errors} differing body entries")
    torch.testing.assert_close(observed[guard:-guard], expected[guard:-guard],
                               rtol=0, atol=0)


@triton.jit
def _minimum(a, b):
    return tl.minimum(a, b)


@triton.jit
def _column(x, y, ROWS: tl.constexpr, COLS: tl.constexpr, MIN: tl.constexpr, HOLES: tl.constexpr):
    rows = tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, COLS)[None, :]
    ptr = tl.program_id(0) * ROWS * COLS + rows * COLS + cols
    mask = (rows + cols) % 3 != 1
    if HOLES:
        data = tl.load(x + ptr, mask, other=2147483647 if MIN else 0)
    else:
        data = tl.load(x + ptr)
    if MIN:
        result = tl.associative_scan(data, 0, _minimum)
    else:
        result = tl.associative_scan(data, 0, _add)
    if HOLES:
        tl.store(y + ptr, result, mask)
    else:
        tl.store(y + ptr, result)


@pytest.mark.parametrize('rows,cols', [(8, 1), (8, 4), (16, 8), (4, 64)])
@pytest.mark.parametrize('minimum', [True, False])
@pytest.mark.parametrize('holes', [False, True])
def test_column_prefix(rows, cols, minimum, holes):
    guard = 128
    n = 3 * rows * cols
    source = torch.arange(n + 2 * guard, dtype=torch.int32) % 37 + 1
    data = source[guard:-guard].view(3, rows, cols)
    expected = torch.full_like(source, -213)
    valid = ((torch.arange(rows)[:, None] + torch.arange(cols)[None, :]) % 3 != 1)
    if not holes:
        valid.fill_(True)
    masked = torch.where(valid, data, 2147483647 if minimum else 0)
    prefix = masked.cummin(1).values if minimum else masked.cumsum(1)
    expected[guard:-guard].view(3, rows, cols)[:, valid] = prefix.to(data.dtype)[:, valid]
    x, y = source.cuda(), torch.full_like(source, -213).cuda()
    _column[(3,)](x[guard:], y[guard:], rows, cols, minimum, holes)
    torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)
