"""Mixed-width initialization and loop-carried tuple reductions on KL3."""

import os
import re

import pytest
import torch

import triton
import triton.language as tl
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_ELFCONV = os.path.join(os.path.dirname(triton.__file__), "backends", "xpu", "xpu3", "bin", "xpu3-elfconv-triton")
pytestmark = pytest.mark.skipif("xpu" not in backends or not os.access(_ELFCONV, os.X_OK),
                                reason="Requires the XPU3 backend and toolchain")
device = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible XPU")


@triton.jit
def _count(keys, counts, markers, output, n, SMALL: tl.constexpr):
    pid = tl.program_id(0)
    lane = pid * 512 + tl.arange(0, 512)
    tl.store(output + lane, n, lane < 1024)
    tag = pid * SMALL + tl.arange(0, SMALL)
    tl.store(markers + tag, -1, tag < 2 * SMALL)
    key = tl.load(keys + lane, lane < n, other=0)
    tl.atomic_add(counts + (pid + 1) * 512 + key, 1, mask=lane < n)


@triton.jit
def _masked_rmw(ptr, old, n, SPARSE: tl.constexpr):
    lane = tl.program_id(0) * 128 + tl.arange(0, 128)
    active = lane < n
    if SPARSE:
        active = active & ((lane % 3) != 1)
    value = tl.atomic_add(ptr + (lane % 7), 1, mask=active)
    tl.store(old + lane, value, active)


@triton.jit
def _select(scores, out, rows):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 256)
    x = tl.load(scores + row[:, None] * 256 + col[None, :], row[:, None] < rows, other=-float("inf"))
    for rank in range(3):
        _, best = tl.max(x, axis=1, return_indices=True)
        tl.store(out + row * 3 + rank, best, row < rows)
        x = tl.where(col[None, :] == best[:, None], -float("inf"), x)


def _compile(fn, signature, constants, tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(tmp_path / "passes"))
    src = ASTSource(fn, signature, constexprs=constants)
    obj = triton.compile(src, target=GPUTarget("cuda", 3, 1), options={"is_sdnn": False, "buffer_size_limit": 512})
    assert obj.asm["xpubin"]
    return (tmp_path / "passes.make_llir.repro.mlir").read_text()


@pytest.mark.parametrize("small", [8, 16])
def test_atomic_slice_width(tmp_path, monkeypatch, small):
    signature = {"keys": "*i32", "counts": "*i32", "markers": "*i32", "output": "*i32", "n": "i32"}
    ir = _compile(_count, signature, {"SMALL": small}, tmp_path, monkeypatch)
    assert "triton_xpu.get_core_id" in ir
    # Each update needs to see the previous increment, even for duplicate keys.
    # A one-element slice must also stop at its own trip count.
    bounds = dict(re.findall(r"(%\w+) = arith.constant (\d+) : index", ir))
    trips = [int(bounds[name]) for name in re.findall(r"scf.for %\w+ = %\w+ to (%\w+) step", ir) if name in bounds]
    for width in (small, 512):
        assert width in trips
        assert re.search(r"triton_xpu.make_range .*end = 1 : i32, realSize = " + str(width) + r" : i32", ir)


def test_compile_loop_carried_argmax(tmp_path, monkeypatch):
    ir = _compile(_select, {"scores": "*fp32", "out": "*i32", "rows": "i32"}, {}, tmp_path, monkeypatch)
    assert "triton_xpu.reduce" in ir and "iter_args" in ir


@device
@pytest.mark.parametrize("small", [8, 16])
def test_atomic_counts(small):
    n = 973
    keys = (torch.arange(1024, dtype=torch.int32) % 13).contiguous()
    expected = torch.zeros((3, 512), dtype=torch.int32)
    for pid in range(2):
        valid = keys[pid * 512:min(n, (pid + 1) * 512)]
        expected[pid + 1] = torch.bincount(valid, minlength=512)
    counts = torch.zeros_like(expected, device="cuda")
    markers = torch.full((2 * 512, ), 73, dtype=torch.int32, device="cuda")
    output = torch.full_like(keys, -1, device="cuda")
    _count[(2, )](keys.cuda(), counts, markers, output, n, small, is_sdnn=False)
    assert torch.all(output.cpu() == n)
    assert torch.equal(counts.cpu(), expected)
    result = markers.cpu()
    assert torch.all(result[:2 * small] == -1)
    assert torch.all(result[2 * small:] == 73)


@device
def test_loop_carried_argmax():
    scores = ((torch.arange(6 * 256).reshape(6, 256) * 37) % 257).float()
    expected = scores.topk(3, dim=1).indices.int()
    out = torch.full((8, 3), -1, device="cuda", dtype=torch.int32)
    _select[(2, )](scores.cuda(), out, 6, is_sdnn=False)
    actual = out.cpu()
    assert torch.equal(actual[:6], expected)
    assert torch.all(actual[6:] == -1)


@triton.jit
def _rank_and_rescale(scores, weights, indices, rows, stride, k, width: tl.constexpr, normalize: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, width)
    x = tl.load(scores + row[:, None] * stride + col[None, :], (row[:, None] < rows) & (col[None, :] < stride),
                other=-float("inf"))
    p = tl.exp(x - tl.max(x, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    total = tl.full((32, ), 0., tl.float32)
    for rank in range(k):
        value, index = tl.max(p, axis=1, return_indices=True)
        offset = row * k + rank
        tl.store(weights + offset, value, row < rows)
        tl.store(indices + offset, index, row < rows)
        if normalize:
            total += value
        p = tl.where(col[None, :] == index[:, None], -float("inf"), p)
    if normalize:
        for rank in range(k):
            offset = row * k + rank
            value = tl.load(weights + offset, row < rows, other=0.)
            tl.store(weights + offset, value / total, row < rows)


@pytest.mark.parametrize("normalize", [False, True])
def test_compile_rank_and_rescale(tmp_path, monkeypatch, normalize):
    sig = {"scores": "*fp32", "weights": "*fp32", "indices": "*i32", "rows": "i32", "stride": "i32", "k": "i32"}
    ir = _compile(_rank_and_rescale, sig, {"width": 32, "normalize": normalize}, tmp_path, monkeypatch)
    assert "triton_xpu.reduce" in ir


@device
def test_rank_and_rescale():
    scores = ((torch.arange(5 * 32).reshape(5, 32) * 11) % 37).float() / 7
    values, indices = scores.softmax(1).topk(3, dim=1)
    expected = values / values.sum(1, keepdim=True)
    weights = torch.full((32, 3), -1., device="cuda")
    out = torch.full((32, 3), -1, device="cuda", dtype=torch.int32)
    _rank_and_rescale[(1, )](scores.cuda(), weights, out, 5, 32, 3, 32, True, is_sdnn=False)
    torch.testing.assert_close(weights[:5].cpu(), expected)
    assert torch.equal(out[:5].cpu(), indices.int())
    assert torch.all(out[5:].cpu() == -1)
    assert torch.all(weights[5:].cpu() == -1)


@pytest.mark.parametrize("sparse", [False, True])
def test_atomic_owner(tmp_path, monkeypatch, sparse):
    signature = {"ptr": "*i32", "old": "*i32", "n": "i32"}
    ir = _compile(_masked_rmw, signature, {"SPARSE": sparse}, tmp_path, monkeypatch)
    assert "atomicSim = true" in ir
    assert "triton_xpu.get_core_id" in ir


@device
@pytest.mark.parametrize("sparse", [False, True])
def test_atomic_returned_counts(sparse):
    n = 117
    lane = torch.arange(128)
    active = lane < n
    if sparse:
        active &= lane % 3 != 1
    counts = torch.zeros(7, dtype=torch.int32, device="cuda")
    old = torch.full((128, ), -1, dtype=torch.int32, device="cuda")
    _masked_rmw[(1, )](counts, old, n, sparse, is_sdnn=False)
    old = old.cpu()
    assert (old[~active] == -1).all()
    for key, count in enumerate(counts.cpu().tolist()):
        selected = old[active & (lane % 7 == key)]
        assert count == selected.numel()
        assert torch.equal(selected.sort().values, torch.arange(count, dtype=torch.int32))
