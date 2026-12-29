import pytest
import torch

import triton
import triton.language as tl
from triton import knobs
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _constancy_volatile_load_kernel(P, Out, n):
    # num_warps=1 on Wave64 -> threadsPerWarp=[1, 64], warpsPerCTA=[1, 1],
    # ctaTile[1]=64 < constancy[1]=128 -> constRepeatPerThread would be 2 if
    # volatile loads were not exempted.
    x = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    r = tl.arange(0, 128)[None, :]
    ptr = P + tl.broadcast_to(x // 32, [4, 128])
    val = tl.load(ptr, mask=x < n, other=0, volatile=True)
    tl.store(Out + x * 128 + r, val, mask=x < n)


@triton.jit
def _constancy_disable_load_store_opt_kernel(P, Out, n):
    # num_warps=1 on Wave64 -> ctaTile[1]=64 < constancy[1]=128.
    x = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    r = tl.arange(0, 128)[None, :]
    ptr = P + tl.broadcast_to(x // 32, [4, 128])
    val = tl.load(ptr, mask=x < n, other=0)
    tl.store(Out + x * 128 + r, val, mask=x < n)


@triton.jit
def _constancy_masked_or_varying_other_kernel(P, Out, n, CUT: tl.constexpr, INVERT: tl.constexpr,
                                              VARYING_OTHER: tl.constexpr):
    # num_warps=1 on Wave64 -> ctaTile[1]=64 < constancy[1]=128.
    # Tests both divergent mask across CTA tiles (r < 64 / r >= 64) and
    # varying `other=r` with uniform mask (x < n).
    x = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    r = tl.arange(0, 128)[None, :]
    ptr = P + tl.broadcast_to(x // 32, [4, 128])
    if VARYING_OTHER:
        val = tl.load(ptr, mask=(x < n) & (x // 32 == 0), other=r)
    else:
        active = r < CUT if INVERT else r >= CUT
        val = tl.load(ptr, mask=(x < n) & active, other=0)
    tl.store(Out + x * 128 + r, val, mask=x < n)


@gluon.jit
def _constancy_blocked_row_load_kernel(P, Out):
    # Explicit BlockedLayout with sizePerThread=[2, 1], order=[1, 0]:
    # dim 1 has sizePerThread=1 and constancy=128 > ctaTile=64, while dim 0 has
    # sizePerThread=2 occupying reg bit 0 before dim 1's CTA-tile repetition at
    # reg bit 1. Rows must not alias even for an unmasked load.
    layout: gl.constexpr = gl.BlockedLayout([2, 1], [1, 64], [2, 1], [1, 0])
    i = gl.arange(0, 4, layout=gl.SliceLayout(1, layout))[:, None]
    j = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))[None, :]
    zeros = gl.full([4, 128], 0, gl.int32, layout=layout)
    ptr = P + (zeros + i)
    val = gl.load(ptr)
    gl.store(Out + i * 128 + j, val)


@triton.jit
def _constancy_env_toggle_kernel(P, Out, n):
    x = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    r = tl.arange(0, 128)[None, :]
    ptr = P + tl.broadcast_to(x // 32, [4, 128])
    val = tl.load(ptr, mask=(x < n) & (r >= 64), other=0)
    tl.store(Out + x * 128 + r, val, mask=x < n)


def test_constancy_load_volatile_and_disable_load_store_opt(metax_device, monkeypatch, tmp_path):
    """Ensure constRepeatPerThread>1 does not break volatile loads or TRITON_DISABLE_LOAD_STORE_OPT."""
    with knobs.metax.scope():
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache_volatile"))
        monkeypatch.delenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT", raising=False)
        monkeypatch.delenv("TRITON_DISABLE_LOAD_STORE_OPT", raising=False)

        n = 64
        p = torch.arange(100, 104, dtype=torch.int64, device=metax_device)
        out = torch.empty((n, 128), dtype=p.dtype, device=metax_device)
        _constancy_volatile_load_kernel[(triton.cdiv(n, 4), )](p, out, n, num_warps=1)
        expected = p.cpu()[torch.arange(n) // 32][:, None].expand(n, 128)
        torch.testing.assert_close(out.cpu(), expected)

        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache_no_opt"))
        monkeypatch.setenv("TRITON_DISABLE_LOAD_STORE_OPT", "1")
        out2 = torch.empty((n, 128), dtype=p.dtype, device=metax_device)
        _constancy_disable_load_store_opt_kernel[(triton.cdiv(n, 4), )](p, out2, n, num_warps=1)
        torch.testing.assert_close(out2.cpu(), expected)


@pytest.mark.parametrize(
    "cut, invert, varying_other",
    [
        (64, False, False),
        (64, True, False),
        (32, True, False),
        (None, False, True),
    ],
)
def test_constancy_load_masked_and_varying_other(metax_device, monkeypatch, tmp_path, cut, invert, varying_other):
    """Ensure mask constancy units and non-constant `other` never corrupt CTA-tile repeat loads."""
    with knobs.metax.scope():
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache_mask_other"))
        monkeypatch.delenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT", raising=False)

        n = 67
        p = torch.arange(43, 47, dtype=torch.int64, device=metax_device)
        out = torch.empty((n, 128), dtype=p.dtype, device=metax_device)
        _constancy_masked_or_varying_other_kernel[(triton.cdiv(n, 4), )](
            p, out, n, cut, invert, varying_other, num_warps=1
        )
        row = torch.arange(n)[:, None] // 32
        col = torch.arange(128)[None, :]
        if varying_other:
            expected = torch.where(row == 0, p.cpu()[row], col)
        else:
            active = col < cut if invert else col >= cut
            expected = torch.where(active, p.cpu()[row], 0)
        torch.testing.assert_close(out.cpu(), expected)


def test_constancy_load_distinct_rows_no_aliasing(metax_device, monkeypatch, tmp_path):
    """Unmasked loads must not alias rows when sizePerThread>1 on a dim other than order[0]."""
    with knobs.metax.scope():
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache_rows"))
        monkeypatch.delenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT", raising=False)

        p = torch.tensor([1000, 1001, 1002, 1003], dtype=torch.int64, device=metax_device)
        out = torch.empty((4, 128), dtype=p.dtype, device=metax_device)
        _constancy_blocked_row_load_kernel[(1, )](p, out, num_warps=2)
        expected = p.cpu()[:, None].expand(4, 128)
        torch.testing.assert_close(out.cpu(), expected)


def test_constancy_env_var_invalidates_shared_cache(metax_device, monkeypatch, tmp_path):
    """Toggling TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT must produce distinct cache entries and valid outputs."""
    with knobs.metax.scope():
        cache_dir = tmp_path / "shared_cache"
        monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))

        n = 32
        p = torch.arange(10, 12, dtype=torch.int64, device=metax_device)
        col = torch.arange(128)[None, :]
        row = torch.arange(n)[:, None] // 32
        expected = torch.where(col >= 64, p.cpu()[row], 0)

        def _run(raw_value):
            if raw_value is None:
                monkeypatch.delenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT", raising=False)
            else:
                monkeypatch.setenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT", raw_value)
            _constancy_env_toggle_kernel.device_caches.clear()
            out = torch.empty((n, 128), dtype=p.dtype, device=metax_device)
            kernel = _constancy_env_toggle_kernel[(triton.cdiv(n, 4), )](p, out, n, num_warps=1)
            torch.testing.assert_close(out.cpu(), expected)
            return kernel.hash

        h_unset = _run(None)
        h_empty = _run("")
        h_zero = _run("0")
        h_one = _run("1")
        h_true = _run("true")

        assert h_unset == h_empty
        assert h_one == h_true
        assert h_unset != h_one
        assert h_zero != h_one
