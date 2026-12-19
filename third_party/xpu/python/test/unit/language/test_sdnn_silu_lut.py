import pytest
import torch

import triton
import triton.language as tl


@triton.jit
def _silu_kernel(src, dst, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + offsets)
    tl.store(dst + offsets, x / (1.0 + tl.exp(-x)))


def test_sdnn_silu_lut():
    if not torch.cuda.is_available():
        pytest.skip("requires a P800")
    target = triton.runtime.driver.active.get_current_target()
    if (target.arch, target.warp_size) != (3, 1):
        pytest.skip("requires a KL3 target")

    x = torch.linspace(-3.0, 3.0, 65536, dtype=torch.float32, device="cuda")
    out = torch.full_like(x, float("nan"))
    _silu_kernel[(8, )](x, out, BLOCK=8192, num_warps=8, num_stages=1, is_sdnn=True)
    torch.cuda.synchronize()
    max_abs_error = (out - torch.nn.functional.silu(x)).abs().max().item()
    assert max_abs_error < 3e-4, max_abs_error


def test_silu_table_cache_separates_intervals(tmp_path, monkeypatch):
    """Exercise a direct SiLU table request even if the kernel folds to sigmoid."""
    from types import SimpleNamespace
    import numpy as np
    from triton._C import libtriton
    if not hasattr(libtriton, "xpu"):
        pytest.skip("requires an XPU build")
    from triton.backends.xpu import compiler

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    paths = []
    for interval in (0.5, 0.25, 0.5):
        info = SimpleNamespace(dtype=0, mode=1, size=8, min=-2., interval=interval)
        monkeypatch.setattr(compiler.xpu, "get_lut_info", lambda mod: {"tt.silu@0": info})
        metadata = {}
        compiler.XPUBackend.make_ewtable(None, metadata, None)
        paths.append(metadata["ewtable"])
        # Interpolation stores even samples first, then odd samples.
        table = np.fromfile(paths[-1], dtype=np.float32).reshape(2, 8).T.reshape(-1)
        x = torch.arange(16, dtype=torch.float64) * interval - 2.
        torch.testing.assert_close(torch.from_numpy(table), torch.nn.functional.silu(x).float())
    assert paths[0] == paths[2] and paths[0] != paths[1]
