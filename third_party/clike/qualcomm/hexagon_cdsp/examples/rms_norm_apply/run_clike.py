"""Compile kernel.py with clike, run it on the NPU and check the result against NumPy.

On the board:
    bash third_party/clike/qualcomm/hexagon_cdsp/examples/rms_norm_apply/run_clike.sh
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import standalone  # noqa: E402

standalone.install()

from kernel import rms_norm_apply  # noqa: E402

ROWS, COLS, EPSILON = 16, 1024, 1e-6


def main():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((ROWS, COLS), dtype=np.float32)
    w = rng.standard_normal(COLS, dtype=np.float32)
    b = rng.standard_normal(COLS, dtype=np.float32)
    stats = (x * x).sum(axis=1)
    out = np.zeros_like(x)

    args = (x, stats, w, b, out, ROWS, COLS, EPSILON)
    compiled = rms_norm_apply.compile(*args, profile=True)
    source = compiled.source
    codegen_path = Path(__file__).resolve().parent / "codegen" / "rms_norm_apply.cpp"
    codegen_path.parent.mkdir(parents=True, exist_ok=True)
    codegen_path.write_text(source)

    compiled.build(source)
    result = compiled.launch(*args)

    ref = x / np.sqrt(stats[:, None] / COLS + EPSILON) * w + b
    max_err = float(np.abs(out - ref).max())
    ok = np.allclose(out, ref, rtol=1e-4, atol=1e-4)
    print(f"{'PASS' if ok else 'FAIL'} max_err={max_err:.3e} dsp={result.dsp_us} us")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
