"""Copy through a runtime-length array, then check two lengths with one compile."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import standalone  # noqa: E402

standalone.install()

import triton.language as tl  # noqa: E402
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec  # noqa: E402
from triton.experimental.clike import clike  # noqa: E402


@clike(vendor="qualcomm", target="hexagon_cdsp")
def copy_tile(src, dst, N, TILE: tl.constexpr):
    buf = tlec.array(tl.float32, N)
    for start in tl.range(0, N, TILE):
        offs = start + tl.arange(0, TILE)
        tile = tl.load(src + offs)
        tl.store(buf + offs, tile)
        tl.store(dst + offs, tl.load(buf + offs))


def check(n, compiled):
    rng = np.random.default_rng(n)
    src = rng.standard_normal(n, dtype=np.float32)
    dst = np.zeros(n, np.float32)
    compiled.launch(src, dst, n)
    max_err = float(np.abs(dst - src).max())
    ok = np.allclose(dst, src, rtol=0, atol=0)
    print(f"{'PASS' if ok else 'FAIL'} N={n} max_err={max_err:.3e}")
    return ok


def main():
    src = np.zeros(64, np.float32)
    dst = np.zeros(64, np.float32)
    compiled = copy_tile.compile(src, dst, 64, TILE=32)
    compiled.build(compiled.source)
    ok = check(64, compiled) and check(32, compiled)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
