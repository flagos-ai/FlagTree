"""Write struct fields on the device and check the stored values."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import standalone  # noqa: E402

standalone.install()

import triton.language as tl  # noqa: E402
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec  # noqa: E402
from triton.experimental.clike import clike  # noqa: E402


@tlec.struct
class RowStats:
    energy: tl.float32
    skipped: tl.int32


@clike(vendor="qualcomm", target="hexagon_cdsp")
def record(out, energy, skip):
    stats = tlec.alloc(RowStats, {})
    stats.energy = energy
    stats.skipped = skip
    tl.store(out, stats.energy)
    tl.store(out + 1, tlec.cast(stats.skipped, tl.float32))


def main():
    out = np.zeros(2, np.float32)
    compiled = record.compile(out, 1.5, 1)
    compiled.build(compiled.source)
    compiled.launch(out, 1.5, 1)
    ok = float(out[0]) == 1.5 and int(out[1]) == 1
    print(f"{'PASS' if ok else 'FAIL'} out={out.tolist()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
