"""Compile-only tests for XPU3 rank-one tile analysis."""
import os
import re

import pytest
import triton
import triton.language as tl
from triton import knobs
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_ELFCONV = os.path.join(os.path.dirname(triton.__file__), "backends", "xpu", "xpu3", "bin", "xpu3-elfconv-triton")
pytestmark = pytest.mark.skipif("xpu" not in backends or not os.access(_ELFCONV, os.X_OK),
                                reason="Requires the XPU3 backend and toolchain")


@triton.jit
def _copy_rows(x, y, BLOCK: tl.constexpr, PERIOD: tl.constexpr, PITCH: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    i = pid.to(tl.int64) * BLOCK + lane
    idx = i
    if MODE == 1:
        idx = (pid * BLOCK).to(tl.int64) + lane
    elif MODE == 2:
        idx = i + 1
    elif MODE == 3:
        idx = i * 2
    col = idx % PERIOD
    if MODE == 4:
        col = (idx + 1) % PERIOD
    offset = (idx // PERIOD) * PITCH + col
    tl.store(y + i, tl.load(x + offset))


@pytest.mark.parametrize("period, pitch, mode, expected",
                         [(320, 320, 0, -1),  # Reconstructed index retains the signed remainder guard.
                          (321, 0, 0, 0),  # Periodic read traverses packet boundaries.
                          (321, 329, 0, 329),  # Padded rows.
                          (320, 0, 0, -1),  # Repeats start at packet boundaries.
                          (17, 0, 0, None),  # More than one boundary per packet.
                          (1101, 0, 0, None),  # The first tile does not contain two full rows.
                          (321, 1 << 30, 0, None),  # Pitched i64 row index may overflow.
                          (321, 321, 1, None),  # Multiplication may wrap before widening.
                          (321, 321, 2, None),  # Shifted origin.
                          (321, 321, 3, None),  # Non-unit step.
                          (321, 321, 4, None),  # Quotient and remainder of different values.
                          (321, 320, 0, None),  # Overlapping rows.
                          ])
def test_row_proof(period, pitch, mode, expected, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("TRITONXPU_DUMP_OFFSET_STATE", "1")
    source = ASTSource(fn=_copy_rows, signature={"x": "*fp32", "y": "*fp32"},
                       constexprs={"BLOCK": 2048, "PERIOD": period, "PITCH": pitch, "MODE": mode})
    with knobs.cache.scope(), knobs.compilation.scope():
        knobs.cache.dir = str(tmp_path)
        knobs.compilation.store_binary_only = False
        compiled = triton.compile(source, target=GPUTarget("xpu", 3, 1), options={"buffer_size_limit": 128})
    assert compiled.asm["xpubin"]
    trace = capfd.readouterr().err
    load = trace.split('"triton_xpu.gm2lm"')[0]
    assert load != trace
    proof = re.findall(r"symbolic tile, stride (-?\d+), row length (-?\d+), pitch (-?\d+)", load)
    if expected is None:
        assert not proof
    else:
        assert len(proof) == 1
        assert proof[0][1:] == (str(period), str(expected))
