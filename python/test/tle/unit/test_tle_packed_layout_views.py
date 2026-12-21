# Copyright 2026 FlagOS Contributors

from pathlib import Path

import pytest
import torch
import triton
from triton._internal_testing import is_cuda

INPUTS = Path(__file__).resolve().parents[4] / "third_party/tle/test/GPU/Inputs"
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available() or not is_cuda(), reason="requires NVIDIA inline PTX"),
    pytest.mark.skip_if_tle_unsupported("gpu.set_layout"),
]


def _check_output(output, indices):
    expected = torch.zeros_like(output)
    expected[indices] = 5
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("view, indices", [("transpose", [0, 2]), ("reshape", [0, 1])])
def test_packed_asm_after_layout_view(view, indices):
    kernel = triton.compile(str(INPUTS / f"packed-{view}.ttir"), options={"num_warps": 4})
    output = torch.zeros(256, dtype=torch.int32, device="cuda")
    kernel[(1, 1, 1)](output, 0)

    # Only the pair containing 0 and 1 passes the mask. After transpose its
    # elements are two positions apart in the row-major output.
    _check_output(output, indices)


@pytest.mark.parametrize("reverse_requests", [False, True], ids=["store-first", "asm-first"])
def test_packed_asm_after_shared_reshape(tmp_path, reverse_requests):
    source = INPUTS / "packed-reshape-two-requests.ttir"
    if reverse_requests:
        lines = source.read_text().splitlines(keepends=True)
        first, second = [i for i, line in enumerate(lines) if "tle.gpu.set_layout %flat " in line]
        lines[first], lines[second] = lines[second], lines[first]
        source = tmp_path / source.name
        source.write_text("".join(lines))

    kernel = triton.compile(str(source), options={"num_warps": 4})
    output = torch.zeros(256, dtype=torch.int32, device="cuda")
    scratch = torch.full_like(output, -1)
    kernel[(1, 1, 1)](output, scratch, 0)
    _check_output(output, [0, 1])
    # allow_reorder may permute the values written by the other store.
    torch.testing.assert_close(scratch.sort().values, torch.arange(256, dtype=scratch.dtype, device=scratch.device))


@pytest.mark.parametrize("load_mask", [True, False], ids=["mask-true", "mask-false"])
def test_packed_asm_after_masked_load(tmp_path, load_mask):
    source = INPUTS / "packed-masked-load.ttir"
    if not load_mask:
        ir = source.read_text().replace("dense<true>", "dense<false>")
        source = tmp_path / source.name
        source.write_text(ir)

    kernel = triton.compile(str(source), options={"num_warps": 4})
    src = torch.arange(256, dtype=torch.int32, device="cuda") - 2
    output = torch.zeros_like(src)
    kernel[(1, 1, 1)](src, output, 0)
    # The loaded values start at -2 and the fallback starts at 0. A pair
    # passes the store mask when its second value is less than 3.
    _check_output(output, [0, 1, 2, 3] if load_mask else [0, 1])
