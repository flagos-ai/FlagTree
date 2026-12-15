# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standalone CLI pipeline entry points, without an installed Triton package."""

import shutil
import subprocess

import pytest
from evas_test_support import TEST_ROOT


@pytest.mark.parametrize("pipeline", ["--triton-to-evas", "--pass-pipeline=builtin.module(triton-to-evas)"])
def test_standalone_masked_add(tmp_path, pipeline):
    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH")
    output = tmp_path / "lowered with spaces.mlir"
    result = subprocess.run([tool, str(TEST_ROOT / "Inputs/add.ttir"), pipeline, "-o",
                             str(output)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert "linalg.add" in lowered and "memref.copy" in lowered
    assert "tt.load" not in lowered and "tt.store" not in lowered
