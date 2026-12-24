import subprocess
from pathlib import Path

import pytest

import triton
from triton._flagtree_backend import FLAGTREE_BACKEND

from python.build_helpers import get_cmake_dir

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "hcu", reason="requires the FlagTree HCU backend")


@pytest.mark.parametrize("arch", ["gfx938", "gfx936"])
def test_tle_set_layout_isolation_mlir(arch):
    triton_opt = get_cmake_dir() / "third_party/hcu/bin/triton-opt"
    test = Path(__file__).resolve().parents[4] / "test/Conversion/tle_set_layout_isolation.mlir"
    filecheck = Path(triton.__file__).parent / "FileCheck"
    if not filecheck.is_file():
        pytest.fail(f"Missing bundled FileCheck at {filecheck}")
    output = subprocess.check_output([
        triton_opt, test, "-split-input-file",
        f"--convert-triton-to-tritongpu=target=hip:{arch} num-warps=4 threads-per-warp=64", "-verify-each"
    ])
    subprocess.run([filecheck, "--enable-var-scope", test], input=output, check=True)
