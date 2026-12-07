import importlib.util
import warnings
from pathlib import Path

import pytest

import triton.language.target_info as target_info
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import ConstexprFunction


def test_is_hip_gfx1250_is_importable():
    # Packages written against Triton 3.8/3.9, such as vLLM's triton_kernels,
    # import is_hip_gfx1250; upstream main names it is_hip_cdna5.
    from triton.language.target_info import is_hip_cdna5, is_hip_gfx1250

    assert isinstance(is_hip_gfx1250, ConstexprFunction)
    assert is_hip_cdna5 is is_hip_gfx1250


@pytest.mark.parametrize(
    "target, expected",
    [
        (GPUTarget("hip", "gfx1250", 32), True),
        (GPUTarget("hip", "gfx1250-strict", 32), True),
        (GPUTarget("hip", "gfx1201", 32), False),
        (GPUTarget("hip", "gfx1100", 32), False),
        (GPUTarget("hip", "gfx950", 64), False),
        (GPUTarget("hip", "gfx942", 64), False),
        (GPUTarget("cuda", 90, 32), False),
        (None, False),
    ],
    ids=["gfx1250", "gfx1250-strict", "gfx1201", "gfx1100", "gfx950", "gfx942", "cuda-sm90", "no-target"],
)
def test_is_hip_gfx1250_matches_only_gfx1250(monkeypatch, target, expected):
    monkeypatch.setattr(target_info, "current_target", lambda: target)
    assert target_info.is_hip_gfx1250() is expected
    assert target_info.is_hip_cdna5() is expected
    # The existing CDNA predicates keep their own architectures.
    assert target_info.is_hip_cdna4() is (target is not None and target.arch == "gfx950")


def test_triton_kernels_reexports_is_hip_gfx1250():
    # Load the triton_kernels source next to this test rather than whatever
    # triton_kernels the environment has installed.
    path = Path(__file__).resolve().parents[3] / "triton_kernels" / "triton_kernels" / "target_info.py"
    if not path.is_file():
        pytest.skip("the triton_kernels source tree is not available")
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("_flagtree_triton_kernels_target_info", path)
    kernels_target_info = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels_target_info)

    for name in ("is_hip_gfx1250", "is_hip_cdna5"):
        assert getattr(kernels_target_info, name) is getattr(target_info, name)
        assert name in kernels_target_info.__all__


def test_compiling_for_gfx1250_warns_that_flagtree_does_not_support_it():
    amd = pytest.importorskip("triton.backends.amd.compiler")
    with pytest.warns(RuntimeWarning, match=r"FlagTree does not support gfx1250 \(CDNA5\)"):
        amd.HIPOptions(arch="gfx1250")


@pytest.mark.parametrize("arch", ["gfx1201", "gfx1100", "gfx950", "gfx942"])
def test_supported_amd_targets_do_not_warn(arch):
    amd = pytest.importorskip("triton.backends.amd.compiler")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        amd.HIPOptions(arch=arch)
