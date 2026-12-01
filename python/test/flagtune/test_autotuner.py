"""Test FlagTune autotuner dtype identity extraction."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import pytest
import triton

from triton.flagtune import flagtune
from triton.flagtune.runtime import autotuner as autotuner_mod
from triton.flagtune.contract.identity import ModelIdentity
from triton.flagtune.runtime.autotuner import Flagtuner, _infer_tensor_dtypes


class _DtypeLookalike:
    """Expose a dtype attribute without representing a tensor argument."""

    dtype = torch.float16


def test_default_dtype_extraction_ignores_non_tensor_dtype_attributes():
    """Keep FlagTree's default identity aligned with FlagGems LibTuner."""
    tensor = torch.empty(1, dtype=torch.bfloat16)

    assert _infer_tensor_dtypes((tensor, _DtypeLookalike())) == (torch.bfloat16, )


def test_enabled_flagtune_propagates_model_initialization_failure(monkeypatch):
    """An explicitly enabled model contract must never degrade to Triton pruning."""
    identity = ModelIdentity("nvidia-h20", "flaggems/mm", "gemv", "bf16-bf16-bf16")
    tuner = Flagtuner.__new__(Flagtuner)
    tuner._flagtune_op_id = "flaggems/mm"
    tuner._flagtune_variant = "gemv"
    tuner._flagtune_models = {}
    monkeypatch.setattr("triton.flagtune.is_enabled", lambda: True)
    monkeypatch.setattr(
        "triton.flagtune.runtime.proposer.load_model_bundle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad package")),
    )

    with pytest.raises(RuntimeError, match="bad package"):
        tuner._ensure_flagtune(identity)


def test_enabled_flagtune_propagates_identity_failure(monkeypatch):
    """Identity failures are contract failures when the named tuner is enabled."""
    tuner = Flagtuner.__new__(Flagtuner)
    tuner._flagtune_op_id = "flaggems/mm"
    tuner._flagtune_variant = "gemv"
    tuner.nargs = {}
    monkeypatch.setattr("triton.flagtune.is_enabled", lambda: True)
    monkeypatch.setattr(
        autotuner_mod.Autotuner,
        "prune_configs",
        lambda _self, _kwargs: ["baseline"],
    )
    monkeypatch.setattr(
        tuner,
        "_runtime_identity",
        lambda _kwargs: (_ for _ in ()).throw(ValueError("no identity")),
    )

    with pytest.raises(ValueError, match="no identity"):
        tuner.prune_configs({})


def test_ranked_configs_keep_original_launch_options_and_hooks(monkeypatch):
    from triton.flagtune.contract.operator_schema import parse_operator_config
    from triton.flagtune.runtime import proposer

    identity = ModelIdentity("huawei-ascend910b4", "test/add", "general", "bf16")
    variant = parse_operator_config({
        "op_id": identity.op_id,
        "variants":
        {"general": {
            "inputs": {"N": {}},
            "params": {"BLOCK": {"values": [32, 64]}},
            "features": ["BLOCK"],
        }},
    }).get_variant("general")
    model = SimpleNamespace(predict=lambda matrix: matrix[:, 0])
    monkeypatch.setattr(proposer, "load_model_bundle",
                        lambda *a, **kw: SimpleNamespace(variant=variant, predictor=model))
    monkeypatch.setattr(proposer, "_TOP_K_CACHE", 1)
    monkeypatch.delenv("FLAGTUNE_DISABLE_OPS", raising=False)
    monkeypatch.setattr("triton.flagtune.is_enabled", lambda: True)

    hooks = []
    launches = []
    slower = triton.Config({"BLOCK": 64, "EXTRA": 1}, num_stages=2, pre_hook=lambda args: hooks.append("slower"))
    faster = triton.Config({"BLOCK": 64, "EXTRA": 2}, num_stages=4, maxnreg=32, ir_override="test.ttir",
                           pre_hook=lambda args: hooks.append("faster"))
    configs = [triton.Config({"BLOCK": 64, "EXTRA": 0}), triton.Config({"BLOCK": 32}), slower, faster]

    @flagtune(configs=configs, key=["N"], op_id=identity.op_id, variant=identity.variant,
              prune_configs_by={"early_config_prune": lambda candidates, args, **kw: candidates[1:]})
    @triton.jit
    def kernel(N, BLOCK, EXTRA):
        pass

    def measure(launch, quantiles):
        launch()
        return [1.0 if launches[-1]["EXTRA"] == 2 else 2.0]

    monkeypatch.setattr(kernel, "_runtime_identity", lambda kwargs: identity)
    kernel.do_bench = measure
    kernel.cache_results = False
    monkeypatch.setattr(kernel.fn, "run", lambda *args, **kwargs: launches.append(kwargs))
    kernel.run(128)
    kernel.run(128)

    assert kernel.best_config is faster
    assert hooks == ["slower", "faster", "faster", "faster"]
    assert launches == [slower.all_kwargs(), faster.all_kwargs(), faster.all_kwargs(), faster.all_kwargs()]
