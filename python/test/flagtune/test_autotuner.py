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


@pytest.mark.parametrize("top_k", [1, 2, 3, 4, 10])
@pytest.mark.parametrize(("include_stages", "candidate_order"), [
    (True, [2, 4, 1, 3, 5]),
    (False, [2, 1, 3, 4, 5]),
])
def test_top_k_limits_original_configs_and_preserves_hooks(monkeypatch, top_k, include_stages, candidate_order):
    from triton.flagtune.contract.operator_schema import parse_operator_config
    from triton.flagtune.runtime import proposer

    identity = ModelIdentity("nvidia-h20", "test/add", "general", "bf16")
    params = {"BLOCK": {"values": [32, 64]}}
    if include_stages:
        params["num_stages"] = {"values": [2, 3]}
    variant = parse_operator_config({
        "op_id": identity.op_id,
        "variants": {"general": {
            "inputs": {"N": {}},
            "params": params,
            "features": ["BLOCK"],
        }},
    }).get_variant("general")
    model = SimpleNamespace(predict=lambda matrix: matrix[:, 0])
    monkeypatch.setattr(proposer, "load_model_bundle",
                        lambda *a, **kw: SimpleNamespace(variant=variant, predictor=model))
    monkeypatch.setattr(proposer, "_TOP_K_CACHE", None)
    monkeypatch.setenv("FLAGTUNE_TOP_K", str(top_k))
    monkeypatch.delenv("FLAGTUNE_DISABLE_OPS", raising=False)
    monkeypatch.setattr("triton.flagtune.is_enabled", lambda: True)

    hooks = []
    launches = []

    def config(block, stages, extra):
        return triton.Config({"BLOCK": block, "EXTRA": extra}, num_stages=stages, maxnreg=32, ir_override="test.ttir",
                             pre_hook=lambda args: hooks.append(extra))

    # EXTRA is outside the schema. BLOCK=64 forms one or two groups depending
    # on whether the schema includes num_stages.
    configs = [
        config(64, 2, 0),  # removed by early_config_prune
        config(32, 2, 1),
        config(64, 2, 2),
        config(64, 2, 3),
        config(64, 3, 4),
        config(64, 3, 5),
    ]

    def measure(launch, quantiles):
        launch()
        return [10.0 - launches[-1]["EXTRA"]]

    monkeypatch.setattr(autotuner_mod, "resolve_benchmarker",
                        lambda *args, **kwargs: SimpleNamespace(benchmark=measure, protocol=None))

    @flagtune(configs=configs, key=["N"], op_id=identity.op_id, variant=identity.variant,
              prune_configs_by={"early_config_prune": lambda candidates, args, **kw: candidates[1:]})
    @triton.jit
    def kernel(N, BLOCK, EXTRA):
        pass

    monkeypatch.setattr(kernel, "_runtime_identity", lambda kwargs: identity)
    kernel.cache_results = False
    monkeypatch.setattr(kernel.fn, "run", lambda *args, **kwargs: launches.append(kwargs))
    kernel.run(128)
    kernel.run(128)

    expected = candidate_order[:top_k]
    winner = max(expected)
    assert kernel.best_config.pre_hook is configs[winner].pre_hook
    # A later tuning run must still see the original configuration values.
    kernel.best_config.kwargs["BLOCK"] = 128
    assert configs[winner].kwargs["BLOCK"] in (32, 64)
    # Initial candidate benchmarks, the winning launch, and a cache hit.
    assert hooks == expected + [winner, winner]
    assert launches == [configs[i].all_kwargs() for i in hooks]
