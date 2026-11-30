"""Exercise the production dependency loader in fresh Ascend processes."""
import os
import subprocess
import sys

import pytest

from triton.flagtune._dependencies import _needs_xgboost_isolation


@pytest.mark.parametrize("order", ["torch-first", "flagtune-first", "foreign-first", "foreign-used-first"])
def test_ascend_xgboost_native_load_order(order, tmp_path):
    if not _needs_xgboost_isolation():
        pytest.skip("requires Linux Ascend runtime")
    code = '''
import json
import sys
from pathlib import Path

if sys.argv[1] == "foreign-used-first":
    import xgboost
    import numpy as np
    foreign_features = np.array([[0., 1.], [1., 0.]], dtype=np.float32)
    foreign_model = xgboost.XGBRanker(n_estimators=2, n_jobs=1)
    foreign_model.fit(foreign_features, np.array([0., 1.]), group=[2])
    foreign_predictions = foreign_model.predict(foreign_features)
if sys.argv[1] != "flagtune-first":
    import torch
    tensor = torch.empty(1)
if sys.argv[1] == "foreign-first":
    import xgboost
foreign = sys.modules.get("xgboost")
from triton.flagtune._dependencies import require_xgboost
from triton.flagtune.contract.archive import platform_package_name, write_platform_package
from triton.flagtune.contract.identity import ModelIdentity, gpu_metadata, make_dtype_key
from triton.flagtune.contract.operator_schema import parse_operator_config
from triton.flagtune.runtime.proposer import load_model_bundle
from triton.flagtune.training.ranker import XGBoostTrainingOptions, export_ranker_model, train_xgboost_ranker

xgb = require_xgboost("subprocess regression")
import torch
import numpy as np
assert require_xgboost("repeated load") is xgb
if foreign is not None:
    assert sys.modules["xgboost"] is foreign
    assert xgb is not foreign

root = Path(sys.argv[2])
variant = parse_operator_config({
    "op_id": "tests/progress",
    "variants": {
        "kernel": {
            "inputs": {"N": {}},
            "params": {"BLOCK": {"values": [16, 32]}},
            "features": ["N", "BLOCK"],
        },
    },
}).get_variant("kernel")
gpu = dict(gpu_metadata(
    backend="npu", vendor="huawei", device_name="Ascend910B4", architecture="ascend910b4",
))
dtypes = ["float32", "float32"]
identity = ModelIdentity(gpu["platform_key"], variant.op_id, variant.name, make_dtype_key(dtypes))
benchmark_path = root / "benchmark.jsonl"
with benchmark_path.open("w", encoding="utf-8") as handle:
    for size in (64, 128):
        for block, latency in ((16, 2.0), (32, 1.0)):
            print(json.dumps({
                "schema_version": 2,
                "model_identity": {"platform_key": identity.platform_key, "dtype_key": identity.dtype_key},
                "dtypes": {"inputs": dtypes[:1], "outputs": dtypes[1:]},
                "device": {"metadata": gpu},
                "ranking_group": {
                    "operator_id": identity.op_id, "variant": identity.variant,
                    "dimensions": {"N": size}, "model_dtype_key": identity.dtype_key,
                },
                "inputs": {"N": size},
                "config": {"BLOCK": block},
                "latency_ms": latency,
            }), file=handle)

model, summary = train_xgboost_ranker(
    variant, benchmark_path, XGBoostTrainingOptions(n_estimators=2, n_jobs=1, min_train_rows=2, show_progress=True),
)
assert isinstance(model, xgb.XGBRanker)
assert len(model.callbacks) == 1
assert isinstance(model.callbacks[0], xgb.callback.TrainingCallback)
version = "1.0.0"
exported = export_ranker_model(
    model, variant, root / "stage", summary, identity=identity, dtypes=dtypes, gpu=gpu, model_version=version,
)
packages = root / "packages"
packages.mkdir()
write_platform_package(
    packages / platform_package_name(identity.platform_key, version),
    platform_key=identity.platform_key, package_version=version, model_archives={identity: exported.model_path},
)
loaded = load_model_bundle(
    identity.op_id, identity.variant, platform_key=identity.platform_key, dtype_key=identity.dtype_key,
    model_version=version,
)
assert loaded.identity == identity
features = np.array([[64, 16], [64, 32]], dtype=np.float32)
predictions = loaded.predictor.predict(features)
assert np.isfinite(predictions).all()
np.testing.assert_allclose(model.predict(features), predictions)
if sys.argv[1] == "foreign-used-first":
    assert np.isfinite(foreign_predictions).all()
    np.testing.assert_allclose(foreign_model.predict(foreign_features), foreign_predictions)
print("training, prediction, reload passed")
'''
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "FLAGTUNE_MODEL_DIR": str(tmp_path / "packages"),
        "FLAGTUNE_DISABLE_REMOTE": "1",
    }
    result = subprocess.run([sys.executable, "-c", code, order, str(tmp_path)], env=env, capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reload passed" in result.stdout
    assert "Exception ignored" not in result.stderr


def test_flagtune_import_keeps_xgboost_lazy():
    code = '''
import sys
import triton.flagtune
from triton.flagtune import _dependencies
assert "xgboost" not in sys.modules
assert _dependencies._XGBOOST_LIBRARY is None
print("lazy import passed")
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
