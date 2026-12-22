from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from triton.flagtune import _dependencies
from triton.flagtune._dependencies import FlagTuneDependencyError
from triton.flagtune.runtime import model_loader, model_sources
from triton.flagtune.runtime.errors import ModelValidationError


def _missing_module(name: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(f"No module named {name!r}", name=name)


def test_optional_dependency_error_identifies_package_and_extra(monkeypatch):

    def fail_import(name):
        raise _missing_module(name)

    monkeypatch.setattr(_dependencies, "import_module", fail_import)

    with pytest.raises(
            FlagTuneDependencyError,
            match="requires optional dependency 'numpy'.*'flagtune' extra",
    ) as error:
        _dependencies.require_optional_dependency(
            "numpy",
            distribution_name="numpy",
            feature="FlagTune test feature",
        )

    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == "numpy"


def test_xgboost_dependency_check_reports_missing_scikit_learn(monkeypatch):

    def import_without_sklearn(name):
        if name == "xgboost":
            return SimpleNamespace()
        raise _missing_module(name)

    monkeypatch.setattr(_dependencies, "import_module", import_without_sklearn)

    with pytest.raises(
            FlagTuneDependencyError,
            match="requires optional dependency 'scikit-learn'",
    ):
        _dependencies.require_xgboost("FlagTune model loading")


@pytest.mark.parametrize(("module", "distribution"), [("xgboost", "xgboost"), ("sklearn", "scikit-learn")])
@pytest.mark.parametrize("error_type", [ModuleNotFoundError, OSError, ValueError])
def test_download_checks_dependencies_before_network(tmp_path, monkeypatch, module, distribution, error_type):
    import_error = (_missing_module(module)
                    if error_type is ModuleNotFoundError else error_type(f"{module} failed to initialize"))

    def import_dependency(name):
        if name == module:
            raise import_error
        return SimpleNamespace()

    cache = tmp_path / "cache"
    monkeypatch.setenv("FLAGTUNE_MODEL_CACHE", str(cache))
    monkeypatch.delenv("FLAGTUNE_MODEL_DIR", raising=False)
    monkeypatch.delenv("FLAGTUNE_DISABLE_REMOTE", raising=False)
    monkeypatch.setattr(_dependencies, "import_module", import_dependency)
    monkeypatch.setattr(model_loader, "_open_https", lambda *_args, **_kwargs: pytest.fail("unexpected model download"))
    monkeypatch.setattr(model_sources, "resolve_package_info",
                        lambda *_args, **_kwargs: pytest.fail("unexpected Manifest lookup"))
    package = model_sources.RemotePackage(
        "1.0.0",
        "https://models.example.com/nvidia-h20_v1.0.0.tar.gz",
        "0" * 64,
    )

    manager = model_loader.FlagTuneModelManager()
    message = f"requires optional dependency '{distribution}'"
    with pytest.raises(FlagTuneDependencyError, match=message) as download_error:
        manager._download_package("nvidia-h20", package, remote_disabled=False)
    with pytest.raises(ModelValidationError, match=message) as error:
        manager.load("flaggems/mm", "gemv", platform_key="nvidia-h20", dtype_key="bf16-bf16-bf16")

    assert isinstance(error.value.__cause__, FlagTuneDependencyError)
    assert error.value.__cause__.__cause__ is import_error
    assert download_error.value.__cause__ is import_error
    assert not cache.exists()


def test_download_preserves_dependency_error_from_package_validation(tmp_path, monkeypatch):
    payload = b"downloaded platform package"
    dependency_error = FlagTuneDependencyError("XGBoost is unavailable")

    class Response:

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return payload

    manager = model_loader.FlagTuneModelManager()
    monkeypatch.setenv("FLAGTUNE_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(model_loader, "require_xgboost", lambda _feature: None)
    monkeypatch.setattr(model_loader, "_open_https", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(
        model_loader,
        "read_platform_package_bytes",
        lambda *_args, **_kwargs: object(),
    )

    def reject_package(*_args, **_kwargs):
        raise dependency_error

    monkeypatch.setattr(manager, "_validate_package_for_cache", reject_package)
    package = model_sources.RemotePackage(
        "1.0.0",
        "https://models.example.com/nvidia-h20_v1.0.0.tar.gz",
        hashlib.sha256(payload).hexdigest(),
    )

    with pytest.raises(FlagTuneDependencyError) as error:
        manager._download_package("nvidia-h20", package)

    assert error.value is dependency_error
    assert not list(tmp_path.rglob("*.tar.gz"))
