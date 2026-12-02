# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""The composite adapter preserves the public content-verified pool contract."""

from types import SimpleNamespace

import pytest

from flagtree.flagmega.runtime import loader
from flagtree.flagmega.runtime.module import (
    GeneratedTirCallGraphModule,
    GeneratedTirCompositeModelModule,
)
from flagtree.flagmega.runtime.shared_readonly import SharedReadonlyPool


@pytest.mark.parametrize("share", [False, True])
@pytest.mark.gpu
def test_public_composite_loading_preserves_shared_pool(monkeypatch, tmp_path, share):
    # Isolate public adapter dispatch from device allocation. The subclass's
    # real load override must still run its ownership initialization.
    runtime = GeneratedTirCompositeModelModule.__new__(GeneratedTirCompositeModelModule)
    runtime._kda_config = SimpleNamespace(logical_types=None)
    received = []

    def allocate(self, device="cuda:0", *, shared_rdata=None):
        received.append((self, device, shared_rdata))
        return self

    monkeypatch.setattr(GeneratedTirCallGraphModule, "load", allocate)
    source = tmp_path / "generated_kernels.py"
    source.write_text("def run():\n    pass\n", encoding="utf-8")
    manifest = {
        "status": "executable",
        "target": "nvidia-sm90",
        "semantic_hash": "0" * 64,
        "codegen_backend": "triton",
        "codegen": {"kind": "tir_call_graph/v1", "source": source.name, "symbol": "run"},
    }
    monkeypatch.setattr(loader, "load_artifact", lambda *a, **k: (manifest, None))
    monkeypatch.setattr(loader.package_registry, "resolve", lambda *a: SimpleNamespace(factory=lambda *a: runtime))
    pool = SharedReadonlyPool(16, device="cpu") if share else None
    result = loader.load(tmp_path, device="cpu", shared_rdata=pool)
    assert result is runtime
    assert received == [(runtime, "cpu", pool)]
