# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Native Triton CompiledKernel/EVAS driver initialization, without an SDK."""

from types import SimpleNamespace

from triton.backends.compiler import GPUTarget
from triton.backends.evas.driver import EvasDriver


def test_compiled_kernel_initializes_launcher_and_load_hooks_once(monkeypatch):
    from triton import knobs
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime import driver

    instance = EvasDriver()
    events = []

    def make_launcher(source, metadata):
        events.append("initialize")

        def launch(*args):
            assert args[4] is image
            events.append("launch")

        return launch

    monkeypatch.setattr(instance, "launcher_cls", make_launcher)
    monkeypatch.setattr(driver, "_active", instance)
    monkeypatch.setattr(knobs.runtime, "kernel_load_start_hook", lambda *_: events.append("load start"))
    monkeypatch.setattr(knobs.runtime, "kernel_load_end_hook", lambda *_: events.append("load end"))
    # launch_metadata() also requests handle initialization when an enter hook
    # is installed. It must reuse the adapter instead of creating another one.
    monkeypatch.setattr(knobs.runtime, "launch_enter_hook", lambda *_: None)
    monkeypatch.setattr(knobs.runtime, "launch_exit_hook", None)
    image = b"\x7fELFtest"
    kernel = CompiledKernel.__new__(CompiledKernel)
    kernel.src = SimpleNamespace()
    kernel.metadata = SimpleNamespace(target=GPUTarget("evaca", "epoch100", 0), shared=0, num_warps=0)
    kernel.metadata_group, kernel.packed_metadata = {}, ()
    kernel.name, kernel.hash = "test_kernel", "driver-init-regression"
    kernel.kernel = image
    kernel.module = kernel.function = kernel._run = None
    for _ in range(2):
        kernel[(1, 1, 1)]()
    assert events == ["initialize", "load start", "load end", "launch", "launch"]
    assert kernel.module is image and kernel.function is image
    assert kernel.n_regs is None and kernel.n_spills is None
