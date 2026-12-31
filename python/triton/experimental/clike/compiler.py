"""C-like compilation flow that calls the selected backend."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .cache_key import cache_dir, cache_key
from .ir import Module, verify
from .runtime import Backend, get_backend


@dataclass
class CompiledKernel:
    backend: Backend
    module: Module
    source: str
    workdir: Path
    binary: Any = None

    def build(self, source: Optional[str] = None) -> Any:
        """Compile the generated source, or the given one, into a device binary."""
        if source is not None:
            self.binary = self.backend.runtime.build(source, self.workdir)
        elif self.binary is None:
            self.binary = self.backend.runtime.build(self.source, self.workdir)
        return self.binary

    def launch(self, *args: Any) -> Any:
        """Run the kernel on the device, building it first if needed."""
        return self.backend.runtime.launch(self.build(), self.module, list(args))


def parse_kernel(vendor: str, target: str, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
    return _parse(get_backend(vendor, target), fn, signature, constexprs)


def _parse(backend: Backend, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
    module = backend.parse(fn, signature, constexprs)
    verify(module)
    for run_pass in backend.passes:
        run_pass(module)
        verify(module)
    return module


def compile_kernel(vendor: str, target: str, fn: Callable[..., Any], signature: dict, constexprs: dict,
                  profile: bool = False) -> CompiledKernel:
    backend = get_backend(vendor, target)
    module = _parse(backend, fn, signature, constexprs)
    source = backend.codegen.emit(module, profile=profile)
    workdir = cache_dir(cache_key(vendor, target, fn, signature, constexprs, profile))
    return CompiledKernel(backend, module, source, workdir)


def launch(kernel: CompiledKernel, args: list) -> Any:
    return kernel.launch(*args)
