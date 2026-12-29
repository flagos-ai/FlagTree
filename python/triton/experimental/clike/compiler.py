"""C-like compilation flow that calls the selected backend."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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


def parse_kernel(vendor: str, target: str, codegen: str, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
    return _parse(get_backend(vendor, target, codegen), fn, signature, constexprs)


def _parse(backend: Backend, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
    module = backend.parse(fn, signature, constexprs)
    verify(module)
    for run_pass in backend.passes:
        run_pass(module)
        verify(module)
    return module


def compile_kernel(vendor: str, target: str, codegen: str, fn: Callable[..., Any], signature: dict, constexprs: dict) -> CompiledKernel:
    backend = get_backend(vendor, target, codegen)
    module = _parse(backend, fn, signature, constexprs)
    source = backend.codegen.emit(module)
    workdir = cache_dir(cache_key(vendor, target, codegen, fn, signature, constexprs))
    return CompiledKernel(backend, module, source, workdir)


def launch(kernel: CompiledKernel, args: list) -> Any:
    if kernel.binary is None:
        kernel.binary = kernel.backend.runtime.build(kernel.source, kernel.workdir)
    return kernel.backend.runtime.launch(kernel.binary, kernel.module, args)
