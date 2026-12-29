"""C-like decorator, shared backend registry and dispatch."""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable

from .ast import ASTParser
from .cache_key import cache_key
from .ir import Module
from .ir.types import PtrType, ScalarType, Type, f32, i1, i32, i64


class Backend:
    """Base class for C-like backends."""

    vendor: str = ""
    target: str = ""
    ast_parser: type[ASTParser] = ASTParser
    language: Any = None
    codegens: dict[str, Any] = {}
    runtime: Any = None
    passes: tuple = ()
    num_threads: int = 1

    def __init__(self, codegen: str) -> None:
        if codegen not in self.codegens:
            raise KeyError(f"C-like target {self.vendor}/{self.target} has no codegen {codegen!r}; "
                           f"available: {', '.join(self.codegens)}")
        self.codegen_name = codegen
        self.codegen = self.codegens[codegen]

    def parse(self, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
        return self.ast_parser(self).parse(fn, signature, constexprs)


registry: dict[tuple[str, str], type[Backend]] = {}


def register_backend(backend: type[Backend]) -> type[Backend]:
    if not backend.vendor or not backend.target:
        raise ValueError("C-like backend needs a vendor and a target")
    key = (backend.vendor, backend.target)
    if not backend.codegens:
        raise ValueError(f"C-like backend {backend.vendor}/{backend.target} needs at least one codegen")
    if key in registry:
        raise ValueError(f"C-like backend {backend.vendor}/{backend.target} is already registered")
    registry[key] = backend
    return backend


def get_backend(vendor: str, target: str, codegen: str) -> Backend:
    key = (vendor, target)
    if key not in registry:
        package = f"triton.clike_backends.{vendor}"
        module = f"{package}.{target}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name not in (module, package, "triton.clike_backends"):
                raise
    if key not in registry:
        raise KeyError(f"unknown C-like target {vendor}/{target}")
    return registry[key](codegen)


_NUMPY = {
    "bool": "i1", "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
    "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64",
    "float16": "f16", "bfloat16": "bf16", "float32": "f32", "float64": "f64",
}


def infer_type(arg: Any) -> Type:
    if isinstance(arg, bool):
        return i1
    if isinstance(arg, int):
        return i32 if -2**31 <= arg < 2**31 else i64
    if isinstance(arg, float):
        return f32
    dtype = getattr(arg, "dtype", None)
    if dtype is not None:
        name = str(dtype).replace("torch.", "")
        if name not in _NUMPY:
            raise TypeError(f"unsupported dtype {dtype}")
        scalar = ScalarType(_NUMPY[name])
        return PtrType(scalar) if getattr(arg, "ndim", 0) else scalar
    raise TypeError(f"unsupported kernel argument {type(arg).__name__}")


class ClikeFunction:
    def __init__(self, fn: Callable[..., Any], vendor: str, target: str, codegen: str) -> None:
        self.fn = fn
        self.vendor = vendor
        self.target = target
        self.codegen = codegen
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self.params = inspect.signature(fn)
        self.constexprs = {n for n, p in self.params.parameters.items()
                           if getattr(p.annotation, "__name__", p.annotation) in ("constexpr", "tl.constexpr")}
        self._cache: dict[str, Any] = {}

    def _bind(self, args, kwargs):
        bound = self.params.bind(*args, **kwargs)
        bound.apply_defaults()
        signature, constexprs, values = {}, {}, []
        for name, arg in bound.arguments.items():
            if name in self.constexprs:
                constexprs[name] = arg
            else:
                signature[name] = infer_type(arg)
                values.append(arg)
        return signature, constexprs, values

    def _compiled(self, signature, constexprs):
        from .compiler import compile_kernel
        key = cache_key(self.vendor, self.target, self.codegen, self.fn, signature, constexprs)
        if key not in self._cache:
            self._cache[key] = compile_kernel(self.vendor, self.target, self.codegen, self.fn, signature, constexprs)
        return self._cache[key]

    def compile(self, *args, **kwargs):
        """Compile without running and return the compiled kernel."""
        signature, constexprs, _ = self._bind(args, kwargs)
        return self._compiled(signature, constexprs)

    def __call__(self, *args, **kwargs):
        from .compiler import launch
        signature, constexprs, values = self._bind(args, kwargs)
        return launch(self._compiled(signature, constexprs), values)


def clike(vendor: str, target: str, codegen: str):
    get_backend(vendor, target, codegen)

    def decorate(fn: Callable[..., Any]) -> ClikeFunction:
        return ClikeFunction(fn, vendor, target, codegen)

    return decorate
