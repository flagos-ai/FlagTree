from . import backends

from . import language
from .language import (
    make_partition_view,
    make_strided_view,
    make_gather_scatter_view,
    tile_load,
    tile_store,
)

try:
    from . import raw
except ModuleNotFoundError:
    raw = None

import ast
import importlib
from collections.abc import Callable, Iterable
from typing import Any, Dict, Optional, Union

from triton._C.libtriton import ir
from triton.runtime import JITFunction
from typing_extensions import override

from .language.builder import setup_unified_builder_with_tle_builder
from .language.primitives import TLE_PRIMITIVES

try:
    from triton._C.libtriton import tle as tle_ir
except ImportError:
    raise RuntimeError("tle is not available")

triton_compiler = importlib.import_module("triton.compiler", package=__package__)

_TLE_LANGUAGE_PREFIX = "triton.experimental.tle.language."
_TLE_PRIMITIVE_PREFIXES = (
    "triton.experimental.tle.",
    "tle.",
    "language.",
)


class TLEUnsupportedPrimitiveError(RuntimeError):
    """Raised when a backend does not declare support for a TLE primitive."""


def _callable_primitive_name(primitive: Callable[..., Any]) -> str:
    if primitive is scope:
        return "scope"
    dsa = vars(language).get("dsa")
    if dsa is not None and primitive is dsa.ascend.rint:
        return "dsa.ascend.rint"

    module = getattr(primitive, "__module__", "")
    qualname = getattr(primitive, "__qualname__", "")
    if module.startswith(_TLE_LANGUAGE_PREFIX):
        if module.endswith(".dsa.ascend.pipe"):
            name = primitive_name(f"{module}.{qualname}")
            if name in TLE_PRIMITIVES:
                return name
        module_parts = set(module[len(_TLE_LANGUAGE_PREFIX):].split("."))
        candidates = {name for name in TLE_PRIMITIVES if name == qualname or name.endswith(f".{qualname}")}
        scoped = {name for name in candidates if "." in name and name.split(".", 1)[0] in module_parts}
        if len(scoped) == 1:
            return scoped.pop()
        if qualname in candidates:
            return qualname
        raise ValueError(f"{primitive!r} is not listed in TLE_PRIMITIVES")

    name = getattr(primitive, "__name__", "")
    if name not in TLE_PRIMITIVES:
        raise ValueError(f"{primitive!r} is not listed in TLE_PRIMITIVES")

    import triton.language as tl

    language_extensions = getattr(tl, "ext", None)
    try:
        extension = getattr(language_extensions, name) if language_extensions is not None else None
    except (AttributeError, RuntimeError):
        extension = None
    if extension is primitive:
        return name
    raise ValueError(f"{primitive!r} is not a registered backend language extension")


def primitive_name(primitive: str | Callable[..., Any]) -> str:
    """Return the stable public whitelist name for a TLE primitive."""
    if isinstance(primitive, str):
        name = primitive
        for prefix in _TLE_PRIMITIVE_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name.startswith("language."):
            name = name[len("language."):]
    else:  # callable(primitive)
        return _callable_primitive_name(primitive)

    aliases = (
        ("core.", ""),
        ("dsa.core.", "dsa."),
        ("dsa.ascend.pipe.pipe_value.", "pipe."),
        ("dsa.ascend.pipe.pipe_reader.", "pipe.reader."),
        ("dsa.ascend.pipe.pipe_writer.", "pipe.writer."),
    )
    for prefix, replacement in aliases:
        if name.startswith(prefix):
            name = replacement + name[len(prefix):]
            break
    if name == "pipe.pipe":
        return "pipe"
    if not name or name.startswith(".") or name.endswith("."):
        raise ValueError(f"invalid TLE primitive name: {primitive!r}")
    return name


def get_supported_primitives() -> frozenset[str]:
    """Return the TLE primitives declared by the active backend."""
    if backends.BACKEND != "ascend":
        return frozenset()

    from triton.backends.ascend.tle_supported import TLE_SUPPORTED_PRIMITIVES

    return TLE_PRIMITIVES.intersection(TLE_SUPPORTED_PRIMITIVES)


_PrimitiveArg = Union[str, Callable[..., Any]]


def _unsupported_primitives(primitives: _PrimitiveArg | Iterable[_PrimitiveArg]) -> list[str]:
    if isinstance(primitives, str) or callable(primitives):
        primitives = [primitives]
    supported = get_supported_primitives()
    return [name for name in map(primitive_name, primitives) if name not in supported]


def is_tle_supported(primitives: _PrimitiveArg | Iterable[_PrimitiveArg]) -> bool:
    """Return whether the backend explicitly declares every requested primitive."""
    return not _unsupported_primitives(primitives)


def require_tle(primitives: _PrimitiveArg | Iterable[_PrimitiveArg]) -> None:
    """Raise if any requested TLE primitive is unsupported."""
    unsupported = _unsupported_primitives(primitives)
    if unsupported:
        names = ", ".join(map(repr, unsupported))
        raise TLEUnsupportedPrimitiveError(f"backend {backends.BACKEND!r} does not support TLE primitive(s) {names}")


class scope:
    """Scope marker for `with tle.scope(core_mode=...)`."""

    def __init__(self, *, core_mode):
        if core_mode not in ("cube", "vector"):
            raise ValueError(f'core_mode must be "cube" or "vector", got {core_mode!r}')
        self.core_mode = core_mode

    def __enter__(self):
        raise RuntimeError("tle.scope() can only be used inside a Triton kernel")

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _is_tle_attr_call(context, attr):
    return isinstance(context, ast.Call) and isinstance(context.func, ast.Attribute) and context.func.attr == attr


def _validate_tle_scope(context):
    if context.args:
        raise ValueError("tle.scope() only accepts keyword arguments")
    keywords = {kw.arg: kw.value for kw in context.keywords}
    if set(keywords) != {"core_mode"}:
        raise ValueError('tle.scope() requires exactly core_mode="cube" or core_mode="vector"')
    value = keywords["core_mode"]
    if not isinstance(value, ast.Constant) or value.value not in ("cube", "vector"):
        raise ValueError('tle.scope() core_mode must be the literal "cube" or "vector"')


def _emit_tle_scope(generator, node):
    from triton.language.extra.cann.extension.code_generator import handle_scope_with

    return handle_scope_with(generator, node)


def tle_patch_for_triton_compile():
    original_compile_fn = triton_compiler.compile

    def tle_compile(src, target=None, options=None):
        # ir.context() will return a new MLIRContext each time, here should keep the same context
        cur_context = ir.context()
        tle_ir.load_dialects(cur_context)
        # commonir: load tile.* dialect only when the Ascend DSA plugin is present.
        if hasattr(tle_ir, "dsa_ir"):
            tle_ir.dsa_ir.load_tile_dialects(cur_context)

        original_context_fn = ir.context

        def patched_context():
            return cur_context

        ir.context = patched_context

        try:
            compiled_kernel = original_compile_fn(src, target, options)
        finally:
            ir.context = original_context_fn

        return compiled_kernel

    return tle_compile


code_generator = importlib.import_module("triton.compiler.code_generator", package=__package__)


class TleCodeGenerator(code_generator.CodeGenerator):

    def __init__(self, context, prototype, gscope, function_name, jit_fn: JITFunction, *, options, codegen_fns,
                 module_map, is_gluon, module=None, is_kernel=False, function_types: Optional[Dict] = None,
                 noinline=False, caller_context=None, file_name: Optional[str] = None, begin_line=0):
        super().__init__(context, prototype, gscope, function_name, jit_fn, options=options, codegen_fns=codegen_fns,
                         module_map=module_map, is_gluon=is_gluon, module=module, is_kernel=is_kernel,
                         function_types=function_types, noinline=noinline, caller_context=caller_context,
                         file_name=file_name, begin_line=begin_line)

        # Stack to keep track of active `with`-hints (e.g., tle.hint(...))
        # Each entry is a dict mapping hint names to literal values.
        self.with_hints = []

        if not is_gluon:
            self.tle_builder = self.builder
        else:
            self.tle_builder = None

        if backends.BACKEND == "ascend":
            from .language.dsa.ascend.pipe import reset_pipe_event_allocator
            reset_pipe_event_allocator()

    @override
    def visit_With(self, node):
        assert len(node.items) == 1
        context = node.items[0].context_expr

        # extract tle hints
        hints = {}
        if _is_tle_hint := _is_tle_attr_call(context, "hint"):
            for kw in context.keywords:
                if not isinstance(kw.value, ast.Constant):
                    raise self._unsupported(node, "keyword arguments to hint() are only supported for constant values")
                hints[kw.arg] = kw.value.value

        # append hints to with_hints anyway, to indicate that we're in the with scope
        self.with_hints.append(hints)

        try:
            if _is_tle_hint:
                # tle.dsa.hint() is a marker for TLE codegen, not a runtime context
                # manager. Do not visit the context expression, otherwise the dummy
                # Python function is called and raises.
                return self.visit_compound_statement(node.body)
            if _is_tle_attr_call(context, "scope") and self.visit(context.func) is scope:
                _validate_tle_scope(context)
                return _emit_tle_scope(self, node)
            return super().visit_With(node)
        finally:
            # pop hints to indicate that we're out of the with scope
            self.with_hints.pop()


def extract_tle_hints_scope(generator: TleCodeGenerator):
    """
    with tle.hints(inter_no_alias=True):
        with xxxx:
            with tle.hints(inter_no_alias=False):
                ...
                with xxx:
                    call_fn1(...)
                call_fn(...)

    when visit_Call for call_fn1, we can get the hints scope as follows:
        [{'inter_no_alias': True}, {xxx}, {'inter_no_alias': False}, {xxx}]
    should get the parent scope hints 'inter_no_alias': False for call_fn1, after visit call_fn1, pop the scope

    when visit_Call for call_fn, we can get the hints scope as follows:
        [{'inter_no_alias': True}, {xxx}, {'inter_no_alias': False}]
    and now the hint scope is 'inter_no_alias': False' for call_fn, after visit call_fn, pop the scope
    """
    if not generator.with_hints:
        return {}

    # visit with_hints backward to find inter_no_alias hint
    for i in range(len(generator.with_hints) - 1, -1, -1):
        hints = generator.with_hints[i]
        if "inter_no_alias" in hints:
            return hints

    return {}


triton_compiler.compile = tle_patch_for_triton_compile()
code_generator.CodeGenerator = TleCodeGenerator


def __getattr__(name):
    if name == "dsa":
        from .language import dsa
        globals()[name] = dsa
        return dsa
    if name == "pipe":
        from .language.pipe import pipe
        globals()[name] = pipe
        return pipe
    try:
        return getattr(backends, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "language",
    "TLE_PRIMITIVES",
    "TLEUnsupportedPrimitiveError",
    "get_supported_primitives",
    "is_tle_supported",
    "primitive_name",
    "require_tle",
    "dsa",
    "pipe",
    "scope",
    "make_partition_view",
    "make_strided_view",
    "make_gather_scatter_view",
    "tile_load",
    "tile_store",
    *backends.ops(),
]

if raw is not None:
    __all__.append("raw")
