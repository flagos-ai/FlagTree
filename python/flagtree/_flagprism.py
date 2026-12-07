"""Integration boundary between FlagTree core and FlagPrism components.

Core compiler and runtime code must use this module instead of importing the
Debugger or Profiler implementations directly. Optional callbacks are no-ops
until their package is imported and registers a compatible component.
"""

# FlagPrism: keep the core-to-component integration boundary in one module.
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from math import prod
from threading import RLock
from typing import Any

# This version describes the host/component protocol, not a FlagTree release.
# Minor revisions are backward compatible; capabilities describe optional hooks.
HOST_API_VERSION = (2, 0)
HOST_CAPABILITIES = frozenset({
    "compiler.dialects.v1",
    "compiler.events.v1",
    "compiler.options.v1",
    "frontend.statement_events.v1",
    "language.debug_collect.v1",
    "runtime.launch_context.v1",
})
_COMPONENT_MODULES = {
    "debugger": "flagtree.debugger",
    "profiler": "flagtree.profiler",
}
_COMPONENT_BUILD_OPTION = "TRITON_BUILD_FLAGPRISM"


class ComponentNotInstalledError(ModuleNotFoundError):
    pass


class ComponentCompatibilityError(ImportError):
    pass


_lock = RLock()
_components: dict[str, Any] = {}


@dataclass(frozen=True)
class HostInfo:
    api_version: tuple[int, int]
    capabilities: frozenset[str]
    core_version: str


@dataclass(frozen=True)
class CompilerEvent:
    phase: str
    ir_kind: str
    backend: str
    module: Any
    metadata: dict[str, Any]


@dataclass(frozen=True)
class StatementResult:
    name: str | None
    value: Any


@dataclass(frozen=True)
class StatementEvent:
    kind: str
    source: str
    statement_id: int
    builder: Any
    results: tuple[StatementResult, ...]


@dataclass(frozen=True)
class LaunchEvent:
    backend: str
    metadata: Any
    grid: Any
    stream: Any
    launch_metadata: Any
    kernel_args: Any


def get_host_info() -> HostInfo:
    from triton import __version__

    return HostInfo(HOST_API_VERSION, HOST_CAPABILITIES, str(__version__))


def _api_version(value: Any) -> tuple[int, int]:
    if isinstance(value, int):
        return value, 0
    if isinstance(value, str):
        parts = value.split(".", 1)
    else:
        try:
            parts = tuple(value)
        except TypeError as error:
            raise ComponentCompatibilityError(f"invalid FlagPrism API version {value!r}") from error
    if len(parts) not in {1, 2}:
        raise ComponentCompatibilityError(f"invalid FlagPrism API version {value!r}")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) == 2 else 0
    except (TypeError, ValueError) as error:
        raise ComponentCompatibilityError(f"invalid FlagPrism API version {value!r}") from error


def _capabilities(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset({value})
    try:
        return frozenset(str(capability) for capability in value)
    except TypeError as error:
        raise ComponentCompatibilityError(f"invalid FlagPrism capability list {value!r}") from error


def _module_name(name: str) -> str:
    try:
        return _COMPONENT_MODULES[name]
    except KeyError as error:
        raise ComponentCompatibilityError(f"unsupported FlagPrism component {name!r}") from error


def _validate_component(name: str, component: Any) -> Any:
    actual_name = str(getattr(component, "name", ""))
    if actual_name != name:
        raise ComponentCompatibilityError(f"FlagPrism component {name!r} returned {actual_name!r}")
    api_version = _api_version(getattr(component, "api_version", (-1, 0)))
    if api_version[0] != HOST_API_VERSION[0] or api_version > HOST_API_VERSION:
        raise ComponentCompatibilityError(f"FlagTree {name} API mismatch: host={HOST_API_VERSION}, "
                                          f"component={api_version}. Use a matching FlagPrism submodule revision.")
    required = _capabilities(getattr(component, "required_capabilities", ()))
    missing = required - HOST_CAPABILITIES
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise ComponentCompatibilityError(f"FlagTree {name} requires unsupported host capabilities: "
                                          f"{missing_names}")
    return component


def register_component(name: str, component: Any) -> Any:
    _module_name(name)
    component = _validate_component(name, component)
    with _lock:
        current = _components.get(name)
        if current is not None and current is not component:
            raise ComponentCompatibilityError(f"FlagPrism component {name!r} is already loaded")
        _components[name] = component
    return component


def load_component(name: str, *, required: bool = True) -> Any | None:
    module_name = _module_name(name)
    with _lock:
        if name in _components:
            return _components[name]
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            if not required:
                return None
            raise ComponentNotInstalledError(f"FlagTree {name} is not included in this build. Rebuild FlagTree "
                                             "with its FlagPrism submodule initialized and "
                                             f"`{_COMPONENT_BUILD_OPTION}=ON`.") from None
        return register_component(name, getattr(module, "component", module))


def _registered_components() -> tuple[Any, ...]:
    with _lock:
        return tuple(_components.values())


def _registered_callbacks(method: str) -> tuple[Any, ...]:
    return tuple(callback for component in _registered_components()
                 if callable(callback := getattr(component, method, None)))


def _call_registered(method: str, *args: Any) -> None:
    for callback in _registered_callbacks(method):
        callback(*args)


def _call_required(name: str, method: str, *args: Any):
    component = load_component(name)
    callback = getattr(component, method, None)
    if not callable(callback):
        raise ComponentCompatibilityError(f"FlagTree {name} does not implement required callback {method!r}")
    return callback(*args)


def load_dialects(context: Any) -> None:
    _call_registered("load_dialects", context)


def apply_compile_options(options: dict[str, Any]) -> None:
    _call_registered("apply_compile_options", options)


class RecordingHook:
    """Explicit opt-in for FlagPrism compiler instrumentation and scratch allocators."""


def is_recording_hook(value):
    # Inspect the real type without invoking a foreign object's attribute hooks.
    return issubclass(type(value), RecordingHook)


def patch_ttgpuir(instrumentation, pm, context):
    """Place automatic scopes after the last TTGPU IR transform."""
    if is_recording_hook(instrumentation):
        instrumentation.patch("ttgpuir_complete", pm, context)


def save_lowering_input(source_ir, instrumentation, metadata):
    if is_recording_hook(instrumentation):
        # Nested recorder metadata belongs to exactly one lowering candidate.
        source_ir["input_metadata"] = deepcopy(metadata)


def retry_lowering_metadata(source_ir, metadata, context, **changed_options):
    if "input_metadata" not in source_ir:
        return dict(metadata)
    load_dialects(context)
    retry = deepcopy(source_ir["input_metadata"])
    retry.update(changed_options)
    return retry


def transform_backend_artifact(backend, stage, value, metadata, options):
    """Let FlagPrism instrument artifacts produced by a vendor lowering stage."""
    if not metadata.get("debug_enabled"):
        return value
    for callback in _registered_callbacks("transform_backend_artifact"):
        transformed = callback(backend, stage, value, metadata, options)
        if not isinstance(transformed, type(value)):
            raise TypeError(f"{backend} {stage} transform changed the artifact type")
        value = transformed
    return value


def lowering_artifacts(backend, metadata, options):
    """Resolve lowering options once and use them for every artifact in this stage."""
    if not metadata.get("debug_enabled"):
        return options, _unchanged_artifact
    options = transform_backend_artifact(backend, "lowering_options", options, metadata, options)

    def transform(stage, value):
        return transform_backend_artifact(backend, stage, value, metadata, options)

    return options, transform


def _unchanged_artifact(stage, value):
    return value


# A recorded zero-grid launch may legitimately allocate None.
DEFAULT_PROFILE_SCRATCH = object()


def allocate_recording_scratch(allocator_slot, metadata, function, grid, stream):
    """Validate and allocate a FlagPrism buffer through a single allocator snapshot."""
    if not getattr(metadata, "flagprism_recorded", False) or not metadata.profile_scratch_size:
        return DEFAULT_PROFILE_SCRATCH
    allocator = allocator_slot.get()
    mode = getattr(metadata, "instrumentation_mode", None)
    if not mode or not is_recording_hook(allocator) or getattr(allocator, "recording_mode", None) != mode:
        raise RuntimeError("This kernel requires an active FlagPrism allocator for its compiled recording mode")
    size = metadata.profile_scratch_size
    alignment = metadata.profile_scratch_align
    num_ctas = getattr(metadata, "num_ctas", 1)
    allocator.validate_launch(function=function, grid=grid, scratch_size=size, alignment=alignment, num_ctas=num_ctas,
                              stream=stream)
    return allocator(prod(grid) * num_ctas * size, alignment, stream)


def gcu_debug_launcher(metadata, signature):
    """Prepare the launcher ABI before the backend prepends distributed arguments."""
    if not getattr(metadata, "debug_enabled", False):
        return _identity_launcher
    user_arg_count = len(signature)
    if getattr(metadata, "debug_launch_hidden_arg", False):
        signature[user_arg_count] = "*i32"

    def wrap(launch):

        def debug_launch(*args, **kwargs):
            user_args = args[-user_arg_count:] if user_arg_count else ()
            with debugger_launch_context("gcu", metadata, args[:3], args[3], args[6], user_args) as hidden:
                return launch(*args, *hidden, **kwargs)

        return debug_launch

    return wrap


def _identity_launcher(launch):
    return launch


def with_profile_scratch(launch):
    """Append the launch-local scratch pointer after host argument expansion."""

    def launch_with_scratch(*args, _flagprism_profile_scratch):
        return launch(*args, _flagprism_profile_scratch)

    return launch_with_scratch


def transform_optimized_llvm(instrumentation, text: str, metadata: dict[str, Any]) -> str:
    """Run the FlagPrism recorder after optimization, while source locations are available."""
    if not is_recording_hook(instrumentation):
        return text
    result = instrumentation.transform_optimized_llvm(text, metadata)
    if not isinstance(result, str) or not result.strip():
        raise RuntimeError("Optimized LLVM transform must return nonempty text")
    if metadata.get("profile_scratch_size", 0) > 0 and "flagprism_recorded" not in metadata:
        raise ComponentCompatibilityError("The FlagPrism recorder must declare ownership of its scratch buffer")
    return result


def _metadata_backend(metadata: dict[str, Any]) -> str:
    target = metadata.get("target")
    if isinstance(target, dict):
        backend = target.get("backend")
    else:
        backend = getattr(target, "backend", None)
    return str(backend or "").lower()


def emit_compiler_event(*, phase: str, ir_kind: str, module: Any, metadata: dict[str, Any]) -> None:
    callbacks = _registered_callbacks("on_compiler_event")
    if not callbacks:
        return
    event = CompilerEvent(
        phase=str(phase),
        ir_kind=str(ir_kind),
        backend=_metadata_backend(metadata),
        module=module,
        metadata=metadata,
    )
    for callback in callbacks:
        callback(event)


def _statement_source(generator: Any, node: ast.AST) -> str:
    source = None
    if hasattr(node, "lineno"):
        try:
            source = ast.get_source_segment(generator.jit_fn.src, node)
        except Exception:
            source = None
    if source is None and hasattr(ast, "unparse"):
        try:
            source = ast.unparse(node)
        except Exception:
            source = None
    return "" if source is None else " ".join(source.strip().split())


def _statement_id(generator: Any, node: ast.AST) -> int:
    line = int(generator.begin_line + getattr(node, "lineno", 0))
    column = int(getattr(node, "col_offset", 0))
    return max(0, min(line * 1000 + min(column, 999), (1 << 31) - 1))


def _assignment_results(target: ast.AST, value: Any) -> tuple[StatementResult, ...]:
    if isinstance(target, ast.Name):
        return (StatementResult(target.id, value), )
    if isinstance(target, ast.Tuple):
        values = getattr(value, "values", ())
        results = []
        for child, child_value in zip(target.elts, values):
            results.extend(_assignment_results(child, child_value))
        return tuple(results)
    return ()


def emit_statement_event(kind: str, generator: Any, node: Any, target: Any, value: Any) -> None:
    callbacks = _registered_callbacks("on_statement_event")
    if not callbacks:
        return
    if kind == "assignment":
        results = () if target is None else _assignment_results(target, value)
    elif kind == "expression":
        results = (StatementResult(None, value), )
    else:
        raise ValueError(f"unsupported statement metadata event: {kind}")
    event = StatementEvent(
        kind=kind,
        source=_statement_source(generator, node),
        statement_id=_statement_id(generator, node),
        builder=generator.builder,
        results=results,
    )
    for callback in callbacks:
        callback(event)


def debug_collect_start(semantic: Any, level: Any, addr_level: Any):
    return _call_required("debugger", "debug_collect_start", semantic, level, addr_level)


def debug_collect_end(semantic: Any):
    return _call_required("debugger", "debug_collect_end", semantic)


def debugger_launch_context(
    backend: str,
    metadata: Any,
    grid: Any,
    stream: Any,
    launch_metadata: Any,
    kernel_args: Any,
):
    return _call_required(
        "debugger",
        "launch_context",
        LaunchEvent(
            backend=str(backend).lower(),
            metadata=metadata,
            grid=grid,
            stream=stream,
            launch_metadata=launch_metadata,
            kernel_args=kernel_args,
        ),
    )
