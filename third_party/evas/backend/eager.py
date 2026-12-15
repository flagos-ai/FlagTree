# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Prepare immutable inputs for an already compiled eager dual-die kernel.

The public entry point, prepare_for_kernel(), binds the compiled specialization's
runtime arguments and evaluated grid, then asks LocalBufferPlan which dies read
registered storage. ReadonlyDataCache owns the replicas and synchronously prepares
only missing consumers. Callers register finalized LPU data before preparation
and activate the same cache around subsequent launches to reuse those replicas.

Preparation does not compile or launch kernels, register dynamic inputs, or
materialize outputs. Unsupported address proofs select the shared path without
preparing replicas. Actual launches rebuild their plans for the current arguments
and grid.

The internal canonical_grid() helper shares scheduling limits with the launcher.
validate_registered_writes() protects active registrations when buffer plans are
prepared, including aliases whose writes may bypass Tensor version counters.
"""

import math
import operator
from collections.abc import Mapping

from . import hardware
from .readonly_data import active_cache


def canonical_grid(grid):
    """Pad one to three integer dimensions to the launcher's three-axis grid.

    Accept the integer index protocol, reject negative dimensions, and enforce
    i32 dimension/product limits with the hardware profile's scheduling margin.
    A zero dimension is valid; the caller handles it as an empty launch.
    """
    dimensions = tuple(operator.index(n) for n in grid)
    if not 1 <= len(dimensions) <= 3:
        raise ValueError("EVAS grid must have one to three dimensions")
    dimensions += (1, ) * (3 - len(dimensions))
    if any(n < 0 for n in dimensions):
        raise ValueError("EVAS grid dimensions must be non-negative")
    if any(n > hardware.SCHEDULER_I32_MAX for n in dimensions):
        raise OverflowError("EVAS grid dimension exceeds i32")
    if math.prod(dimensions) > hardware.EPOCH100.max_grid_programs:
        raise OverflowError("EVAS grid exceeds the i32 scheduling range")
    return dimensions


def validate_registered_writes(normal):
    """Reject potential writes to registered storage, including its aliases.

    ``normal`` is an AutoBufferPlan containing allocation descriptors and access
    roles. Return the active cache, or None if absent; empty registrations need
    no inspection. With registrations present, raw pointers are rejected even
    when declared read-only because their aliases cannot be verified.

    Compare half-open physical byte ranges on the same device. Unknown access
    roles are potentially writable; verified read-only groups need no registered
    descriptor queries. Registering a view protects its entire verified root.
    Overlap raises ValueError before preparation copies or launch materialization.
    This is an access guard, not mutation tracking: Triton stores need not bump
    Tensor._version, and callers must invalidate registrations before writing.
    """
    cache = active_cache()
    registered = cache.registered_tensors if cache is not None else ()
    if not registered:
        return cache
    if normal.raw_pointers:
        raise ValueError("Raw-pointer aliases cannot be checked against registered immutable data")
    write_ranges = [
        region for group in normal.groups.values() if normal.roles is None or group["write"]
        for region in group["descriptor"].physical_ranges
    ]
    if not write_ranges:
        return cache
    registered_ranges = [
        region for tensor in registered if tensor.device == normal.device
        for region in normal.runtime.describe(tensor).physical_ranges
    ]
    if any(max(a, c) < min(b, d) for a, b in registered_ranges for c, d in write_ranges):
        raise ValueError("Kernel may write registered immutable data; invalidate it before writing")
    return cache


def _preparation_contract(metadata):
    """Require executable metadata with verified local-window access contracts.

    LocalBufferPlan evaluates the address proof and selects local or shared data.
    """
    if getattr(metadata, "to_ttsharedir", False):
        raise ValueError("Frontend-only IR is not an executable preparation contract")
    graph = getattr(metadata, "local_access", None)
    effects = getattr(metadata, "buffer_access", None)
    if not (graph and graph.get("abi") and effects and effects.get("supported")):
        raise ValueError("Preparation requires verified local access metadata")
    return effects, graph


def _runtime_arguments(source, arguments):
    """Bind runtime values to original source indices, preserving constexpr gaps.

    Accept compact runtime values, full positional values, or name/index maps.
    Named map entries take precedence over numeric entries. IR sources without a
    Python function use numeric signature keys and numeric argument-map keys.
    """
    names = source.fn.arg_names if hasattr(source, "fn") else ()
    indices = {name: index for index, name in enumerate(names)}
    signature = {(indices[key] if isinstance(key, str) else key): ty
                 for key, ty in source.signature.items()
                 if ty != "constexpr"}
    if isinstance(arguments, Mapping):
        values = [arguments[names[i]] if names and names[i] in arguments else arguments[i] for i in signature]
    else:
        values = list(arguments)
        if len(values) != len(signature):
            values = [values[i] for i in signature]
    return signature, values


def prepare_for_kernel(compiled_kernel, arguments, *, grid, cache=None, runtime=None):
    """Synchronously prepare registered read-only inputs before an eager launch.

    ``compiled_kernel`` must be an executable specialization, normally obtained
    with warmup(...). Frontend-only IR and missing local access metadata are
    rejected.

    ``arguments`` accepts the full positional JIT argument list (including
    constexprs), compact runtime values in signature order, or a mapping keyed by
    source argument names/original indices. Names take precedence in mixed maps.
    Numeric IRSource signatures need no Python function. ``grid`` is an evaluated
    iterable of one to three integer dimensions, not a callable grid expression.

    An explicit ``cache`` overrides the active ReadonlyDataCache; one is required.
    It is activated temporarily and the enclosing scope is restored on success
    or failure. Register immutable inputs first and activate that same cache
    around later launches. ``runtime`` optionally supplies the planner's buffer
    runtime; ordinary callers leave it unset.

    Return a plan report with ``mode`` and ``prepared_arguments``. Mode ``local``
    prepares registered read-only roots on proven consumer dies, reusing ready
    replicas. Its argument indices retain source constexpr gaps. Mode ``shared``
    carries a fallback ``reason`` and prepares nothing; ``empty`` denotes a zero
    grid and skips planning after metadata/cache/argument validation. Both have
    empty prepared-argument lists. Diagnostic windows/byte counts describe launch
    materialization, which this call never enters, rather than cache-copy volume.

    Outputs and unregistered inputs remain untouched. Unsafe accesses, registered
    writes, cache budget and runtime failures propagate to the caller. A report
    is not a reusable launch plan: repeat for changed arguments, grids or
    specializations; each launch checks current bounds.
    """
    from .local_shards import LocalBufferPlan

    effects, graph = _preparation_contract(compiled_kernel.metadata)
    cache = active_cache() if cache is None else cache
    if cache is None:
        raise ValueError("Provide or activate a ReadonlyDataCache before preparation")
    signature, values = _runtime_arguments(compiled_kernel.src, arguments)
    dimensions = canonical_grid(grid)
    if not all(dimensions):
        return {"mode": "empty", "prepared_arguments": []}
    plan = LocalBufferPlan(signature, values, effects, graph, dimensions, runtime=runtime)
    with cache.activate():
        plan.prepare_registered()
    return dict(plan.local_report)


__all__ = ["prepare_for_kernel"]
