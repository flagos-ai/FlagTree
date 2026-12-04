# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Conservative TTIR argument effects for the full-buffer runtime bridge.

This tracks pointer provenance, not access bounds or parallel safety.
Unlowered tensor descriptors and unknown pointer operations make materialization
unavailable instead of guessing outputs from Python parameter names. Uses the
existing libtriton IR inspection API.
"""

_FORWARD_OPS = {
    "tt.addptr",
    "tt.splat",
    "tt.broadcast",
    "tt.expand_dims",
    "tt.trans",
    "tt.reshape",
    "tt.join",
    "tt.split",
    "tt.bitcast",
    "arith.select",
    "tt.gather",
    "tt.cat",
}

_MEMORY_EFFECTS = {
    "tt.load": "r",
    "tt.store": "w",
}


def _pointer(value):
    return "!tt.ptr<" in str(value.get_type())


def _has_descriptor(values):
    return any("!tt.tensordesc<" in str(value.get_type()) for value in values)


def _inspect_ir(module):
    """Snapshot operations and region ownership through the existing bindings."""
    operations, owners, blocks = [], {}, {}

    def inspect(op):
        operations.append((op, op.get_name(), [op.get_operand(i) for i in range(op.get_num_operands())],
                           [op.get_result(i) for i in range(op.get_num_results())]))
        for i in range(op.get_num_regions()):
            owners[op.get_region(i).id()] = op
        block = op.get_block()
        if block is not None:
            blocks[block.get_parent().id()] = block

    module.walk(inspect)
    return operations, owners, blocks


def _yield_targets(op, owners, blocks, reasons):
    """Map each structured yield to its result and optional loop-carried slot."""
    parent = owners.get(op.get_block().get_parent().id())
    if parent is None:
        reasons.add("unknown yield owner")
        return []
    kind = parent.get_name()
    if kind not in ("scf.for", "scf.if"):
        return []
    targets = [[parent.get_result(i)] for i in range(op.get_num_operands())]
    if kind == "scf.for":
        block = blocks[parent.get_region(0).id()]
        for i, group in enumerate(targets):
            group.append(block.get_argument(i + 1))
    return targets


def _flow_edges(operations, owners, blocks, reasons):
    """Connect pointer aliases, including initial and yielded loop values."""
    edges = []

    def connect(sources, targets):
        # Scalar offsets, shapes, strides and conditions carry no storage roots.
        sources = [value.id() for value in sources if _pointer(value)]
        edges.extend((value.id(), sources) for value in targets if _pointer(value))

    for op, name, ins, outs in operations:
        if name in _FORWARD_OPS:
            connect(ins, outs)
        elif name == "scf.for":
            block = blocks.get(op.get_region(0).id())
            if block is None:
                reasons.add("missing loop body")
                continue
            for i, value in enumerate(ins[3:]):
                connect([value], [block.get_argument(i + 1), outs[i]])
        elif name == "scf.yield":
            for value, targets in zip(ins, _yield_targets(op, owners, blocks, reasons)):
                connect([value], targets)
    return edges


def _propagate_roots(arguments, edges):
    """Union finite entry-argument root sets until pointer cycles settle."""
    provenance = {value.id(): {i} for i, value in enumerate(arguments) if _pointer(value)}
    changed = True
    while changed:
        changed = False
        for target, sources in edges:
            roots = provenance.setdefault(target, set())
            size = len(roots)
            for source in sources:
                roots.update(provenance.get(source, ()))
            changed |= len(roots) != size
    return provenance


def _unsupported_reason(op, name, ins, outs):
    if name in ("tt.call", "func.call", "tt.elementwise_inline_asm"):
        return name
    if name.startswith("tt.atomic"):
        return "atomic memory operation"
    if name == "tt.extern_elementwise" and not op.get_bool_attr("pure"):
        return "external operation without a pure contract"
    known = name in _FORWARD_OPS or name in _MEMORY_EFFECTS or name in ("scf.for", "scf.if", "scf.yield")
    if not known and any(_pointer(v) for v in ins + outs):
        return name
    return None


def _access_roles(operations, provenance, argument_count, reasons):
    """Collect data-buffer effects; unsupported operations leave diagnostic roles."""
    effects = [set() for _ in range(argument_count)]
    for op, name, ins, outs in operations:
        reason = _unsupported_reason(op, name, ins, outs)
        if reason:
            reasons.add(reason)
        effect = _MEMORY_EFFECTS.get(name)
        if effect is None:
            continue
        roots = provenance.get(ins[0].id(), set())
        if not roots:
            reasons.add("unresolved memory pointer")
        for i in roots:
            effects[i].update(effect)
        if any(_pointer(v) for v in ins[1:] + outs):
            reasons.add("pointer-valued memory")
    return ["".join(sorted(effect)) or "none" for effect in effects]


def argument_access(module):
    """Return the ``buffer_access`` contract consumed by the runtime bridge.

    ``roles`` follows the TTIR entry signature, including scalar and unused
    arguments: ``r``, ``w``, ``rw`` or ``none``. Inspect operations once, build
    pointer edges, then propagate entry-argument roots to a fixed point.
    Loads and stores contribute effects to every possible root; branches and
    loops are conservatively merged without evaluating conditions or masks.

    Tensor descriptors must be lowered to pointers before analysis. Any
    remaining descriptor, including an unused entry argument, is rejected.

    ``supported=False`` and sorted, unique ``reasons`` report effects that
    cannot be verified. Roles can then be incomplete and must not authorize
    materialization. Bounds, physical aliasing, parallel safety and die
    placement require separate analysis or runtime checks.
    """
    entry = module.get_function(module.get_entry_func_name())
    arguments = [entry.args(i) for i in range(entry.get_num_args())]
    operations, owners, blocks = _inspect_ir(module)
    if _has_descriptor(arguments) or any(_has_descriptor(ins + outs) for _, _, ins, outs in operations):
        return {
            "supported": False,
            "roles": ["none"] * len(arguments),
            "reasons": ["tensor descriptor must be lowered to pointers"],
        }
    reasons = set()
    edges = _flow_edges(operations, owners, blocks, reasons)
    provenance = _propagate_roots(arguments, edges)
    roles = _access_roles(operations, provenance, len(arguments), reasons)
    return {"supported": not reasons, "roles": roles, "reasons": sorted(reasons)}
