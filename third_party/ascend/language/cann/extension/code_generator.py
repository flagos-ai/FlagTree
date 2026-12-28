# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""
Ascend-specific code generation handlers for 'with' statement context managers.
"""

__all__ = ["handle_scope_with", "mangle_ty"]
import ast


def mangle_ty(ty):
    """
    Replacement implementation for triton.compiler.code_generator.mangle_ty.

    This is registered via ASCEND_WITH_DISPATCH["mangle_ty"] and picked up by
    triton.compiler.code_generator through its global WITH_DISPATCH table.
    """
    # Lazy imports to avoid circular dependencies at module import time.
    from triton import language
    from triton.extension.buffer.language import core as bl

    # Buffer types are Python-side dtypes; handle them first.
    if isinstance(ty, bl.buffer_type):
        elt = mangle_ty(ty.element_ty)
        shape = "_".join(map(str, ty.shape))
        return f"B{elt}S{shape}S"

    if ty.is_ptr():
        return "P" + mangle_ty(ty.element_ty)
    if ty.is_int():
        SIGNED = language.dtype.SIGNEDNESS.SIGNED
        prefix = "i" if ty.int_signedness == SIGNED else "u"
        return prefix + str(ty.int_bitwidth)
    if ty.is_floating():
        return str(ty)
    if ty.is_block():
        elt = mangle_ty(ty.scalar)
        shape = "_".join(map(str, ty.shape))
        return f"{elt}S{shape}S"
    if ty.is_void():
        return "V"
    raise TypeError(f"Unsupported type {ty}")


def _extract_scope_attributes(context_expr):
    """Extract attributes from scope(...) call."""
    scope_attrs = {}
    for keyword in context_expr.keywords:
        if isinstance(keyword.value, ast.Constant):
            scope_attrs[keyword.arg] = keyword.value.value
    return scope_attrs


_SCOPE_MODE_NAMES = ("cube", "vector", "simd")


def _resolve_scope_mode(context_expr):
    """Return the requested scope mode: ``"cube"``, ``"vector"``, ``"simd"`` or None.

    Accepts both spellings:

    * attribute form — ``tle.scope.cube()`` / ``.vector()`` / ``.simd()``;
    * call form — ``tle.scope("simd")`` (positional, compatibility) and
      ``tle.scope(core_mode="vector")``.

    Declaring the mode twice with different values (``tle.scope("vector",
    core_mode="cube")``) is a contradiction, not a precedence question.
    """
    func = context_expr.func
    attribute_mode = None
    if isinstance(func, ast.Attribute) and func.attr in _SCOPE_MODE_NAMES:
        attribute_mode = func.attr

    args = context_expr.args
    if len(args) > 1:
        raise ValueError("scope() takes at most one positional mode argument")
    if args and attribute_mode is not None:
        raise ValueError(f"tle.scope.{attribute_mode}() takes no positional arguments")
    if args:
        arg = args[0]
        if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                and arg.value in _SCOPE_MODE_NAMES):
            raise ValueError("scope() positional argument must be one of "
                             "'cube', 'vector', 'simd'")

    declared = []
    if attribute_mode is not None:
        declared.append(attribute_mode)
    if args:
        declared.append(args[0].value)
    for keyword in context_expr.keywords:
        if keyword.arg is None:
            raise ValueError("scope() does not accept **kwargs")
        if keyword.arg == "vf_mode":
            raise ValueError("vf_mode is internal to tle.scope.simd() and is "
                             "not accepted as a scope argument")
        if keyword.arg == "core_mode":
            if not (isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)):
                raise ValueError("core_mode must be one of 'cube' or 'vector'")
            if keyword.value.value == "simd":
                raise ValueError("'simd' is a scope kind, not a core mode; use "
                                 "tle.scope.simd() or tle.scope('simd')")
            if keyword.value.value not in ("cube", "vector"):
                raise ValueError("core_mode must be one of 'cube' or 'vector'")
            declared.append(keyword.value.value)
    if len(set(declared)) > 1:
        raise ValueError(f"conflicting scope modes: {' vs '.join(declared)}")
    return declared[0] if declared else None


def _scope_attrs_for_mode(context_expr, scope_attrs, mode):
    """Fold the resolved core ``mode`` into the scope attributes.

    ``_resolve_scope_mode`` has already validated arity, types and
    contradictions, so ``mode`` is unambiguous and any positional argument on
    the attribute form has been rejected.

    * ``tle.scope.cube()`` / ``.vector()`` — mode comes from the attribute;
    * ``tle.scope("cube" | "vector")`` — positional compatibility alias (which
      used to be silently dropped, yielding a scope with no core type at all).
    """
    if mode in ("cube", "vector"):
        scope_attrs["core_mode"] = mode
    return scope_attrs


def _simd_scope_attrs(generator, node):
    """Validate a SIMD scope and return the attributes that mark it.

    A SIMD scope is a plain ``scope.scope`` like the cube/vector ones; what makes
    it SIMD is ``hivm.tcore_type = VECTOR`` plus ``hivm.vf_mode = SIMD``. The
    downstream pass finds it by that pair, so there is one scope op and one code
    path instead of a dedicated ``tile.simd_scope`` op.
    """
    context_expr = node.items[0].context_expr
    args = context_expr.args
    attribute_mode = (context_expr.func.attr
                      if isinstance(context_expr.func, ast.Attribute) else None)
    # Compatibility alias: `tle.scope("simd")` only (not `tle.scope.simd("simd")`).
    # Anything else (including `core_mode=`, which would contradict the implied
    # vector core) is an error.
    legacy = (attribute_mode not in _SCOPE_MODE_NAMES and len(args) == 1
              and isinstance(args[0], ast.Constant) and args[0].value == "simd")
    if (args and not legacy) or context_expr.keywords or node.items[0].optional_vars:
        raise ValueError("tle.scope.simd() takes no arguments and has no result")
    options = generator.builder.options
    if not options.compile_on_910_95 or options.compile_mode == "simt_only":
        raise ValueError("tle.scope.simd() requires the Ascend 950 SIMD pipeline")
    if getattr(generator, "_tle_simd_scope", False):
        raise ValueError("cannot nest SIMD scopes")
    if any(isinstance(stmt, ast.Return) for stmt in ast.walk(node)):
        raise ValueError("return inside SIMD scope is unsupported")
    return {"core_mode": "vector", "vf_mode": "simd"}


def _py_value_to_mlir_attr(builder, value):
    """Convert Python value to MLIR attribute."""
    attr_creators = {
        str: lambda v: builder.get_string_attr(v),
        bool: lambda v: builder.get_bool_attr(v),
        int: lambda v: builder.get_int32_attr(v),
        list: lambda v: builder.get_i64_array_attr(v),
    }
    creator = attr_creators.get(type(value))
    return creator(value) if creator else value


def _handle_core_mode_attr(builder, core_mode):
    """Handle core_mode attribute conversion."""
    if core_mode not in ("cube", "vector"):
        return {}
    return {
        builder.get_t_core_type_attr_name():
        (builder.get_t_core_type_cube_attr() if core_mode == "cube" else builder.get_t_core_type_vector_attr())
    }


def _build_mlir_attrs_from_scope_attrs(builder, scope_attrs):
    """Convert Python scope attributes to MLIR attributes.

    Args:
        builder: The IR builder
        scope_attrs: Dict of scope attributes (e.g., {'core_mode': 'vector', 'noinline': True})

    Returns:
        Dict of MLIR attributes
    """
    mlir_attrs = {"noinline": builder.get_unit_attr()}
    for k, v in scope_attrs.items():
        if k == "core_mode":
            mlir_attrs.update(_handle_core_mode_attr(builder, v))
        elif k == "vec_mode":
            if v is not None:
                mlir_attrs["vec_mode"] = builder.get_string_attr(v)
        elif k == "vf_mode":
            # Typed hivm.vf_mode attribute; `simd` marks a SIMD scope, which the
            # lowering finds by (tcore_type=VECTOR, vf_mode=SIMD).
            if v is not None:
                from .core import MODE
                mlir_attrs["hivm.vf_mode"] = builder.get_vf_mode_attr(MODE[v.upper()].value)
        elif k == "noinline":
            if not v:
                mlir_attrs.pop("noinline")
        elif k == "disable_auto_sync":
            if v:
                mlir_attrs["hivm.disable_auto_sync"] = _py_value_to_mlir_attr(builder, v)
        else:
            mlir_attrs[k] = _py_value_to_mlir_attr(builder, v)
    return mlir_attrs


def _verify_loop_carried_variable(_is_triton_value, _is_triton_tensor, name, loop_val, live_val):
    """Verify that loop-carried variable types are consistent."""
    assert _is_triton_value(loop_val), f'cannot reassign constxpr {name} in the loop'
    assert _is_triton_value(live_val), f'cannot reasign constexpr {name} in the loop'
    assert type(loop_val) == type(live_val), f'Loop carried variable {name} changed type'
    assert not _is_triton_tensor(loop_val) or loop_val.type == live_val.type, \
        f'Loop-carried variable {name} has initial type {live_val.type} '\
        f'but is re-assigned to {loop_val.type} in loop! '\
        f'Please make sure that the type stays consistent.'


def _reconstruct_value_from_ir(language, entry_block_arg, ret_type):
    """Reconstruct a tensor value from IR."""
    return language.core.tensor(entry_block_arg, ret_type)


def handle_scope_with(generator, node):
    """
    Handle 'with scope(...)' statements by creating a scope.scope operation.

    All three modes (cube / vector / simd) produce the same `scope.scope` op and
    differ only in attributes; see `_simd_scope_attrs`.

    Args:
        generator: The CodeGenerator instance
        node: AST node for the with statement
    """
    context_expr = node.items[0].context_expr
    mode = _resolve_scope_mode(context_expr)
    if mode is None:
        raise ValueError("scope() requires a core mode: 'cube', 'vector', or 'simd'")
    simd = mode == "simd"
    if getattr(generator, "_tle_simd_scope", False) and not simd:
        raise ValueError("cannot nest a non-SIMD scope inside a SIMD scope")
    if simd:
        scope_attrs = _simd_scope_attrs(generator, node)
    else:
        scope_attrs = _scope_attrs_for_mode(context_expr, _extract_scope_attributes(context_expr), mode)

    # `tle.vload`/`tle.vstore` only accept a SIMD scope, and the body is visited
    # twice (once into a throw-away block to discover the region's definitions),
    # so the marker has to cover both visits.
    previous_simd_scope = getattr(generator, "_tle_simd_scope", False)
    if simd:
        generator._tle_simd_scope = True
    try:
        _build_scope(generator, node, scope_attrs, simd=simd)
    finally:
        generator._tle_simd_scope = previous_simd_scope
    return None


def _build_scope(generator, node, scope_attrs, simd=False):
    """Emit the ``scope.scope`` region for an already-validated scope."""
    from triton import language
    from triton.compiler.code_generator import enter_sub_region, _is_triton_value, _is_triton_tensor

    with enter_sub_region(generator) as sr:
        liveins, _ = sr
        ip, last_loc = generator._get_insertion_point_and_loc()

        if simd:
            # Nothing escapes a SIMD scope (values live in registers), so there is
            # nothing for the generic path's throw-away pass over the body to
            # discover: build the region and visit once. Besides being cheaper,
            # this keeps the region's ops from being created and destroyed in a
            # scratch block, which leaves no dangling values behind.
            scope_op = generator.builder.create_scope_op(
                _build_mlir_attrs_from_scope_attrs(generator.builder, scope_attrs), [])
            entry_block = generator.builder.create_block_with_parent(scope_op.get_region(0), [])
            generator._set_insertion_point_and_loc(ip, last_loc)
            generator.builder.set_insertion_point_to_start(entry_block)
            generator.lscope = liveins.copy()
            generator.visit_compound_statement(node.body)
            rebound = liveins.keys() & generator.local_defs.keys()
            if rebound:
                raise ValueError(f"SIMD local value '{sorted(rebound)[0]}' would rebind an "
                                 "outer name; write results out with tle.vstore")
            generator.builder.set_insertion_point_to_end(entry_block)
            generator.builder.scope_return([])
            return None

        # This implementation is similar to visit_while
        dummy = generator.builder.create_block()
        generator.builder.set_insertion_point_to_start(dummy)
        generator.visit_compound_statement(node.body)
        scope_defs = generator.local_defs
        dummy.erase()

        # Verify and get return type of the scope.scope
        # (variables that exist in parent scope AND are modified in scope)
        names = []
        ret_types = []
        for name in scope_defs:
            scope_val = scope_defs[name]
            ret_types.append(scope_val.type)
            names.append(name)
            if name in liveins:
                live_val = liveins[name]
                _verify_loop_carried_variable(_is_triton_value, _is_triton_tensor, name, scope_val, live_val)

        # Convert Python primitives to MLIR attributes
        mlir_attrs = _build_mlir_attrs_from_scope_attrs(generator.builder, scope_attrs)

        # Create scope operation with operands (values from outside)
        generator._set_insertion_point_and_loc(ip, last_loc)
        scope_op = generator.builder.create_scope_op(mlir_attrs, [ty.to_ir(generator.builder) for ty in ret_types])

        # Create the entry block with arguments matching the operands
        entry_block = generator.builder.create_block_with_parent(scope_op.get_region(0), [])
        generator.builder.set_insertion_point_to_start(entry_block)

        # Initialize the scope's symbol table with liveins
        generator.lscope = liveins.copy()
        generator.visit_compound_statement(node.body)
        generator.builder.set_insertion_point_to_end(entry_block)
        reconstructed_values = []

        for i in range(len(names)):
            # generator.lscope[names[i]] is already a tensor, just get its IR handle
            reconstructed_values.append(generator.lscope[names[i]].handle)
        generator.builder.scope_return(reconstructed_values)

    # After exiting enter_sub_region, update symbol table with results
    # Convert IR values back to tensor objects
    for i, name in enumerate(names):
        generator.set_value(name, _reconstruct_value_from_ir(language, scope_op.get_result(i), ret_types[i]))
    return None
