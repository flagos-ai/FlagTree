# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Triton JIT compilation stages and SDK handoff for EVAS.

Common TTIR optimization is separate from analysis/lowering: argument effects
and optional local-address graphs describe the actual TTIR entering the EVAS
pipeline, including IRSource and stage overrides. These contracts are packed for
the runtime; tensor allocation, movement and kernel launch live in other modules.

The native frontend lowers through FLIR/EVAS. MLIR symbol-table rewriting gives
the SDK its fixed kernel entry, fc-opt/fc-translate produce C++, and evcc produces
the ELF. The C++ adapter handles named parameter declarations and the verified
per-die scheduler, not arbitrary C++ syntax. External tool identities join
Triton's cache key; auxiliary
incbin storage uses the full compilation identity. Frontend-only mode needs no
SDK and produces IR rather than an executable.
"""

import ast
import hashlib
import os
import tempfile
import importlib.util
from pathlib import Path
import re
import shutil
import functools
import json
from dataclasses import dataclass, replace
from typing import Any, Tuple, Dict
from types import ModuleType

from triton.runtime.cache import get_dump_manager, get_cache_manager
from triton.backends.compiler import BaseBackend, GPUTarget
from triton._C import libtriton
from triton._C.libtriton import ir, passes
from .utils import run_command, get_sdk_root, evcc_command, compile_cpp, _tool_digest
from .arg_access import argument_access
from . import hardware


def _optimize_ttir(mod, metadata, opt):
    """Run common AST-path optimizations and return TTIR text.

    The entry name is provisional here. Effects and local addresses are analyzed
    by the next stage, after Triton has applied any .ttir override. IRSource skips
    this stage and does not rerun inlining or descriptor-to-pointer rewriting.
    """
    metadata["name"] = mod.get_entry_func_name()
    pm = ir.pass_manager(mod.context)
    _configure_pass_debug(pm, metadata, "ttir_ir")
    passes.common.add_inliner(pm)
    passes.ttir.add_rewrite_tensor_pointer(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.ttir.add_triton_licm(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod, "make_ttir")
    return mod.str()


def _configure_pass_debug(pm, metadata, stage):
    pm.enable_debug()
    kernel_hash = metadata.get("hash") if isinstance(metadata, dict) else None
    if os.environ.get("TRITON_KERNEL_DUMP", "0") == "1" and kernel_hash:
        directory = Path(get_dump_manager(kernel_hash).cache_dir) / stage
        directory.mkdir(parents=True, exist_ok=True)
        libtriton.evas.enable_ir_dump(pm, str(directory))


def _parse_module(source):
    """Return a fresh module owning its context and loaded EVAS/core dialects.

    Both TTIR lowering and the SDK symbol-renaming boundary use this parser.
    Keeping the context on the module prevents it outliving its native context.
    """
    context = ir.context()
    ir.load_dialects(context)
    libtriton.evas.load_dialects(context)
    return libtriton.evas.parse_module(source, context)


def _lower_ttir_to_linalg(ttir_code, metadata):
    """Return lowered IR text and refresh contracts from the actual input TTIR.

    Text and parsed modules follow the same path through a fresh module; the
    caller's parsed IR is not mutated. Entry name, buffer_access and
    local_access are refreshed before lowering erases Triton structure.

    local_access.abi requires both a supported graph and verified effects. It
    selects the pointer/origin calling convention, not a guarantee that runtime
    bounds, aliases and layouts admit local windows for every invocation.
    """
    module = _parse_module(ttir_code if isinstance(ttir_code, str) else ttir_code.str())
    name = module.get_entry_func_name()
    if not name:
        raise ValueError("EVAS TTIR requires a public kernel entry")
    metadata["name"] = name
    # Analyze here so overridden TTIR cannot retain the previous IR's roles.
    metadata["buffer_access"] = argument_access(module)
    access = json.loads(libtriton.evas.export_local_access(module))
    pm = ir.pass_manager(module.context)
    _configure_pass_debug(pm, metadata, "ttshared_ir")
    libtriton.evas.add_triton_to_evas_pipeline(pm)
    pm.run(module, "triton_to_evas")
    lowered = libtriton.evas.module_to_string(module)
    if not metadata.get("buffer_access", {}).get("supported", False):
        access.update(supported=False, reason="argument effects are not verified")
    access["abi"] = bool(access.get("supported"))
    metadata["local_access"] = access
    return lowered


def _rename_sdk_entry(linalg_ir: str, metadata) -> str:
    """Give the SDK a kernel entry while preserving the exported launch name.

    Native symbol-table rewriting updates references along with the selected
    function and rejects missing/conflicting symbols. metadata['name'] is kept
    for the final C++ wrapper. The caller's stage text is not modified in place.
    """
    module = _parse_module(linalg_ir)
    libtriton.evas.rename_kernel_entry(module, metadata["name"])
    return libtriton.evas.module_to_string(module)


def _mask_cpp_non_code(source):
    """Keep code positions while hiding comments and ordinary C++ literals."""
    pattern = r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    return re.sub(pattern, lambda match: " " * len(match.group()), source, flags=re.DOTALL)


def _split_parameters(section):
    """Split the SDK's named parameter declarations, respecting nested types."""
    if section.strip() in ("", "void"):
        return []
    closing = {"<": ">", "[": "]", "(": ")"}
    stack, pieces, start = [], [], 0
    for index, char in enumerate(section):
        if char in closing:
            stack.append(closing[char])
        elif char in closing.values():
            if not stack or stack.pop() != char:
                raise ValueError("Unbalanced delimiters in EVAS kernel parameters")
        elif char == ',' and not stack:
            pieces.append(section[start:index].strip())
            start = index + 1
    if stack:
        raise ValueError("Unbalanced delimiters in EVAS kernel parameters")
    return [*pieces, section[start:].strip()]


def _split_call_arguments(section):
    """Split C++ call arguments while respecting nested () and [], not < >."""
    if not section.strip():
        return []
    closing = {"(": ")", "[": "]"}
    stack, pieces, start = [], [], 0
    for index, char in enumerate(section):
        if char in closing:
            stack.append(closing[char])
        elif char in closing.values():
            if not stack or stack.pop() != char:
                raise ValueError("Unbalanced delimiters in EVAS call arguments")
        elif char == ',' and not stack:
            pieces.append(section[start:index].strip())
            start = index + 1
    if stack:
        raise ValueError("Unbalanced delimiters in EVAS call arguments")
    return [*pieces, section[start:].strip()]


def _parameter_name(declaration):
    match = re.search(r'([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$', declaration)
    if not match or not declaration[:match.start()].strip():
        raise ValueError(f"Unsupported EVAS kernel parameter: {declaration!r}")
    return match.group(1)


def _rename_cpp_kernel_and_get_parameters(source):
    """Return renamed C++ and (complete declaration, argument name) pairs.

    Require exactly one void kernel definition outside comments and ordinary
    literals. Nested declaration delimiters protect template commas; arrays and
    qualifiers remain in the wrapper signature. Direct calls and prototypes
    become kernel_block; comments and literals retain their original text.
    """
    code = _mask_cpp_non_code(source)
    definitions = list(re.finditer(r'\bvoid\s+kernel\s*\((?P<args>[^;{}]*?)\)\s*\{', code, re.DOTALL))
    if len(definitions) != 1:
        raise RuntimeError("Expected exactly one EVAS kernel function definition")
    match = definitions[0]
    declarations = _split_parameters(code[match.start("args"):match.end("args")])
    args = [(declaration, _parameter_name(declaration)) for declaration in declarations]
    # Rename prototypes and direct calls as well, without touching strings/comments.
    for match in reversed(list(re.finditer(r'\bkernel(?=\s*\()', code))):
        source = source[:match.start()] + "kernel_block" + source[match.end():]
    return source, args


def _sdk_integer_expression(source, bindings):
    """Evaluate only the integer arithmetic used by the SDK scheduler loop."""
    source = re.sub(r'\(\s*(?:int32_t|size_t)\s*\)', '', source).strip()

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in bindings:
            return bindings[node.id]
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Mult):
                return left * right
        raise ValueError("unsupported scheduler expression")

    return value(ast.parse(source, mode="eval").body)


def _cpp_scope_end(code, opening):
    depth = 0
    for index in range(opening, len(code)):
        depth += (code[index] == '{') - (code[index] == '}')
        if not depth:
            return index
    raise RuntimeError("Unbalanced SDK C++ scope")


_DESCRIPTOR_TOKEN_RE = re.compile(r'\s*(?:(<=|>=|==|!=|[+\-*/%<>?:()])|([0-9]+[uUlL]*)|([A-Za-z_]\w*)|(\S))')


def _is_pure_descriptor_expression(expression, allowed_names):
    """Validate pure C++ integer arithmetic used in SDK descriptor fields."""
    tokens = []
    pos = 0
    while pos < len(expression):
        match = _DESCRIPTOR_TOKEN_RE.match(expression, pos)
        if not match:
            break
        op, num, ident, bad = match.groups()
        if bad is not None:
            return False
        if op is not None:
            tokens.append(("op", op))
        elif num is not None:
            tokens.append(("num", num))
        elif ident is not None:
            if ident not in allowed_names:
                return False
            tokens.append(("id", ident))
        pos = match.end()
    if not tokens:
        return False

    index = 0

    def peek():
        return tokens[index] if index < len(tokens) else (None, None)

    def consume(expected=None):
        nonlocal index
        token = peek()
        if expected is not None and token != ("op", expected):
            raise ValueError("unexpected token")
        index += 1
        return token

    def parse_primary():
        kind, value = peek()
        if kind in ("num", "id"):
            consume()
            return
        if kind == "op" and value == "(":
            consume("(")
            parse_ternary()
            consume(")")
            return
        raise ValueError("invalid primary")

    def parse_unary():
        kind, value = peek()
        if kind == "op" and value in ("+", "-"):
            consume()
            parse_unary()
            return
        parse_primary()

    def parse_mul():
        parse_unary()
        while peek()[0] == "op" and peek()[1] in ("*", "/", "%"):
            consume()
            parse_unary()

    def parse_add():
        parse_mul()
        while peek()[0] == "op" and peek()[1] in ("+", "-"):
            consume()
            parse_mul()

    def parse_rel():
        parse_add()
        while peek()[0] == "op" and peek()[1] in ("<", "<=", ">", ">=", "==", "!="):
            consume()
            parse_add()

    def parse_ternary():
        parse_rel()
        if peek() == ("op", "?"):
            consume("?")
            parse_ternary()
            consume(":")
            parse_ternary()

    try:
        parse_ternary()
    except ValueError:
        return False
    return index == len(tokens)


def _sdk_pure_subview_helpers(code):
    """Identify SDK-emitted subview_rank_* helpers that only compute descriptor fields."""
    helpers = {}
    for match in re.finditer(r'\bvoid\s+(subview_rank_\w+)\s*\(([^;{}]*)\)\s*\{', code):
        name = match[1]
        try:
            params = _split_parameters(match[2])
        except ValueError:
            continue
        if len(params) < 2:
            continue
        src_match = re.fullmatch(r'int64_t\s*\*\s*(\w+)', params[0])
        dst_match = re.fullmatch(r'int64_t\s*\*\s*(\w+)', params[1])
        if not src_match or not dst_match or src_match[1] == dst_match[1]:
            continue
        src_param, dst_param = src_match[1], dst_match[1]
        local_scalars = set()
        valid_params = True
        for param in params[2:]:
            scalar_param = re.fullmatch(r'(?:u?int(?:8|16|32|64)_t|size_t)\s+(\w+)', param)
            if not scalar_param:
                valid_params = False
                break
            local_scalars.add(scalar_param[1])
        if not valid_params:
            continue
        try:
            closing = _cpp_scope_end(code, match.end() - 1)
        except RuntimeError:
            continue
        body = code[match.end():closing]
        if '{' in body or '}' in body:
            continue
        max_src, max_dst = -1, -1
        valid_body = True
        for raw_stmt in body.split(';'):
            stmt = raw_stmt.strip()
            if not stmt or stmt == 'return':
                continue
            local_decl = re.fullmatch(r'(?:u?int(?:8|16|32|64)_t|size_t)\s+(\w+)\s*=\s*(.+)', stmt)
            dst_assign = re.fullmatch(re.escape(dst_param) + r'\s*\[\s*(\d+)\s*\]\s*=\s*(.+)', stmt)
            if local_decl:
                target_var, rhs = local_decl[1], local_decl[2]
            elif dst_assign:
                target_var, rhs = None, dst_assign[2]
                max_dst = max(max_dst, int(dst_assign[1]))
            else:
                valid_body = False
                break
            rhs = re.sub(r'\(\s*(?:u?int(?:8|16|32|64)_t|size_t)\s*\)', '', rhs)

            def replace_field(field_match):
                nonlocal max_src, max_dst
                arr, idx = field_match[1], int(field_match[2])
                if arr == src_param:
                    max_src = max(max_src, idx)
                    return '0'
                if arr == dst_param:
                    max_dst = max(max_dst, idx)
                    return '0'
                raise ValueError("unknown field")

            try:
                rhs = re.sub(r'\b(\w+)\s*\[\s*(\d+)\s*\]', replace_field, rhs)
            except ValueError:
                valid_body = False
                break
            if not _is_pure_descriptor_expression(rhs, local_scalars):
                valid_body = False
                break
            if target_var is not None:
                local_scalars.add(target_var)
        if valid_body and max_src >= 0 and max_dst >= 0:
            helpers[name] = (len(params), max_src, max_dst)
    return helpers


def _sdk_descriptor_initializers(prefix, pointer_names, scalar_names, pure_subviews=None):
    """Find pure descriptor statements derived from kernel pointer arguments.

    The SDK emits multi-field reinterpret_cast descriptors and then derives a
    view by reading their local array fields or calling a pure subview_rank_*
    helper defined in the same translation unit. Track this finite, address-only
    grammar; arbitrary calls, device dereferences and dynamic subscripts are
    excluded.
    """
    pure_subviews = pure_subviews or {}
    statements = [(m.start(), m.end(), m.group().strip()) for m in re.finditer(r'[^;]*;', prefix)]
    arrays = {}
    records = []
    for start, end, statement in statements:
        match = re.fullmatch(r'int64_t\s+(\w+)\[(\d+)\]\s*=\s*\{[-0-9,\s]+\}\s*;', statement)
        if match:
            arrays[match[1]] = int(match[2])
            records.append((start, end, match[1], set(), False))
    scalar_names = scalar_names | set(re.findall(r'\b(?:u?int(?:8|16|32|64)_t|size_t)\s+(\w+)\s*=', prefix))

    def dependencies(expression):
        expression = re.sub(r'\(\s*(?:u?int(?:8|16|32|64)_t|size_t)\s*\)', '', expression)
        names = set()

        def field(match):
            if match[1] not in arrays or int(match[2]) >= arrays[match[1]]:
                raise ValueError("unknown descriptor field")
            names.add(match[1])
            return '0'

        try:
            expression = re.sub(r'\b(\w+)\s*\[\s*(\d+)\s*\]', field, expression)
        except ValueError:
            return None
        if not _is_pure_descriptor_expression(expression, scalar_names):
            return None
        scalar_uses = set(re.findall(r'\b[A-Za-z_]\w*\b', expression))
        return names | scalar_uses

    for start, end, statement in statements:
        field = re.fullmatch(r'(\w+)\[(\d+)\]\s*=\s*(.+);', statement)
        scalar = re.fullmatch(r'(?:u?int(?:8|16|32|64)_t|size_t)\s+(\w+)\s*=\s*(.+);', statement)
        subview = re.fullmatch(r'(subview_rank_\w+)\s*\((.+)\)\s*;', statement)
        if field and field[1] in arrays and int(field[2]) < arrays[field[1]]:
            target, expression = field[1], field[3]
            root = re.fullmatch(r'\(\s*int64_t\s*\)\s*(\w+)(?:\s*\+\s*(.+))?', expression)
            rooted = bool(root and root[1] in pointer_names and field[2] == '0')
            if rooted:
                uses = set() if root[2] is None else dependencies(root[2])
            else:
                uses = dependencies(expression)
        elif scalar:
            target, expression = scalar[1], scalar[2]
            rooted = False
            uses = dependencies(expression)
        elif subview and subview[1] in pure_subviews:
            param_count, max_src, max_dst = pure_subviews[subview[1]]
            try:
                call_args = _split_call_arguments(subview[2])
            except ValueError:
                continue
            if len(call_args) != param_count:
                continue
            src_arr, dst_arr = call_args[0], call_args[1]
            if (src_arr not in arrays or dst_arr not in arrays or max_src >= arrays[src_arr]
                    or max_dst >= arrays[dst_arr]):
                continue
            uses = {src_arr}
            valid_call = True
            for arg_expr in call_args[2:]:
                arg_uses = dependencies(arg_expr)
                if arg_uses is None:
                    valid_call = False
                    break
                uses |= arg_uses
            if not valid_call:
                continue
            target, rooted = dst_arr, False
        else:
            continue
        if uses is not None:
            records.append((start, end, target, uses, rooted))

    moved = {target for _, _, target, _, rooted in records if rooted}
    while True:
        extended = moved | {target for _, _, target, uses, _ in records if uses & moved}
        if extended == moved:
            break
        moved = extended
    return sorted((start, end) for start, end, target, _, _ in records if target in moved), moved


def _automatic_sdk_cpp(source, args, metadata):
    """Implement automatic scheduling/local pointer ABI over EvoFC SDK C++.

    Both physical dies otherwise execute the same per-die 16-worker PID loop.
    Keep global PID coordinates but give each die its contiguous half, matching
    local_shards.access_footprints. Reject other scheduler forms instead of
    guessing their meaning. No SDK pipeline extension is required.
    """
    local = (metadata.get("local_access") or {}).get("abi", False)
    forwarded = [name for _, name in args]
    code = _mask_cpp_non_code(source)
    if re.search(r'\b__evas_(?:auto|local_arg)_\w*', code):
        raise RuntimeError("SDK C++ conflicts with EVAS automatic adapter names")
    if len(args) < 3 or any(not re.fullmatch(r'int32_t\s+' + re.escape(name), declaration)
                            for declaration, name in args[-3:]):
        raise RuntimeError("Unsupported SDK scheduler grid argument ABI")
    entry = re.search(r'\bvoid\s+kernel_block\s*\([^;{}]*\)\s*\{', code)
    if not entry:
        raise RuntimeError("Missing SDK scheduler entry")
    opening = entry.end() - 1
    closing = _cpp_scope_end(code, opening)
    body = code[opening + 1:closing]
    if re.search(r'\bDieId\s*\(', body):
        raise RuntimeError("SDK automatic scheduler already contains die-specific mapping")
    grid = [name for _, name in args[-3:]]

    def product_names(node):
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return product_names(node.left) + product_names(node.right)
        raise ValueError("unsupported grid product")

    pattern = (r'\bfor\s*\(\s*int32_t\s+(?P<iv>[A-Za-z_]\w*)\s*=\s*(?P<start>[^;{}]+);\s*'
               r'(?P=iv)\s*<\s*(?P<end>[^;{}]+);\s*(?P=iv)\s*\+=\s*(?P<step>\w+)\s*\)')
    candidates = []
    for match in re.finditer(pattern, body):
        try:
            if sorted(product_names(ast.parse(match['end'].strip(), mode='eval').body)) != sorted(grid):
                continue
        except (SyntaxError, ValueError):
            continue
        prefix = body[:match.start()]
        if prefix.count('{') != prefix.count('}'):
            continue
        candidates.append(match)
    if len(candidates) != 1:
        raise RuntimeError("Unsupported SDK scheduler: expected one outer grid loop")
    loop = candidates[0]
    prefix = body[:loop.start()]
    constants = {
        name: int(number)
        for name, number in re.findall(r'\b(?:int32_t|size_t)\s+(\w+)\s*=\s*(\d+)[uUlL]*\s*;', prefix)
    }
    core_names = re.findall(r'\b(?:size_t|int32_t)\s+(\w+)\s*=\s*EvamindId\(\)\s*;', prefix)
    cluster_names = re.findall(r'\b(?:size_t|int32_t)\s+(\w+)\s*=\s*ClusterId\(\)\s*;', prefix)
    profile = hardware.EPOCH100
    try:
        names = set(re.findall(r'\b[A-Za-z_]\w*\b', loop['start'] + ' ' + loop['step']))
        scheduler_inputs = (names & constants.keys()) | set(core_names + cluster_names)
        for name in scheduler_inputs:
            if (len(re.findall(r'\b' + re.escape(name) + r'\s*=(?!=)', prefix)) != 1
                    or re.search(r'\b' + re.escape(name) + r'\s*(?:[+*/-]=|\+\+|--)', prefix)):
                raise ValueError("mutable scheduler inputs")
        if any(re.search(r'\b' + re.escape(name) + r'\s*(?:=(?!=)|[+*/-]=|\+\+|--)', prefix) for name in grid):
            raise ValueError("mutated grid arguments")
        if profile.die_count != 2 or _sdk_integer_expression(loop['step'], constants) != profile.workers_per_die:
            raise ValueError("unexpected worker count")
        for cluster in range(profile.clusters_per_die):
            for core in range(profile.cores_per_cluster):
                bindings = {**constants, **dict.fromkeys(cluster_names, cluster), **dict.fromkeys(core_names, core)}
                if _sdk_integer_expression(loop['start'], bindings) != cluster * profile.cores_per_cluster + core:
                    raise ValueError("unexpected worker ID")
    except (SyntaxError, ValueError) as error:
        raise RuntimeError("Unsupported SDK scheduler worker geometry") from error
    loop_opening = opening + 1 + loop.end()
    while loop_opening < closing and code[loop_opening].isspace():
        loop_opening += 1
    if code[loop_opening] != '{':
        raise RuntimeError("Unsupported SDK scheduler loop body")
    loop_closing = _cpp_scope_end(code, loop_opening)
    # Move pure descriptors and their derived views into the PID loop, so a die
    # with no work does not form local-window addresses. Other pointer uses and
    # descriptor consumers remaining outside the loop are still rejected.
    hoisted, edits, descriptor_names = [], [], []
    pointer_names = {name for declaration, name in args[:-3] if '*' in declaration}
    scalar_names = {name for declaration, name in args if '*' not in declaration}
    pure_subviews = _sdk_pure_subview_helpers(code)
    spans, descriptor_names = _sdk_descriptor_initializers(prefix, pointer_names, scalar_names, pure_subviews)
    for begin, finish in spans:
        start, end = opening + 1 + begin, opening + 1 + finish
        hoisted.append(source[start:end])
        edits.append((start, end, ''))
    clean_prefix = prefix
    for start, end, _ in reversed(edits):
        clean_prefix = clean_prefix[:start - opening - 1] + clean_prefix[end - opening - 1:]
    outside_loop = clean_prefix + code[loop_closing + 1:closing]
    if any(re.search(r'\b' + re.escape(name) + r'\b', outside_loop) for name in descriptor_names):
        raise RuntimeError("SDK descriptor use outside the automatic PID loop")
    for declaration, name in args[:-3]:
        if '&' in declaration or '[' in declaration:
            raise RuntimeError("Unsupported SDK automatic argument declaration")
        if '*' in declaration and re.search(r'\b' + re.escape(name) + r'\b', outside_loop):
            raise RuntimeError("SDK pointer use outside the automatic PID loop")
    total = f"(({grid[0]} * {grid[1]}) * {grid[2]})"
    schedule = (
        f"const int32_t __evas_auto_total = {total};\n"
        "  const int32_t __evas_auto_half = __evas_auto_total / 2 + __evas_auto_total % 2;\n"
        f"  const bool __evas_auto_single_die = (__evas_cluster_num() <= {profile.clusters_per_die});\n"
        "  const int32_t __evas_auto_begin = __evas_auto_single_die ? 0 : (DieId() == 0 ? 0 : __evas_auto_half);\n"
        "  const int32_t __evas_auto_end = __evas_auto_single_die ? __evas_auto_total : (DieId() == 0 ? __evas_auto_half : __evas_auto_total);\n"
        f"  for (int32_t {loop['iv']} = __evas_auto_begin + ({loop['start'].strip()}); "
        f"{loop['iv']} < __evas_auto_end; {loop['iv']} += {loop['step']})")
    start, end = opening + 1 + loop.start(), opening + 1 + loop.end()
    edits.append((start, end, schedule))
    if hoisted:
        edits.append((loop_opening + 1, loop_opening + 1, '\n' + '\n'.join(hoisted)))
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    if not local:
        return source, args, forwarded, ""
    access = metadata['local_access']
    sizes = access.get('element_bytes', ())
    if (not access.get('supported') or not metadata.get('buffer_access', {}).get('supported')
            or len(sizes) != len(args) - 3 or any(type(size) is not int or size < 0 for size in sizes)):
        raise RuntimeError("EVAS local pointer ABI lacks verified element sizes")
    extras, preparation = [], ["static_assert(sizeof(uintptr_t) == sizeof(uint64_t));"]
    for index, ((declaration, name), itemsize) in enumerate(zip(args[:-3], sizes)):
        if bool('*' in declaration) != bool(itemsize):
            raise RuntimeError("SDK pointer declarations disagree with local access metadata")
        if not itemsize:
            continue
        peer, origin0, origin1, pointer = (f'__evas_local_arg_{index}_{suffix}' for suffix in ('peer', 'origin0',
                                                                                               'origin1', 'pointer'))
        pointer_type = declaration[:declaration.rfind(name)].rstrip()
        extras.extend([(pointer_type + ' ' + peer, peer), (f'int64_t {origin0}', origin0),
                       (f'int64_t {origin1}', origin1)])
        # Origins are in elements. Unsigned address arithmetic preserves i64
        # origins without asking the SDK's scalar lowering to retain them, and
        # avoids C++ pointer arithmetic before the allocated local window.
        preparation.extend([
            f'static_assert(sizeof(*{name}) == {itemsize}, "EVAS local element size mismatch");',
            f'auto {pointer} = reinterpret_cast<decltype({name})>(',
            f'    reinterpret_cast<uintptr_t>(DieId() == 0 ? {name} : {peer}) -',
            f'    static_cast<uintptr_t>(DieId() == 0 ? {origin0} : {origin1}) * uintptr_t({itemsize}));',
        ])
        forwarded[index] = pointer
    return source, [*args[:-3], *extras, *args[-3:]], forwarded, '\n    '.join(preparation)


def _fence_sdk_transfers(source):
    """Complete generated TE transfers and their producers before MM reuse.

    EvoFC SDK codegen can emit constant_fill followed by a VE consumer, or a VE
    result followed by line_copy, with no matching cross-engine wait. Serialize
    these generated transfer statements at the C++ boundary; CPU fences alone
    do not wait for either device engine. Wrap each fenced transfer in a block
    so single-statement branches remain structurally sound.
    """
    code = _mask_cpp_non_code(source)
    transfer = (r'\b(?:visa::te::)?(?:line_copy|constant_fill|broadcast|'
                r'gather_scatter_pingpong(?:_masked)?)\s*<\s*TE\b')
    for match in reversed(list(re.finditer(transfer, code))):
        start = match.start()
        indent = code[code.rfind('\n', 0, start) + 1:start]
        end = code.find(';', match.end())
        if indent.strip() or end < 0 or not code[start:end].rstrip().endswith(')'):
            raise RuntimeError("Unsupported SDK transfer statement for engine synchronization")
        end += 1
        source = (source[:start] + '{\n' + indent + '  FENCE_ALL();\n' + indent + '  ' + source[start:end] + '\n' +
                  indent + '  FENCE_ALL();\n' + indent + '}' + source[end:])
    # Collapse consecutive identical engine barriers emitted within the same block
    # (for example, an explicit MLIR FENCE_ALL immediately before a fenced TE copy).
    # Deliberately do NOT collapse across `}` -> `{`: the preceding block may
    # be the body of a conditional `if (...)` that skipped execution at runtime.
    source = re.sub(r'([;{}][ \t]*\n[ \t]*)FENCE_ALL\(\);[ \t]*\n([ \t]*)\{[ \t]*\n([ \t]*)FENCE_ALL\(\);',
                    r'\1{\n\3FENCE_ALL();', source)
    source = re.sub(r'([;{}][ \t]*\n[ \t]*)FENCE_ALL\(\);([ \t]*\n[ \t]*)FENCE_ALL\(\);', r'\1FENCE_ALL();', source)
    return source


def adapt_sdk_cpp(cpp_source: str, metadata):
    """Return SDK-adapted C++ with an exported wrapper named by metadata.

    The generated body becomes kernel_block. A wrapper forwards the original
    named declarations, including empty/void parameter lists, without rebuilding
    their types. VISA/runtime includes, scalar bitcast/control-read helpers,
    DMA-staged scalar memory, data-section and modulo-template adjustments
    support the current SDK emission conventions.
    Automatic options split global PIDs and bind local pointer origins in the
    exported wrapper, using the SDK's ordinary per-die scheduler.
    This adapter targets generated SDK C++, not a general C++ grammar.
    """
    kernel_name = metadata["name"]
    if not re.fullmatch(r'[A-Za-z_]\w*', kernel_name, flags=re.ASCII):
        raise ValueError(f"EVAS kernel name is not a C++ identifier: {kernel_name!r}")
    cpp_source, args = _rename_cpp_kernel_and_get_parameters(cpp_source)
    cpp_source, args, forwarded, preparation = _automatic_sdk_cpp(cpp_source, args, metadata)
    cpp_source = _fence_sdk_transfers(cpp_source)
    cpp_source = re.sub(r'(?!.*__device__)(\bMCU.+\([^;{]*\)\s*{)', r'__device__ \1', cpp_source, flags=re.MULTILINE)
    cpp_source = re.sub(r'\bMCU\s*', '', cpp_source).replace('.wtdata', '.data')
    # This VISA SDK's dynamic modulo entry has (CORE, T0, T1, T2)
    # template parameters, unlike arithmetic calls with an explicit CT.
    # Let its pointer types be deduced instead of binding T0 to int32_t.
    cpp_source = re.sub(r'\bmod_mm<([^,<>]+),\s*/\*CT\*/\s*[^<>]+>', r'mod_mm<\1>', cpp_source)
    return f"""
#ifdef __AC_DEVICE_COMPILE__
#include <ev_core.h>
#include <ev_comm.h>
#include "visa_defs_v1.h"
#include "visa.h"
#include "operator/te/te.h"
#include "target/evamind/evamind-v1/visa_evamind_me.h"
#include "target/evamind/visa_evamind_te.h"
#include "target/evamind/visa_evamind_vcall.h"
#include "util/tuple.h"
#include "visa_matrix.h"
namespace visa::te {{
// EvoFC emits 5-argument gather_scatter_pingpong_masked(..., free_mm) sized
// for (2 * H + 1) * sizeof(uint32_t) + H * W * sizeof(src_t) + H * sizeof(idx_t).
// Keep allocations naturally aligned without 64B padding so small H buffers never overrun.
template <ENGINE E, TE_OP te_op, uint64_t BUFFER_SIZE, int H, int W,
          int HALF_INDEXRAM = 1024, REDUCE_MODE SHARED_REDUCE_MODE = NO_REDUCE,
          uint32_t BROADCAST_DIR = CALCULATE_BC_BITMAP(),
          bool IS_CROSS_CLUSTER = false, bool SRC_BANK_UNALIGN = true,
          bool DST_BANK_UNALIGN = true, CHN_priority_t ddr_qos = CHN_PRIORITY_0,
          typename T0, typename T1, typename T2, typename T3>
MCU_FN void gather_scatter_pingpong_masked(T0 src, T1 dst, T2 index_cache_addr,
                                           T3 mask_cache_addr, void *free_mm,
                                           bool enable_relu = false,
                                           int stride_width = 0) {{
  using src_t = ETYPE<T0>;
  using idx_t = ETYPE<T2>;
  using mask_t = ETYPE<T3>;
  idx_t *idx_ptr = (idx_t *)((uintptr_t)get_ptr(index_cache_addr) + EVAMIND_MM_BASE);
  mask_t *mask_ptr = (mask_t *)((uintptr_t)get_ptr(mask_cache_addr) + EVAMIND_MM_BASE);
  uintptr_t idx_mm_addr = (uintptr_t)free_mm;
  idx_t *new_idx_mm = (idx_t *)idx_mm_addr;
  idx_t *new_idx_mcu = (idx_t *)(idx_mm_addr + EVAMIND_MM_BASE);
  uintptr_t src_align = alignof(src_t);
  uintptr_t src_mm_addr =
      (idx_mm_addr + (size_t)H * sizeof(idx_t) + src_align - 1u) & ~(src_align - 1u);
  src_t *new_src_mm = (src_t *)src_mm_addr;
  src_t *new_src_mcu = (src_t *)(src_mm_addr + EVAMIND_MM_BASE);
  int H_eff = 0;
  for (int i = 0; i < H; ++i) {{
    if (*((volatile mask_t *)(mask_ptr + i)) != 0) {{
      *((volatile idx_t *)(new_idx_mcu + H_eff)) = *((volatile idx_t *)(idx_ptr + i));
      if constexpr (te_op == SCATTER_MD) {{
        src_t *src_ptr = (src_t *)((uintptr_t)get_ptr(src) + EVAMIND_MM_BASE);
        for (int w = 0; w < W; ++w) {{
          *((volatile src_t *)(new_src_mcu + H_eff * W + w)) =
              *((volatile src_t *)(src_ptr + i * W + w));
        }}
      }}
      ++H_eff;
    }}
  }}
  if (H_eff == 0)
    return;
  fence_mtv();
  bsync(4);
  visa::tuple shape = visa::make_tuple(H_eff, W);
  if constexpr (te_op == SCATTER_MD) {{
    gather_scatter_pingpong<
        E, te_op, target::evamind::memory::MM, SCOPE(T1::scope_id),
        target::evamind::memory::MM, HALF_INDEXRAM, SHARED_REDUCE_MODE,
        BROADCAST_DIR, IS_CROSS_CLUSTER, get_am_policy<T0>(), SRC_BANK_UNALIGN,
        DST_BANK_UNALIGN, ddr_qos>(
        new_src_mm, get_ptr(dst), new_idx_mm, BUFFER_SIZE, shape,
        enable_relu, stride_width);
  }} else {{
    gather_scatter_pingpong<
        E, te_op, SCOPE(T0::scope_id), SCOPE(T1::scope_id),
        target::evamind::memory::MM, HALF_INDEXRAM, SHARED_REDUCE_MODE,
        BROADCAST_DIR, IS_CROSS_CLUSTER, get_am_policy<T0>(), SRC_BANK_UNALIGN,
        DST_BANK_UNALIGN, ddr_qos>(
        get_ptr(src), get_ptr(dst), new_idx_mm, BUFFER_SIZE, shape,
        enable_relu, stride_width);
  }}
}}
}}  // namespace visa::te

#include <npurt.h>
using namespace visa::te;
using namespace visa::matrix;
using namespace visa;
#ifndef EXTERN
#define EXTERN(symbol, type, size) extern type symbol[size]
#endif
#endif

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <hpe.h>
#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef NAN
#define NAN (__builtin_nanf(""))
#endif
#ifdef __AC_DEVICE_COMPILE__
// These helpers accept only explicitly allocated local MM, never DDR. Engine
// fences complete DMA/compute; the CPU fence orders MM accesses with TE issue.
template <typename T>
[[maybe_unused]] static __device__ inline T __evas_read_local_scalar(const int64_t *descriptor) {{
    FENCE_ALL();
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const uintptr_t address = static_cast<uintptr_t>(descriptor[0] + descriptor[1]) + EVAMIND_MM_BASE;
    T value = *reinterpret_cast<volatile const T *>(address);
    // Capture the scalar before a following engine command reuses this MM
    // slot. The predicate may be consumed only after other vector operations.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    FENCE_ALL();
    return value;
}}
template <typename T>
[[maybe_unused]] static __device__ inline void __evas_write_local_scalar(const int64_t *descriptor, T value) {{
    FENCE_ALL();
    const uintptr_t address = static_cast<uintptr_t>(descriptor[0] + descriptor[1]) + EVAMIND_MM_BASE;
    *reinterpret_cast<volatile T *>(address) = value;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}}
// Only singleton 0/1 flags use this bridge. Follow the SDK masked-scatter
// control read, using its MCU-visible MM base and the current core's storage.
[[maybe_unused]] static __device__ inline bool __evas_read_mask_predicate(const int64_t *descriptor) {{
    return __evas_read_local_scalar<uint32_t>(descriptor) != 0;
}}
// Preserve all i32 bits when a reduction result controls a loop or branch.
[[maybe_unused]] static __device__ inline int32_t __evas_read_scalar_i32(const int64_t *descriptor) {{
    return __evas_read_local_scalar<int32_t>(descriptor);
}}
[[maybe_unused]] static __device__ inline int32_t __evas_bitcast_f32_i32(float value) {{
    union {{ float floating; int32_t integer; }} bits;
    bits.floating = value;
    return bits.integer;
}}
[[maybe_unused]] static __device__ inline float __evas_bitcast_i32_f32(int32_t value) {{
    union {{ float floating; int32_t integer; }} bits;
    bits.integer = value;
    return bits.floating;
}}
[[maybe_unused]] static __device__ inline int32_t __evas_cluster_num() {{
    return static_cast<int32_t>(ClusterNum);
}}
#else
[[maybe_unused]] static inline int32_t __evas_cluster_num() {{
#ifdef __EVAS_HOST_CLUSTER_NUM
    return __EVAS_HOST_CLUSTER_NUM;
#else
    return {hardware.EPOCH100.total_clusters};
#endif
}}
#endif
{cpp_source}

extern "C" __global__ void {kernel_name}({', '.join(declaration for declaration, _ in args)}) {{
    {preparation}
    kernel_block({', '.join(forwarded)});
}}
"""


def device_compile_command(src_path: str, dst_path: str):
    return evcc_command(src_path, dst_path, device=True)


def compile_device_cpp(cc: bytes, metadata):
    """Compile device C++ bytes through the shared SDK helper; return ELF bytes."""
    return compile_cpp(cc, device=True)


def sdk_compiler_paths():
    """Return executable absolute paths to a matching fc-opt/fc-translate pair.

    PATH wins if either tool is found, and must supply both from the same resolved
    directory. Only when neither is on PATH may the SDK's jax_plugins.epu package
    provide both tools. A partial installation cannot borrow the other tool from
    the package. evcc selection remains tied to the explicit EVAS_SDK_ROOT.
    """
    # A PATH override selects the SDK/compiler installation as a pair.
    # Never silently mix a partial PATH installation with a Python package.
    names = ("fc-opt", "fc-translate")
    found = [shutil.which(name) for name in names]
    if any(found):
        if not all(found):
            raise FileNotFoundError("Put both fc-opt and fc-translate from the same installation on PATH.")
        paths = [Path(path).resolve() for path in found]
        if paths[0].parent != paths[1].parent:
            raise ValueError("fc-opt and fc-translate on PATH must resolve to the same installation directory.")
    else:
        try:
            spec = importlib.util.find_spec("jax_plugins.epu")
        except ModuleNotFoundError:
            spec = None
        if spec is None or spec.origin is None:
            raise FileNotFoundError("Put fc-opt and fc-translate on PATH or install the SDK's jax_plugins.epu package.")
        tool_dir = Path(spec.origin).parent
        paths = [tool_dir / "fc-opt", tool_dir / "fc-translate"]
    for path in paths:
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"EVAS compiler tool is not executable: {path}")
    return tuple(str(path.resolve()) for path in paths)


def sdk_toolchain_key():
    """Fingerprint the hardware profile and selected fc/evcc compiler tools.

    Triton hashes backend Python and libtriton separately. Tool contents are
    read even when in-place replacements retain the same file stat fields.
    All profile fields also participate, so target/geometry changes cannot reuse
    an incompatible device ELF. Callers cannot override this derived key through
    kernel options.
    """
    identities = [repr(hardware.EPOCH100)]
    sdk = get_sdk_root()
    for path in (*sdk_compiler_paths(), str(sdk / "base_env/hgss/bin/evcc")):
        stat = os.stat(path)
        identities.append(path + ":" + _tool_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return hashlib.sha256("\n".join(identities).encode()).hexdigest()


def fc_opt_command(src: str, dst: str, metadata):
    """Build the SDK lowering command and persistent per-compilation incbin path.

    Full compilation identity isolates auxiliary files. The path is quoted for
    MLIR's option parser as well as being a single subprocess argument. Automatic
    scheduling and the extended local pointer ABI are implemented by the C++
    adapter, not SDK-only pipeline options. TRITON_KERNEL_DUMP also requests
    per-pass SDK IR dumps.
    """
    fc_opt, _ = sdk_compiler_paths()
    incbin_key = hashlib.sha256(f"incbin/{metadata['hash']}".encode()).hexdigest()
    incbin_dir = get_cache_manager(incbin_key).cache_dir
    pipeline_options = ("simt-level=simt "
                        "rank-collapse-level=necessary "
                        "simplify-line-break=true "
                        "allow-return-allocs-from-loops=true "
                        f"visa-incbin-dir={json.dumps(incbin_dir, ensure_ascii=False)}")
    command = [
        fc_opt,
        f"--evofc-flagtree-evas-codegen-pipeline={pipeline_options}",
        src,
        "-o",
        dst,
    ]
    kernel_hash = metadata.get("hash") if isinstance(metadata, dict) else None
    enable_ir_dump = os.environ.get("TRITON_KERNEL_DUMP", "0") == "1" and bool(kernel_hash)
    if enable_ir_dump:
        fn_dump_manager = get_dump_manager(kernel_hash)
        command.extend([
            "--mlir-print-ir-after-all",
            "--mlir-print-ir-tree-dir=" + fn_dump_manager.cache_dir + "/evopt_ir",
        ])
    return command


def fc_translate_command(src: str, dst: str):
    _, fc_translate = sdk_compiler_paths()
    command = [fc_translate, "-mlir-to-cpp", src, "-o", dst]
    return command


def _compile_linalg_to_cpp(linalg_ir: str, metadata):
    """Rename the entry, run fc-opt/fc-translate, and return wrapped C++ text.

    Source/EmitC/raw-C++ files are temporary. Triton owns the returned stage
    cache, and the incbin path remains persistent for subsequent ELF compilation.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "linalg.mlir")
        Path(src_path).write_text(_rename_sdk_entry(linalg_ir, metadata))
        emitc_path = os.path.join(tmpdir, "emitc.mlir")
        cc_path = os.path.join(tmpdir, "dst.cc")

        run_command(fc_opt_command(src_path, emitc_path, metadata))
        run_command(fc_translate_command(emitc_path, cc_path))
        return adapt_sdk_cpp(Path(cc_path).read_text(), metadata)


def _compile_cpp_to_elf(cpp_source: str, metadata):
    return compile_device_cpp(cpp_source.encode("utf-8"), metadata)


@dataclass(frozen=True)
class EvasOptions:
    """Immutable JIT options whose hash participates in Triton's kernel cache.

    Automatic dual-die scheduling with built-in local-window planning is always
    enabled. Frontend-only debugging skips SDK discovery. The toolchain key is
    derived by the backend rather than trusted from user input.
    """
    debug: bool = False
    arch: str = None
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    instrumentation_mode: str = ""
    one_tile_per_cta: bool = False
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    toolchain_key: str = ""
    shared: bool = False
    allow_fp8e4nv: bool = True
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    max_num_imprecise_acc_default: int = 0
    # Target backend identifier exposed to Triton compilation option consumers.
    backend_name = "evaca"
    # Stop compilation after frontend Linalg/Kernel lowering for IR inspection.
    to_ttsharedir: bool = False
    sanitize_overflow: bool = True
    # Permit FP8 IR generation for debugging; lowering support is incomplete.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5")
    ir_override: str = None

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class EvasBackend(BaseBackend):
    """Register the evaca target's stages, libdevice overrides and launch contract.

    Compilation lowers TTIR to Linalg/Kernel IR, then SDK C++ and ELF. The
    existing ttir/ttsharedir/cc/elf stage names remain stable. Frontend-only mode places
    lowered IR in the final elf slot for debugging; it is not a device binary.
    pack_metadata forwards launch flags and analysis contracts to the runtime,
    which performs tensor preparation and execution separately.
    """
    binary_ext = "elf"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "evaca"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        if target.arch != hardware.EPOCH100.name:
            raise ValueError(f"Unsupported EVAS target arch: {target.arch!r} (expected {hardware.EPOCH100.name!r})")

    def parse_options(self, opts) -> Any:
        args = {"arch": self.target.arch}
        args.update({k: opts[k] for k in EvasOptions.__dataclass_fields__.keys() if k in opts})
        # Compiler identity is derived here, never trusted from kernel kwargs.
        # Frontend-only debugging needs no SDK. The common cache hashes
        # libtriton and the backend Python modules for frontend identity.
        args["toolchain_key"] = ""
        options = EvasOptions(**args)
        return options if options.to_ttsharedir else replace(options, toolchain_key=sdk_toolchain_key())

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        """Pack Triton's common prefix followed by the EVAS launcher contract.

        The suffix carries entry name, verified argument effects and the
        local-window graph/ABI for automatic dual-die execution. It describes
        execution requirements; it does not contain prepared tensor buffers or
        replicas.
        """
        # Keep Triton's common prefix followed by the EVAS launch contract.
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
            metadata.name,
            getattr(metadata, "buffer_access", None),
            getattr(metadata, "local_access", None),
        )

    def load_dialects(self, ctx):
        # JIT language extensions use the EVAS bindings in this FlagTree build.
        libtriton.evas.load_dialects(ctx)

    def add_stages(self, stages, options, language=None):
        stages["ttir"] = lambda src, metadata: _optimize_ttir(src, metadata, options)
        if options.to_ttsharedir:
            stages["elf"] = _lower_ttir_to_linalg
        else:
            stages["ttsharedir"] = _lower_ttir_to_linalg
            stages["cc"] = _compile_linalg_to_cpp
            stages["elf"] = _compile_cpp_to_elf

    def get_module_map(self) -> Dict[str, ModuleType]:
        """
        Return a map of interface modules to their device-specific implementations
        """
        from triton.language.extra.evas import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    @functools.lru_cache()
    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()
