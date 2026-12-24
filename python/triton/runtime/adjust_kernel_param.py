# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from dataclasses import dataclass
import ast
import inspect
import textwrap
from triton import knobs
from triton._flagtree_backend import FLAGTREE_BACKEND


@dataclass(frozen=True)
class _TileFlow:
    """Abstract TMA tile lineage carried by a local SSA/AST expression."""
    shapes: frozenset[tuple[str, tuple[str, ...]]] = frozenset()
    opaque: bool = False
    opaque_descs: frozenset[str] = frozenset()


_EMPTY_FLOW = _TileFlow()
_DOT_OPAQUE_FLOW = _TileFlow(opaque=True)

# ========
# Analyzer
# ========


class VariableCollector(ast.NodeVisitor):

    def __init__(self):
        self.variables = set[str]()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.variables.add(node.id)
        self.generic_visit(node)

    def visit_Subscript(self, node):
        self.generic_visit(node)

    def visit_Call(self, node):
        self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Attribute(self, node):
        # For tl.arange, skip module prefix 'tl'; for a.b collect 'a'
        if isinstance(node.value, ast.Name):
            # Skip module prefixes like tl, np, etc.
            if node.value.id not in ('tl', 'triton', 'language', 'np', 'torch'):
                self.variables.add(node.value.id)
        self.generic_visit(node)

    @staticmethod
    def collect(node) -> set[str]:
        collector = VariableCollector()
        collector.visit(node)
        return collector.variables


class KernelDependencyAnalyzer(ast.NodeVisitor):

    # Parameter order of `tl.make_tensor_descriptor`, mirrored from
    # `python/triton/language/core.py::make_tensor_descriptor`.
    # Both positional and keyword call forms must be handled because user
    # kernels routinely use either (e.g. `tl.make_tensor_descriptor(a_ptr,
    # shape=..., strides=..., block_shape=...)` mixes positional `base` with
    # keyword tail).
    _MAKE_TMA_DESC_PARAM_ORDER = ('base', 'shape', 'strides', 'block_shape')

    # Parameter order of `tl.load_tensor_descriptor`, mirrored from
    # `python/triton/language/core.py::load_tensor_descriptor`. This functional
    # form lowers to `desc.load(offsets)` and is equivalent to the method-call
    # form for our purposes.
    _LOAD_TMA_DESC_PARAM_ORDER = ('desc', 'offsets')

    def __init__(self, kernel_globals: dict | None = None):
        self.input_params = set[str]()  # input params
        self.constexpr_params = set[str]()  # constexpr params
        self.var_definitions = dict[str, ast.AST]()  # var -> latest definition node
        # for input-constexpr dependencies analyze
        # (address, mask) for each tl.load. Keeping the mask associated with
        # its load prevents unrelated semantic comparisons from being treated
        # as tensor-bound evidence for every load in the kernel.
        self.load_records = list[tuple[ast.AST, ast.AST | None]]()
        # for TMA descriptor load dependencies analyze
        self.fn_node: ast.FunctionDef | None = None
        self.tma_load_assignments = list[dict[str, str | list[ast.AST]]]()
        self.tma_load_calls = list[dict[str, str | list[ast.AST]]]()
        self.transpose_args_nodes = list[ast.AST]()  # tl.trans args
        # for tl.dot K-dim analyze
        self.dot_calls = list[ast.AST]()  # tl.dot call nodes
        # for tl.load BLOCK_X <-> X pairing via tl.cdiv(X, BLOCK_X).
        # Also stores virtual cdiv Calls synthesized from user helpers
        # whose body wraps tl.cdiv (e.g. prev_multiple_of(K, BLOCK_K)).
        self.cdiv_calls = list[ast.Call]()  # tl.cdiv call nodes
        # desc var -> {"shape": [...], "block_shape": [...]} from make_tensor_descriptor or hook
        self.tma_device_desc_defs_map = dict[str, dict[str, list[str]]]()
        self.tma_device_desc_bshapes = dict[str, list[list[str]]]()
        self.tma_device_unknown_descs = set[str]()
        # all historical definitions per var (in order); used for arange extraction
        # to avoid losing info when later assignments overwrite earlier ones
        self.var_all_definitions = dict[str, list[ast.AST]]()
        # Kernel's __globals__; used to resolve user-defined helper functions
        # to their source so we can detect tl.cdiv wrappers.
        self._kernel_globals = kernel_globals or {}
        # Cache: helper_fn_name -> (param_idx_X, param_idx_BLOCK_X) | None.
        # `None` means "no cdiv-wrapping pair" (also used as in-flight sentinel
        # to break recursion cycles).
        self._helper_cdiv_pair_cache = dict[str, tuple[int, int] | None]()

    # Collect function parameters and mark constexpr ones
    def visit_FunctionDef(self, node):
        if self.fn_node is None:
            self.fn_node = node
        for arg in node.args.args:
            arg_name = arg.arg
            self.input_params.add(arg_name)

            if arg.annotation:
                ann_str = ast.unparse(arg.annotation) if hasattr(ast, 'unparse') else ''
                if not ann_str:
                    try:
                        ann_str = ast.dump(arg.annotation)
                    except Exception:
                        ann_str = ''  # Python 3.8 fallback
                if 'constexpr' in ann_str:
                    self.constexpr_params.add(arg_name)

        self.generic_visit(node)

    # Record variable definitions, capture desc.load and make_tensor_descriptor
    def visit_Assign(self, node):
        targets = node.targets
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            var_name = targets[0].id

            # Capture TMA descriptor load assignments in both call forms:
            #   (a) method form:     a = a_desc.load([offset_am, offset_ak])
            #   (b) functional form: a = tl.load_tensor_descriptor(a_desc, [offset_am, offset_ak])
            # Both lower to the same TMA load; normalize into (desc_name, addr_exprs).
            tma_load_record = self._extract_tma_load(node.value)
            if tma_load_record is not None:
                desc_name, addr_exprs = tma_load_record
                self.tma_load_assignments.append(
                    {'var_name': var_name, 'desc_name': desc_name, 'addr_exprs': addr_exprs})

            # TMA device: record LHS name + shape/block_shape from make_tensor_descriptor.
            # Supports both positional (`tl.make_tensor_descriptor(a_ptr, [M,K], [K,1], [BM,BK])`)
            # and keyword (`tl.make_tensor_descriptor(base=a_ptr, shape=..., block_shape=...)`)
            # forms, and any partial mix of the two.
            if (isinstance(node.value, ast.Call) and self._is_tl_make_tensor_descriptor(node.value)):
                shape_node = self._resolve_call_arg(node.value, 'shape', self._MAKE_TMA_DESC_PARAM_ORDER)
                block_shape_node = self._resolve_call_arg(node.value, 'block_shape', self._MAKE_TMA_DESC_PARAM_ORDER)
                shape_names = self._extract_list_name_ids(shape_node)
                block_names = self._extract_exact_list_name_ids(block_shape_node)
                if block_names is None:
                    self.tma_device_unknown_descs.add(var_name)
                elif block_names:
                    self.tma_device_desc_bshapes.setdefault(var_name, list[list[str]]()).append(block_names)
                if shape_names or block_names:
                    self.tma_device_desc_defs_map[var_name] = {
                        "shape": shape_names,
                        "block_shape": block_names or list[str](),
                    }

            self.var_all_definitions.setdefault(var_name, list[ast.AST]()) \
                                    .append(node.value)
            self.var_definitions[var_name] = node.value
        self.generic_visit(node)

    # Treat x += expr as x = x <op> expr for dependency tracking
    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name):
            var_name = node.target.id
            # Synthesize an equivalent BinOp node
            binop = ast.BinOp(
                left=ast.Name(id=var_name, ctx=ast.Load()),
                op=node.op,
                right=node.value,
            )
            self.var_all_definitions.setdefault(var_name, list[ast.AST]()) \
                                    .append(binop)
            self.var_definitions[var_name] = binop
        self.generic_visit(node)

    # Record annotated assignments, mark constexpr if annotated
    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.value is not None:
            var_name = node.target.id
            self.var_all_definitions.setdefault(var_name, list[ast.AST]()) \
                                    .append(node.value)
            self.var_definitions[var_name] = node.value

            if node.annotation:
                ann_str = ast.unparse(node.annotation) if hasattr(ast, 'unparse') else ''
                if not ann_str:
                    try:
                        ann_str = ast.dump(node.annotation)
                    except Exception:
                        ann_str = ''
                if 'constexpr' in ann_str:
                    self.constexpr_params.add(var_name)

        self.generic_visit(node)

    # Capture tl.load addresses, tl.trans args, tl.dot
    # (Device-side make_tensor_descriptor is handled in visit_Assign which
    # populates `tma_device_desc_defs_map`; nothing else needs to be collected
    # at the Call level here.)
    def visit_Call(self, node):
        tma_load_record = self._extract_tma_load(node)
        if tma_load_record is not None:
            desc_name, addr_exprs = tma_load_record
            self.tma_load_calls.append({'desc_name': desc_name, 'addr_exprs': addr_exprs})
        if self._is_tl_load(node) and node.args:
            mask_node = node.args[1] if len(node.args) >= 2 else None
            for kw in node.keywords:
                if kw.arg == 'mask':
                    mask_node = kw.value
                    break
            self.load_records.append((node.args[0], mask_node))
        elif self._is_tl_transpose(node) and node.args:
            self.transpose_args_nodes.append(node.args[0])
        elif self._is_tl_dot(node):
            self.dot_calls.append(node)
        elif self._is_tl_func(node, 'cdiv') and len(node.args) >= 2:
            self.cdiv_calls.append(node)
        else:
            # User-defined helper that wraps tl.cdiv internally
            # (e.g. `prev_multiple_of(a, b) -> tl.cdiv(a, b) * b - b`).
            # Synthesize a virtual `tl.cdiv(args[i], args[j])` Call so the
            # downstream BLOCK_X <-> X matching can treat it like a real cdiv.
            virtual_cdiv = self._build_virtual_cdiv_from_helper(node)
            if virtual_cdiv is not None:
                self.cdiv_calls.append(virtual_cdiv)
        self.generic_visit(node)

    # Treat `expr.T` (inline transpose) as semantically equivalent to
    # `tl.trans(expr)` for the purpose of descriptor transpose analysis.
    # The `.T` form appears commonly inside `tl.dot(a, b.T, ...)` style code
    # (e.g. python/tutorials/09-persistent-matmul.py) where the user never
    # actually invokes `tl.trans`. Without this, the analyzer would mistake
    # the load result for the canonical layout and emit an "inconsistent
    # bshape" warning while computing K.
    def visit_Attribute(self, node):
        if node.attr == 'T':
            self.transpose_args_nodes.append(node.value)
        self.generic_visit(node)

    # `for _ in range(start, stop, step)` (and `tl.range(...)`) with step ==
    # constexpr BLOCK_X and stop == input/constexpr X iterates ceil(stop/step)
    # times — semantically equivalent to `tl.cdiv(stop, step)`. Some kernels
    # (e.g. mthreads gemv_kernel) write the K-loop as
    #   `for k_start in range(0, K, BLOCK_K):`
    # instead of the more common `for k in range(tl.cdiv(K, BLOCK_K)):` and
    # therefore never expose any `tl.cdiv(X, BLOCK_X)` call. Synthesizing a
    # virtual cdiv here recovers the BLOCK_X <-> X pairing.
    def visit_For(self, node):
        it = node.iter
        if isinstance(it, ast.Call) and len(it.args) >= 3:
            is_range = (isinstance(it.func, ast.Name) and it.func.id == 'range') or self._is_tl_func(it, 'range')
            if is_range:
                self._maybe_add_virtual_cdiv(stop_node=it.args[1], step_node=it.args[2])
        self.generic_visit(node)

    # Synthesize `tl.cdiv(stop, step)` and append it to `cdiv_calls` when both
    # operands are bare Names. The downstream `_find_paired_dim_size` performs
    # the actual input/constexpr filtering, so this helper stays permissive.
    # Returns True if a virtual cdiv was appended.
    def _maybe_add_virtual_cdiv(self, stop_node: ast.AST, step_node: ast.AST) -> bool:
        if not (isinstance(stop_node, ast.Name) and isinstance(step_node, ast.Name)):
            return False
        if stop_node.id == step_node.id:
            return False
        self.cdiv_calls.append(
            ast.Call(
                func=ast.Attribute(value=ast.Name(id='tl', ctx=ast.Load()), attr='cdiv', ctx=ast.Load()),
                args=[stop_node, step_node],
                keywords=[],
            ))
        return True

    # If `call_node` invokes a user-defined helper whose body wraps
    # `tl.cdiv(p_X, p_BLOCK_X)` (with p_X, p_BLOCK_X being the helper's formals),
    # build a synthetic `tl.cdiv(call_node.args[i], call_node.args[j])` Call
    # for downstream pairing. Returns None when no such helper / pair exists.
    #
    # Example handled here::
    #
    #     def prev_multiple_of(a, b):
    #         return tl.cdiv(a, b) * b - b
    #     ...
    #     prev_multiple = prev_multiple_of(K, BLOCK_K)  # virtual tl.cdiv(K, BLOCK_K)
    #
    # Recursion (helper -> helper -> tl.cdiv) is supported via
    # `_get_helper_cdiv_pair`'s in-flight-cycle-breaker cache.
    def _build_virtual_cdiv_from_helper(self, call_node) -> ast.Call | None:
        if not isinstance(call_node.func, ast.Name):
            return None
        helper_name = call_node.func.id
        pair = self._get_helper_cdiv_pair(helper_name)
        if pair is None:
            return None
        i, j = pair
        if i >= len(call_node.args) or j >= len(call_node.args):
            return None
        return ast.Call(
            func=ast.Attribute(value=ast.Name(id='tl', ctx=ast.Load()), attr='cdiv', ctx=ast.Load()),
            args=[call_node.args[i], call_node.args[j]],
            keywords=[],
        )

    # Memoized lookup. Sets the cache to None *before* recursing to break
    # cycles (helper A -> helper A directly or transitively).
    def _get_helper_cdiv_pair(self, helper_name: str) -> tuple[int, int] | None:
        if helper_name in self._helper_cdiv_pair_cache:
            return self._helper_cdiv_pair_cache[helper_name]
        self._helper_cdiv_pair_cache[helper_name] = None
        pair = self._inspect_helper_for_cdiv(helper_name)
        self._helper_cdiv_pair_cache[helper_name] = pair
        return pair

    # Walk `helper_name`'s body and find the first Call whose two args are
    # *both* helper formals and which either (a) is `tl.cdiv` directly, or
    # (b) is itself a Call to another helper that wraps `tl.cdiv`. Returns
    # the (i, j) indices of those formals in helper_name's parameter list.
    def _inspect_helper_for_cdiv(self, helper_name: str) -> tuple[int, int] | None:
        helper_obj = self._kernel_globals.get(helper_name)
        if helper_obj is None:
            return None
        fn_def = self._get_helper_fndef(helper_obj, helper_name)
        if fn_def is None:
            return None
        param_names = [a.arg for a in fn_def.args.args]
        if len(param_names) < 2:
            return None

        for sub in ast.walk(fn_def):
            if not isinstance(sub, ast.Call):
                continue
            # Determine which two arg positions of `sub` are the logical
            # (X, BLOCK_X) cdiv pair.
            if self._is_tl_func(sub, 'cdiv') and len(sub.args) >= 2:
                i_in_sub, j_in_sub = 0, 1
            elif isinstance(sub.func, ast.Name):
                inner_pair = self._get_helper_cdiv_pair(sub.func.id)
                if inner_pair is None:
                    continue
                i_in_sub, j_in_sub = inner_pair
            else:
                continue
            if i_in_sub >= len(sub.args) or j_in_sub >= len(sub.args):
                continue
            ai, aj = sub.args[i_in_sub], sub.args[j_in_sub]
            if not (isinstance(ai, ast.Name) and isinstance(aj, ast.Name)):
                continue
            if ai.id in param_names and aj.id in param_names:
                return (param_names.index(ai.id), param_names.index(aj.id))
        return None

    # Get the FunctionDef AST of a helper function object. Tries
    # JITFunction.parse() first (cheap, already cached source), then falls
    # back to inspect.getsource() for plain Python helpers.
    @staticmethod
    def _get_helper_fndef(helper_obj, helper_name: str) -> ast.FunctionDef | None:
        if hasattr(helper_obj, 'parse') and callable(helper_obj.parse):
            try:
                tree = helper_obj.parse()
                if (isinstance(tree, ast.Module) and tree.body and isinstance(tree.body[0], ast.FunctionDef)):
                    return tree.body[0]
            except Exception:
                pass
        try:
            import inspect
            import textwrap
            src = textwrap.dedent(inspect.getsource(helper_obj))
            tree = ast.parse(src)
            for n in ast.walk(tree):
                if isinstance(n, ast.FunctionDef) and n.name == helper_name:
                    return n
        except Exception:
            return None
        return None

    # Check if a Call node refers to triton.language.<func_name>.
    # Covers: tl.f(), language.f(), triton.language.f(), f()
    @staticmethod
    def _is_tl_func(node, func_name: str) -> bool:
        func = node.func
        # tl.f() / language.f()
        if isinstance(func, ast.Attribute) and func.attr == func_name:
            if isinstance(func.value, ast.Name):
                return func.value.id in ('tl', 'language', 'triton')
            # triton.language.f()
            if (isinstance(func.value, ast.Attribute) and func.value.attr == 'language'
                    and isinstance(func.value.value, ast.Name) and func.value.value.id == 'triton'):
                return True
        # f() (bare import)
        if isinstance(func, ast.Name) and func.id == func_name:
            return True
        return False

    def _is_tl_load(self, node) -> bool:
        return self._is_tl_func(node, 'load')

    # desc.load(...) — any .load() that is NOT triton.language.load
    def _is_tma_load(self, node) -> bool:
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'load':
            return not self._is_tl_func(node, 'load')
        return False

    # tl.load_tensor_descriptor(desc, offsets) — functional alias for `desc.load(offsets)`.
    # See python/triton/language/core.py::load_tensor_descriptor for the lowering.
    def _is_tl_load_tensor_descriptor(self, node) -> bool:
        return self._is_tl_func(node, 'load_tensor_descriptor')

    # Normalize either `desc.load([...])` or `tl.load_tensor_descriptor(desc, [...])`
    # to `(desc_name, addr_exprs)`. Returns None when `node` is neither form or
    # the desc/offsets cannot be statically resolved.
    def _extract_tma_load(self, node: ast.AST) -> tuple[str, list[ast.AST]] | None:
        if not isinstance(node, ast.Call):
            return None
        desc_name = None
        offsets_node = None
        # Method form: <desc>.load([...]) or <desc>.load(offsets=[...]) where <desc> is a bare Name.
        if self._is_tma_load(node):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                desc_name = node.func.value.id
                offsets_node = self._resolve_call_arg(node, 'offsets', ('offsets', ))
        # Functional form: tl.load_tensor_descriptor(desc, offsets) in any
        # positional / keyword / mixed combination.
        elif self._is_tl_load_tensor_descriptor(node):
            desc_arg = self._resolve_call_arg(node, 'desc', self._LOAD_TMA_DESC_PARAM_ORDER)
            offsets_node = self._resolve_call_arg(node, 'offsets', self._LOAD_TMA_DESC_PARAM_ORDER)
            if isinstance(desc_arg, ast.Name):
                desc_name = desc_arg.id
        if desc_name is None or not isinstance(offsets_node, (ast.List, ast.Tuple)):
            return None
        return desc_name, list(offsets_node.elts)

    def _is_tl_make_tensor_descriptor(self, node) -> bool:
        return self._is_tl_func(node, 'make_tensor_descriptor')

    def _is_tl_transpose(self, node) -> bool:
        return self._is_tl_func(node, 'trans')

    # Return the AST node bound to parameter `name` in `call_node`, looking
    # up either keyword form (`name=value`) or positional form (by index in
    # `param_order`). `param_order` MUST mirror the callee's signature so
    # positional resolution is correct.
    #
    # Returns None when `name` is neither passed positionally nor as kwarg.
    @staticmethod
    def _resolve_call_arg(call_node: ast.Call, name: str, param_order: tuple[str, ...]) -> ast.AST | None:
        for kw in call_node.keywords:
            if getattr(kw, 'arg', None) == name:
                return kw.value
        if name in param_order:
            idx = param_order.index(name)
            if idx < len(call_node.args):
                return call_node.args[idx]
        return None

    # Given an AST node expected to be an `ast.List`, return its `Name` elements'
    # ids (skipping non-Name elements such as BinOps / Constants).
    @staticmethod
    def _extract_list_name_ids(list_node: ast.AST | None) -> list[str]:
        if not isinstance(list_node, (ast.List, ast.Tuple)):
            return list[str]()
        return [elt.id for elt in list_node.elts if isinstance(elt, ast.Name)]

    # Strict version for TMA block_shape: returns None if the node is not a
    # list/tuple of bare Name elements so computed entries like `BLOCK_N // 2`
    # are never silently truncated into a shorter shape.
    @staticmethod
    def _extract_exact_list_name_ids(list_node: ast.AST | None) -> list[str] | None:
        if not isinstance(list_node, (ast.List, ast.Tuple)) or not list_node.elts:
            return None
        names = list[str]()
        for elt in list_node.elts:
            if not isinstance(elt, ast.Name):
                return None
            names.append(elt.id)
        return names

    # Resolve a symbol (e.g. a local TMA desc var) to its underlying tensor input param
    def _resolve_tensor_param(self, symbol: str | None) -> str | None:
        if not symbol:
            return None

        if symbol in self.input_params:
            return symbol

        # Local var from make_tensor_descriptor: resolve 'base' (positional or keyword)
        def_nodes = self.var_all_definitions.get(symbol)
        if not def_nodes and symbol in self.var_definitions:
            def_nodes = [self.var_definitions[symbol]]
        if def_nodes:
            base_names = set[str]()
            for node in def_nodes:
                if isinstance(node, ast.Call) and self._is_tl_make_tensor_descriptor(node):
                    base_node = self._resolve_call_arg(node, "base", self._MAKE_TMA_DESC_PARAM_ORDER)
                    if isinstance(base_node, ast.Name) and base_node.id in self.input_params:
                        base_names.add(base_node.id)
            if len(base_names) == 1:
                return next(iter(base_names))

        # Fallback: find the unique input param via dependency analysis
        input_deps, _ = self.get_dependencies(symbol)
        if len(input_deps) == 1:
            return list[str](input_deps)[0]

        return None

    # Find the input-param tensor base of an address expression used in
    # `tl.load(addr)`. Handles two common patterns:
    #
    #   Inline:      tl.load(A + offs_m[:,None] * K + offs_k[None,:])
    #                -> walk BinOp.left* until Name in input_params
    #
    #   Indirect:    a_ptrs = A + offs_m[:,None] * K + offs_k[None,:]
    #                tl.load(a_ptrs)
    #                -> addr is Name('a_ptrs'); look up var_all_definitions
    #                   and recurse on each definition until an input param is
    #                   found; cycle-safe via `visited`.
    def _find_tensor_base(self, addr_node: ast.AST, visited: set[str] | None = None) -> str | None:
        if visited is None:
            visited = set()
        # Walk BinOp.left* to find the leftmost atom
        base = addr_node
        while isinstance(base, ast.BinOp):
            base = base.left
        # Direct match: leftmost atom is already an input param
        if isinstance(base, ast.Name) and base.id in self.input_params:
            return base.id
        # Indirect: addr is a bare Name referencing a local pointer variable
        if isinstance(addr_node, ast.Name) and addr_node.id not in visited:
            var_id = addr_node.id
            new_visited = visited | {var_id}
            for def_node in self.var_all_definitions.get(var_id, []):
                result = self._find_tensor_base(def_node, new_visited)
                if result is not None:
                    return result
        return None

    def _is_any_tl_dot(self, node) -> bool:
        return self._is_tl_func(node, 'dot') or self._is_tl_func(node, 'dot_scaled')

    def _is_tl_dot(self, node) -> bool:
        return self._is_tl_func(node, 'dot')

    def _is_tl_arange(self, node) -> bool:
        return isinstance(node, ast.Call) and self._is_tl_func(node, 'arange')

    def _extract_arange_bs(self, node: ast.AST) -> set[str]:
        out = set[str]()
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and self._is_tl_arange(child) and len(child.args) >= 2:
                if isinstance(child.args[1], ast.Name):
                    out.add(child.args[1].id)
        return out

    def _extract_arange_bs_recursive(self, var_name: str, visited: set[str] | None = None) -> set[str]:
        # Case (mm_kernel_general): a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
        # Case1: var_name = 'rk', ret = {'BLOCK_K'}
        # Case2: var_name = 'ram', ret = {'BLOCK_M'}
        if visited is None:
            visited = set[str]()
        if var_name in visited:
            return set[str]()
        visited.add(var_name)

        # Case1:   var_all_definitions['rk'] = [
        #              (start_k + tl.arange(0, BLOCK_K)).to(tl.int64),
        #              (prev_multiple + tl.arange(0, BLOCK_K)).to(tl.int64)
        #          ]
        # Case2:   var_all_definitions['ram'] = [
        #              tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
        #          ]
        # Case2.1: var_all_definitions['rm'] = [
        #              pid_m * BLOCK_M + tl.arange(0, BLOCK_M),
        #              rm.to(tl.int64)
        #          ]
        ret = set[str]()
        for def_node in self.var_all_definitions.get(var_name, []):
            ret.update(self._extract_arange_bs(def_node))
            # Case1:   found tl.arange(0, BLOCK_K) => 'BLOCK_K'
            #          VariableCollector.collect(def_node) = {'start_k', 'prev_multiple'}
            # Case2:   not found tl.arange
            #          VariableCollector.collect(def_node) = {'rm'}
            # Case2.1: found tl.arange(0, BLOCK_M) => 'BLOCK_M'
            #          VariableCollector.collect(def_node) = {}
            for child_var in VariableCollector.collect(def_node):
                if child_var == var_name or child_var in self.constexpr_params:
                    continue
                # For plain input params (never reassigned) skip them to avoid noise from
                # tensor pointers and stride parameters.
                # Exception: if an input param was augassigned inside the kernel
                # (e.g. `weight_ptr += stride * arange_derived_offset`), its entry in
                # var_all_definitions carries block-size information that we must follow.
                if child_var in self.input_params and child_var not in self.var_all_definitions:
                    continue
                ret.update(self._extract_arange_bs_recursive(child_var, visited.copy()))
        return ret

    def get_dependencies(self, var_name: str) -> tuple[set[str], set[str]]:
        # Layered (BFS) dependency analysis with input short-circuit.
        # For each layer (one level of definitions):
        #   - constexpr params encountered are always accumulated
        #   - if any input param appears in this layer, return immediately
        #     (don't dive deeper through other branches)
        # This avoids polluting input_deps via pid-derived chains that
        # eventually reach grid_m/grid_n -> M/N. Example: ram's definition
        # `tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), ...)` directly
        # contains M, so we stop there and never traverse rm -> pid_m -> ...
        input_deps = set[str]()
        constexpr_deps = set[str]()

        if var_name in self.input_params and var_name not in self.constexpr_params:
            input_deps.add(var_name)
            return input_deps, constexpr_deps
        if var_name in self.constexpr_params:
            constexpr_deps.add(var_name)
            return input_deps, constexpr_deps

        visited = {var_name}
        queue = [var_name]
        while queue:
            next_queue = list[str]()
            layer_inputs = set[str]()
            for cur in queue:
                if cur not in self.var_definitions:
                    continue
                used_vars = VariableCollector.collect(self.var_definitions[cur])
                for v in used_vars:
                    if v in self.input_params and v not in self.constexpr_params:
                        layer_inputs.add(v)
                    elif v in self.constexpr_params:
                        constexpr_deps.add(v)
                    elif v not in visited:
                        visited.add(v)
                        next_queue.append(v)
            if layer_inputs:
                input_deps.update(layer_inputs)
                return input_deps, constexpr_deps
            queue = next_queue
        return input_deps, constexpr_deps

    def _contains_tl_dot(self, node: ast.AST) -> bool:
        return any(isinstance(sub, ast.Call) and self._is_any_tl_dot(sub) for sub in ast.walk(node))

    def _get_dependencies_vars(self, var_name: str, visited: set[str] | None = None, *,
                               stop_at_dot: bool = False) -> set[str]:
        visited_set = set[str]() if visited is None else set(visited)
        var_deps = set[str]()

        # Check if it is an input or constexpr parameter
        if (var_name in visited_set or var_name in self.input_params or var_name in self.constexpr_params):
            return var_deps

        visited_set.add(var_name)
        queue = [var_name]
        while queue:
            cur = queue.pop()
            def_nodes = self.var_all_definitions.get(cur)
            if not def_nodes and cur in self.var_definitions:
                def_nodes = [self.var_definitions[cur]]
            if not def_nodes:
                continue
            if stop_at_dot and any(self._contains_tl_dot(dn) for dn in def_nodes):
                continue
            for def_node in def_nodes:
                if stop_at_dot and (self._extract_tma_load(def_node) is not None or
                                    (isinstance(def_node, ast.Call) and self._is_tl_load(def_node))):
                    continue
                for used_var in VariableCollector.collect(def_node):
                    if used_var in self.input_params or used_var in self.constexpr_params:
                        continue
                    if used_var != var_name:
                        var_deps.add(used_var)
                    if used_var not in visited_set:
                        visited_set.add(used_var)
                        queue.append(used_var)
        return var_deps

    @staticmethod
    def _merge_tile_flows(f1: _TileFlow, f2: _TileFlow) -> _TileFlow:
        if f1 == f2:
            return f1
        if f1 == _EMPTY_FLOW:
            return f2
        if f2 == _EMPTY_FLOW:
            return f1
        if f1.opaque or f2.opaque:
            descs = (f1.opaque_descs | f2.opaque_descs | frozenset(d for d, _ in f1.shapes)
                     | frozenset(d for d, _ in f2.shapes))
            return _TileFlow(opaque=True, opaque_descs=descs)
        merged = f1.shapes | f2.shapes
        if len(merged) == 1:
            return _TileFlow(shapes=merged)
        descs = frozenset(d for d, _ in merged)
        return _TileFlow(opaque=True, opaque_descs=descs)

    @staticmethod
    def _make_opaque_flow(flow: _TileFlow) -> _TileFlow:
        if flow == _EMPTY_FLOW:
            return _EMPTY_FLOW
        descs = flow.opaque_descs | frozenset(d for d, _ in flow.shapes)
        return _TileFlow(opaque=True, opaque_descs=descs)

    @classmethod
    def _transpose_tile_flow(cls, flow: _TileFlow, perm: tuple[int, ...] | None = None) -> _TileFlow:
        if flow == _EMPTY_FLOW or flow.opaque or not flow.shapes:
            return flow
        new_shapes = set[tuple[str, tuple[str, ...]]]()
        for desc_name, shape in flow.shapes:
            if perm is None:
                if len(shape) < 2:
                    return cls._make_opaque_flow(flow)
                swapped = list[str](shape)
                swapped[-1], swapped[-2] = swapped[-2], swapped[-1]
                new_shapes.add((desc_name, tuple(swapped)))
            else:
                if len(perm) != len(shape) or sorted(perm) != list(range(len(shape))):
                    return cls._make_opaque_flow(flow)
                new_shapes.add((desc_name, tuple(shape[i] for i in perm)))
        return _TileFlow(shapes=frozenset(new_shapes))

    @staticmethod
    def _extract_const_perm(call_node: ast.Call, start_idx: int = 1) -> tuple[int, ...] | None:
        # Handle tl.trans(x, 0, 2, 1), tl.trans(x, (0, 2, 1)), or tl.permute(x, (0, 2, 1)).
        extra = call_node.args[start_idx:]
        if not extra:
            for kw in call_node.keywords:
                if kw.arg in ('dims', 'order'):
                    extra = [kw.value]
                    break
        if not extra:
            return None
        if len(extra) == 1 and isinstance(extra[0], (ast.List, ast.Tuple)):
            elts = extra[0].elts
        else:
            elts = extra
        perm = list[int]()
        for elt in elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int) and not isinstance(elt.value, bool):
                perm.append(elt.value)
            else:
                return ()
        return tuple(perm)

    _SHAPE_CHANGING_FUNCS = frozenset(
        {'reshape', 'view', 'ravel', 'broadcast_to', 'expand_dims', 'split', 'join', 'cat', 'interleave'})
    _REDUCTION_OR_FRESH_FUNCS = frozenset(
        {'sum', 'max', 'min', 'argmax', 'argmin', 'reduce', 'xor_sum', 'load', 'zeros', 'full', 'arange'})

    def _resolve_tma_load_flow(self, desc_name: str, addr_exprs: list[ast.AST],
                               desc_bshapes_map: dict[str, list[list[str]]], unknown_descs: set[str]) -> _TileFlow:
        if desc_name in unknown_descs:
            return _TileFlow(opaque=True, opaque_descs=frozenset({desc_name}))
        raw_candidates = desc_bshapes_map.get(desc_name) or []
        unique_candidates = [list[str](b) for b in dict.fromkeys(tuple(b) for b in raw_candidates if b)]
        if not unique_candidates:
            return _EMPTY_FLOW
        if len(unique_candidates) == 1:
            return _TileFlow(shapes=frozenset({(desc_name, tuple(unique_candidates[0]))}))
        candidate_bs_names = set[str]()
        for candidate_bshape in unique_candidates:
            candidate_bs_names.update(candidate_bshape)
        matched_bshape = self._match_bshape_by_addr(addr_exprs, unique_candidates, candidate_bs_names)
        if not matched_bshape:
            return _TileFlow(opaque=True, opaque_descs=frozenset({desc_name}))
        return _TileFlow(shapes=frozenset({(desc_name, tuple(matched_bshape))}))

    def _analyze_tma_dot_dim_flow(
        self,
        desc_bshapes_map: dict[str, list[list[str]]],
        unknown_descs: set[str],
    ) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], set[str], bool]:
        if self.fn_node is None or not self.dot_calls:
            return {}, {}, set[str](), set[str](), False

        dot_operands = list[tuple[_TileFlow, _TileFlow]]()

        def eval_expr(node: ast.AST | None, env: dict[str, _TileFlow], record_dots: bool) -> _TileFlow:
            if node is None:
                return _EMPTY_FLOW
            if isinstance(node, ast.Name):
                return env.get(node.id, _EMPTY_FLOW)
            if isinstance(node, ast.Constant):
                return _EMPTY_FLOW
            if isinstance(node, ast.Attribute):
                if node.attr == 'T':
                    return self._transpose_tile_flow(eval_expr(node.value, env, record_dots))
                eval_expr(node.value, env, record_dots)
                return _EMPTY_FLOW
            if isinstance(node, ast.UnaryOp):
                return eval_expr(node.operand, env, record_dots)
            if isinstance(node, ast.BinOp):
                left_flow = eval_expr(node.left, env, record_dots)
                right_flow = eval_expr(node.right, env, record_dots)
                return self._merge_tile_flows(left_flow, right_flow)
            if isinstance(node, ast.IfExp):
                eval_expr(node.test, env, record_dots)
                body_flow = eval_expr(node.body, env, record_dots)
                else_flow = eval_expr(node.orelse, env, record_dots)
                return self._merge_tile_flows(body_flow, else_flow)
            if isinstance(node, ast.Subscript):
                base_flow = eval_expr(node.value, env, record_dots)
                eval_expr(node.slice, env, record_dots)
                return self._make_opaque_flow(base_flow)
            if isinstance(node, ast.Call):
                tma_load = self._extract_tma_load(node)
                if tma_load is not None:
                    desc_name, addr_exprs = tma_load
                    for addr_expr in addr_exprs:
                        eval_expr(addr_expr, env, record_dots)
                    return self._resolve_tma_load_flow(desc_name, addr_exprs, desc_bshapes_map, unknown_descs)
                if self._is_tl_dot(node):
                    a_arg = self._resolve_call_arg(node, 'input', ('input', 'other', 'acc'))
                    b_arg = self._resolve_call_arg(node, 'other', ('input', 'other', 'acc'))
                    a_flow = eval_expr(a_arg, env, record_dots)
                    b_flow = eval_expr(b_arg, env, record_dots)
                    for extra_arg in node.args[2:]:
                        eval_expr(extra_arg, env, record_dots)
                    for kw in node.keywords:
                        if kw.arg not in ('input', 'other'):
                            eval_expr(kw.value, env, record_dots)
                    if record_dots and a_arg is not None and b_arg is not None:
                        dot_operands.append((a_flow, b_flow))
                    return _DOT_OPAQUE_FLOW
                if self._is_any_tl_dot(node):
                    for arg in node.args:
                        eval_expr(arg, env, record_dots)
                    for kw in node.keywords:
                        eval_expr(kw.value, env, record_dots)
                    return _DOT_OPAQUE_FLOW
                if self._is_tl_transpose(node) or self._is_tl_func(node, 'permute'):
                    src_arg = self._resolve_call_arg(node, 'input', ('input', ))
                    if src_arg is not None:
                        src_flow = eval_expr(src_arg, env, record_dots)
                        for extra_arg in node.args[1:]:
                            eval_expr(extra_arg, env, record_dots)
                        for kw in node.keywords:
                            if kw.arg != 'input':
                                eval_expr(kw.value, env, record_dots)
                        perm = self._extract_const_perm(node, start_idx=1)
                        if perm == ():
                            return self._make_opaque_flow(src_flow)
                        return self._transpose_tile_flow(src_flow, perm=perm)
                if (isinstance(node.func, ast.Attribute) and node.func.attr in ('trans', 'permute')
                        and not (isinstance(node.func.value, ast.Name)
                                 and node.func.value.id in ('tl', 'triton', 'language'))):
                    src_flow = eval_expr(node.func.value, env, record_dots)
                    for arg in node.args:
                        eval_expr(arg, env, record_dots)
                    for kw in node.keywords:
                        eval_expr(kw.value, env, record_dots)
                    perm = self._extract_const_perm(node, start_idx=0)
                    if perm == ():
                        return self._make_opaque_flow(src_flow)
                    return self._transpose_tile_flow(src_flow, perm=perm)

                # Evaluate receiver (for method calls on tensors/tiles) and all arguments.
                merged = _EMPTY_FLOW
                if isinstance(node.func, ast.Attribute):
                    if not (isinstance(node.func.value, ast.Name)
                            and node.func.value.id in ('tl', 'triton', 'language', 'np', 'torch')):
                        merged = self._merge_tile_flows(merged, eval_expr(node.func.value, env, record_dots))
                for arg in node.args:
                    merged = self._merge_tile_flows(merged, eval_expr(arg, env, record_dots))
                for kw in node.keywords:
                    merged = self._merge_tile_flows(merged, eval_expr(kw.value, env, record_dots))

                callee_name = None
                if isinstance(node.func, ast.Attribute):
                    callee_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    callee_name = node.func.id

                if callee_name in self._REDUCTION_OR_FRESH_FUNCS:
                    return _EMPTY_FLOW
                if callee_name in self._SHAPE_CHANGING_FUNCS:
                    return self._make_opaque_flow(merged)
                return merged

            # Other expression containers (Compare, BoolOp, Tuple, List, etc.):
            # traverse children so nested tl.dot calls are still observed, but
            # do not forward tile shapes through boolean/container constructs.
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    eval_expr(child, env, record_dots)
            return _EMPTY_FLOW

        def join_envs(e1: dict[str, _TileFlow], e2: dict[str, _TileFlow]) -> dict[str, _TileFlow]:
            out = dict[str, _TileFlow]()
            for k in e1.keys() | e2.keys():
                if k in e1 and k in e2:
                    out[k] = self._merge_tile_flows(e1[k], e2[k])
                elif k in e1:
                    out[k] = e1[k]
                else:
                    out[k] = e2[k]
            return out

        def eval_rhs_tree(node: ast.AST, env: dict[str, _TileFlow], record_dots: bool):
            if isinstance(node, (ast.Tuple, ast.List)):
                return tuple(eval_rhs_tree(elt, env, record_dots) for elt in node.elts)
            return eval_expr(node, env, record_dots)

        def assign_target(target: ast.AST, rhs_val, env: dict[str, _TileFlow]) -> None:
            if isinstance(target, ast.Name):
                env[target.id] = rhs_val if isinstance(rhs_val, _TileFlow) else _EMPTY_FLOW
            elif isinstance(target, (ast.Tuple, ast.List)):
                if isinstance(rhs_val, tuple) and len(rhs_val) == len(target.elts):
                    for t_elt, v_elt in zip(target.elts, rhs_val):
                        assign_target(t_elt, v_elt, env)
                else:
                    sub_flow = (self._make_opaque_flow(rhs_val)
                                if isinstance(rhs_val, _TileFlow) and rhs_val != _EMPTY_FLOW else _EMPTY_FLOW)
                    for t_elt in target.elts:
                        assign_target(t_elt, sub_flow, env)

        def exec_stmts(stmts: list[ast.stmt], env: dict[str, _TileFlow], record_dots: bool) -> dict[str, _TileFlow]:
            cur_env = env
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    # Evaluate the entire RHS once before mutating cur_env so
                    # simultaneous swaps (`a, b = b.T, a.T`) and chained targets
                    # never observe half-written LHS state or double-record dots.
                    rhs_val = eval_rhs_tree(stmt.value, cur_env, record_dots)
                    for tgt in stmt.targets:
                        assign_target(tgt, rhs_val, cur_env)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        rhs_val = eval_rhs_tree(stmt.value, cur_env, record_dots)
                        assign_target(stmt.target, rhs_val, cur_env)
                elif isinstance(stmt, ast.AugAssign):
                    rhs_flow = eval_expr(stmt.value, cur_env, record_dots)
                    if isinstance(stmt.target, ast.Name):
                        cur_env[stmt.target.id] = self._merge_tile_flows(cur_env.get(stmt.target.id, _EMPTY_FLOW),
                                                                         rhs_flow)
                elif isinstance(stmt, ast.Expr):
                    eval_expr(stmt.value, cur_env, record_dots)
                elif isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        eval_expr(stmt.value, cur_env, record_dots)
                elif isinstance(stmt, ast.If):
                    eval_expr(stmt.test, cur_env, record_dots)
                    then_env = exec_stmts(stmt.body, dict(cur_env), record_dots)
                    else_env = exec_stmts(stmt.orelse, dict(cur_env), record_dots)
                    cur_env = join_envs(then_env, else_env)
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    if isinstance(stmt, ast.While):
                        eval_expr(stmt.test, cur_env, record_dots)
                    else:
                        eval_expr(stmt.iter, cur_env, record_dots)
                    loop_env = dict(cur_env)
                    max_iters = max(len(loop_env) + 4, 8)
                    for _ in range(max_iters):
                        body_out = exec_stmts(stmt.body, dict(loop_env), False)
                        next_env = join_envs(loop_env, body_out)
                        if next_env == loop_env:
                            break
                        loop_env = next_env
                    final_body = exec_stmts(stmt.body, dict(loop_env), record_dots)
                    cur_env = join_envs(loop_env, final_body)
                    if stmt.orelse:
                        cur_env = exec_stmts(stmt.orelse, cur_env, record_dots)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        eval_expr(item.context_expr, cur_env, record_dots)
                    cur_env = exec_stmts(stmt.body, cur_env, record_dots)
                elif isinstance(stmt, ast.Try):
                    cur_env = exec_stmts(stmt.body, cur_env, record_dots)
                    if stmt.orelse:
                        cur_env = exec_stmts(stmt.orelse, cur_env, record_dots)
                    if stmt.finalbody:
                        cur_env = exec_stmts(stmt.finalbody, cur_env, record_dots)
            return cur_env

        exec_stmts(self.fn_node.body, dict[str, _TileFlow](), True)

        bs_m_map = dict[str, set[str]]()
        tma_k_map = dict[str, set[str]]()
        unprotected_lhs_descs = set[str]()
        unprotected_rhs_descs = set[str]()

        for a_flow, b_flow in dot_operands:
            if a_flow.opaque:
                unprotected_lhs_descs.update(a_flow.opaque_descs)
            if b_flow.opaque:
                unprotected_rhs_descs.update(b_flow.opaque_descs)

            k_from_a = None
            k_from_b = None
            a_desc_name = None
            b_desc_name = None

            # a: shape (..., M, K) -> block_shape[-2]=M, block_shape[-1]=K
            if not a_flow.opaque and len(a_flow.shapes) == 1:
                a_desc_name, a_bs = next(iter(a_flow.shapes))
                if len(a_bs) >= 2:
                    m_from_a = a_bs[-2]
                    a_tensor_param_for_m = self._resolve_tensor_param(a_desc_name)
                    if m_from_a is not None and a_tensor_param_for_m is not None:
                        bs_m_map.setdefault(m_from_a, set[str]()).add(a_tensor_param_for_m)
                    k_from_a = a_bs[-1]
                else:
                    unprotected_lhs_descs.add(a_desc_name)

            # b: shape (..., K, N) -> block_shape[-2]=K
            if not b_flow.opaque and len(b_flow.shapes) == 1:
                b_desc_name, b_bs = next(iter(b_flow.shapes))
                if len(b_bs) >= 2:
                    k_from_b = b_bs[-2]
                else:
                    unprotected_rhs_descs.add(b_desc_name)

            bs_k_name = k_from_a if k_from_a is not None else k_from_b
            if k_from_a is not None and k_from_b is not None and k_from_a != k_from_b:
                if knobs.autotuning.print:
                    print(f"[Analyzer] Warning: inconsistent bshape {k_from_a} != {k_from_b}")
                return {}, {}, unprotected_lhs_descs, unprotected_rhs_descs, True

            a_tensor_param = self._resolve_tensor_param(a_desc_name)
            b_tensor_param = self._resolve_tensor_param(b_desc_name)

            if bs_k_name is not None:
                if a_tensor_param is not None:
                    tma_k_map.setdefault(bs_k_name, set[str]()).add(a_tensor_param)
                if b_tensor_param is not None:
                    tma_k_map.setdefault(bs_k_name, set[str]()).add(b_tensor_param)

        return bs_m_map, tma_k_map, unprotected_lhs_descs, unprotected_rhs_descs, False

    # Analyzer 3: tl.dot
    def analyze_tma_dot_dim(
            self, tma_map: dict[str, set[tuple[str, ...]]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        desc_bshapes_map = {desc_name: [list[str](bs) for bs in bs_set] for desc_name, bs_set in tma_map.items()}
        bs_m_map, tma_k_map, _, _, _ = self._analyze_tma_dot_dim_flow(desc_bshapes_map, set[str]())
        return bs_m_map, tma_k_map

    # Analyzer 4: tl.dot for general (non-TMA) kernels driven by tl.load.
    def analyze_general_dot_dim(
            self, load_map: dict[str, str]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
        """Map each `tl.dot` operand to (tensor_param, BLOCK_X set) using
        `tl.load` results. Parallel of `analyze_tma_dot_dim` for non-TMA paths.

        Algorithm:
          1. For every var that has a `tl.load(addr)` definition in its history
             (`var_all_definitions`), derive:
               - tensor_param: resolved via `_find_tensor_base(addr)` which
                 handles both inline pointer expressions
                 (`tl.load(A + offset)`) and intermediate pointer variables
                 (`tl.load(a_ptrs)` where `a_ptrs = A + offset`);
               - bs_set: BLOCK_X used in `addr` (via `_extract_arange_bs_recursive`),
                 intersected with `load_map.keys()` to filter out spurious BLOCKs.
          2. Chain through `tl.trans`: `var2 = tl.trans(var1)` inherits var1's
             tensor + bs_set. Axis identity is encoded in the bs *set* (not in
             per-axis order), so the swap is irrelevant for set semantics.
          3. For each `tl.dot(a, b)`:
               - Resolve a -> (A, a_bs); b -> (B, b_bs).
               - K-block = a_bs ∩ b_bs (singleton expected -> shared K dim).
               - M-block = a_bs - b_bs (singleton expected -> a's M dim).
               - N-block = b_bs - a_bs (singleton expected -> b's N dim).
               - m_map[M-block].add(A); k_map[K-block].add({A, B}); n_map[N-block].add(B).

        Example (mthreads mm_kernel)::

            a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
            b = tl.load(B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn))
            acc += tl.dot(a, b, ...)
            # -> m_map = {'BLOCK_M': {'A'}}
            # -> k_map = {'BLOCK_K': {'A', 'B'}}
            # -> n_map = {'BLOCK_N': {'B'}}
        """
        # var -> tensor_param and var -> set of BLOCK_X, derived from the
        # earliest tl.load definition of `var` (handles later reassignments
        # like `a = a.to(C.dtype.element_ty)` without losing the load info).
        var_to_tensor = dict[str, str]()
        var_to_bs = dict[str, set[str]]()
        for var_name, def_nodes in self.var_all_definitions.items():
            for def_node in def_nodes:
                if not (isinstance(def_node, ast.Call) and self._is_tl_load(def_node) and def_node.args):
                    continue
                addr = def_node.args[0]
                # Base tensor: use _find_tensor_base which handles both inline
                # pointer expressions (`tl.load(A + offset)`) and intermediate
                # pointer variables (`tl.load(a_ptrs)` where `a_ptrs = A + offset`).
                tensor_base = self._find_tensor_base(addr)
                if tensor_base is not None:
                    var_to_tensor[var_name] = tensor_base
                # Collect BLOCK_X names reachable via tl.arange chains from the
                # load address.  We intentionally do NOT filter by load_map.keys()
                # here: for kernels that use augassigned pointer bases
                # (e.g. `ptr += stride * arange_offset; curr_ptr = ptr + ...`),
                # the relevant BLOCK_X may not appear in load_map because the
                # paired dimension is an intermediate local variable rather than a
                # raw input param, so cdiv-based pairing never fires.
                # The cardinality checks (len(common)==1, len(m_blocks)==1,
                # len(n_blocks)==1) below act as the safety net against spurious
                # block names slipping through.
                used_bs = set[str]()
                for v in VariableCollector.collect(addr):
                    used_bs.update(self._extract_arange_bs_recursive(v))
                var_to_bs[var_name] = used_bs
                break  # earliest tl.load definition wins

        # Chain through tl.trans: `var2 = tl.trans(var1)` inherits var1's info.
        for var_name, def_node in self.var_definitions.items():
            if not (isinstance(def_node, ast.Call) and self._is_tl_transpose(def_node) and def_node.args):
                continue
            for src_var in VariableCollector.collect(def_node.args[0]):
                if src_var in var_to_tensor:
                    var_to_tensor[var_name] = var_to_tensor[src_var]
                    var_to_bs[var_name] = var_to_bs.get(src_var, set[str]())
                    break

        def _resolve(var_node) -> tuple[str | None, set[str]]:
            for v in VariableCollector.collect(var_node):
                if v in var_to_tensor:
                    return var_to_tensor[v], var_to_bs.get(v, set[str]())
            return None, set[str]()

        m_map = dict[str, set[str]]()
        k_map = dict[str, set[str]]()
        n_map = dict[str, set[str]]()
        for dot_node in self.dot_calls:
            args = dot_node.args
            if len(args) < 2:
                continue
            a_param, a_bs = _resolve(args[0])
            b_param, b_bs = _resolve(args[1])
            if a_param is None or b_param is None or not a_bs or not b_bs:
                continue
            common = a_bs & b_bs  # K-block: shared between a and b
            m_blocks = a_bs - common  # M-block: exclusive to a
            n_blocks = b_bs - common  # N-block: exclusive to b
            if len(common) != 1 or len(m_blocks) != 1 or len(n_blocks) != 1:
                if knobs.autotuning.print:
                    print(f"[Analyzer] Warning: ambiguous dim, common={common} "
                          f"m_only={m_blocks} n_only={n_blocks}")
                return {}, {}, {}
            m_block = next(iter(m_blocks))
            k_block = next(iter(common))
            n_block = next(iter(n_blocks))
            m_map.setdefault(m_block, set[str]()).add(a_param)
            k_map.setdefault(k_block, set[str]()).add(a_param)
            k_map.setdefault(k_block, set[str]()).add(b_param)
            n_map.setdefault(n_block, set[str]()).add(b_param)

        return m_map, k_map, n_map

    def _find_cdiv_x(self, bs_name: str) -> str | None:
        for call in self.cdiv_calls:
            arg0, arg1 = call.args[0], call.args[1]
            if not (isinstance(arg0, ast.Name) and isinstance(arg1, ast.Name)):
                continue
            if arg1.id != bs_name:
                continue
            x_name = arg0.id
            if x_name == bs_name:
                continue
            if x_name not in self.input_params and x_name not in self.constexpr_params:
                continue
            return x_name
        return None

    def _find_mask_x(self, mask_node: ast.AST | None, bs_name: str) -> str | None:
        """Find the dimension paired with ``bs_name`` in one tl.load mask.

        Comparisons are weak pairing evidence: ``offs < X`` may be an
        out-of-bounds mask, but it may also implement unrelated kernel
        semantics. Only comparisons reachable from this load's mask are
        considered. Bare mask variables are followed through all recorded
        definitions so combined and precomputed masks remain supported.
        """
        if mask_node is None:
            return None

        candidates = set[str]()
        visited_vars = set[str]()

        def visit_mask_expr(node: ast.AST):
            if isinstance(node, ast.Name) and node.id in self.var_all_definitions:
                if node.id in visited_vars:
                    return
                visited_vars.add(node.id)
                for definition in self.var_all_definitions[node.id]:
                    visit_mask_expr(definition)
                return

            if (isinstance(node, ast.Compare) and len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))):
                left, right = node.left, node.comparators[0]
                for arange_side, x_side in ((left, right), (right, left)):
                    if not isinstance(x_side, ast.Name):
                        continue
                    x_name = x_side.id
                    if x_name not in self.input_params and x_name not in self.constexpr_params:
                        continue
                    bs_set = self._extract_arange_bs(arange_side)
                    for var_name in VariableCollector.collect(arange_side):
                        bs_set.update(self._extract_arange_bs_recursive(var_name))
                    if bs_set == {bs_name} and x_name != bs_name:
                        candidates.add(x_name)

            for child in ast.iter_child_nodes(node):
                visit_mask_expr(child)

        visit_mask_expr(mask_node)
        if len(candidates) == 1:
            return next(iter(candidates))
        return None

    # Analyzer 1: tl.load
    def analyze_tl_load_bs(self) -> dict[str, str]:
        """Map BLOCK_X (used in any tl.load address) to its tensor-dim arg X.

        Algorithm (driven by tl.load):
          1. For each `tl.load(addr)` address expression, find BLOCK_X actually
             used through the `tl.arange(0, BLOCK_X)` chain.
          2. For each such BLOCK_X, prefer a strong `tl.cdiv(X, BLOCK_X)` pairing
             elsewhere in the kernel. If none exists, inspect only this load's
             mask for an `arange`-derived comparison against X.

        Examples in a typical mm kernel (any of these establishes the pair)::

            grid_m = tl.cdiv(M, BLOCK_M)               # BLOCK_M <-> M
            grid_n = tl.cdiv(N, BLOCK_N)               # BLOCK_N <-> N
            for k in range(0, tl.cdiv(K, BLOCK_K)):    # BLOCK_K <-> K

        Limitations:
          - `tl.cdiv` is recognized via `_is_tl_func` (handles `tl.`, `language.`,
            `triton.language.`, and bare `cdiv()`); user-defined import aliases
            (e.g. `import triton.language as L; L.cdiv(...)`) are not recognized.
        """
        load_map = dict[str, str]()  # [bs_name, ts_name]
        for addr_expr, mask_expr in self.load_records:
            # BLOCK_X referenced from this load address (via tl.arange chain)
            used_bs = set[str]()
            for var_name in VariableCollector.collect(addr_expr):
                used_bs.update(self._extract_arange_bs_recursive(var_name))
            # Look up X for each BLOCK_X via tl.cdiv(X, BLOCK_X)
            for bs_name in used_bs:
                ts_name = self._find_cdiv_x(bs_name)
                if ts_name is None:
                    ts_name = self._find_mask_x(mask_expr, bs_name)
                if ts_name is not None:
                    load_map[bs_name] = ts_name
        if knobs.autotuning.print:
            print(f"[Analyzer] load_map={load_map}")
        return load_map

    # Extract KEY (str) from `nargs["KEY"]` or `nargs.get("KEY", ...)`, where
    # `nargs` is whatever the hook function names its first parameter.
    # Returns None if `value_node` does not match either pattern.
    @staticmethod
    def _extract_nargs_key(value_node: ast.AST, nargs_param: str) -> str | None:
        # Form 1: nargs["KEY"]
        if isinstance(value_node, ast.Subscript) and isinstance(value_node.value, ast.Name):
            if value_node.value.id == nargs_param:
                sl = value_node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    return sl.value
                # py3.8 backward-compat: ast.Index(Constant(...))
                inner = getattr(sl, "value", None)
                if isinstance(inner, ast.Constant) and isinstance(inner.value, str):
                    return inner.value
        # Form 2: nargs.get("KEY", ...)
        if isinstance(value_node, ast.Call):
            f = value_node.func
            if (isinstance(f, ast.Attribute) and f.attr == "get" and isinstance(f.value, ast.Name)
                    and f.value.id == nargs_param and value_node.args and isinstance(value_node.args[0], ast.Constant)
                    and isinstance(value_node.args[0].value, str)):
                return value_node.args[0].value
        return None

    # Parse nargs["a_desc"].block_shape = [BLOCK_M, BLOCK_K] in a pre_hook.
    # Also returns the set of descriptor names whose block_shape has any
    # unparseable / computed / tainted assignment so callers never mistake a
    # multi-branch descriptor for a single-layout one.
    def _parse_hook_desc_bshapes_with_unknowns(
            self, hook_ast: ast.FunctionDef) -> tuple[dict[str, list[list[str]]], set[str]]:
        # Hook's first parameter name (typically 'nargs'); support positional-only args too.
        pos_args = list(getattr(hook_ast.args, "posonlyargs", ())) + list(hook_ast.args.args)
        nargs_param = pos_args[0].arg if pos_args else None

        # Build local-name -> constexpr-key substitution from hook-local rebinds:
        #   BLOCK_M = nargs["BLOCK_SIZE_M"]            -> {'BLOCK_M': 'BLOCK_SIZE_M'}
        #   BLOCK_M = nargs.get("BLOCK_SIZE_M", ...)   -> {'BLOCK_M': 'BLOCK_SIZE_M'}
        # Track all writes to each local name; any conflicting rebind or
        # non-nargs mutation (e.g. `BLOCK_N = BLOCK_N // 2`, `BLOCK_N //= 2`,
        # `D0 = nargs["BLOCK_K"]` vs `D0 = nargs["BLOCK_M"]`) taints the local
        # name to `None` so referencing it marks the descriptor opaque.
        local_to_key = dict[str, str | None]()

        def _record_local(name: str, key: str | None) -> None:
            if name in local_to_key:
                if local_to_key[name] != key:
                    local_to_key[name] = None
            else:
                local_to_key[name] = key

        def _taint_store_names(target_node: ast.AST) -> None:
            for sub in ast.walk(target_node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    _record_local(sub.id, None)

        if nargs_param is not None:
            for stmt in ast.walk(hook_ast):
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        key = self._extract_nargs_key(stmt.value, nargs_param)
                        _record_local(stmt.targets[0].id, key)
                    elif (len(stmt.targets) == 1 and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
                          and isinstance(stmt.value,
                                         (ast.Tuple, ast.List)) and len(stmt.targets[0].elts) == len(stmt.value.elts)):
                        for t_elt, v_elt in zip(stmt.targets[0].elts, stmt.value.elts):
                            if isinstance(t_elt, ast.Name):
                                _record_local(t_elt.id, self._extract_nargs_key(v_elt, nargs_param))
                            else:
                                _taint_store_names(t_elt)
                    else:
                        for tgt in stmt.targets:
                            _taint_store_names(tgt)
                elif isinstance(stmt, ast.AnnAssign):
                    if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                        _record_local(stmt.target.id, self._extract_nargs_key(stmt.value, nargs_param))
                    else:
                        _taint_store_names(stmt.target)
                elif isinstance(stmt, ast.AugAssign):
                    _taint_store_names(stmt.target)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _taint_store_names(stmt.target)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        if item.optional_vars is not None:
                            _taint_store_names(item.optional_vars)
                elif isinstance(stmt, ast.ExceptHandler):
                    if stmt.name:
                        _record_local(stmt.name, None)
                elif isinstance(stmt, ast.NamedExpr):
                    _record_local(stmt.target.id, None)

        ret = dict[str, list[list[str]]]()
        unknown_descs = set[str]()
        invalidate_all = False

        def _resolve_block_shape_owner(owner_node: ast.AST) -> tuple[str | None, bool]:
            if isinstance(owner_node, ast.Subscript):
                if isinstance(owner_node.value, ast.Name) and (nargs_param is None
                                                               or owner_node.value.id == nargs_param):
                    desc_name = None
                    if isinstance(owner_node.slice, ast.Constant):
                        desc_name = owner_node.slice.value
                    elif getattr(owner_node.slice, "value", None) is not None and isinstance(
                            owner_node.slice.value, ast.Constant):
                        desc_name = owner_node.slice.value.value
                    try:
                        if desc_name is None:
                            desc_name = ast.literal_eval(owner_node.slice)
                    except Exception:
                        pass
                    if isinstance(desc_name, str):
                        return desc_name, False
                    return None, True
                return None, True
            if isinstance(owner_node, ast.Name):
                if owner_node.id in local_to_key:
                    key = local_to_key[owner_node.id]
                    if isinstance(key, str):
                        return key, False
                    return None, True
                return None, True
            return None, True

        def _mark_mutated_owner(owner_node: ast.AST) -> None:
            nonlocal invalidate_all
            desc_name, dynamic = _resolve_block_shape_owner(owner_node)
            if dynamic:
                invalidate_all = True
            elif desc_name is not None:
                unknown_descs.add(desc_name)

        _LIST_MUTATORS = frozenset({"reverse", "sort", "pop", "append", "extend", "insert", "clear"})
        for node in ast.walk(hook_ast):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Attribute) and t.attr == "block_shape":
                        desc_name, dynamic = _resolve_block_shape_owner(t.value)
                        if dynamic:
                            invalidate_all = True
                            continue
                        if not isinstance(desc_name, str):
                            continue
                        if not isinstance(node.value, (ast.List, ast.Tuple)) or not node.value.elts:
                            unknown_descs.add(desc_name)
                            continue
                        desc_bshape = list[str]()
                        valid_bshape = True
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Name):
                                if elt.id in local_to_key:
                                    resolved = local_to_key[elt.id]
                                    if resolved is None:
                                        valid_bshape = False
                                        break
                                    desc_bshape.append(resolved)
                                elif elt.id in self.constexpr_params:
                                    desc_bshape.append(elt.id)
                                else:
                                    valid_bshape = False
                                    break
                            elif nargs_param is not None:
                                key = self._extract_nargs_key(elt, nargs_param)
                                if key is not None:
                                    desc_bshape.append(key)
                                else:
                                    valid_bshape = False
                                    break
                            else:
                                valid_bshape = False
                                break
                        if valid_bshape and desc_bshape:  # ['BLOCK_M', 'BLOCK_K']
                            ret.setdefault(desc_name, list[list[str]]()) \
                               .append(desc_bshape)
                        else:
                            unknown_descs.add(desc_name)
                    elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute)
                          and t.value.attr == "block_shape"):
                        _mark_mutated_owner(t.value.value)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Attribute) and node.target.attr == "block_shape":
                    _mark_mutated_owner(node.target.value)
                elif (isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Attribute)
                      and node.target.value.attr == "block_shape"):
                    _mark_mutated_owner(node.target.value.value)
            elif isinstance(node, ast.Call):
                if (isinstance(node.func, ast.Attribute) and node.func.attr in _LIST_MUTATORS
                        and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "block_shape"):
                    _mark_mutated_owner(node.func.value.value)

        if invalidate_all:
            unknown_descs.update(ret.keys())
            unknown_descs.update(self.input_params)
            unknown_descs.update(self.tma_device_desc_bshapes.keys())
            unknown_descs.update(rec["desc_name"] for rec in self.tma_load_calls)

        if knobs.autotuning.print:
            # {'a_desc': [['BLOCK_M', 'BLOCK_K'], ['BLOCK_K', 'BLOCK_M']], ...}
            print(f"[Analyzer] hook_desc_bshapes_map = {ret}, unknown_descs = {unknown_descs}")
        return ret, unknown_descs

    def _parse_hook_desc_bshapes(self, hook_ast: ast.FunctionDef) -> dict[str, list[list[str]]]:
        ret, _ = self._parse_hook_desc_bshapes_with_unknowns(hook_ast)
        return ret

    def _collect_desc_bshapes(self, pre_hook_fn: object | None = None) -> tuple[dict[str, list[list[str]]], set[str]]:
        desc_bshapes_map = dict[str, list[list[str]]]()
        unknown_descs = set[str](self.tma_device_unknown_descs)

        # 2.1) Build desc_bshapes_map from tma_device
        for desc_name, blists in self.tma_device_desc_bshapes.items():
            for blist in blists:
                if blist:
                    desc_bshapes_map.setdefault(desc_name, list[list[str]]()).append(list[str](blist))

        # 2.2) Extend desc_bshapes_map from tma_host pre_hook
        if pre_hook_fn is not None and hasattr(pre_hook_fn, "__code__"):
            try:
                hook_src = textwrap.dedent(inspect.getsource(pre_hook_fn))
                hook_ast = ast.parse(hook_src)
                for n in ast.walk(hook_ast):
                    if not isinstance(n, ast.FunctionDef):
                        continue
                    hook_desc_bshapes_map, hook_unknown_descs = self._parse_hook_desc_bshapes_with_unknowns(n)
                    unknown_descs.update(hook_unknown_descs)
                    for desc_name, hook_desc_bshapes in hook_desc_bshapes_map.items():
                        desc_bshapes_map.setdefault(desc_name, list[list[str]]()) \
                                             .extend(hook_desc_bshapes)
                    break
            except Exception as e:
                if knobs.autotuning.print:
                    print(f"[AABS] Warning: Parse tma_host desc_bshapes_map failed: {e}")

        return desc_bshapes_map, unknown_descs

    # Analyzer 2: desc.load (physical descriptor layout for TMA shape clamping)
    def _analyze_desc_load_physical_map(
        self,
        desc_bshapes_map: dict[str, list[list[str]]],
        unknown_descs: set[str],
    ) -> dict[str, set[tuple[str, ...]]]:
        tma_physical_map = dict[str, set[tuple[str, ...]]]()
        if knobs.autotuning.print and self.tma_load_calls:
            print(f"[Analyzer] tma_load_calls = {self.tma_load_calls}")
        loaded_descs = {rec["desc_name"] for rec in self.tma_load_calls}
        for desc_name in loaded_descs:
            if desc_name in unknown_descs:
                continue
            unique_candidates = {tuple(b) for b in (desc_bshapes_map.get(desc_name) or []) if b}
            if len(unique_candidates) == 1:
                tma_physical_map[desc_name] = unique_candidates
        return tma_physical_map

    def analyze_desc_load_bs(self, pre_hook_fn: object | None = None) -> dict[str, set[tuple[str, ...]]]:
        desc_bshapes_map, unknown_descs = self._collect_desc_bshapes(pre_hook_fn)
        return self._analyze_desc_load_physical_map(desc_bshapes_map, unknown_descs)

    def _collect_expr_candidate_bs(self, expr: ast.AST, candidate_bs_names: set[str]) -> set[str]:
        # Layered BFS: stop at the first definition layer intersecting
        # `candidate_bs_names` so offsets like `offs_m = pid_m * BLOCK_M`
        # (or 2-hop `start_m = pid_m * BLOCK_M; offs_m = start_m + base`)
        # do not walk past `BLOCK_M` into 2D-swizzle or split-K `pid_m` math.
        frontier = VariableCollector.collect(expr)
        matched = frontier & candidate_bs_names
        if matched:
            return matched

        visited = set[str](frontier)
        queue = [v for v in frontier if v not in self.input_params and v not in self.constexpr_params]
        while queue:
            next_queue = list[str]()
            layer_matches = set[str]()
            for cur in queue:
                def_nodes = self.var_all_definitions.get(cur)
                if not def_nodes and cur in self.var_definitions:
                    def_nodes = [self.var_definitions[cur]]
                if not def_nodes:
                    continue
                for def_node in def_nodes:
                    if self._contains_tl_dot(def_node):
                        continue
                    for v in VariableCollector.collect(def_node):
                        if v in candidate_bs_names:
                            layer_matches.add(v)
                        elif v not in visited and v not in self.input_params and v not in self.constexpr_params:
                            visited.add(v)
                            next_queue.append(v)
            if layer_matches:
                return layer_matches
            queue = next_queue
        return set[str]()

    def _match_bshape_by_addr(self, addr_exprs: list, candidate_bshapes: list[list[str]],
                              candidate_bs_names: set[str]) -> list[str]:
        # Deduplicate identical candidates while preserving order.
        unique_candidates = [list[str](b) for b in dict.fromkeys(tuple(b) for b in candidate_bshapes if b)]
        if len(unique_candidates) == 1:
            return unique_candidates[0]
        # unique_candidates: [['BLOCK_M', 'BLOCK_K'], ['BLOCK_K', 'BLOCK_M']]
        # candidate_bs_names: {'BLOCK_K', 'BLOCK_M'}
        matched_bshape = list[str | set[str]]()
        for addr_expr in addr_exprs:
            matched_bs_set = self._collect_expr_candidate_bs(addr_expr, candidate_bs_names)
            if len(matched_bs_set) == 1:
                matched_bshape.append(matched_bs_set.pop())
            else:
                matched_bshape.append(matched_bs_set)
        # matched_bshape = ['BLOCK_M', 'BLOCK_K']
        partial_matches = list[list[str]]()
        has_constraint = any(bool(item) for item in matched_bshape)
        for candidate_bshape in unique_candidates:
            if candidate_bshape == matched_bshape:
                return list[str](candidate_bshape)
            if len(candidate_bshape) == len(matched_bshape) and has_constraint:
                matched = True
                for i in range(len(candidate_bshape)):
                    candidate_bs = candidate_bshape[i]
                    matched_bs_or_set = matched_bshape[i]
                    if isinstance(matched_bs_or_set, set):
                        # Empty set means this axis offset had no BLOCK_* evidence
                        # (e.g. a constant 0 offset); treat as a wildcard.
                        if matched_bs_or_set and candidate_bs not in matched_bs_or_set:
                            matched = False
                            break
                    elif candidate_bs != matched_bs_or_set:
                        matched = False
                        break
                if matched:
                    partial_matches.append(list[str](candidate_bshape))
        if len(partial_matches) == 1:
            return partial_matches[0]
        if knobs.autotuning.print:
            print("[AABS] Warning: _match_bshape_by_addr failed")
        return list[str]()


_analysis_cache = dict[int, tuple]()


# Analyzer
def analyze_kernel_dependencies(jit_fn, pre_hook_fn: object | None = None) -> tuple:
    cache_key = (id(jit_fn), id(pre_hook_fn) if pre_hook_fn is not None else None)
    if cache_key in _analysis_cache:
        return _analysis_cache[cache_key]

    try:
        fn_ast = jit_fn.parse()
        # Pass __globals__ so the analyzer can resolve user-defined helpers
        # whose body wraps tl.cdiv (e.g. prev_multiple_of, next_multiple_of).
        kernel_globals = getattr(jit_fn, '__globals__', None)
        analyzer = KernelDependencyAnalyzer(kernel_globals=kernel_globals)
        analyzer.visit(fn_ast)

        # Analyzer 1: tl.load - tl.arange
        load_map = analyzer.analyze_tl_load_bs()  # BS_M: M
        # Analyzer 2: desc.load - desc.block_shape (physical layout)
        desc_bshapes_map, unknown_descs = analyzer._collect_desc_bshapes(pre_hook_fn)
        tma_map = analyzer._analyze_desc_load_physical_map(desc_bshapes_map, unknown_descs)
        # Analyzer 3: tl.dot M/N/K via flow-sensitive per-operand TMA resolution
        (tma_m_map, tma_k_map, unprotected_lhs_descs, unprotected_rhs_descs,
         tma_dot_failed) = analyzer._analyze_tma_dot_dim_flow(desc_bshapes_map, unknown_descs)
        # Analyzer 4: tl.dot M/N/K via load_map
        ge_m_map, ge_k_map, ge_n_map = analyzer.analyze_general_dot_dim(load_map)  # BS_M: {A}, BS_K: {A, B}, BS_N: {B}
        # clear load_map without any adjustment while dot analyzing encounters a special case,
        # or the later adjustment of load_map may lead to the BS_X below the dot lower bound.
        # for example: tl.dot(tl.load(A + offset0), tl.load(A + offset1))
        if analyzer.dot_calls and not ge_k_map:
            load_map.clear()
        # Mirror the same safety guard for TMA: never shrink any block size that
        # belongs to a TMA descriptor whose tl.dot lower-bound analysis failed
        # or was ambiguous.
        if tma_dot_failed or (analyzer.dot_calls and not tma_k_map and not ge_k_map):
            tma_map.clear()
        elif unprotected_lhs_descs or unprotected_rhs_descs:
            all_unprotected = unprotected_lhs_descs | unprotected_rhs_descs
            if all_unprotected & unknown_descs:
                tma_map.clear()
            else:
                unprotected_bs = set[str]()
                clear_all = False
                for dn in unprotected_lhs_descs:
                    shapes = desc_bshapes_map.get(dn) or []
                    if not shapes:
                        clear_all = True
                        break
                    for shape in shapes:
                        for dim in shape:
                            if dim not in tma_m_map or dim not in tma_k_map:
                                unprotected_bs.add(dim)
                if not clear_all:
                    for dn in unprotected_rhs_descs:
                        shapes = desc_bshapes_map.get(dn) or []
                        if not shapes:
                            clear_all = True
                            break
                        for shape in shapes:
                            for dim in shape:
                                if dim not in tma_k_map:
                                    unprotected_bs.add(dim)
                if clear_all:
                    tma_map.clear()
                else:
                    for dn in list(tma_map.keys()):
                        if dn in all_unprotected or any(dim in unprotected_bs
                                                        for bs_tuple in tma_map[dn]
                                                        for dim in bs_tuple):
                            tma_map.pop(dn, None)
        # cache
        _analysis_cache[cache_key] = (load_map, tma_map, tma_m_map, tma_k_map, ge_m_map, ge_k_map, ge_n_map)

        if knobs.autotuning.print:
            jit_fn_name = getattr(jit_fn, '__name__', 'unknown')
            if load_map:
                print(f"\n=== [Analyzer] tl.load (by tl.arange): {jit_fn_name} ===")
                for bs_name, ts_name in load_map.items():
                    print(f"  load_map[bs_name, ts_name] = '{bs_name}' -> '{ts_name}'")
            if tma_map:
                print(f"\n=== [Analyzer] desc.load (by block_shape): {jit_fn_name} ===")
                for desc_name, bs_names_set in tma_map.items():
                    print(f"  tma_map[desc_name, set[bshapes]] = '{desc_name}' -> {bs_names_set}")
            if tma_m_map or tma_k_map:
                print(f"\n=== [Analyzer] tma tl.dot: {jit_fn_name} ===")
                print(f"  tma_m_map[bs_name, set[param_name]] = {tma_m_map}")
                print(f"  tma_k_map[bs_name, set[param_name]] = {tma_k_map}")
            if ge_m_map or ge_k_map or ge_n_map:
                print(f"\n=== [Analyzer] general tl.dot: {jit_fn_name} ===")
                print(f"  ge_m_map[bs_name, set[param_name]] = {ge_m_map}")
                print(f"  ge_k_map[bs_name, set[param_name]] = {ge_k_map}")
                print(f"  ge_n_map[bs_name, set[param_name]] = {ge_n_map}")
            print("==============================================================\n")

        return (load_map, tma_map, tma_m_map, tma_k_map, ge_m_map, ge_k_map, ge_n_map)

    except Exception as e:
        print(f"Warning: adjust_kernel_param failed: {e}")
        return (None, None, None, None, None, None, None)


def clear_analysis_cache():
    _analysis_cache.clear()


# ========
# Adjuster
# ========


def update_bs(nargs, current, config, bs_name, bs, title, reason):
    if knobs.autotuning.print:
        print(f'[AABS] {title}: adjust {bs_name} {current[bs_name]} => {bs} because {bs_name} {reason}')
    current[bs_name] = bs
    config.kwargs[bs_name] = bs


def adjust_block_size_tl_load(nargs, current, config, bs_name, ts_name, min_bs=1):
    if bs_name not in current or bs_name not in config.kwargs or ts_name not in nargs:
        return
    bs = current[bs_name]
    ts = nargs[ts_name]
    if not isinstance(bs, int) or isinstance(bs, bool) or not isinstance(ts, int) or isinstance(ts, bool):
        return
    if ts <= 0:
        return
    if bs > ts:  # block_size > tensor_size
        from triton import next_power_of_2
        updated_bs = next_power_of_2(ts)
        if updated_bs < min_bs:
            updated_bs = min_bs
        if updated_bs < bs:
            update_bs(nargs, current, config, bs_name, updated_bs, "tl.load", f"> {ts}")


def adjust_block_size_tma(nargs, current, config, desc_name, bs_names):
    from triton.tools.tensor_descriptor import TensorDescriptor
    from triton import next_power_of_2
    if desc_name not in nargs:
        return
    desc = nargs[desc_name]
    if not isinstance(desc, TensorDescriptor):
        return
    desc_shape = getattr(desc, "shape", None)
    if not isinstance(desc_shape, (list, tuple)):
        return
    if len(desc_shape) != len(bs_names):
        if knobs.autotuning.print:
            print(
                f"[AABS] Warning: len(desc.shape)={len(desc_shape)} != {len(bs_names)}=len(bs_names), bs_names={bs_names}"
            )
        return
    for shape_size, bs_name in zip(desc_shape, bs_names):
        if bs_name not in current or bs_name not in config.kwargs:
            continue
        bs = current[bs_name]
        if (not isinstance(shape_size, int) or isinstance(shape_size, bool) or not isinstance(bs, int)
                or isinstance(bs, bool)):
            continue
        if shape_size <= 0:
            continue
        if bs > shape_size:
            new_bs = next_power_of_2(shape_size)
            if new_bs < bs:
                update_bs(nargs, current, config, bs_name, new_bs, "TMA", f"> {shape_size}")


def adjust_block_size_dot_k_dim(nargs, current, config, tma_k_map, limit):
    for bs_name in tma_k_map.keys():
        if bs_name not in current or bs_name not in config.kwargs:
            continue
        bs = current[bs_name]
        if not isinstance(bs, int) or isinstance(bs, bool):
            continue
        if bs < limit:
            update_bs(nargs, current, config, bs_name, limit, "tma tl.dot", f"< {limit}=limit_k")


def adjust_block_size_dot_m_dim(nargs, current, config, tma_k_map, tma_m_map, limit_bytes):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    bs_k = None
    for bs_k_name in tma_k_map.keys():
        val = current.get(bs_k_name) if bs_k_name in current else nargs.get(bs_k_name)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            bs_k = val
            break
    if bs_k is None:
        return

    for bs_name, param_names in tma_m_map.items():
        if bs_name not in current or bs_name not in config.kwargs:
            continue
        bs = current[bs_name]
        if not isinstance(bs, int) or isinstance(bs, bool):
            continue
        elem_type_size = None
        for pname in param_names:
            if pname not in nargs:
                continue
            narg = nargs[pname]
            if isinstance(narg, TensorDescriptor):
                narg = narg.base
            if isinstance(narg, torch.Tensor):
                elem_type_size = narg.element_size()
                break
        if elem_type_size is None:
            continue
        # SWIZZLE_NONE: bs_k * elem_type_size = 16B, limit = 8
        # SWIZZLE_16B:  bs_k * elem_type_size = 16B, limit = 8
        # SWIZZLE_32B:  bs_k * elem_type_size = 32B, limit = 4
        # SWIZZLE_64B:  bs_k * elem_type_size = 64B, limit = 2
        # SWIZZLE_128B: bs_k * elem_type_size = 128B, limit = 1
        limit = max(int(limit_bytes / bs_k / elem_type_size), 1)
        if bs < limit:
            update_bs(nargs, current, config, bs_name, limit, "tma tl.dot", f"< {limit}=limit_m")


def adjust_block_size_dot_m_dim_only(nargs, current, config, tma_m_map, limit):
    for bs_name in tma_m_map.keys():
        if bs_name not in current or bs_name not in config.kwargs:
            continue
        bs = current[bs_name]
        if not isinstance(bs, int) or isinstance(bs, bool):
            continue
        if bs < limit:
            update_bs(nargs, current, config, bs_name, limit, "tma tl.dot", f"< {limit}=limit_m only")


def adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_mn_map, limit):
    for bs_name in ge_mn_map.keys():
        if bs_name not in current or bs_name not in config.kwargs:
            continue
        bs = current[bs_name]
        if not isinstance(bs, int) or isinstance(bs, bool):
            continue
        if bs < limit:
            update_bs(nargs, current, config, bs_name, limit, "general tl.dot", f"< {limit}=limit_m/n")


# AABS
def auto_adjust_block_sizes(nargs, fn, configs, current, config):
    pre_hook_fn = getattr(config, "pre_hook", None) or (configs[0].pre_hook if configs else None)
    load_map, tma_map, tma_m_map, tma_k_map, ge_m_map, ge_k_map, ge_n_map = analyze_kernel_dependencies(
        fn, pre_hook_fn=pre_hook_fn)

    if load_map:  # tl.load or tma_device.load
        if knobs.autotuning.print:
            print("[AABS] 1. adjust bs in tl.load or tma_device.load")
        min_bs = 1
        if FLAGTREE_BACKEND == "enflame":
            min_bs = 4
        for bs_name, ts_name in load_map.items():
            adjust_block_size_tl_load(nargs, current, config, bs_name, ts_name, min_bs)

    if tma_map:  # tma_host.load
        if knobs.autotuning.print:
            print("[AABS] 2. adjust bs in tma_host.load")
        for desc_name, bs_names_set in tma_map.items():
            for bs_names in bs_names_set:
                adjust_block_size_tma(nargs, current, config, desc_name, bs_names)

    if tma_k_map or tma_m_map:  # tl.dot with tma_device or tma_host
        if knobs.autotuning.print:
            print("[AABS] 3. adjust bs in tl.dot with tma_device or tma_host")
        adjust_block_size_dot_k_dim(nargs, current, config, tma_k_map, 16)
        adjust_block_size_dot_m_dim(nargs, current, config, tma_k_map, tma_m_map, 128)
        if FLAGTREE_BACKEND == "mthreads":
            adjust_block_size_dot_m_dim_only(nargs, current, config, tma_m_map, 64)  # mthreads

    if ge_k_map:  # tl.dot with general tl.load
        if FLAGTREE_BACKEND == "":
            if knobs.autotuning.print:
                print("[AABS] 4. adjust bs in tl.dot with general tl.load on nvidia")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_k_map, 16)
        elif FLAGTREE_BACKEND == "ppu":
            if knobs.autotuning.print:
                print(f"[AABS] 4. adjust bs in tl.dot with general tl.load on {FLAGTREE_BACKEND}")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_k_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_m_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_n_map, 16)
        elif FLAGTREE_BACKEND == "hcu":
            if knobs.autotuning.print:
                print(f"[AABS] 4. adjust bs in tl.dot with general tl.load on {FLAGTREE_BACKEND}")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_m_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_n_map, 16)
        elif FLAGTREE_BACKEND == "metax":
            if knobs.autotuning.print:
                print(f"[AABS] 4. adjust bs in tl.dot with general tl.load on {FLAGTREE_BACKEND}")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_m_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_n_map, 16)
        elif FLAGTREE_BACKEND == "sunrise":
            # sunrise min_dot_size = (M=8, N=8, K=16/4) (see sunrise compiler.py
            # min_dot_size). The tl.load shrink path above can lower a BLOCK that
            # also feeds tl.dot below the dot lower bound; bump M/N/K back up to
            # at least min_dot_size so AABS never produces a config that violates
            # the dot constraint checked in semantic.py.
            if knobs.autotuning.print:
                print(f"[AABS] 4. adjust bs in tl.dot with general tl.load on {FLAGTREE_BACKEND}")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_k_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_m_map, 8)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_n_map, 8)
        elif FLAGTREE_BACKEND == "iluvatar":
            if knobs.autotuning.print:
                print(f"[AABS] 4. adjust bs in tl.dot with general tl.load on {FLAGTREE_BACKEND}")
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_k_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_m_map, 16)
            adjust_block_size_general_dot_mn_dim(nargs, current, config, ge_n_map, 16)
        else:
            pass

    if knobs.autotuning.print:
        nargs_str = ''
        if nargs:
            import torch
            from triton.tools.tensor_descriptor import TensorDescriptor
            nargs_parts = list[str]()
            for k, v in nargs.items():
                if isinstance(v, (torch.Tensor, TensorDescriptor)):
                    nargs_parts.append(k)
                else:
                    nargs_parts.append(f'{k}={v}')
            nargs_str = ', '.join(nargs_parts)
        base_fn = fn
        while not inspect.isfunction(base_fn):
            base_fn = base_fn.fn
        print(f'[AABS] ==== Finish: {base_fn.__name__}({nargs_str})')
        print(f'[AABS] ====         adjusted_config={config}')
        print("==============================================================\n")
