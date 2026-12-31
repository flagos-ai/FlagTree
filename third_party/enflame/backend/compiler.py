#
# Copyright 2024 Enflame. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import logging
import re
import os
import subprocess
import tempfile
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.backends.enflame.backend import GCUBackend, _version_key, _triton_version, collect_ptr_int_args
from triton.backends.enflame import toolkit
from triton.backends.enflame.toolkit import (resolve_gcu500_tool, resolve_gcu500_libdevice, PY_TOOLS_PATH)

from dataclasses import dataclass
import functools
from typing import Any, Tuple
import hashlib
from triton.runtime.cache import get_cache_manager
from triton._C.libtriton import ir, passes, llvm
try:
    from triton._C.libtriton import tle
    from triton._common_ir import ENABLED as COMMON_IR_ENABLED
except ImportError:
    tle = None
    COMMON_IR_ENABLED = False
from triton.backends.enflame import passes as gcu_passes
from typing import Dict
from types import ModuleType
from triton.runtime.errors import OutOfResources

if toolkit.get_bool_env("TRITON_GCU_COMPILE_TIME"):
    import triton.knobs as knobs
    from triton.compiler.compiler import ASTSource

    def gcu_listener(*, src, metadata, metadata_group, times, cache_hit):
        if cache_hit:
            print(f"==== Triton Cache Hit for function:  {src.name} ===")
            return
        print(f"\n=== Triton Compile Times for function: {src.name} ===")
        opt_keys = ("num_warps", "num_ctas", "num_stages", "warp_size", "vector_length", "arch")
        opt_parts = [f"{k}={metadata[k]}" for k in opt_keys if k in metadata]
        if opt_parts:
            print(f"  options: {', '.join(opt_parts)}")
        print(f"  IR init (AST->TTIR): {times.ir_initialization / 1000:.1f} ms")
        for stage_name, us in times.lowering_stages:
            print(f"  {stage_name}: {us / 1000:.1f} ms")
        print(f"  Store results: {times.store_results / 1000:.1f} ms")
        print(f"  Total lowering: {times.total_lowering / 1000:.1f} ms")
        print(f"  Total: {times.total / 1000:.1f} ms")
        if isinstance(src, ASTSource):
            print(f"\n  signature for function: {src.name}:")
            for name, ty in sorted(src.signature.items()):
                print(f"  {name}: {ty!r}")
            arg_names = src.fn.arg_names
            if src.constants:
                print(f"\n  constant args for function: {src.name}:")
                for key, val in sorted(src.constants.items()):
                    if isinstance(key, tuple) and len(key) == 1 and isinstance(key[0], int):
                        i = key[0]
                        pname = arg_names[i] if i < len(arg_names) else f"arg[{i}]"
                    else:
                        pname = str(key)
                    print(f"    {pname}: {val!r}")

    knobs.compilation.listener = gcu_listener


def _patch_kernel_for_gcuir(kernel):
    # LLVM 21 models gpu.barrier as a workgroup barrier without a scope
    # attribute. Triton 3.8 emits that default explicitly using an attribute
    # introduced by newer MLIR, which the fixed GCU parser cannot register.
    kernel = re.sub(r'((?:"gpu\.barrier"\(\)|gpu\.barrier))\s*<\{\s*scope\s*=\s*#gpu\.barrier_scope<workgroup>\s*\}>',
                    r'\1', kernel)
    # add gpu module
    kernel = re.sub('module ([^\n]+)\n', 'module \\1\ngpu.module @triton {\n', kernel)
    pattern = r'#loc\d* = loc\(.*?\)\n'
    loc_lines = re.findall(pattern, kernel)
    kernel = re.sub(pattern, '', kernel)
    kernel = ''.join(loc_lines) + kernel.replace(pattern, '')
    kernel += '}\n'
    return kernel


def _pack_i1_dense_hex(kernel):
    """Convert Triton 3.8's byte-per-i1 hex payloads for the fixed GCU parser."""
    pattern = re.compile(r'dense<"0x([0-9A-Fa-f]+)">\s*:\s*vector<(\d+)xi1>')

    def pack(match):
        payload = bytes.fromhex(match.group(1))
        element_count = int(match.group(2))
        if len(payload) != element_count:
            return match.group(0)
        packed = bytearray((element_count + 7) // 8)
        for index, value in enumerate(payload):
            if value:
                packed[index // 8] |= 1 << (index % 8)
        return f'dense<"0x{packed.hex().upper()}"> : vector<{element_count}xi1>'

    return pattern.sub(pack, kernel)


def _patch_kernel_for_llir(kernel, arch):
    # GCU passes may materialize the newer default barrier scope after the
    # initial TTGIR compatibility patch. Strip it again before LLVM 21 parses
    # the GCUIR text for LLIR lowering.
    kernel = re.sub(r'((?:"gpu\.barrier"\(\)|gpu\.barrier))\s*<\{\s*scope\s*=\s*#gpu\.barrier_scope<workgroup>\s*\}>',
                    r'\1', kernel)
    if _triton_version() >= (3, 8):
        kernel = _pack_i1_dense_hex(kernel)
    # strip arith.trunci's overflowFlags attribute
    kernel = re.sub(r'((?:")?arith\.trunci(?:")?\([^)]*\))\s*<\{overflowFlags\s*=\s*#arith\.overflow<[^>]*>\}>', r'\1',
                    kernel)
    kernel = re.sub(r'((?:")?arith\.trunci(?:")?\([^)]*\)\s*<\{)overflowFlags\s*=\s*#arith\.overflow<[^>]*>,\s*', r'\1',
                    kernel)
    _overflow_map = {'0': 'none', '1': 'nsw', '2': 'nuw', '3': 'nsw, nuw'}

    def _fix_overflow(m):
        val = m.group(1)
        return f'overflowFlags = #llvm.overflow<{_overflow_map.get(val, "none")}>'

    kernel = re.sub(r'overflowFlags\s*=\s*(\d+)\s*:\s*i32', _fix_overflow, kernel)
    return kernel


def _default_enable_i64():
    """Whether the passes should handle 64-bit integers when the caller is silent.

    ENABLE_I64_CHECK=0 switches the i64 verifier off, which is the same thing as
    telling the passes to deal with i64 themselves; that is what enable_i64 means
    to make_gcuir and make_llir.
    """
    return not toolkit.get_bool_env("ENABLE_I64_CHECK", True)


_warned_enable_i64_dropped = False


def _warn_enable_i64_dropped():
    global _warned_enable_i64_dropped
    if _warned_enable_i64_dropped:
        return
    _warned_enable_i64_dropped = True
    print("warning: the GCU toolkit in " + toolkit.TOOLKIT_PATH +
          " does not support enable_i64, dropping it from --convert-gpu-to-gcu. "
          "Kernels that rely on 64-bit integer handling may be miscompiled; "
          "set TRITON_GCU_ENABLE_I64=1 to send the option anyway.")


def _enable_i64_pass_option(options):
    """The trailing ' enable_i64=true' for --convert-gpu-to-gcu, when it is usable.

    The option is only emitted when the toolkit's parser knows it. A toolkit that
    does not (tops1.9.10, for one) rejects the whole command, so every kernel
    fails to compile, whether or not it uses 64-bit integers.
    See toolkit.toolkit_supports_enable_i64.
    """
    if not options.enable_i64:
        return ''
    if options.arch == "gcu300":
        if not toolkit.toolkit_supports_enable_i64():
            _warn_enable_i64_dropped()
            return ''
    return ' enable_i64=true'


def _distributed_lite_mode():
    """True when the TLE distributed parameter injection is active."""
    try:
        from triton.runtime._distributed import DistributedRtContext
        return DistributedRtContext().is_lite_mode
    except Exception:
        return False


def _uses_flagcx_remote_ops(text):
    """Whether remote/barrier ops target a FlagCX team.

    ``tle.remote_pointers(space="cluster")`` and cluster barriers go through the
    DSM/cluster path, not FlagCX, so they must not pull the FlagCX bitcode in.
    """
    for op in ("tle.remote_pointers", "tle.distributed_barrier"):
        for line in text.splitlines():
            if op not in line:
                continue
            m = re.search(r'space\s*=\s*"([^"]*)"', line)
            if m is None or m.group(1) != "cluster":
                return True
    return False


def _uses_tle_distributed(mod):
    """Whether this TTIR needs FlagCX-backed TLE lowering for this build.

    True only when the kernel uses a FlagCX-backed TLE op *and* FlagCX is
    selected for the build (USE_FLAGCX and the artifacts are available); a
    kernel whose only remote/barrier ops are cluster-space does not need it.
    """
    text = str(mod)
    uses_flagcx = _uses_flagcx_remote_ops(text) or any(op in text for op in (
        "tle.get_device_id",
        "tle.get_num_pes",
        "tle.get_world_rank",
        "tle.signal",  # covers tle.signal_wait too
        "tle.flagcx signal",  # FlagCx layer: signal / signal_wait
        "tle.flagcx_barrier",
        "tle.remote_put",
        "tle.remote_get",
    ))
    if not uses_flagcx:
        return False
    try:
        from triton.backends.enflame.distributed import flagcx_rt_conf
        return bool(flagcx_rt_conf.is_available)
    except Exception:
        return False


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _flagcx_bitcode_hash():
    try:
        from triton.backends.enflame.distributed import flagcx_rt_conf
        if flagcx_rt_conf.is_available:
            path = str(flagcx_rt_conf.bitcode_path)
            if os.path.isfile(path):
                return file_hash(path)
    except Exception:
        pass
    return ""


def _gcu500_split_scalar_dot_enabled(options):
    return (options.arch == "gcu500" and _triton_version() == (3, 8) and options.num_warps == 4
            and options.num_ctas == 1 and not _distributed_lite_mode())


def make_ttir(mod, metadata, options):
    # flagtree tle raw: post-compile kernel init hooks (e.g. efshmem cumodule
    # init), stamped by the TOPS EDSL via tle.raw.kernel_init_hooks. Without
    # this, run_kernel_init_hooks() silently no-ops on TOPS.
    kernel_init_hooks = mod.get_operation().get_str_attr("tle.raw.kernel_init_hooks")
    metadata['kernel_init_hooks'] = kernel_init_hooks.split(",") if kernel_init_hooks else []
    # flagtree tle raw: efshmem device bitcode is a per-kernel decision, stamped
    # by the TOPS EDSL as `tle.raw.efshmem_device_bc`; make_llir attaches it.
    metadata['tle_raw_efshmem'] = bool(mod.get_operation().get_str_attr("tle.raw.efshmem_device_bc"))
    # flagtree tle distributed: kernels that use FlagCX-backed TLE ops need
    # libflagcx_device.bc for the flagcxDev* calls they lower to. The two
    # leading i64 parameters are added by add_params_for_distribution below.
    metadata['tle_flagcx'] = _uses_tle_distributed(mod)

    metadata['ptr_int_args'] = sorted(collect_ptr_int_args(str(mod)))
    # Validate num_warps constraints
    if options.arch in ("gcu400", "gcu410") and options.num_warps > 4:
        print(mod)
        assert False, "num_warps must not exceed 4"
    elif options.arch in ("gcu300", "gcu500") and options.num_warps > 8:
        print(mod)
        assert False, "num_warps must not exceed 8"
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()

    passes.common.add_inliner(pm)
    if COMMON_IR_ENABLED:
        tle.passes.commonir.add_to_ttgir(pm, False)
    # flagtree tle distributed: prepend the two device-pointer parameters to
    # every kernel, following the nvidia/iluvatar route. The GCU launcher
    # (GcuLauncher) adds the matching "*i64" slots; jit.run supplies the two
    # values in front of the bound arguments.
    if _distributed_lite_mode():
        from triton._C.libtriton import tle as _tle
        add_params = getattr(_tle.passes, "add_params_for_distribution", None)
        if add_params is None:
            raise RuntimeError("TLE distributed parameters require add_params_for_distribution "
                               "in this libtriton build")
        add_params(pm)
    # Triton 3.8 removed this pass; use it only when available.
    if options.arch == "gcu500":
        rewrite_pass = getattr(passes.ttir, "add_rewrite_tensor_pointer", None)
        if rewrite_pass is not None:
            rewrite_pass(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    _major, _minor = _triton_version()
    if (_major, _minor) == (3, 5):
        pm.run(mod)
    else:
        pm.run(mod, "ttir")
    if _gcu500_split_scalar_dot_enabled(options):
        text = str(mod)
        dot_count = len(re.findall(r"\btt\.dot\b", text))
        if dot_count and re.search(r"tensor<64x64x(?:f16|f8E4M3FN|f8E5M2)>", text):
            gcu500 = toolkit._load_gcu_opt_module("gcu500")
            pipeline = gcu500.Pipeline()
            pipeline.add_split_scalar_dot()
            rewritten = pipeline.run(text)
            if len(re.findall(r"\btt\.dot\b", rewritten)) > dot_count:
                context = mod.context
                with tempfile.NamedTemporaryFile(mode="w", suffix=".ttir") as source:
                    source.write(rewritten)
                    source.flush()
                    mod = ir.parse_mlir_module(source.name, context)
                mod.context = context
    return mod


def make_ttgir(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    # Fuse device and node copies before GPU lowering obscures pointer provenance.
    fuse_remote = getattr(getattr(tle, "passes", None), "add_fuse_remote_transfers", None)
    if fuse_remote is not None:
        fuse_remote(pm)
    # TritonToTritonGPU -- add GPU encoding (BlockedEncodingAttr).
    # GCU300/400 handle this later in make_gcuir; GCU500 does it here (like NV/AMD).
    if options.arch == "gcu500":
        passes.ttir.add_convert_to_ttgpuir(pm, f"gcu:{options.arch}", options.num_warps, options.warp_size,
                                           options.num_ctas)
        # bf16x3/bf16x6: split f32 dots into 3/6 bf16 dots so they hit the
        # existing bf16 MMA. TF32x3 is not enabled (PTX inline asm path).
        passes.ttgpuir.add_f32_dot_tc(pm, False)
    if options.arch in ("gcu400", "gcu410", "gcu500"):
        if options.arch == "gcu500":
            try:
                passes.ttgpuir.add_optimize_thread_locality(pm)
            except AttributeError:
                pass
    _major, _minor = _triton_version()
    if (_major, _minor) != (3, 5):
        passes.ttgpuir.add_fuse_nested_loops(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.common.add_canonicalizer(pm)
    if options.arch == "gcu500" and (_major, _minor) == (3, 8):
        import re

        # Retain the existing layout pipeline for batched dots,
        # where layout removal can expose stack spill issues.
        dot_lines = [line for line in str(mod).splitlines() if "tt.dot" in line]
        dot_ranks = [[shape.count("x") for shape in re.findall(r"tensor<((?:[0-9?]+x)+)", line)] for line in dot_lines]
        has_batched_dot = any(not ranks or max(ranks) > 2 for ranks in dot_ranks)

        # Preserve the original layout pipeline for dot configurations
        # with observed numerical failures or execution timeouts after
        # layout removal. Revisit these restrictions once the underlying
        # correctness and execution issues are resolved.
        compatibility_guard = False

        if options.num_ctas == 1:
            for line in dot_lines:
                if not re.search(r"\btt\.dot\s", line):
                    continue

                operands = re.findall(
                    r"tensor<(\d+)x(\d+)x([a-zA-Z0-9]+)>",
                    line,
                )

                if len(operands) < 2:
                    continue

                m, k, dtype_a = operands[0]
                k_b, n, dtype_b = operands[1]

                if k != k_b or dtype_a != dtype_b:
                    continue

                shape = (int(m), int(n), int(k))

                if (shape == (128, 256, 32) and options.num_warps == 8 and dtype_a in ("f16", "f32", "i8")):
                    compatibility_guard = True

                elif (shape == (64, 128, 128) and options.num_warps == 4 and dtype_a == "i8"):
                    compatibility_guard = True

        if not has_batched_dot and not compatibility_guard:
            passes.ttgpuir.add_remove_layout_conversions(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
    if (_major, _minor) == (3, 5):
        pm.run(mod)
    else:
        pm.run(mod, "ttgir")
    metadata["tle_remote_buffer_bindings"] = mod.get_operation().get_str_attr("tle.remote_buffer_bindings") or ""
    metadata["launch_cooperative_grid"] = getattr(options, "launch_cooperative_grid", False)
    metadata["cluster_dims"] = tuple(getattr(options, "cluster_dims", (1, 1, 1)))
    return mod


def make_gcuir(mod, metadata, options):
    patched_mod = _patch_kernel_for_gcuir(str(mod))
    metadata['name'] = re.search('tt.func public @(\\w+)\\(', patched_mod).group(1).strip()
    metadata['tle_raw'] = '"tle.dsl_region"' in patched_mod
    metadata['tle_raw_deferred'] = 'tle_raw.dsl_file_name' in patched_mod
    arch = options.arch if options.arch != "gcu410" else "gcu400"
    PipelineClass = toolkit.get_gcu_pipeline_class(arch)
    pm = PipelineClass()

    dump_enabled = False
    ws_inner_barrier_enabled = True
    if toolkit.get_bool_env("MLIR_ENABLE_DUMP"):
        gcu_passes.mlir.add_print_ir_after_all(pm)
        gcu_passes.mlir.add_disable_threading(pm)
        gcu_passes.mlir.add_print_ir_module_scope(pm)
        dump_enabled = True
    if toolkit.get_bool_env("MLIR_ENABLE_TIMING"):
        gcu_passes.mlir.add_timing(pm)
        gcu_passes.mlir.add_timing_display(pm, 'list')

    if options.arch == "gcu300":
        if not options.enable_i64:
            gcu_passes.gcu300.add_gcu64_type_verifier(pm)
        gcu_passes.gcu300.add_gcu_convert_triton_to_tritongpu(pm, options.num_warps, options.warp_size,
                                                              options.num_ctas, f'gcu:{options.arch}')
        if _triton_version() == (3, 8):
            gcu_passes.gcu300.add_triton_gcu_remove_layout_conversions(pm)
        else:
            gcu_passes.gcu300.add_tritongpu_remove_layout_conversions(pm)
        if metadata['tle_raw']:
            gcu_passes.gcu300.add_tle_remove_redundant_copy(pm)
        gcu_passes.gcu300.add_tle_to_triton_gcu(pm, getattr(options, 'cluster_dims', (1, 1, 1)))
        gcu_passes.gcu300.add_triton_gpu_to_triton_gcu(pm)
        gcu_passes.gcu300.add_convert_tensor_pointer(pm)
        gcu_passes.gcu300.add_triton_gcu_dot_layout_optimize(pm)
        if _triton_version() == (3, 8):
            gcu_passes.gcu300.add_triton_gcu_remove_layout_conversions(pm)
        else:
            gcu_passes.gcu300.add_tritongpu_remove_layout_conversions(pm)
        gcu_passes.gcu300.add_convert_triton_load_store_to_gcu_dma(pm, options.enable_stride0, options.enable_i64)
        gcu_passes.mlir.add_canonicalize(pm)
        gcu_passes.mlir.add_loop_invariant_code_motion(pm)
        gcu_passes.gcu300.add_gcu_combine_ops(pm)
        gcu_passes.gcu300.add_gcu_triton_fusion(pm, options.arch, options.enable_i64)
        gcu_passes.gcu300.add_triton_gcu_data_layout_optimize(pm)
        gcu_passes.mlir.add_canonicalize(pm)
        gcu_passes.gcu300.add_triton_gcu_pingpong(pm, options.num_stages)
        gcu_passes.gcu300.add_flatten_triton_func(pm)
        gcu_passes.gcu300.add_convert_triton_to_gcu(pm, options.vector_length, options.enable_i64)
        gcu_passes.mlir.add_cse(pm)
        gcu_passes.mlir.add_canonicalize(pm)

    elif options.arch == "gcu400" or options.arch == "gcu410":
        if toolkit.get_bool_env("ENABLE_I64_CHECK"):
            gcu_passes.gcu400.add_gcu64_type_verifier(pm)
        gcu_passes.gcu400.add_gcu_convert_triton_to_tritongpu(pm, options.num_warps, options.warp_size,
                                                              options.num_ctas, f'gcu:{options.arch}')
        if _triton_version() >= (3, 8):
            gcu_passes.gcu400.add_triton_gcu_remove_layout_conversions38(pm)
        else:
            gcu_passes.gcu400.add_triton_gcu_remove_layout_conversions(pm)
        if metadata['tle_raw']:
            gcu_passes.gcu400.add_tle_remove_redundant_copy(pm)
            if not metadata['tle_raw_deferred']:
                gcu_passes.gcu400.add_tle_dslregion_inline(pm)
        gcu_passes.gcu400.add_tle_to_triton_gcu(pm, getattr(options, 'cluster_dims', (1, 1, 1)))
        gcu_passes.gcu400.add_triton_gpu_to_triton_gcu(pm)
        gcu_passes.gcu400.add_tle_lower_pipe_to_gcuws(pm)
        gcu_passes.gcu400.add_triton_gcu_optimize_dot_operands(pm)
        gcu_passes.gcu400.add_tritongcu_accelerate_matmul(pm)
        gcu_passes.mlir.add_cse(pm)
        gcu_passes.gcu400.add_gcu_warp_specialization(pm, options.num_stages, dump_enabled, ws_inner_barrier_enabled)
        gcu_passes.gcu400.add_triton_gcu_allocate_warp_groups(pm)
        gcu_passes.gcu400.add_convert_tensor_pointer(pm)
        gcu_passes.gcu400.add_convert_triton_load_store_to_gcu_dma(pm, options.enable_stride0, options.redundant_sip)
        gcu_passes.mlir.add_canonicalize(pm)
        gcu_passes.gcu400.add_triton_wgdot_to_gcu(pm)
        if _triton_version() >= (3, 8):
            gcu_passes.gcu400.add_triton_gcu_remove_layout_conversions38(pm)
        else:
            gcu_passes.gcu400.add_triton_gcu_remove_layout_conversions(pm)
        gcu_passes.gcu400.add_triton_gcu_data_layout_optimize(pm)
        gcu_passes.mlir.add_loop_invariant_code_motion(pm)
        gcu_passes.gcu400.add_annotate_dot_acc_reuse(pm)
        gcu_passes.mlir.add_cse(pm)
        gcu_passes.mlir.add_canonicalize(pm)
        gcu_passes.gcu400.add_gcu_combine_ops(pm)
        gcu_passes.gcu400.add_gcu_triton_fusion(pm, options.arch)
        gcu_passes.gcu400.add_annotate_dot_fusion(pm)
        # gcu_passes.gcu400.add_annotate_dot_alloca_reuse(pm)
        gcu_passes.mlir.add_cse(pm)
        gcu_passes.mlir.add_canonicalize(pm)
        gcu_passes.gcu400.add_flatten_triton_func(pm)
        gcu_passes.gcu400.add_gcu_normalize_local_store(pm)
        gcu_passes.gcu400.add_gcu_tle_assign_memory_space(pm)
        gcu_passes.gcu400.add_triton_gcu_local_mem_optimize(pm)
        gcu_passes.gcu400.add_gcu_tle_lower_async_load(pm)
        gcu_passes.gcu400.add_triton_gcu_insert_producer_fences(pm)
        gcu_passes.gcu400.add_convert_triton_to_gcu(pm, options.single_kernel_slot)
        gcu_passes.gcu400.add_annotate_gcu_matmul_sched(pm)
        gcu_passes.mlir.add_cse(pm)
        gcu_passes.mlir.add_canonicalize(pm)
        if metadata['tle_raw']:
            if metadata['tle_raw_deferred']:
                gcu_passes.gcu400.add_tle_dslregion_inline(pm)
    gcu_passes.mlir.add_print_op_generic(pm)

    return pm.run(patched_mod)


def make_llir(mod, metadata, options):
    mod = _patch_kernel_for_llir(str(mod), options.arch)
    # flagtree tle raw: attach the efshmem device bitcode only to kernels that
    # stamped `tle.raw.efshmem_device_bc` (see TOPSJITFunction.mark_kernel_init_hook).
    extern_libs = list(options.extern_libs or [])
    if metadata.get('tle_raw_efshmem'):
        from triton.experimental.tle.raw.tops.efshmem.utils import get_efshmem_extern_libs
        efshmem_libs = get_efshmem_extern_libs()
        if not efshmem_libs:
            raise RuntimeError("efshmem kernel requires libefshmem_device.bc: set EFSHMEM_HOME "
                               "(or EFSHMEM_LIBDEVICE_PATH) to the efshmem install")
        extern_libs += list(efshmem_libs.items())
    if metadata.get('tle_flagcx'):
        from triton.backends.enflame.distributed import Distributed
        flagcx_libs = Distributed().get_extern_libs()
        if not flagcx_libs:
            raise RuntimeError("FlagCX kernel requires libflagcx_device.bc: install FlagCX or set "
                               "FLAGCX_BITCODE_PATH / FLAGCX_MODULE_PATH")
        extern_libs += list(flagcx_libs.items())
    passes = []
    if toolkit.get_bool_env("MLIR_ENABLE_DUMP"):
        passes.append('-mlir-print-ir-after-all')
    if (not toolkit.get_bool_env("TRITON_DISABLE_LINE_INFO", True) and toolkit.toolkit_supports_debug_info_scope()):
        passes.append('--ensure-debug-info-scope-on-llvm-func')
    if toolkit.get_bool_env("MLIR_ENABLE_TIMING"):
        passes.append('--mlir-timing')
        passes.append('--mlir-timing-display=list')
    passes += [
        '-insert-local-fence=arch=' + options.arch, '--convert-vector-to-scf=target-rank=1', '-lower-affine',
        '-convert-vector-to-gcu=vector-bit-width=' + str(options.vector_length * 8), '-canonicalize',
        '-convert-private-tag-to-gcu', '-convert-memref-to-gcu', '-kernel-memory-alloc=arch=' + options.arch +
        ' num-warps=' + str(options.num_warps), '-convert-warp-specialize-to-scf', '-loop-invariant-code-motion',
        '-scf-loop-unroll', '-convert-scf-to-cf', '-canonicalize', '--symbol-dce', '-gcu-remove-transform-ir',
        '-convert-vector-to-gcu=vector-bit-width=' + str(options.vector_length * 8), '-canonicalize',
        '--expand-strided-metadata', '-lower-affine', '-canonicalize', '-cse', '--convert-gpu-to-gcu=chipset=' +
        options.arch + ' vector-bit-width=' + str(options.vector_length * 8) + _enable_i64_pass_option(options),
        '--gcu-attach-target=arch=' + options.arch + ''.join([f' l={path}' for name, path in extern_libs if path]),
        '-convert-index-to-llvm', '-gpu-to-llvm', '-convert-llvm-to-gcu', '-alloca-to-entry=arch=' + options.arch,
        '-canonicalize'
    ]

    # Get some metadata
    # warp-specialization mutates num_warps
    m = re.search(r'"ttg\.total-num-warps"\s*=\s*(\d+)\s*:\s*i32', mod)
    if m:
        metadata["num_warps"] = int(m.group(1))

    ## Do nothing, until we figure out how to link .bc into triton_gcu.
    #if options.extern_libs:
    #    paths = [path for (name, path) in options.extern_libs]
    #    llvm.link_extern_libs(llvm_mod, paths)

    return toolkit.gcu_compiler_opt(mod, *passes)


def make_fatbin(mod, metadata, options):
    """Unified fatbin generation for all GCU architectures.

    For gcu500: uses EFGCU toolchain (llc + lld + bundler)
    For gcu300/400/410: uses gcu-compiler-compile
    """
    if options.arch == "gcu300":
        metadata['shared'] = int(re.search('gcu.shared_memory_size = (\\d+)', str(mod)).group(1).strip())
        local_mem_size = int(re.search('gcu.local_memory_size = (\\d+)', str(mod)).group(1).strip())
        if metadata['shared'] > options.max_shared:
            raise OutOfResources(metadata['shared'], options.max_shared, "shared memory")
        if local_mem_size > options.max_local:
            raise OutOfResources(local_mem_size, options.max_local, "local memory")
    elif options.arch == "gcu400" or options.arch == "gcu410":
        metadata['shared'] = int(re.search('gcu.shared_memory_size = (\\d+)', str(mod)).group(1).strip())
        dsm_mem_size = int(re.search('gcu.dsm_memory_size = (\\d+)', str(mod)).group(1).strip())
        if dsm_mem_size > options.max_dsm:
            raise OutOfResources(dsm_mem_size, options.max_dsm, "dsm memory")
        block_dsm_mem_size = int(match.group(1).strip()) if (match := re.search('gcu.block_dsm_memory_size = (\\d+)',
                                                                                str(mod))) else 0
        if block_dsm_mem_size > 7 * 1024 * 1024:
            raise OutOfResources(block_dsm_mem_size, 7 * 1024 * 1024, "block dsm memory")
    elif options.arch == "gcu500":
        if 'shared' not in metadata:
            metadata['shared'] = 0
        dsm_mem_size_match = re.search('gcu.dsm_memory_size = (\\d+)', str(mod))
        if dsm_mem_size_match:
            dsm_mem_size = int(dsm_mem_size_match.group(1).strip())
            if dsm_mem_size > options.max_dsm:
                raise OutOfResources(dsm_mem_size, options.max_dsm, "dsm memory")

    if options.arch == "gcu500":
        return _make_fatbin_gcu500(str(mod), metadata, options)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            bin = os.path.join(tmpdir, "kernel.fatbin")
            compile_args = [
                "--device-only", "--is-triton-backend", f"--arch={options.arch}", f"--toolkit-path={toolkit.datadir}",
                f"--output={bin}"
            ]
            toolkit.compile(mod, *compile_args)
            with open(bin, "rb") as f:
                return f.read()


# The per-kernel attributes this backend encodes in the entry ``define`` (see
# _apply_kernel_entry_attrs_gcu500).


def _apply_kernel_entry_attrs_gcu500(src_str, kernel_name, options):
    """Attach the per-kernel launch attributes to the entry ``define``.

    Two groups, both read by the EFGCU backend *from the define* (there is no
    llc command-line option for either), and both spelled exactly the way the
    TOPS GCU500 C++ frontend spells them:

    * ``maxnreg``      -> ``"efgcu-max-registers"="N"``
      The CUDA PTX ``.maxnreg`` equivalent: ``__maxnreg__(N)`` in
      ``<tops.h>`` (``trt/__tops_defines.h``) compiles to precisely this
      attribute, and ``EFGCUMachineFunction`` clamps the register allocator
      with it.  As on CUDA it applies to the entry kernel only, never to
      ``noinline`` callees.

    * ``num_ctas``/``cluster_dims`` -> ``"cluster_dimx/y/z"="N"``
      ``__cluster_dims__(x, y, z)`` compiles to these three attributes, which
      is what makes llc emit ``cluster_dimx/y/z`` into
      ``.efgcu_kernel_code_t``.  The launch side alone is not enough: a CGA
      launched with clusterDim=(2,1,1) against a descriptor that says
      ``cluster_dimx 1`` is an inconsistent kernel, so the descriptor has to
      match what backend._launch() requests.

    Kept as a text edit because the IR reaches llc as text, and it is applied
    twice: once in the llir stage (so that CompiledKernel.asm["llir"] shows
    what will be compiled) and once after ``gcu500.patch_llir()``, which
    re-prints the module and may move function attributes into an attribute
    group.  The second call is a no-op when the attributes are already present
    -- they must never be stripped and re-added, because removing the only
    member of an attribute group leaves ``attributes #N = { }`` behind and llc
    rejects that ("attribute group has no attributes").
    """
    attrs = []
    maxnreg = getattr(options, "maxnreg", 0) or 0
    if maxnreg:
        attrs.append(f'"efgcu-max-registers"="{maxnreg}"')
    cluster_dims = tuple(getattr(options, "cluster_dims", (1, 1, 1)) or (1, 1, 1))
    if cluster_dims != (1, 1, 1):
        attrs.extend(f'"cluster_dim{axis}"="{size}"' for axis, size in zip("xyz", cluster_dims))
    if not attrs:
        return src_str

    # Already encoded (either inline on the define or in the attribute group
    # patch_llir() may have moved it to): leave the module byte-identical.
    if all(attr in src_str for attr in attrs):
        return src_str

    pattern = re.compile(r'^(define\b[^\n]*?@' + re.escape(kernel_name) + r'\s*\([^\n]*\))([^\n{]*\{)$', re.MULTILINE)
    match = pattern.search(src_str)
    if match is None:
        raise RuntimeError(f"gcu500: cannot attach {', '.join(attrs)} to kernel "
                           f"'{kernel_name}' (no matching define found)")
    head, tail = match.group(1), match.group(2)
    patched = f'{head} {" ".join(attrs)}{tail}'
    return src_str[:match.start()] + patched + src_str[match.end():]


def _prepare_llir_for_llc_gcu500(src_str, metadata, options):
    """Patch LLIR and re-attach kernel entry attrs for EFGCU llc."""
    kernel_name = metadata.get("name", "kernel") if isinstance(metadata, dict) else "kernel"
    gcu500 = toolkit._load_gcu_opt_module('gcu500')
    patched = gcu500.patch_llir(src_str, kernel_name)
    patched = _apply_kernel_entry_attrs_gcu500(patched, kernel_name, options)
    enable_fp_fusion = bool(getattr(options, "enable_fp_fusion", True))
    return patched, enable_fp_fusion, kernel_name


def _make_asm_gcu500(src_str, metadata, options):
    """GCU500 ``s`` stage: LLIR -> EPX asm for h.asm['s'] (next stage src)."""
    patched, enable_fp_fusion, kernel_name = _prepare_llir_for_llc_gcu500(src_str, metadata, options)
    cache = get_cache_manager(metadata.get("hash"))
    cache.put(patched, f"{kernel_name}.ll")
    epx_asm = toolkit.compile_llir_to_asm_gcu500(patched, kernel_name, enable_fp_fusion=enable_fp_fusion)
    cache.put(epx_asm, f"{kernel_name}.epx")
    return epx_asm


def _make_fatbin_gcu500(src_str, metadata, options):
    """EPX asm (from ``s`` / override) or LLIR -> fatbin."""
    kernel_name = metadata.get("name", "kernel") if isinstance(metadata, dict) else "kernel"
    cache = get_cache_manager(metadata.get("hash"))
    if _triton_version() >= (3, 8):
        # Use stage input directly (honors TRITON_KERNEL_OVERRIDE on fatbin).
        result = toolkit.compile_llir_to_fatbin_gcu500("", kernel_name, epx_asm=src_str)
    else:
        patched, enable_fp_fusion, kernel_name = _prepare_llir_for_llc_gcu500(src_str, metadata, options)
        cache.put(patched, f"{kernel_name}.ll")
        result = toolkit.compile_llir_to_fatbin_gcu500(patched, kernel_name, enable_fp_fusion=enable_fp_fusion)
        if result["asm"]:
            cache.put(result["asm"], f"{kernel_name}.epx")
    return result["fatbin"]


def _make_llir_gcu500(mod, metadata, options):
    """GCU500 LLIR stage: lower TTGIR directly to EFGCU LLVM IR.

    Uses the _triton_gcu500 nanobind extension (in-process pipeline).
    The pass pipeline mirrors the former triton-gcu500-opt pass list.
    """
    gcu500 = toolkit._load_gcu_opt_module('gcu500')

    ttgir_str = str(mod)
    m = re.search(r'tt\.func public @(\w+)\s*\(', ttgir_str)
    if m and 'name' not in metadata:
        metadata['name'] = m.group(1).strip()

    pipeline = gcu500.Pipeline()
    # gcu500-accelerate-matmul is NOT part of the pipeline: it marks a dot for
    # the 2D GEMM family.  The Draco toolchain previously aborted every such
    # kernel with
    #     LLVM ERROR: Cannot select: intrinsic %llvm.efvm.gemm.lva.async.f16
    # so tl.dot takes the scalar SIMT FMA lowering, which is numerically
    # equivalent and always compiles.  The EFVM dialect now emits the ISA 5.10
    # interface the current topscc selects
    # (llvm.efvm.gemm.{lva,rva,mem,bva}.v<i32-words>, see
    # lib/Dialect/EFVM/IR/EFVMDialect.cpp); the pass and its MLIR tests stay in
    # the tree.
    #
    # add_allocate_shared_memory maps to the upstream Triton AllocateSharedMemory
    # pass (createAllocateSharedMemory); the former Enflame copy
    # (AllocateGCUSharedMemory) was identical and is removed.
    pipeline.add_allocate_shared_memory()
    pipeline.add_convert_scf_to_cf()
    pipeline.add_convert_index_to_llvm()
    pipeline.add_convert_triton_gpu_to_efgcu()
    pipeline.add_canonicalizer()
    pipeline.add_cse()
    pipeline.add_convert_cf_to_llvm()
    pipeline.add_convert_arith_to_llvm()
    pipeline.add_canonicalizer()
    pipeline.add_cse()
    # Keeps the f32 clamp to [0, 1] printable: `llc` folds the
    # `llvm.efvm.fmax.f(x, 0.0)` + `llvm.efvm.fmin.f(that, 1.0)` pair -- what
    # every tl.clamp / tl.minimum(tl.maximum(x, 0), 1) lowers to -- into one
    # `cvt.sat.f32.f32`, which caps 4.3's `epxas` refuses to assemble
    # ("'cvt.f32_f32' carries a flush or saturation modifier").  The pass makes
    # the outer leg the NaN-propagating `min`, which llc does not fold, so the
    # kernel keeps the max.f32 + min.NaN.f32 pair.  It runs after the
    # canonicalizer because that is what folds the insertvalue/extractvalue
    # packing around the operands into the plain form the pass matches.
    pipeline.add_expand_saturating_clamp()
    pipeline.add_symbol_dce()

    result_mlir = pipeline.run(ttgir_str)
    kernel_name = metadata.get("name", "kernel")
    cache = get_cache_manager(metadata.get("hash"))
    cache.put(result_mlir, f"{kernel_name}.efvm.mlir")

    shared_match = re.search(r'ttg\.shared\s*=\s*(\d+)', result_mlir)
    if shared_match:
        metadata['shared'] = int(shared_match.group(1))

    gcu_shared_match = re.search(r'gcu\.shared_memory_size\s*=\s*(\d+)', result_mlir)
    if gcu_shared_match:
        gcu_shared = int(gcu_shared_match.group(1))
        metadata['shared'] = max(metadata.get('shared', 0), gcu_shared)

    # Triton >= 3.8: fusion tagging inside translate (in-memory Module) before
    # print, so user-kernel contract FMF is set prior to libdevice link.
    # Triton 3.7 keeps IR FMF unchanged (no enable_fp_fusion arg).
    if _triton_version() >= (3, 8):
        llir = pipeline.translate_to_llvmir(result_mlir,
                                            enable_fp_fusion=bool(getattr(options, "enable_fp_fusion", True)))
    else:
        llir = pipeline.translate_to_llvmir(result_mlir)

    # Printer emits f0x<hex> immediates; normalize before llvm-link / llc parse.
    llir = toolkit.normalize_float_literals(llir)

    if options.extern_libs:
        libdevice_path = None
        for name, path in options.extern_libs:
            if name == 'libdevice' and os.path.isfile(path):
                libdevice_path = path
                break
        if libdevice_path and ('@__ef_' in llir or '@__efvm_reflect' in llir):
            llvm_link = resolve_gcu500_tool('llvm-link')
            # Do not link python/triton/lib/efvm_reflect.ll (always returns 1).
            # Fold __efvm_reflect after link using enable_reflect_ftz instead
            # (NVIDIA nvvm-reflect-ftz parity).
            link_inputs = [libdevice_path]
            with tempfile.NamedTemporaryFile(suffix='.ll', mode='w', delete=False) as f:
                f.write(llir)
                linked_input_ll = f.name
            try:
                linked_ll = linked_input_ll + '.linked.ll'
                cp = subprocess.run([llvm_link, linked_input_ll] + link_inputs +
                                    ['-S', '--only-needed', '-o', linked_ll], capture_output=True, text=True,
                                    timeout=30)
                # A silent failure here leaves the __ef_* helpers undefined.
                # lld then drops the resulting R_EFGCU_ADDR_LO32_ICALL (see
                # the --noinhibit-exec retry) and the kernel branches to
                # address 0, i.e. the test hangs with no diagnostic at all.
                # Fail loudly instead of compiling such a kernel.
                if cp.returncode != 0 or not os.path.isfile(linked_ll):
                    raise RuntimeError("gcu500: linking the libdevice failed for kernel '%s' "
                                       "(%s): %s" % (kernel_name, llvm_link, (cp.stderr or "").strip()[:800]))
                with open(linked_ll, 'r') as f:
                    llir = f.read()
                # Fold reflect *before* O3 so FTZ vs non-FTZ libdevice arms DCE.
                if "@__efvm_reflect" in llir:
                    llir = _resolve_efvm_reflect_llir(llir, bool(getattr(options, "enable_reflect_ftz", True)))
                # Mirror the NVIDIA backend's llvm.optimize_module(mod,
                # OPTIMIZE_O3): internalize every function except the kernel
                # and run the default O3 pipeline, with IR loop/SLP
                # vectorization disabled as before.  llc never runs IR-level
                # passes for EFGCU, so this step is what folds the linked
                # libdevice helpers (e.g. __ef_exp2f) into the kernel before
                # lld resolves relocations.  Fall back to the linked
                # (un-optimized) IR if the in-process pass fails, matching
                # the former subprocess opt fallback.
                try:
                    llir = gcu500.optimize_llvmir(llir, kernel_name)
                except Exception as e:
                    logging.warning(
                        "gcu500: in-process O3 optimization failed for kernel "
                        "'%s', falling back to linked IR: %s", kernel_name, e)
                # llc does not run the always-inliner for EFGCU either, so
                # force-inline whatever the O3 pipeline deliberately kept:
                # mark every non-noinline definition (and its call sites)
                # alwaysinline, then run the AlwaysInlinerPass.  Mirrors the
                # NVIDIA backend's translate_to_asm() force-inline step and
                # the former `opt -passes=always-inline,default<O3>` run.
                # Both steps stay scoped to the post-link module: the linked
                # libdevice helpers are the only definitions that reach llc
                # here, and this must run before patch_llir() injects the
                # epx_kernel calling convention, which the in-process
                # parser does not accept.  On failure keep the O3-optimized
                # IR rather than failing the compile.
                try:
                    llir = gcu500.inline_llvmir(llir)
                except Exception as e:
                    logging.warning(
                        "gcu500: in-process always-inline failed for kernel "
                        "'%s', continuing with the O3-optimized IR: %s", kernel_name, e)
            finally:
                for p in [linked_input_ll, linked_ll]:
                    if os.path.isfile(p):
                        os.remove(p)

    # Honor enable_reflect_ftz (NVIDIA parity): fold __efvm_reflect("__EF_FTZ")
    # before a final simplify so libdevice FTZ/non-FTZ arms DCE correctly.
    # Without this, patch_llir() forces every reflect to 1 and llc keeps both
    # msf.exp2.ftz and msf.exp2 arms behind a constant branch.
    if "@__efvm_reflect" in llir:
        llir = _resolve_efvm_reflect_llir(llir, bool(getattr(options, "enable_reflect_ftz", True)))
        try:
            gcu500_opt = toolkit._load_gcu_opt_module('gcu500')
            llir = gcu500_opt.optimize_llvmir(llir, kernel_name)
        except Exception as e:
            logging.warning("gcu500: post-reflect O3 failed for kernel '%s': %s", kernel_name, e)

    # Keep the IR exposed through CompiledKernel.asm["llir"] in agreement with
    # what llc consumes: _make_fatbin_gcu500 re-applies the same attributes
    # after patch_llir(), which is the copy llc actually reads.
    llir = _apply_kernel_entry_attrs_gcu500(llir, kernel_name, options)
    return llir


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def min_dot_size(target: GPUTarget):
    return lambda lhsType, rhsType: (1, 1, 1)


def _resolve_efvm_reflect_llir(llir: str, enable_reflect_ftz: bool) -> str:
    """Fold ``@__efvm_reflect`` calls the way EFVMTarget does.

    ``__EF_FTZ`` / ``__CUDA_FTZ`` become ``1`` iff ``enable_reflect_ftz``,
    matching NVIDIA ``enable_reflect_ftz`` / ``nvvm-reflect-ftz``.  Other
    reflect keys keep returning ``1`` (historical Triton-GCU stub behavior).

    Must run after libdevice link and before the final simplify/O3 so FTZ vs
    non-FTZ libdevice paths (e.g. ``ex2.approx.ftz.f`` vs ``ex2.approx.f``)
    can be DCE'd.  Also makes later ``patch_llir``'s always-1 reflect patch a
    no-op when no calls remain.
    """
    if "@__efvm_reflect" not in llir:
        return llir

    # Map private string globals that hold the reflect key.
    str_globals = {}
    for m in re.finditer(
            r'@([\w.]+)\s*=\s*(?:private\s+)?(?:unnamed_addr\s+)?'
            r'(?:addrspace\(\d+\)\s+)?constant\s+\[[^\]]*x\s+i8\]\s+'
            r'c"([^"]*)"', llir):
        # c"..." uses LLVM escaped bytes; keys we care about are plain ASCII.
        raw = m.group(2).encode("utf-8").decode("unicode_escape")
        key = raw.rstrip("\x00")
        str_globals[m.group(1)] = key

    ftz_val = 1 if enable_reflect_ftz else 0
    call_re = re.compile(r'^(\s*)(%[\w.]+)\s*=\s*(?:(?:tail|musttail|notail)\s+)?'
                         r'call\s+i32\s+@__efvm_reflect\b(.*)$')

    out_lines = []
    for line in llir.splitlines(keepends=True):
        call_match = call_re.match(line.rstrip("\n"))
        if not call_match:
            # Drop leftover declare/define of the reflect intrinsic.
            if "@__efvm_reflect" in line and (line.lstrip().startswith("declare")
                                              or line.lstrip().startswith("define")):
                continue
            out_lines.append(line)
            continue

        indent, res, rest = call_match.group(1), call_match.group(2), call_match.group(3)
        key = None
        gm = re.search(r'@([\w.]+)', rest)
        if gm:
            key = str_globals.get(gm.group(1))
        if key in ("__EF_FTZ", "__CUDA_FTZ"):
            val = ftz_val
        else:
            # Unknown / non-FTZ reflect: keep prior Triton stub (= feature on).
            val = 1
        out_lines.append(f"{indent}{res} = add i32 0, {val}\n")

    return "".join(out_lines)


@dataclass()
class GCUOptions:
    num_warps: int = 4
    warp_size: int = 1
    num_ctas: int = 1
    num_stages: int = 3
    vector_length: int = 512
    debug: bool = False
    cluster_dims: tuple = (1, 1, 1)
    allow_fp8e4nv: bool = False
    allow_fp8e4b15: bool = False
    supported_fp8_dtypes: Tuple[str] = ()
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    backend_name: str = 'gcu'
    max_num_imprecise_acc_default: int = 0
    enable_fp_fusion: bool = True
    # Mirror NVIDIA CUDAOptions.enable_reflect_ftz: drives __efvm_reflect("__EF_FTZ")
    # for libdevice FTZ paths (exp2 -> ex2.approx.ftz.f vs ex2.approx.f).
    enable_reflect_ftz: bool = True
    enable_stride0: bool = False
    redundant_sip: bool = False
    single_kernel_slot: bool = False
    enable_i64: bool = False
    launch_cooperative_grid: bool = False
    extern_libs: dict = None
    sanitize_overflow: bool = False
    num_buffers_warp_spec: int = 0
    num_consumer_groups: int = 0
    reg_dec_producer: int = 0
    reg_inc_consumer: int = 0
    arch: str = None
    maxnreg: int = 0
    max_shared: int = 0
    max_local: int = 0
    max_dsm: int = 0
    instrumentation_mode: str = ""
    launch_pdl: bool = False

    def __post_init__(self):
        architecture = GCUBackend().get_architecture_descriptor()
        # Do not clobber an arch passed via warmup(..., arch=...) or override_arch.
        if not self.arch:
            self.arch = "gcu" + str(architecture['version'])
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"
        # num_ctas > 1 means a CGA / thread-block cluster launch.  CUDA derives
        # the cluster from num_ctas at launch time and the AMD driver sets
        # cluster_dims = (num_ctas, 1, 1); do the same here when the caller did
        # not ask for explicit cluster_dims, so that num_ctas is not silently
        # dropped by the launch path (backend._launch passes cluster_dims and
        # _apply_kernel_entry_attrs_gcu500 turns them into the kernel
        # descriptor's cluster_dimx/y/z).
        if self.arch == "gcu500" and self.num_ctas > 1 \
                and tuple(getattr(self, "cluster_dims", (1, 1, 1))) == (1, 1, 1):
            self.cluster_dims = (self.num_ctas, 1, 1)
        if self.arch == "gcu400" or self.arch == "gcu410":
            self.vector_length = 2048
            self.allow_fp8e4nv = True
            self.allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee")
            self.max_num_imprecise_acc_default = 2**30
            self.supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5")
            self.deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
            self.max_dsm = 896 * 1024
            # Handle exceptions for the num_warps parameter
            if self.num_warps > 4:
                self.num_warps = 4
                if toolkit.get_bool_env("TRITON_GCU_DEBUG"):
                    print(f"warning: num_warps {self.num_warps}, "
                          f"exceeds triton-gcu limit (4). "
                          f"Triton-gcu automatically resets num_warps to 4!")
        elif self.arch == "gcu500":
            self.vector_length = 2048
            self.allow_fp8e4nv = True
            self.allow_fp8e4b15 = True
            self.allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", "bf16x3", "bf16x6")
            self.max_num_imprecise_acc_default = 2**30
            self.supported_fp8_dtypes: Tuple[str] = ("fp8e4b15", "fp8e4b8", "fp8e4nv", "fp8e5", "fp8e5b16")
            self.deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
            self.max_dsm = 312 * 1024  # Increased DSM for SIMT
            # GCU500 (5.0): 1 warp = 128 threads (equivalent to 128 CUDA threads per warp)
            self.warp_size = 128  # SIMT warp size (5.0: 128 threads per warp)
            self.simt_lane_size = 128  # SIMT lane size (same as warp size for GCU500)
            self.enable_i64 = True  # GCU500 SIMT ISA supports s64/u64
            # Handle exceptions for the num_warps parameter (SIMT mode supports more warps)
            if self.num_warps > 8:
                self.num_warps = 8
                if toolkit.get_bool_env("TRITON_GCU_DEBUG"):
                    print(f"warning: num_warps {self.num_warps}, "
                          f"exceeds triton-gcu500 limit (8). "
                          f"Triton-gcu500 automatically resets num_warps to 8!")
        elif self.arch == "gcu300":
            self.max_local = (1024 * (1024 + 512) - 512)
            self.max_shared = 1024 * 1024 * 8 * self.num_warps
            # Handle exceptions for the num_warps parameter
            if self.num_warps > 8:
                self.num_warps = 8
                if toolkit.get_bool_env("TRITON_GCU_DEBUG"):
                    print(f"warning: num_warps {self.num_warps}, "
                          f"exceeds triton-gcu limit (8). "
                          f"Triton-gcu automatically resets num_warps to 8!")

        ## register the libdevice
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if self.arch == "gcu500" and not extern_libs.get('libdevice', None):
            # TRITON_LIBDEVICE_PATH overrides the bitcode, otherwise take the one
            # shipped with the same LLVM 22 tree as llc/lld below.  Register the
            # override too: setting the variable without registering it used to
            # leave __ef_* unlinked and lld then failed.
            libdevice_path = os.getenv("TRITON_LIBDEVICE_PATH", "")
            if not libdevice_path or not os.path.isfile(libdevice_path):
                libdevice_path = resolve_gcu500_libdevice()
            extern_libs['libdevice'] = libdevice_path

        if not extern_libs.get('libnvshmem_device', None):
            nvshmem_libdevice_path = os.getenv("NVSHMEM_LIBDEVICE_PATH", None)
            if nvshmem_libdevice_path and os.path.isfile(nvshmem_libdevice_path):
                extern_libs['libnvshmem_device'] = nvshmem_libdevice_path
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))

        pass

    def hash(self):
        # The prebuilt extern bitcodes were previously left out of the key, so
        # swapping libdevice/efshmem/flagcx bitcode could reuse stale kernels.
        extern_libs = getattr(self, 'extern_libs', ()) or ()
        lib_key = tuple((name, file_hash(path) if path and os.path.isfile(path) else "") for name, path in extern_libs)
        version_key = _version_key()
        key = (version_key + '_' + '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()]) +
               '_extern_libs-' + repr(lib_key) + '_flagcx-' + _flagcx_bitcode_hash())
        if _gcu500_split_scalar_dot_enabled(self):
            key += "_gcu500_scalar_dot_split_fp8_k16"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class _GCUBackend(BaseBackend):

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self._backend = GCUBackend()
        self.binary_ext = "fatbin"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'gcu'

    def get_target_name(self, options) -> str:
        return f"gcu:{options.arch}"

    def parse_options(self, opts) -> Any:
        args = {k: opts[k] for k in GCUOptions.__dataclass_fields__.keys() if k in opts}
        # Honor TRITON_OVERRIDE_ARCH / knobs.runtime.override_arch (CUDA/HIP already do).
        from triton import knobs
        if knobs.runtime.override_arch:
            args["arch"] = knobs.runtime.override_arch

        if "enable_fp_fusion" not in opts:
            # knobs.language.default_fp_fusion is GCU500 + Triton >= 3.8 only.
            # Triton 3.7: env default only — no arch lookup.
            if _triton_version() >= (3, 8):
                arch = args.get("arch") or knobs.runtime.override_arch
                if not arch:
                    arch = getattr(self.target, "arch", None)
                if isinstance(arch, int):
                    arch = f"gcu{arch}"
                if not arch:
                    arch = "gcu" + str(self.get_architecture_descriptor()['version'])
                if arch == "gcu500":
                    args["enable_fp_fusion"] = knobs.language.default_fp_fusion
                else:
                    args["enable_fp_fusion"] = toolkit.get_bool_env("TRITON_DEFAULT_FP_FUSION")
            else:
                args["enable_fp_fusion"] = toolkit.get_bool_env("TRITON_DEFAULT_FP_FUSION")

        if "ENABLE_STRIDE_GATHER" in opts:
            args["enable_stride0"] = opts["ENABLE_STRIDE_GATHER"]
        else:
            args["enable_stride0"] = toolkit.get_bool_env("TRITON_GCU_ENABLE_STRIDE_GATHER")

        if "ENABLE_I64" in opts:
            args["enable_i64"] = opts["ENABLE_I64"]
        elif "enable_i64" not in opts:
            args["enable_i64"] = _default_enable_i64()

        return GCUOptions(**args)

    def load_dialects(self, ctx):
        self._backend.load_dialects(ctx)
        if COMMON_IR_ENABLED:
            tle.load_tile_dialects(ctx)

    @functools.lru_cache()
    def hash(self):
        return self._backend.hash()

    def get_architecture_descriptor(self, **kwargs):
        return self._backend.get_architecture_descriptor(**kwargs)

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": min_dot_size(self.target)}
        if getattr(options, "arch", None) == "gcu500":
            # Triton's fp8e4b15 is carried as i8 (no MLIR type); the GCU500
            # backend has no native conversion, so provide the bit-level one.
            from triton_gcu.triton.language.extra.efgcu import convert_custom_float8
            codegen_fns["convert_custom_types"] = convert_custom_float8
        return codegen_fns

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
            int(getattr(metadata, "launch_cooperative_grid", False)),
        )

    def add_stages(self, stages, options, language):
        stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
        stages["ttgir"] = lambda src, metadata: make_ttgir(src, metadata, options)
        if options.arch == "gcu500":
            stages["llir"] = lambda src, metadata: _make_llir_gcu500(src, metadata, options)
            # Triton >= 3.8: dedicated assembly stage so CompiledKernel.asm["s"]
            # is populated (same role as NVIDIA's PTX stage for opcode assertions).
            if _triton_version() >= (3, 8):
                stages["s"] = lambda src, metadata: _make_asm_gcu500(src, metadata, options)
        else:
            stages["gcuir"] = lambda src, metadata: make_gcuir(src, metadata, options)
            stages["llir"] = lambda src, metadata: make_llir(src, metadata, options)
        stages["fatbin"] = lambda src, metadata: make_fatbin(src, metadata, options)

    def get_module_map(self) -> Dict[str, ModuleType]:
        return self._backend.get_module_map()
