"""Compile contracts into RPU kernels through the real Triton backend.

Both families share one entry shape: validate the contract, assemble an
ASTSource from the family kernel, then call triton.compile with the RPU
target. The returned CompiledKernel exposes fresh TTIR, RPUPlan, generated
RPU-C and the device REF image.
"""
import math
from types import SimpleNamespace

from .contract import PLFixedTileContract, RPUProfileContract, tile_chunks
from .kernel_source import build_kernel


def _univ_attrs(c, profile_id, cores, warps):
    out = [['tt.rpu.fa_profile', profile_id], ['tt.rpu.fa_batch', c['batch']], ['tt.rpu.fa_seq_q', c['seq_q']],
           ['tt.rpu.fa_seq_k', c['seq_k']], ['tt.rpu.fa_head_dim', c['head_dim']],
           ['tt.rpu.fa_logical_head_dim',
            c['logical_head_dim']], ['tt.rpu.fa_physical_head_dim', c['physical_head_dim']],
           ['tt.rpu.fa_context_len', c['context_len']], ['tt.rpu.fa_per_image_ctx', c['per_image_ctx']],
           ['tt.rpu.fa_image_batch_count', c['image_batch_count']], ['tt.rpu.fa_physical_seq_q', c['seq_q']],
           ['tt.rpu.fa_mask_physical_k', c['physical_mask_k']], ['tt.rpu.fa_q_heads', c['q_heads']],
           ['tt.rpu.fa_kv_heads', c['kv_heads']], ['tt.rpu.fa_cores', cores], ['tt.rpu.fa_block_q', c['block_q']],
           ['tt.rpu.fa_block_kv', c['block_kv']], ['tt.rpu.fa_grid_x', c['grid_x']], ['tt.rpu.fa_grid_y', c['grid_y']],
           ['tt.rpu.fa_warps_per_core', warps],
           [
               'tt.rpu.fa_mask',
               {'none': 0, 'causal': 1, 'additive_1d': 3, 'additive_2d': 4, 'additive_3d': 5, 'additive_4d':
                6}[c['mask']]
           ], ['tt.rpu.fa_no_scale', int(not c['scale'])], ['tt.rpu.fa_kv_prepacked', c['kv_prepacked']],
           ['tt.rpu.fa_abi', 1], ['tt.rpu.fa_memory_domain', 2], ['tt.rpu.fa_abi_variant', 0],
           ['tt.rpu.fa_abi_parameter_count', 8], ['tt.rpu.fa_dsl_parameter_count', 8],
           ['tt.rpu.fa_board_parameter_count', 8], ['tt.rpu.fa_sync', 0], ['tt.rpu.fa_accumulate_rounding', 0],
           ['tt.rpu.fa_qk_accum', 0], ['tt.rpu.fa_softmax_accum', 0], ['tt.rpu.fa_pv_accum', 0],
           ['tt.rpu.fa_mma_internal', 0], ['tt.rpu.fa_tile_carry', 0], ['tt.rpu.fa_emission_feature', 0],
           ['tt.rpu.fa_mask_arg', 4], ['tt.rpu.fa_q_acc_arg', 5], ['tt.rpu.fa_k_scratch_arg', 6],
           ['tt.rpu.fa_v_scratch_arg', 7], ['tt.rpu.fa_qk_loop', (c['seq_k'] + c['block_kv'] - 1) // c['block_kv']],
           ['tt.rpu.fa_pv_loop', (c['seq_k'] + c['block_kv'] - 1) // c['block_kv']]]
    layouts = [['tt.rpu.fa_layout', 0]]
    return {(0, ): out + layouts, (1, ): layouts, (2, ): [['tt.rpu.fa_abi_kind', 2],
                                                          ['tt.rpu.fa_layout', 2]], (3, ): [['tt.rpu.fa_abi_kind', 2],
                                                                                            ['tt.rpu.fa_layout', 2]],
            (4, ): layouts, (6, ): [['tt.rpu.fa_abi_kind', 3], ['tt.rpu.fa_layout', 0]], (7, ):
            [['tt.rpu.fa_abi_kind', 3], ['tt.rpu.fa_layout', 0]]}


def _packed_attrs(contract):
    out = [['tt.rpu.fa_profile', contract.profile_id], ['tt.rpu.fa_batch', contract.batch],
           ['tt.rpu.fa_seq_q', contract.seq_q], ['tt.rpu.fa_seq_k', contract.seq_k],
           ['tt.rpu.fa_head_dim', contract.physical_head_dim],
           ['tt.rpu.fa_logical_head_dim', contract.logical_head_dim], ['tt.rpu.fa_q_heads', contract.q_heads],
           ['tt.rpu.fa_kv_heads', contract.kv_heads], ['tt.rpu.fa_cores', contract.cores],
           ['tt.rpu.fa_block_q', contract.block_q], ['tt.rpu.fa_block_kv', contract.block_kv],
           ['tt.rpu.fa_grid_x', contract.grid_x], ['tt.rpu.fa_grid_y', contract.grid_y],
           ['tt.rpu.fa_warps_per_core', contract.warps_per_core], ['tt.rpu.fa_causal', 0],
           ['tt.rpu.fa_no_scale', int(not contract.scale)], ['tt.rpu.fa_cache_len', contract.cache_len]]
    if contract.profile_id == 2:
        out.extend([['tt.rpu.fa_per_image_ctx', contract.per_image_ctx]])
    else:
        out.extend([['tt.rpu.fa_logical_kv_heads', contract.logical_kv_heads], ['tt.rpu.fa_mask_kind', 2],
                    [
                        'tt.rpu.fa_tail_q', contract.physical_seq_q -
                        contract.seq_q if contract.profile_id == 4 else contract.seq_q % contract.block_q
                    ], ['tt.rpu.fa_physical_seq_q', contract.physical_seq_q],
                    ['tt.rpu.fa_s_qry_acc', contract.seq_q if contract.profile_id == 3 else contract.cache_len],
                    ['tt.rpu.fa_mask_physical_k', contract.physical_mask_k]])
        if contract.profile_id == 4:
            out.append(['tt.rpu.fa_tail_k', contract.physical_mask_k - contract.seq_k])
        if contract.profile_id == 3:
            out[2][1] = contract.seq_q
            out[3][1] = contract.seq_k
            out.extend([['tt.rpu.fa_descriptor_layout', 3]])
    k = [['tt.rpu.fa_abi_kind', 2]]
    v = [['tt.rpu.fa_abi_kind', 2]]
    if contract.profile_id in (3, 4):
        k.append(['tt.rpu.fa_descriptor_layout', 3])
        v.append(['tt.rpu.fa_descriptor_layout', 4])
    else:
        k.append(['tt.rpu.fa_prepacked_layout', 1])
        v.append(['tt.rpu.fa_prepacked_layout', 2])
    scratch = [['tt.rpu.fa_abi_kind', 3]]
    return {(0, ): out, (2, ): k, (3, ): v, (6, ): scratch, (7, ): scratch}


def _attributes(contract):
    c = contract.fa
    if c.kernel_profile >= 101:
        shape = dict(batch=c.batch, seq_q=c.seq_q, seq_k=c.seq_k, head_dim=c.storage_head_dim,
                     logical_head_dim=c.logical_head_dim, physical_head_dim=c.tile_head_dim,
                     physical_mask_k=c.physical_k, context_len=c.context_len or c.seq_k, per_image_ctx=c.per_image_ctx,
                     image_batch_count=c.batch, q_heads=c.q_heads, kv_heads=c.kv_heads, block_q=c.block_q,
                     block_kv=c.block_kv, grid_x=contract.grid[0], grid_y=contract.grid[1], mask=c.mask_kind,
                     scale=c.scale, kv_prepacked=1)
        return _univ_attrs(shape, c.kernel_profile, contract.cores, contract.warps_per_core)
    legacy = SimpleNamespace(**vars(c))
    legacy.profile_id = c.kernel_profile
    legacy.physical_head_dim = c.storage_head_dim
    legacy.physical_seq_q = c.physical_q
    legacy.physical_mask_k = c.physical_k
    legacy.cores = contract.cores
    legacy.grid_x, legacy.grid_y = contract.grid[:2]
    legacy.warps_per_core = contract.warps_per_core
    return _packed_attrs(legacy)


def compile_flash_attention(contract: RPUProfileContract, *, board=False):
    """Compile one FA configuration; unsupported graphs fail in the backend.

    ``board`` selects the compiler's hardware ABI; False emits the
    simulator ABI. Set HXCC_ROOT to the Hxcc package before calling. Cache ownership
    stays with the caller (TRITON_CACHE_DIR); no test modules are imported.
    """
    if not isinstance(contract, RPUProfileContract):
        raise TypeError("expected RPUProfileContract")
    if contract.family != "flash_attention":
        raise ValueError("compile_flash_attention requires a flash_attention contract")
    contract.validate()
    if type(board) is not bool:
        raise ValueError("board must be a boolean")
    import triton
    import triton.language as tl
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    c = contract.fa
    kernel = build_kernel("flash_attention", triton, tl)
    source = ASTSource(
        kernel, signature={name: ("i32" if name == "scalar" else "*fp16")
                           for name in kernel.arg_names[:8]},
        constexprs=dict(
            PROFILE=c.kernel_profile, SEQ_Q=c.seq_q, SEQ_K=c.seq_k, PHYSICAL_SEQ_Q=c.physical_q,
            PHYSICAL_MASK_K=c.physical_k, D_PHYS=c.storage_head_dim, D_BLOCK=c.tile_head_dim, BQ=c.block_q,
            BKV=c.block_kv, KV_TILE=1 << (c.block_kv - 1).bit_length(), Q_HEADS_PER_CORE=c.q_heads // contract.cores,
            PER_IMAGE_CTX=c.per_image_ctx, CACHE_LEN=c.cache_len,
            SCALE=1.0 / math.sqrt(c.logical_head_dim) if c.scale else 1.0,
            MASK_KIND={"none": 0, "causal": 3, "additive_2d": 2, "additive_1d": 4, "additive_3d": 5, "additive_4d":
                       6}[c.mask_kind]), attrs=_attributes(contract))
    return triton.compile(
        source, target=GPUTarget("rpu", "rpu-v1", 1), options={
            "num_warps": 1, "rpu_board": board, "launch_grid": contract.launch_grid, "launch_cores": contract.cores
        })


def make_pl_source(profile: PLFixedTileContract):
    """Assemble the PL ASTSource and its backend options from the contract."""
    import triton
    from triton.compiler import ASTSource
    if profile.accumulation == "full_f32":
        signature = {"y": "*fp16", "x": "*fp16", "w": "*fp16"}
        constants = dict(M=profile.m, N=profile.local_n, K=profile.local_k, FK=profile.k, TM=profile.tile_m,
                         TN=profile.tile_n, ROWS=tile_chunks(profile.tile_m), COLS=tile_chunks(profile.tile_n),
                         ROW=profile.partition == "row", HAS_BIAS=profile.bias)
        if profile.bias:
            signature["bias"] = "*fp16"
        else:
            constants["bias"] = 0
        kernel = build_kernel("parallel_linear", triton, triton.language, accumulation=profile.accumulation)
        source = ASTSource(kernel, signature=signature, constexprs=constants, attrs=profile.source_attributes())
        return source, {"num_warps": 1}
    constants = dict(M=profile.m, N=profile.local_n, K=profile.local_k, CORES=profile.cores,
                     ROW=profile.partition == "row", HAS_BIAS=profile.bias, TILE_M=profile.tile_m,
                     TILE_N=profile.tile_n, BLOCK_M=triton.next_power_of_2(profile.tile_m),
                     BLOCK_N=triton.next_power_of_2(profile.tile_n),
                     ACCUM=int(profile.accumulation != "panel_half_carry"), K_PANEL=profile.k_panel)
    source = ASTSource(build_kernel("parallel_linear", triton, triton.language),
                       signature=dict(X="*fp16", W="*fp16", Scale="*fp16", Bias="*fp16",
                                      Y="*fp16"), constexprs=constants)
    return source, {
        "pl_contract": (profile.m, profile.n, profile.k, profile.cores, profile.tile_m, profile.tile_n,
                        int(profile.partition == "row"), int(profile.bias))
    }


def compile_parallel_linear(contract: RPUProfileContract, *, board=False):
    """Compile an FP16 ParallelLinear contract with its declared rounding semantics."""
    if not isinstance(contract, RPUProfileContract):
        raise TypeError("expected RPUProfileContract")
    if contract.family != "parallel_linear":
        raise ValueError("compile_parallel_linear requires a parallel_linear contract")
    contract.validate()
    if type(board) is not bool:
        raise ValueError("board must be a boolean")
    import triton
    from triton.backends.compiler import GPUTarget
    source, options = make_pl_source(contract.pl)
    warp_size = 1 if contract.pl.accumulation == "full_f32" else 16
    return triton.compile(
        source, target=GPUTarget("rpu", "rpu-v1", warp_size),
        options=dict(options, rpu_board=board, launch_grid=contract.launch_grid, launch_cores=contract.cores))
