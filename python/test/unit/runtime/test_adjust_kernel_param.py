import ast
from types import SimpleNamespace

from triton.runtime.adjust_kernel_param import (
    analyze_kernel_dependencies,
    auto_adjust_block_sizes,
    clear_analysis_cache,
)


class _ParsedKernel:

    def __init__(self, source):
        self.source = source
        self.__globals__ = {}

    def parse(self):
        return ast.parse(self.source)


def _analyze(source):
    clear_analysis_cache()
    return analyze_kernel_dependencies(_ParsedKernel(source))[0]


def test_semantic_mask_does_not_pair_block_size_with_init_blocks():
    source = """
def topk_kernel(
    s_ptr,
    prefix_len,
    init_blocks: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    off_k = tl.arange(0, BLOCK_SIZE_K)
    valid_blocks = prefix_len + 1
    s_ptrs = s_ptr + off_k
    for i in tl.range(0, valid_blocks, BLOCK_SIZE_K):
        causal_mask = i + off_k < valid_blocks
        init_mask = i + off_k < init_blocks
        score = tl.load(s_ptrs, mask=causal_mask)
        score = tl.where(init_mask, 1.0, score)
        s_ptrs += BLOCK_SIZE_K
"""
    load_map = _analyze(source)

    assert load_map == {}

    clear_analysis_cache()
    config = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_SIZE_K": 2048})
    current = {"BLOCK_SIZE_K": 2048}
    auto_adjust_block_sizes(
        {"init_blocks": 4},
        _ParsedKernel(source),
        [config],
        current,
        config,
    )
    assert current["BLOCK_SIZE_K"] == 2048
    assert config.kwargs["BLOCK_SIZE_K"] == 2048


def test_load_mask_pairing_ignores_unrelated_semantic_mask():
    load_map = _analyze("""
def masked_load_kernel(
    x_ptr,
    N,
    init_blocks: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    init_mask = offsets < init_blocks
    boundary_mask = offsets < N
    value = tl.load(x_ptr + offsets, mask=boundary_mask)
    value = tl.where(init_mask, 1.0, value)
""")

    assert load_map == {"BLOCK_SIZE": "N"}


def test_standard_boundary_mask_adjusts_block_size():
    source = """
def masked_load_kernel(
    x_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    value = tl.load(x_ptr + offsets, mask=offsets < N)
"""
    assert _analyze(source) == {"BLOCK_SIZE": "N"}

    clear_analysis_cache()
    config = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_SIZE": 128})
    current = {"BLOCK_SIZE": 128}
    auto_adjust_block_sizes(
        {"N": 33},
        _ParsedKernel(source),
        [config],
        current,
        config,
    )
    assert current["BLOCK_SIZE"] == 64
    assert config.kwargs["BLOCK_SIZE"] == 64


def test_explicit_cdiv_pairing_does_not_require_load_mask():
    load_map = _analyze("""
def cdiv_load_kernel(
    x_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    value = tl.load(x_ptr + offsets)
""")

    assert load_map == {"BLOCK_SIZE": "N"}


def _make_descriptor(shape, block_shape):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    t = torch.empty(shape, dtype=torch.float16)
    return TensorDescriptor(t, list(t.shape), list(t.stride()), list(block_shape))


def _tma_matmul_nt_pre_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    BLOCK_K = nargs["BLOCK_K"]
    nargs["a_desc"].block_shape = [BLOCK_M, BLOCK_K]
    nargs["b_desc"].block_shape = [BLOCK_N, BLOCK_K]
    nargs["c_desc"].block_shape = [BLOCK_M, BLOCK_N]


def test_tma_transposed_load_clamps_physical_dims_and_keeps_dot_k_dim():
    source = """
def matmul_tma_nt(
    a_desc,
    b_desc,
    c_desc,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_am = tl.program_id(0) * BLOCK_M
    offs_bn = tl.program_id(1) * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K
        a = a_desc.load([offs_am, offs_k])
        b = b_desc.load([offs_bn, offs_k])
        acc = tl.dot(a, b.T, acc)
    c_desc.store([offs_am, offs_bn], acc.to(tl.float16))
"""

    clear_analysis_cache()
    kernel = _ParsedKernel(source)
    _, tma_map, tma_m_map, tma_k_map, _, _, _ = analyze_kernel_dependencies(kernel, pre_hook_fn=_tma_matmul_nt_pre_hook)
    # Physical descriptor shape of b_desc is (BLOCK_N, BLOCK_K), while tl.dot K-dim sees both descriptors.
    assert tma_map["b_desc"] == {("BLOCK_N", "BLOCK_K")}
    assert tma_m_map == {"BLOCK_M": {"a_desc"}}
    assert tma_k_map == {"BLOCK_K": {"a_desc", "b_desc"}}

    clear_analysis_cache()
    config = SimpleNamespace(pre_hook=_tma_matmul_nt_pre_hook, kwargs={"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128})
    current = dict(config.kwargs)
    nargs = {
        "a_desc": _make_descriptor((4096, 4096), (128, 128)),
        "b_desc": _make_descriptor((32, 4096), (128, 128)),
        "c_desc": _make_descriptor((4096, 32), (128, 128)),
        "M": 4096,
        "N": 32,
        "K": 4096,
    }
    auto_adjust_block_sizes(nargs, kernel, [config], current, config)
    assert current == {"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 128}
    assert config.kwargs == {"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 128}


def test_tma_transposed_load_through_intermediate_cast_tracks_dependencies():
    source = """
def matmul_tma_cast(
    a_desc,
    b_desc,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_am = tl.program_id(0) * BLOCK_M
    offs_bn = tl.program_id(1) * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K
        a = a_desc.load([offs_am, offs_k])
        b = b_desc.load((offs_bn, offs_k))
        b_cast = b.to(tl.float16)
        b_t = tl.trans(b_cast)
        acc = tl.dot(a, b_t, acc)
"""

    # Also verifies indented/nested positional-only pre_hook with inline nargs["BLOCK_*"] subscript expressions.
    def nested_pre_hook(nargs, /):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["b_desc"].block_shape = [nargs["BLOCK_N"], nargs["BLOCK_K"]]

    clear_analysis_cache()
    kernel = _ParsedKernel(source)
    _, tma_map, tma_m_map, tma_k_map, _, _, _ = analyze_kernel_dependencies(kernel, pre_hook_fn=_tma_matmul_nt_pre_hook)
    assert tma_map["b_desc"] == {("BLOCK_N", "BLOCK_K")}
    assert tma_m_map == {"BLOCK_M": {"a_desc"}}
    assert tma_k_map == {"BLOCK_K": {"a_desc", "b_desc"}}

    clear_analysis_cache()
    _, tma_map_nested, _, tma_k_map_nested, _, _, _ = analyze_kernel_dependencies(kernel, pre_hook_fn=nested_pre_hook)
    assert tma_map_nested["b_desc"] == {("BLOCK_N", "BLOCK_K")}
    assert tma_k_map_nested == {"BLOCK_K": {"a_desc", "b_desc"}}

    # Also verifies chained `desc.load(...).T` (as in 06-fused-attention.py).
    chained_source = """
def chained_tma_load_t(a_desc, b_desc, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b_t = b_desc.load([0, 0]).T
    acc = tl.dot(a, b_t)
"""
    clear_analysis_cache()
    _, tma_map_c, m_c, k_c, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(chained_source),
                                                                  pre_hook_fn=nested_pre_hook)
    assert tma_map_c["b_desc"] == {("BLOCK_N", "BLOCK_K")}
    assert m_c == {"BLOCK_M": {"a_desc"}}
    assert k_c == {"BLOCK_K": {"a_desc", "b_desc"}}


def test_tma_dual_use_tile_gram_dot_and_unrelated_store_transpose():
    # 1) Dual-use tile (FlashAttention backward pattern): q is transposed in the first dot
    # and untransposed in the second dot -> BLOCK_M must be protected in tma_k_map (>= 16).
    bwd_source = """
def attn_bwd_dual_use(
    q_desc,
    k_desc,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    q = q_desc.load([0, 0])
    k = k_desc.load([0, 0])
    s_t = tl.dot(k, q.T)
    ds_t = s_t.to(tl.float16)
    dk = tl.dot(ds_t, q)
"""

    def attn_hook(nargs):
        nargs["q_desc"].block_shape = [nargs["BLOCK_M"], nargs["HEAD_DIM"]]
        nargs["k_desc"].block_shape = [nargs["BLOCK_N"], nargs["HEAD_DIM"]]

    clear_analysis_cache()
    kernel_bwd = _ParsedKernel(bwd_source)
    _, tma_map, tma_m_map, tma_k_map, _, _, _ = analyze_kernel_dependencies(kernel_bwd, pre_hook_fn=attn_hook)
    assert tma_map["q_desc"] == {("BLOCK_M", "HEAD_DIM")}
    assert tma_m_map == {"BLOCK_N": {"k_desc"}}
    assert tma_k_map == {"HEAD_DIM": {"k_desc", "q_desc"}, "BLOCK_M": {"q_desc"}}

    # Runtime check: q_desc.shape = (8, 64) clamps BLOCK_M to 8, then dot K-dim guard restores BLOCK_M to 16.
    clear_analysis_cache()
    config = SimpleNamespace(pre_hook=attn_hook, kwargs={"BLOCK_M": 128, "BLOCK_N": 128})
    current = {"BLOCK_M": 128, "BLOCK_N": 128, "HEAD_DIM": 64}
    nargs = {
        "q_desc": _make_descriptor((8, 64), (128, 64)),
        "k_desc": _make_descriptor((64, 64), (128, 64)),
    }
    auto_adjust_block_sizes(nargs, kernel_bwd, [config], current, config)
    assert current["BLOCK_M"] == 16
    assert config.kwargs == {"BLOCK_M": 16, "BLOCK_N": 64}

    # 2) Unrelated transpose in store must not swap M/K for tl.dot(a, p).
    store_t_source = """
def dot_plus_store_transpose(a_desc, out_desc, p_ptr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    out_desc.store([0, 0], a.T)
    p = tl.load(p_ptr + tl.arange(0, BLOCK_K))
    acc = tl.dot(a, p)
"""

    def hook_a(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]

    clear_analysis_cache()
    _, _, m_store, k_store, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(store_t_source), pre_hook_fn=hook_a)
    assert m_store == {"BLOCK_M": {"a_desc"}}
    assert k_store == {"BLOCK_K": {"a_desc"}}

    # 3) Gram / self-dot tl.dot(x, x.T) resolves M=BLOCK_M and K=BLOCK_K cleanly.
    gram_source = """
def gram_tma(x_desc, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    x = x_desc.load([0, 0])
    acc = tl.dot(x, x.T)
"""

    def hook_x(nargs):
        nargs["x_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]

    clear_analysis_cache()
    _, tma_gram, m_gram, k_gram, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(gram_source), pre_hook_fn=hook_x)
    assert tma_gram == {"x_desc": {("BLOCK_M", "BLOCK_K")}}
    assert m_gram == {"BLOCK_M": {"x_desc"}}
    assert k_gram == {"BLOCK_K": {"x_desc"}}


def test_tma_inline_dot_in_transpose_nested_dot_and_gather_loads():
    # Inline tl.trans(tl.dot(q, k.T)), nested tl.dot(tl.dot(q, w).to(...), v),
    # gather/indexed TMA load a_desc.load([idx, 0]), and pre-dot acc overwritten by tl.dot.
    source = """
def complex_tma_lineage(
    idx_desc,
    q_desc,
    k_desc,
    v_desc,
    c_desc,
    w_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    idx = idx_desc.load([0])
    q = q_desc.load([idx, 0])
    k = k_desc.load([0, 0])
    v = v_desc.load([0, 0])
    w = tl.load(w_ptr + tl.arange(0, HEAD_DIM))
    qk_t = tl.trans(tl.dot(q, k.T))
    out = tl.dot(tl.dot(q, w).to(tl.float16), v)
    acc = c_desc.load([0, 0])
    acc = tl.dot(q, k.T, acc)
    acc_t = tl.trans(acc)
"""

    def pre_hook(nargs):
        nargs["idx_desc"].block_shape = [nargs["BLOCK_M"]]
        nargs["q_desc"].block_shape = [nargs["BLOCK_M"], nargs["HEAD_DIM"]]
        nargs["k_desc"].block_shape = [nargs["BLOCK_N"], nargs["HEAD_DIM"]]
        nargs["v_desc"].block_shape = [nargs["BLOCK_N"], nargs["HEAD_DIM"]]
        nargs["c_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_N"]]

    clear_analysis_cache()
    _, tma_map, tma_m_map, tma_k_map, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(source), pre_hook_fn=pre_hook)
    assert tma_map["q_desc"] == {("BLOCK_M", "HEAD_DIM")}
    assert tma_map["k_desc"] == {("BLOCK_N", "HEAD_DIM")}
    assert tma_map["v_desc"] == {("BLOCK_N", "HEAD_DIM")}
    assert tma_map["c_desc"] == {("BLOCK_M", "BLOCK_N")}
    assert tma_m_map == {"BLOCK_M": {"q_desc"}}
    assert tma_k_map == {"HEAD_DIM": {"q_desc", "k_desc"}, "BLOCK_N": {"v_desc"}}


def test_tma_same_var_branches_opaque_hooks_and_failed_dot_safety():
    # 1) Same variable `a` reused across if/else branches (tilegym/allgather-gemm pattern),
    # 2-hop offset definition, plus computed/opaque EPILOGUE_SUBTILE & tainted local hook rebinds.
    source = """
def branched_same_var_tma(
    a_desc,
    b_desc,
    c_desc,
    d_desc,
    M,
    N,
    K,
    TRANSPOSE_A: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    offset_am = start_m + 0
    offset_bn = tl.program_id(1) * BLOCK_N
    offset_ak = 0
    if TRANSPOSE_A:
        a = a_desc.load([offset_ak, offset_am])
        a = tl.trans(a)
    else:
        a = a_desc.load([offset_am, offset_ak])
    b = b_desc.load([offset_ak, offset_bn])
    c_prev = c_desc.load([offset_am, offset_bn])
    d_prev = d_desc.load([offset_am, offset_bn])
    acc = tl.dot(a, b) + c_prev + d_prev
    c_desc.store([offset_am, offset_bn], acc)
"""

    def hook(nargs):
        BLOCK_M = nargs["BLOCK_M"]
        BLOCK_N = nargs["BLOCK_N"]
        BLOCK_K = nargs["BLOCK_K"]
        if nargs["TRANSPOSE_A"]:
            nargs["a_desc"].block_shape = [BLOCK_K, BLOCK_M]
            D0 = nargs["BLOCK_N"]
        else:
            nargs["a_desc"].block_shape = [BLOCK_M, BLOCK_K]
            D0 = nargs["BLOCK_M"]
        nargs["b_desc"].block_shape = (BLOCK_K, BLOCK_N)
        if nargs.get("EPILOGUE_SUBTILE", False):
            nargs["c_desc"].block_shape = [BLOCK_M, BLOCK_N // 2]
        else:
            nargs["c_desc"].block_shape = [BLOCK_M, BLOCK_N]
        nargs["d_desc"].block_shape = [D0, BLOCK_N]

    clear_analysis_cache()
    _, tma_map, tma_m_map, tma_k_map, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(source), pre_hook_fn=hook)
    # a_desc has 2 distinct layouts -> omitted from physical tma_map, while both branches agree
    # on dot-order (BLOCK_M, BLOCK_K) so tma_m_map/tma_k_map stay intact.
    assert "a_desc" not in tma_map
    # c_desc has an opaque computed branch [BLOCK_M, BLOCK_N // 2] -> excluded from tma_map.
    assert "c_desc" not in tma_map
    # d_desc uses tainted local D0 overwritten across branches -> excluded from tma_map.
    assert "d_desc" not in tma_map
    assert tma_map["b_desc"] == {("BLOCK_K", "BLOCK_N")}
    assert tma_m_map == {"BLOCK_M": {"a_desc"}}
    assert tma_k_map == {"BLOCK_K": {"a_desc", "b_desc"}}

    # 2) Unmatched multi-branch address offsets must NOT guess candidate_bshapes[0].
    unmatched_source = """
def unmatched_branched_tma(a_desc, b_desc, TRANSPOSE_A: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    if TRANSPOSE_A:
        a = a_desc.load([0, 0])
        a = tl.trans(a)
    else:
        a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
    acc = tl.dot(a, b)
"""
    clear_analysis_cache()
    _, tma_u, m_u, k_u, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(unmatched_source), pre_hook_fn=hook)
    assert "a_desc" not in tma_u
    assert m_u == {}
    assert k_u == {"BLOCK_K": {"b_desc"}}

    # 3) Ambiguous mixed-descriptor dot operand drops unprotected descriptors from tma_map,
    # and completely failed/inconsistent dot clears tma_map so BLOCK_K cannot shrink below 16.
    ambiguous_source = """
def mixed_desc_dot(a_desc, b_desc, c_desc, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
    mixed = a + b
    c = c_desc.load([0, 0])
    acc = tl.dot(mixed, c)
"""

    def hook2(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["b_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["c_desc"].block_shape = [nargs["BLOCK_K"], nargs["BLOCK_M"]]

    clear_analysis_cache()
    _, tma_2, m_map2, k_map2, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(ambiguous_source), pre_hook_fn=hook2)
    # a_desc/b_desc fed an opaque LHS -> BLOCK_M is unprotected, so c_desc (which also carries BLOCK_M)
    # must be dropped from tma_map too so BLOCK_M cannot be shrunk without dot lower-bound protection.
    assert tma_2 == {}
    assert m_map2 == {}
    assert k_map2 == {"BLOCK_K": {"c_desc"}}

    # 3b) Simultaneous tuple swap (`a, b = b.T, a.T`) and keyword `tl.trans(input=...)`.
    swap_source = """
def tuple_swap_tma(a_desc, b_desc, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
    a, b = tl.trans(input=b), a.T
    acc = tl.dot(a, b)
"""

    def hook_swap(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["b_desc"].block_shape = [nargs["BLOCK_K"], nargs["BLOCK_N"]]

    clear_analysis_cache()
    _, _, m_swap, k_swap, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(swap_source), pre_hook_fn=hook_swap)
    assert m_swap == {"BLOCK_N": {"b_desc"}}
    assert k_swap == {"BLOCK_K": {"a_desc", "b_desc"}}

    # 3c) 2D-swizzled / split-K offset math must NOT pollute layered BFS in `_match_bshape_by_addr`.
    swizzle_source = """
def swizzled_branched_tma(
    a_desc,
    b_desc,
    M,
    N,
    K,
    GROUP_M: tl.constexpr,
    TRANSPOSE_A: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    num_pid_in_group = GROUP_M * num_pid_n
    pid_m = ((pid // k_tiles) % num_pid_in_group) % num_pid_m
    pid_n = (pid % num_pid_in_group) // GROUP_M
    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N
    offs_k = 0
    if TRANSPOSE_A:
        a = a_desc.load([offs_k, offs_m])
        a = tl.trans(a)
    else:
        a = a_desc.load([offs_m, offs_k])
    b = b_desc.load([offs_k, offs_n])
    acc = tl.dot(a, b)
"""
    clear_analysis_cache()
    _, tma_swz, m_swz, k_swz, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(swizzle_source), pre_hook_fn=hook)
    assert "a_desc" not in tma_swz
    assert tma_swz["b_desc"] == {("BLOCK_K", "BLOCK_N")}
    assert m_swz == {"BLOCK_M": {"a_desc"}}
    assert k_swz == {"BLOCK_K": {"a_desc", "b_desc"}}

    # 3d) Tainted/dynamic `.block_shape` target or in-place `.block_shape` mutation invalidates descriptors.
    def hook_dynamic_target(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        desc = nargs["a_desc"] if nargs["SWAP"] else nargs["b_desc"]
        desc.block_shape = [nargs["BLOCK_K"], nargs["BLOCK_M"]]

    def hook_inplace_mut(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["a_desc"].block_shape.reverse()
        nargs["b_desc"].block_shape = [nargs["BLOCK_K"], nargs["BLOCK_N"]]
        nargs["b_desc"].block_shape[1] //= 2

    simple_tma = """
def simple_tma(a_desc, b_desc, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
"""
    clear_analysis_cache()
    assert analyze_kernel_dependencies(_ParsedKernel(simple_tma), pre_hook_fn=hook_dynamic_target)[1] == {}
    clear_analysis_cache()
    assert analyze_kernel_dependencies(_ParsedKernel(simple_tma), pre_hook_fn=hook_inplace_mut)[1] == {}

    # All-ambiguous dot: tma_map must be cleared so BLOCK_K is not shrunk below 16.
    all_ambig_source = """
def all_ambiguous_dot(a_desc, b_desc, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
    acc = tl.dot(a + b, a + b)
"""
    clear_analysis_cache()
    kernel_ambig = _ParsedKernel(all_ambig_source)
    _, tma_ambig, m_ambig, k_ambig, _, _, _ = analyze_kernel_dependencies(kernel_ambig, pre_hook_fn=hook2)
    assert tma_ambig == {}
    assert m_ambig == {}
    assert k_ambig == {}

    # 4) Positional device-TMA make_tensor_descriptor + 3D batched dot.
    device_tma_3d = """
def batched_device_tma(
    a_ptr,
    b_ptr,
    B,
    M,
    N,
    K,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(a_ptr, [B, M, K], [M * K, K, 1], [BLOCK_B, BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(b_ptr, [B, N, K], [N * K, K, 1], [BLOCK_B, BLOCK_N, BLOCK_K])
    a = a_desc.load([0, 0, 0])
    b = b_desc.load([0, 0, 0])
    acc = tl.dot(a, tl.trans(b, 0, 2, 1))
"""
    clear_analysis_cache()
    _, tma_3d, m_3d, k_3d, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(device_tma_3d))
    assert tma_3d == {
        "a_desc": {("BLOCK_B", "BLOCK_M", "BLOCK_K")},
        "b_desc": {("BLOCK_B", "BLOCK_N", "BLOCK_K")},
    }
    assert m_3d == {"BLOCK_M": {"a_ptr"}}
    assert k_3d == {"BLOCK_K": {"a_ptr", "b_ptr"}}


def test_get_dependencies_vars_handles_cycles_and_dot_barrier():
    from triton.runtime.adjust_kernel_param import KernelDependencyAnalyzer

    source = """
def cyclic_and_dot(a_desc, b_desc, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    a = a_desc.load([0, 0])
    b = b_desc.load([0, 0])
    x = a
    y = x + 1
    x = y + 1
    acc = a_desc.load([0, 0])
    acc = tl.dot(x, b.T, acc)
    acc_cast = acc.to(tl.float16)
"""
    analyzer = KernelDependencyAnalyzer()
    analyzer.visit(ast.parse(source))
    # Direct cycle test: must terminate and return transitive non-param vars.
    deps_x = analyzer._get_dependencies_vars("x", stop_at_dot=True)
    assert {"a", "y"}.issubset(deps_x)
    # Dot barrier: acc was overwritten by tl.dot, so acc_cast must not trace back to a/b.
    deps_acc = analyzer._get_dependencies_vars("acc_cast", stop_at_dot=True)
    assert "a" not in deps_acc and "b" not in deps_acc

    # Also verify cyclic reassignment feeding tl.dot still resolves cleanly end-to-end.
    def hook(nargs):
        nargs["a_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]
        nargs["b_desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]

    clear_analysis_cache()
    _, _, m_cyc, k_cyc, _, _, _ = analyze_kernel_dependencies(_ParsedKernel(source), pre_hook_fn=hook)
    assert m_cyc == {"BLOCK_M": {"a_desc"}}
    assert k_cyc == {"BLOCK_K": {"a_desc", "b_desc"}}


def test_adjust_block_size_tma_skips_non_tuned_and_non_positive_dims():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor
    from triton.runtime.adjust_kernel_param import (
        adjust_block_size_dot_k_dim,
        adjust_block_size_dot_m_dim,
        adjust_block_size_dot_m_dim_only,
        adjust_block_size_tma,
    )

    # 1) Non-tuned constexpr missing from current (e.g., HEAD_DIM) must not raise KeyError.
    config = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 128})
    current = {"BLOCK_M": 128}
    nargs = {"q_desc": _make_descriptor((32, 64), (128, 64))}
    adjust_block_size_tma(nargs, current, config, "q_desc", ("BLOCK_M", "HEAD_DIM"))
    assert current == {"BLOCK_M": 32}
    assert config.kwargs == {"BLOCK_M": 32}

    # 2) Non-tuned launch kwarg present in current but absent from config.kwargs must not be injected into config.kwargs.
    config2 = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 128})
    current2 = {"BLOCK_M": 128, "HEAD_DIM": 64}
    nargs2 = {"q_desc": _make_descriptor((32, 16), (128, 64))}
    adjust_block_size_tma(nargs2, current2, config2, "q_desc", ("BLOCK_M", "HEAD_DIM"))
    assert current2 == {"BLOCK_M": 32, "HEAD_DIM": 64}
    assert config2.kwargs == {"BLOCK_M": 32}

    # 3) Zero-sized descriptor dimension must not shrink a block size to 0.
    config3 = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 128, "BLOCK_N": 128})
    current3 = dict(config3.kwargs)
    desc3 = _make_descriptor((32, 64), (128, 128))
    desc3.shape = [0, 64]
    adjust_block_size_tma({"x_desc": desc3}, current3, config3, "x_desc", ("BLOCK_M", "BLOCK_N"))
    assert current3 == {"BLOCK_M": 128, "BLOCK_N": 64}
    assert config3.kwargs == {"BLOCK_M": 128, "BLOCK_N": 64}

    # 4) Non-tautological bool guards:
    # (a) bool shape_size in desc.shape must not shrink BLOCK_M=128 to 1 (128 > True would trigger without guard).
    desc_bool = _make_descriptor((32, 64), (128, 64))
    desc_bool.shape = [True, 64]
    config4 = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 128, "FLAG": True})
    current4 = dict(config4.kwargs)
    adjust_block_size_tma({"x_desc": desc_bool}, current4, config4, "x_desc", ("BLOCK_M", "BLOCK_N"))
    assert current4["BLOCK_M"] == 128
    # (b) bool tuned param FLAG=True in dot adjusters (True < 16 would mutate FLAG to 16 without guard).
    adjust_block_size_dot_k_dim(nargs, current4, config4, {"FLAG": {"q_desc"}}, 16)
    adjust_block_size_dot_m_dim_only(nargs, current4, config4, {"FLAG": {"q_desc"}}, 64)
    assert current4["FLAG"] is True
    assert config4.kwargs["FLAG"] is True

    # 5) Flattened 2D TensorDescriptor view over a 4D base tensor clamps against desc.shape.
    base_4d = torch.empty((1, 1, 32, 64), dtype=torch.float16)
    desc_2d = TensorDescriptor(base_4d, shape=[32, 64], strides=[64, 1], block_shape=[128, 64])
    config5 = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 128})
    current5 = {"BLOCK_M": 128, "HEAD_DIM": 64}
    adjust_block_size_tma({"q_desc": desc_2d}, current5, config5, "q_desc", ("BLOCK_M", "HEAD_DIM"))
    assert current5 == {"BLOCK_M": 32, "HEAD_DIM": 64}
    assert config5.kwargs == {"BLOCK_M": 32}

    # 6) Dot lower-bound adjusters: skip non-tuned kwargs, resolve positional bs_k from nargs,
    # and skip adjustment instead of defaulting bs_k=1 when bs_k is absent or non-positive.
    config6 = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 32})
    current6 = {"BLOCK_M": 32, "HEAD_DIM": 8}
    adjust_block_size_dot_k_dim(nargs, current6, config6, {"HEAD_DIM": {"q_desc"}}, 16)
    assert current6 == {"BLOCK_M": 32, "HEAD_DIM": 8}
    assert config6.kwargs == {"BLOCK_M": 32}
    # Positional HEAD_DIM=16 in nargs (absent from current): fp16 elem_size=2 -> limit=max(128/16/2, 1)=4.
    # Proves nargs fallback actually resolves positional HEAD_DIM (bumping BLOCK_M=2 -> 4).
    config_pos = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 2})
    cur_pos = {"BLOCK_M": 2}
    nargs_pos = {"q_desc": _make_descriptor((32, 16), (128, 16)), "HEAD_DIM": 16}
    adjust_block_size_dot_m_dim(nargs_pos, cur_pos, config_pos, {"HEAD_DIM": {"q_desc"}}, {"BLOCK_M": {"q_desc"}}, 128)
    assert cur_pos == {"BLOCK_M": 4}
    assert config_pos.kwargs == {"BLOCK_M": 4}
    # Missing HEAD_DIM everywhere: must NOT default bs_k=1 and bump BLOCK_M=2 up to 64.
    config_miss = SimpleNamespace(pre_hook=None, kwargs={"BLOCK_M": 2})
    cur_miss = {"BLOCK_M": 2}
    adjust_block_size_dot_m_dim(nargs, cur_miss, config_miss, {"HEAD_DIM": {"q_desc"}}, {"BLOCK_M": {"q_desc"}}, 128)
    assert cur_miss == {"BLOCK_M": 2}
    assert config_miss.kwargs == {"BLOCK_M": 2}
    # Non-positive bs_k=0 must not ZeroDivisionError or bump BLOCK_M.
    adjust_block_size_dot_m_dim(nargs, {"BLOCK_M": 4, "HEAD_DIM": 0}, config6, {"HEAD_DIM": {"q_desc"}},
                                {"BLOCK_M": {"q_desc"}}, 128)
    assert config6.kwargs == {"BLOCK_M": 32}
