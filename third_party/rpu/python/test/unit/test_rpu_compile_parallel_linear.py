"""Real fresh TTIR positives followed by semantic counterexamples."""
import re
import pytest
from triton._C.libtriton import ir, rpu
from triton.backends.rpu.compiler import RPUBackend
from triton.backends.compiler import GPUTarget
from triton.backends.rpu.contract import PLFixedTileContract
from triton.backends.rpu.compile import make_pl_source


def fresh(dtype, m=None, n=128, k=1024, partition='row', cores=8, bias=False, tile=None):
    tm, tn = tile or (320, 128)
    c = PLFixedTileContract(tm if m is None else m, n, k, cores, partition, dtype, tm, tn, bias=bias)
    src, kwargs = make_pl_source(c)
    backend = RPUBackend(GPUTarget('rpu', 'rpu-v1', 16))
    options = backend.parse_options(kwargs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(backend.target, options, backend.get_codegen_implementation(options), {}, ctx)
    backend.make_ttir(mod, {}, options)
    return str(mod)


def recognize(text, path):
    path.write_text(text)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    rpu.passes.add_recognize_plan(pm)
    pm.run(mod, 'pl_semantic_test')
    return str(mod)


def test_real_packed_pl_positive(tmp_path):
    plan = recognize(fresh("fp16"), tmp_path / 'input.ttir')
    assert 'rpu_plan.kernel' in plan and 'tensor_parallel_packed' in plan


def test_w16_exact_spm_capacity(tmp_path):
    # The per-core local SPM contract includes the launcher prefix.
    # not a launch buffer and must not reduce the product's capacity.
    valid = fresh('fp16', 32767, 64, 64, cores=1)
    recognize(valid, tmp_path / 'exact-spm.ttir')
    with pytest.raises(ValueError, match='local SPM capacity'):
        PLFixedTileContract(32768, 64, 64, 1, 'row', 'fp16', 320, 128)


def test_w16_launch_grid_fits_command_abi(tmp_path):
    with pytest.raises(ValueError, match='grid u16'):
        PLFixedTileContract(1, 2097152, 16, 1, 'row', 'fp16', 608, 32)
    valid = fresh('fp16', 1, 2097120, 16, cores=1, tile=(608, 32))
    recognize(valid, tmp_path / 'max-grid.ttir')
    # Direct TTIR callers bypass the public Python constructor.
    with pytest.raises(RuntimeError):
        recognize(valid.replace('2097120', '2097152'), tmp_path / 'grid-overflow.ttir')


@pytest.mark.parametrize('partition,n,k,cores', [('row', 144, 1152, 8), ('col', 432, 144, 3)])
def test_w16_packed_loop_with_bias(partition, n, k, cores, tmp_path):
    # Multiple grid cells, ragged K and a distinct per-core bias mapping.
    text = fresh('fp16', m=321, n=n, k=k, partition=partition, cores=cores, bias=True)
    recognize(text, tmp_path / 'original.ttir')
    carry = re.search(r'scf.for [^\n]*iter_args\((%[\w.$]+) = ', text).group(1)
    # This is well-typed IR but discards the newly computed dot on every panel.
    bad, count = re.subn(r'scf.yield %[\w.$]+ : tensor<', 'scf.yield ' + carry + ' : tensor<', text, count=1)
    assert count == 1
    with pytest.raises(RuntimeError):
        recognize(bad, tmp_path / 'stale-carry.ttir')
    if partition == 'row':
        bad, count = re.subn(r'arith.cmpi eq,', 'arith.cmpi ne,', text, count=1)
        assert count == 1
        with pytest.raises(RuntimeError):
            recognize(bad, tmp_path / 'wrong-bias-core.ttir')


@pytest.mark.parametrize('rows', [1, 17, 'last'])
def test_row_tail_requires_real_bounds(rows, tmp_path):
    m = 319 if rows == 'last' else rows
    text = fresh("fp16", m=m)
    plan = recognize(text, tmp_path / 'tail.ttir')
    path = tmp_path / 'tail.plan'
    path.write_text(plan)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    source = rpu._emit_rpurc_from_plan(mod)['source']
    assert "vstExecute_async" in source
    # Target the actual global-row bound, not the earlier i<tileM predicate.
    bound = re.search(r'(%[\w.$]+) = arith.constant dense<' + str(m) + r'> : tensor<512x1xi32>', text)
    assert bound, 'real M constant missing from fresh graph'
    predicate = re.search(r'arith.cmpi slt, %[\w.$]+, ' + re.escape(bound.group(1)) + r' : tensor<512x1xi32>', text)
    assert predicate, 'real row<M predicate missing from fresh graph'
    bad = text[:predicate.start()] + predicate.group().replace('cmpi slt', 'cmpi sle', 1) + text[predicate.end():]
    assert bad != text
    with pytest.raises(RuntimeError):
        recognize(bad, tmp_path / 'bad-tail.ttir')


@pytest.mark.parametrize('change', ['core_stride', 'mask', 'weight_stride', 'nonzero_other', 'contract'])
def test_reject_changed_semantics(change, tmp_path):
    text = fresh('fp16')
    # The exact valid graph must pass before any negative is exercised.
    recognize(text, tmp_path / 'valid.ttir')
    if change == 'core_stride': bad = text.replace('arith.constant 40960 : i32', 'arith.constant 40961 : i32', 1)
    elif change == 'mask': bad = text.replace('arith.cmpi slt', 'arith.cmpi sle', 1)
    elif change == 'weight_stride':
        bad = text.replace('dense<8> : tensor<128x128xi32>', 'dense<9> : tensor<128x128xi32>', 1)
    elif change == 'nonzero_other':
        bad = text.replace('dense<0.000000e+00> : tensor<128x128xf16>', 'dense<1.000000e+00> : tensor<128x128xf16>', 1)
    else:
        bad = text.replace('rpu.pl_cores = 8 : i32', 'rpu.pl_cores = 1 : i32', 1)
    assert bad != text, 'test mutation did not apply'
    with pytest.raises(RuntimeError):
        recognize(bad, tmp_path / 'bad.ttir')


@pytest.mark.parametrize('change', ['features', 'source_scale_type', 'rounding'])
def test_direct_pl_plan_rejects_signature_and_feature_gaps(change, tmp_path):
    text = recognize(fresh("fp16"), tmp_path / 'valid.ttir')

    def emit(value, name):
        path = tmp_path / name
        path.write_text(value)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        return rpu._emit_rpurc_from_plan(mod)

    assert 'ctx.mma' in emit(text, 'valid.mlir')['source']
    if change == 'features':
        bad = re.sub(r'required_dsl_features = \[[^\]]*\]', 'required_dsl_features = []', text, count=1)
    elif change == 'rounding':
        bad = text.replace('dot_fp32_half_carry', 'unsupported_rounding')
    else:
        bad = re.sub(r'(%Scale: !tt.ptr<)f16(>)', r'\1i8\2', text, count=1)
    assert bad != text, 'test mutation did not apply'
    with pytest.raises(RuntimeError):
        emit(bad, 'bad.mlir')


from triton.backends.rpu.profile import PL_PROFILES, compile_profile, pl_profile
from _rpu_env import require_rpu_toolchain


@pytest.mark.parametrize("name", list(PL_PROFILES))
def test_packed_full_k_pl_fresh_pipeline(tmp_path, monkeypatch, name):
    """Every accepted packed workload must traverse the public compiler entry."""
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / name))
    kernel = compile_profile(PL_PROFILES[name], board=True)
    assert "tt.dot" in kernel.asm["ttir"]
    assert "full_k" in kernel.asm["rpuplan"]
    source = kernel.asm["rpurc"]
    if PL_PROFILES[name].pl.bias and "schedule: full_local_K_preload_native_FP32_mma" in source:
        # Larger unrolled native B32 bias fragments corrupted early output
        # rows on validated compiler. Bound the internal fragment, not the public tile_m.
        fragment = re.search(r"auto storage=rpu::Tile<int32_t,(\d+),", source)
        assert fragment and int(fragment.group(1)) in (16, 32, 64, 128)
    if name == "PL-PACKED-C-COL-N32-BIAS":
        # The streamed schedule produced 1600/1600 non-finite outputs on the
        # original board fixture; retain the generic full-height admission rule.
        assert "schedule: full_local_K_preload_native_FP32_mma" in kernel.asm["rpurc"]
    for stage in ("rpurc", "rpuelf"):
        assert kernel.asm[stage], stage


def test_full_k_bias_four_core_schedule(tmp_path, monkeypatch):
    # Local K=320 previously selected M96 and corrupted the first output rows.
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "four-core-bias"))
    contract = pl_profile(m=768, n=1152, k=1280, cores=4, partition="row", bias=True, tile_m=384, tile_n=256,
                          accumulation="full_f32")
    kernel = compile_profile(contract, board=True)
    source = kernel.asm["rpurc"]
    assert "schedule: full_local_K_preload_native_FP32_mma" in source
    fragment = re.search(r"auto storage=rpu::Tile<int32_t,(\d+),", source)
    assert fragment and int(fragment.group(1)) in (16, 32, 64, 128)
    assert kernel.metadata.rpu_launch_cores == 4
    assert tuple(kernel.metadata.rpu_launch_grid) == (5, 2, 1)
    assert kernel.asm["rpuelf"] and kernel.asm["rpuelf"]


def _full_k_ttir():
    contract = pl_profile(m=17, n=64, k=256, cores=1, partition="col", tile_m=32, tile_n=64, accumulation="full_f32",
                          bias=True)
    source, kwargs = make_pl_source(contract.pl)
    backend = RPUBackend(GPUTarget("rpu", "rpu-v1", 16))
    options = backend.parse_options(kwargs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = source.make_ir(backend.target, options, backend.get_codegen_implementation(options), {}, ctx)
    backend.make_ttir(mod, {}, options)
    return str(mod)


def test_full_k_pl_rejects_reset_accumulator_with_unchanged_metadata(tmp_path):
    text = _full_k_ttir()
    recognize(text, tmp_path / "full-k.ttir")
    dots = list(re.finditer(r"tt.dot (%[\w.$]+), (%[\w.$]+), (%[\w.$]+)", text))
    assert len(dots) == 2
    first, second = dots
    assert first.group(3) != second.group(3)
    bad = text[:second.start(3)] + first.group(3) + text[second.end(3):]
    with pytest.raises(RuntimeError):
        recognize(bad, tmp_path / "reset-accumulator.ttir")


def test_full_k_pl_rejects_rounding_attribute_drift(tmp_path):
    text = _full_k_ttir()
    assert "tt.rpu.pl_accumulation = 1" in text
    bad = text.replace("tt.rpu.pl_accumulation = 1", "tt.rpu.pl_accumulation = 0")
    with pytest.raises(RuntimeError):
        recognize(bad, tmp_path / "wrong-rounding.ttir")


def test_full_k_panel_tail_load_and_accumulator_fragments(tmp_path, monkeypatch):
    # The selected Hxcc compiler omitted the final K16 load with loopstep-addressed A and
    # corrupted B32 carry when M/N loopsteps overlapped the explicit K repeat.
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "panel-tail"))
    contract = pl_profile(m=255, n=1152, k=3136, cores=1, partition="col", bias=False, tile_m=256, tile_n=256,
                          accumulation="full_f32")
    kernel = compile_profile(contract, board=True)
    source = kernel.asm["rpurc"]
    assert "K_panel_FP32_VLM_carry_then_final_half" in source
    assert "if(row+(int)am*16+(int)threadId<255)" in source
    assert "ctx.zeros<half,256,64>()" in source
    # Initial, middle and final panels must each load all four K16 slices.
    offsets = re.findall(r"\+kb\+(\d+),\(int\)threadId\*3136", source)
    assert list(map(int, offsets)) == [0, 16, 32, 48] * 3
    assert "auto rf=acc32+oi" in source and "auto high=words+oi*2+1" in source
    assert "FragVData rf" not in source
    assert kernel.asm["rpuelf"]
