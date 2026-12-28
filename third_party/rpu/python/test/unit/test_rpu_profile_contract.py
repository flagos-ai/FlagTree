"""Public configuration and real-graph regression for the shared RPU entry."""
import dataclasses
from pathlib import Path
import pytest
from triton.backends.rpu.profile import (FAConfig, RPUProfileContract, FA_PROFILES, FA_PROFILE_REGISTRY, fa_profile,
                                         compile_profile)
from triton.backends.rpu.compile import compile_flash_attention
from _rpu_env import require_rpu_toolchain


def active_case(**changes):
    args = dict(seq_q=256, seq_k=1024, logical_head_dim=128, storage_head_dim=128, q_heads=32, kv_heads=8, block_q=128,
                block_kv=128, scale=False, scalar_kind="total_context")
    args.update(changes)
    return fa_profile(**args)


def test_profile_registry_covers_admitted_fa_layouts():
    expected = {
        "univ_dp": (101, "kv_cache", "query_offset"),
        "univ_vctxlen": (102, "kv_cache", "total_context"),
        "univ_vctxlen_minibatch": (103, "head_image", "image_length"),
        "packed_a": (2, "packed_a", "image_length"),
        "packed_b": (3, "packed_b", "query_offset"),
        "packed_c": (4, "packed_c", "query_offset"),
    }
    assert set(FA_PROFILE_REGISTRY) == set(expected)
    for name, (profile_id, layout, scalar_kind) in expected.items():
        spec = FA_PROFILE_REGISTRY[name]
        assert (spec.triton_profile, spec.layout, spec.scalar_kind) == (profile_id, layout, scalar_kind)
        if name in FA_PROFILES:
            config = FA_PROFILES[name].fa
            assert config.profile_name == name
            assert config.kernel_profile == profile_id


def test_presets_preserve_three_packed_configurations():
    assert set(FA_PROFILES) == {"packed_a", "packed_b", "packed_c"}
    for p in FA_PROFILES.values():
        p.validate()
    p = FA_PROFILES["packed_a"].fa
    assert (p.logical_head_dim, p.storage_head_dim, p.tile_head_dim) == (72, 80, 128)
    assert FA_PROFILES["packed_c"].fa.physical_q == 64
    assert FA_PROFILES["packed_c"].fa.physical_k == 864


def image_case(**changes):
    args = dict(seq_q=128, seq_k=64, logical_head_dim=48, storage_head_dim=48, q_heads=16, kv_heads=16, block_q=32,
                block_kv=32, batch=2, per_image_ctx=64, layout="head_image", scalar_kind="image_length")
    args.update(changes)
    return fa_profile(**args)


def invalid_fa_contract(case):
    if case == "fixed_shape":
        preset = FA_PROFILES["packed_a"]
        return dataclasses.replace(preset, fa=dataclasses.replace(preset.fa, logical_head_dim=64))
    if case == "query_offset":
        preset = active_case(block_q=16)
        return dataclasses.replace(preset, fa=dataclasses.replace(preset.fa, seq_q=32784), grid=(2049, 4, 1))
    preset = image_case()
    if case == "image_tile":
        return dataclasses.replace(preset, fa=dataclasses.replace(preset.fa, block_q=8), grid=(16, 2, 1))
    if case == "image_cores":
        return dataclasses.replace(preset, cores=4, grid=(4, 4, 1))
    if case == "image_q_divisor":
        config = dataclasses.replace(preset.fa, seq_q=32, seq_k=16, per_image_ctx=16, block_kv=16)
        return dataclasses.replace(preset, fa=config, grid=(1, 2, 1))
    raise AssertionError(case)


@pytest.mark.parametrize("case,reason", [
    ("fixed_shape", "fixed packed-layout contract"),
    ("image_cores", "head_image FA requires 8 cores"),
    ("image_q_divisor", "at least two whole Q tiles"),
])
def test_fa_support_domain_rejected_before_kernel_construction(monkeypatch, case, reason):
    from triton.backends.rpu import compile as rpu_compile

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("unsupported configuration reached kernel construction")

    monkeypatch.setattr(rpu_compile, "build_kernel", unexpected_kernel)
    contract = invalid_fa_contract(case)
    for entry in (compile_profile, compile_flash_attention):
        with pytest.raises(NotImplementedError, match=reason):
            entry(contract, board=True)


@pytest.mark.parametrize("case,diagnostic", [
    ("fixed_shape", "fixed FlashAttention requires the configured shape/layout/grid/core/ABI contract"),
    ("image_cores", "FA-univ minibatch DSL emitter received an unsupported shape"),
    ("image_q_divisor", "Unsupported RPU TTIR pattern"),
    ("query_offset", "Unsupported RPU TTIR pattern"),
    ("image_tile", "Unsupported RPU TTIR pattern"),
])
def test_lowering_retains_independent_fa_support_checks(tmp_path, monkeypatch, capfd, case, diagnostic):
    require_rpu_toolchain()
    contract = invalid_fa_contract(case)
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    # A caller can construct TTIR independently of the Python facade. The
    # backend must still reject these unsupported graphs and launch layouts.
    monkeypatch.setattr(RPUProfileContract, "validate", lambda self: None)
    with pytest.raises(RuntimeError):
        compile_profile(contract, board=True)
    assert diagnostic in capfd.readouterr().err


@pytest.mark.parametrize("name,changes", [
    ("packed_a", {"seq_q": 512, "batch": 2}),
    ("packed_a", {"storage_head_dim": 96}),
    ("packed_a", {"block_q": 64}),
    ("packed_a", {"block_kv": 128}),
    ("packed_a", {"cache_len": 128}),
    ("packed_a", {"scale": False}),
    ("packed_b", {"seq_q": 401}),
    ("packed_b", {"logical_kv_heads": 2}),
    ("packed_b", {"physical_mask_k": 816}),
    ("packed_c", {"physical_seq_q": 80}),
    ("packed_c", {"physical_mask_k": 880}),
    ("packed_c", {"cache_len": 0}),
])
def test_fixed_layout_configuration_matches_backend_support(name, changes):
    preset = FA_PROFILES[name]
    contract = dataclasses.replace(preset, fa=dataclasses.replace(preset.fa, **changes))
    with pytest.raises(NotImplementedError, match="fixed packed-layout contract"):
        contract.validate()


@pytest.mark.parametrize("context,bq,bkv,reason", [
    (16, 32, 16, "at least two whole Q tiles"),
    (32, 32, 32, "at least two whole Q tiles"),
    (48, 32, 16, "at least two whole Q tiles"),
    (96, 32, 48, "powers of two"),
    (96, 32, 96, "powers of two"),
    (96, 32, 64, "whole KV tiles"),
])
def test_image_tile_domain_matches_matcher_and_emitter(context, bq, bkv, reason):
    with pytest.raises(NotImplementedError, match=reason):
        image_case(seq_q=2 * context, seq_k=context, per_image_ctx=context, block_q=bq, block_kv=bkv)


@pytest.mark.parametrize("changes,reason", [
    ({"seq_q": 32768}, "signed 16-bit"),
    ({"q_heads": 2048}, "signed 16-bit"),
    ({"seq_k": 1048576}, "KV byte span"),
    ({"mask_kind": "additive_3d", "physical_mask_k": 1048576}, "mask byte span"),
    ({"seq_q": 16 * 65536, "block_q": 16}, "16-bit launch ABI"),
])
def test_fa_indices_rejected_at_public_entry(changes, reason):
    with pytest.raises(ValueError, match=reason):
        active_case(**changes)


def test_fa_signed_query_and_long_kv_boundaries(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    contract = active_case(seq_q=32767, seq_k=524288, q_heads=8, kv_heads=8, logical_head_dim=16, storage_head_dim=16,
                           block_q=16, block_kv=16, scale=True)
    kernel = compile_profile(contract, board=True)
    assert "constexpr int KV_BLOCKS = 32768;" in kernel.asm["rpurc"]
    assert kernel.asm["rpuelf"]


def test_image_tile_and_query_coordinate_limits():
    for changes in ({"block_q": 8}, {"block_kv": 8}):
        with pytest.raises(NotImplementedError, match="powers of two"):
            image_case(**changes)
    with pytest.raises(ValueError, match="signed 16-bit"):
        image_case(seq_q=32768, batch=512)


@pytest.mark.parametrize("block_kv", [16, 32, 48, 96])
def test_image_kv_tile_lowering(tmp_path, monkeypatch, capfd, block_kv):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    contract = image_case(seq_q=192, seq_k=96, per_image_ctx=96, block_kv=16)
    contract = dataclasses.replace(contract, fa=dataclasses.replace(contract.fa, block_kv=block_kv))
    if block_kv in (16, 32):
        assert compile_profile(contract, board=True).asm["rpuelf"]
    else:
        # Exercise native graph recognition independently of the public facade.
        monkeypatch.setattr(RPUProfileContract, "validate", lambda self: None)
        with pytest.raises(RuntimeError):
            compile_profile(contract, board=True)
        assert "Unsupported RPU TTIR pattern" in capfd.readouterr().err


def test_fixed_layout_explicit_default_extents_are_equivalent():
    for preset in FA_PROFILES.values():
        config = dataclasses.replace(preset.fa, physical_seq_q=preset.fa.physical_q,
                                     physical_mask_k=preset.fa.physical_k)
        dataclasses.replace(preset, fa=config).validate()


def test_generic_entry_loads_presets_only_on_request():
    import subprocess
    import sys
    from triton.backends.rpu import profile
    code = """
import sys
import triton.backends.rpu as rpu
rpu.__path__ = [sys.argv[1]]
from triton.backends.rpu import profile
assert "triton.backends.rpu.presets" not in sys.modules
assert callable(profile.fa_profile) and callable(profile.pl_profile)
from triton.backends.rpu import presets
assert profile.FA_PROFILES is presets.FA_PROFILES
assert profile.PL_PROFILES is presets.PL_PROFILES
assert profile.get_fa_profile("packed_a") is presets.FA_PROFILES["packed_a"]
assert profile.get_pl_profile("PL-PACKED-A-PATCH") is presets.PL_PROFILES["PL-PACKED-A-PATCH"]
"""
    subprocess.run([sys.executable, "-c", code, str(Path(profile.__file__).parent)], check=True)


@pytest.mark.parametrize("name", ["packed_a", "packed_b", "packed_c"])
@pytest.mark.parametrize("cores", [1, 2, 4])
def test_packed_fa_rejects_unsupported_core_partitions(name, cores):
    preset = FA_PROFILES[name]
    grid = (preset.grid[0], preset.fa.q_heads // cores, 1)
    contract = dataclasses.replace(preset, cores=cores, grid=grid)
    with pytest.raises(NotImplementedError, match="packed FA layouts require 8 cores"):
        compile_profile(contract, board=True)


@pytest.mark.parametrize("cores", [1, 2, 4, 8])
def test_general_fa_core_partition_validation(cores):
    contract = active_case(cores=cores, q_heads=8, kv_heads=1)
    contract.validate()
    assert contract.launch_grid == (2, 8 // cores, 1)


@pytest.mark.parametrize("changes", [
    {"seq_q": 0},
    {"seq_k": -1},
    {"logical_head_dim": 136},
    {"storage_head_dim": 127},
    {"q_heads": 30},
    {"kv_heads": 3},
    {"cores": 0},
    {"cores": True},
    {"scale": 1},
    {"block_q": 96},
    {"grid": (1, 1, 1)},
    {"grid": (2, 4, 2)},
    {"physical_seq_q": 128},
    {"physical_mask_k": 512},
    {"context_len": 512},
])
def test_illegal_configuration_rejected(changes):
    with pytest.raises((ValueError, TypeError)):
        active_case(**changes)


def test_fa_payload_is_not_silently_routed_to_pl():
    with pytest.raises(TypeError, match="PLFixedTileContract"):
        dataclasses.replace(active_case(), family="parallel_linear").validate()


def test_public_entry_does_not_import_test_helpers():
    import sys
    from triton.backends.rpu import compile as rpu_compile
    assert rpu_compile.compile_flash_attention.__module__ == "triton.backends.rpu.compile"
    assert "pytest" not in Path(rpu_compile.__file__).read_text()
    assert "test_rpu_compile_flashattention" not in sys.modules


def test_unscaled_qk_residual_preserves_bias_and_single_tile_range(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "residual"))
    contract = fa_profile(
        seq_q=16,
        seq_k=16,
        logical_head_dim=16,
        storage_head_dim=16,
        q_heads=1,
        kv_heads=1,
        cores=1,
        block_q=16,
        block_kv=16,
        mask_kind="additive_1d",
        scale=False,
        scalar_kind="total_context",
    )
    kernel = compile_profile(contract, board=True)
    source = kernel.asm["rpurc"]
    assert "S_error += additive_tile" in source
    assert "auto residual_max = ctx.reduce_max<1>(S_error);" in source


def test_generator_active_nomask_graph_and_plan(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(active_case(), board=True)
    assert kernel.asm["rpuelf"]
    text = kernel.asm["ttir"]
    assert "scf.for" in text and text.count("tt.dot") == 2
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend

    def parse(body, name):
        p = tmp_path / (name + ".mlir")
        p.write_text(body)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(p), ctx)
        mod.context = ctx
        return mod

    recognize = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer
    plan = recognize(parse(text, "valid"), {})
    assert rpu._emit_rpurc_from_plan(plan.module)["source"]
    old = "dense<512> : tensor<128x1xi32>"
    assert text.count(old) == 1
    bad = parse(text.replace(old, "dense<256> : tensor<128x1xi32>"), "stride_drift")
    with pytest.raises(RuntimeError):
        recognize(bad, {})
    plan_text = str(plan.module)
    old = "q_head_stride = 128 : i64"
    assert plan_text.count(old) == 1
    bad_plan = parse(plan_text.replace(old, "q_head_stride = 144 : i64"), "plan_drift")
    with pytest.raises(RuntimeError):
        rpu._emit_rpurc_from_plan(bad_plan)


@pytest.mark.parametrize("mask", ["none", "causal"])
def test_single_kv_tile_keeps_graph_proof(tmp_path, monkeypatch, mask):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(active_case(seq_q=128, seq_k=128, block_q=64, mask_kind=mask, scale=True),
                                     board=True)
    assert kernel.asm["rpuelf"]
    text = kernel.asm["ttir"]
    assert "scf.for" not in text and text.count("tt.dot") == 2
    import json
    assert json.loads(kernel.asm["rpuplan"])["emission"]["contract"]["loopless_single_tile"]
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    # A wrong normalization still has the same operation inventory/metadata.
    import re
    assert text.count("arith.divf") == 1
    # Replace with a same-typed numerator, preserving parse validity.
    bad = re.sub(r"arith.divf (%[\w]+), %[\w]+", r"arith.divf \1, \1", text)
    path = tmp_path / "wrong-normalization.mlir"
    path.write_text(bad)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


@pytest.mark.parametrize("changes", [
    {"seq_q": 1, "seq_k": 128, "block_q": 16},
    {"seq_q": 17, "seq_k": 256, "block_q": 16, "block_kv": 64, "q_heads": 16},
    {"seq_q": 16, "seq_k": 32, "block_q": 16, "block_kv": 16, "q_heads": 16},
    {"seq_q": 128, "seq_k": 256, "q_heads": 6, "kv_heads": 3, "cores": 3},
    {"seq_q": 64, "seq_k": 128, "block_q": 64, "q_heads": 32, "kv_heads": 2, "cores": 4},
    {"seq_q": 128, "seq_k": 127, "block_q": 128, "block_kv": 64, "q_heads": 16, "kv_heads": 2, "cores": 8},
    {"seq_q": 33, "seq_k": 65, "block_q": 32, "block_kv": 32, "q_heads": 12, "kv_heads": 2, "cores": 6},
])
def test_parameterized_tile_tail_and_core_graphs(tmp_path, monkeypatch, changes):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(active_case(**changes), board=True)
    assert kernel.asm["rpuelf"]
    assert kernel.asm["ttir"].count("tt.dot") == 2
    import json
    contract = json.loads(kernel.asm["rpuplan"])["emission"]["contract"]
    assert contract["shape"]["seq_q"] == changes["seq_q"]
    assert contract["loops"]["cores"] == changes.get("cores", 8)


@pytest.mark.parametrize("mask", ["none", "causal"])
def test_scale_is_proven_from_ttir(tmp_path, monkeypatch, mask):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(active_case(seq_q=128, seq_k=256, block_q=64, mask_kind=mask, scale=True),
                                     board=True)
    text = kernel.asm["ttir"]
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    old = "dense<0.0883883461>"
    assert text.count(old) == 1
    path = tmp_path / "wrong-scale.mlir"
    path.write_text(text.replace(old, "dense<0.125>"))
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


@pytest.mark.parametrize("q,k,mask", [(1, 1, "none"), (17, 129, "causal")])
def test_k_tail_requires_actual_score_mask(tmp_path, monkeypatch, q, k, mask):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    contract = active_case(seq_q=q, seq_k=k, block_q=16, q_heads=16, mask_kind=mask, scale=True)
    assert contract.fa.kv_cache_capacity == ((k + 127) // 128) * 128
    kernel = compile_flash_attention(contract, board=True)
    text = kernel.asm["ttir"]
    import re
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    # Retain all pointers, launch metadata, dot/reduction counts and types,
    # but make rejected score lanes equal the unmasked scores.
    bad, count = re.subn(r"arith.select (%[\w]+), (%[\w]+), %[\w]+", r"arith.select \1, \2, \2", text)
    assert count >= 1
    path = tmp_path / "missing-score-exclusion.mlir"
    path.write_text(bad)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


def test_public_fa_pipeline_has_no_spurious_failure(tmp_path, monkeypatch, capfd):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=16, seq_k=32, block_q=16, block_kv=16, q_heads=8, kv_heads=2, cores=4, logical_head_dim=32,
                    storage_head_dim=32), board=True)
    assert kernel.asm["rpuelf"]
    assert "error:" not in capfd.readouterr().err


@pytest.mark.parametrize("dim,q,k", [(48, 17, 33), (80, 16, 16)])
def test_padded_dot_columns_require_storage_mask(tmp_path, monkeypatch, dim, q, k):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=q, seq_k=k, block_q=16, block_kv=32, logical_head_dim=dim, storage_head_dim=dim, q_heads=8,
                    kv_heads=2, cores=4), board=True)
    text = kernel.asm["ttir"]
    import re
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    # Preserve address strides and all metadata; widen only the padded-column
    # predicate, so the source would read/write beyond physical D storage.
    old = f"dense<{dim}> : tensor<1x{1 << (dim-1).bit_length()}xi32>"
    assert old in text
    bad = text.replace(old, old.replace(f"<{dim}>", f"<{1 << (dim-1).bit_length()}>"))
    path = tmp_path / "missing-column-bound.mlir"
    path.write_text(bad)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
@pytest.mark.parametrize("q,k", [(1, 1), (17, 33)])
def test_additive_mask_graph_and_bounds(tmp_path, monkeypatch, rank, q, k):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=q, seq_k=k, block_q=16, block_kv=32, logical_head_dim=48, storage_head_dim=48, q_heads=8,
                    kv_heads=2, cores=4, mask_kind=f"additive_{rank}d", scale=True), board=True)
    assert kernel.asm["rpuelf"]
    if k == 1: return
    text = kernel.asm["ttir"]
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    old = "dense<33> : tensor<1x32xi32>"
    assert old in text
    path = tmp_path / "mask-bound-drift.mlir"
    path.write_text(text.replace(old, "dense<34> : tensor<1x32xi32>"))
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


@pytest.mark.parametrize("context,dim,bq,bkv", [(32, 16, 16, 32), (128, 128, 64, 128)])
def test_image_single_kv_block_preserves_head_address(tmp_path, monkeypatch, context, dim, bq, bkv):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    c = fa_profile(seq_q=2 * context, seq_k=context, logical_head_dim=dim, storage_head_dim=dim, q_heads=16,
                   kv_heads=16, block_q=bq, block_kv=bkv, batch=2, per_image_ctx=context, layout="head_image",
                   scalar_kind="image_length")
    kernel = compile_flash_attention(c, board=True)
    text = kernel.asm["ttir"]
    assert "scf.for" not in text and text.count("tt.dot") == 2
    import re
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    # Remove image selection while keeping all metadata and operations.
    bad, count = re.subn(r"arith.divsi (%[\w]+), %c2_i32", r"arith.muli \1, %c2_i32", text)
    assert count == 1
    path = tmp_path / "wrong-image-selection.mlir"
    path.write_text(bad)
    ctx = ir.context()
    ir.load_dialects(ctx)
    rpu.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    with pytest.raises(RuntimeError):
        RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


@pytest.mark.parametrize("logical,storage", [(1, 16), (7, 16), (17, 32)])
def test_logical_dimension_need_not_match_storage_alignment(tmp_path, monkeypatch, logical, storage):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=17, seq_k=33, block_q=16, block_kv=32, logical_head_dim=logical, storage_head_dim=storage,
                    q_heads=8, kv_heads=2, cores=4, scale=True), board=True)
    assert kernel.asm["rpuelf"]


def test_graph_masks_and_online_sum_are_not_metadata_promises(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=128, seq_k=127, block_q=128, block_kv=64, q_heads=16, kv_heads=2, cores=8, scale=False),
        board=True)
    import re
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    text = kernel.asm["ttir"]
    mutations = [
        (r"arith.cmpi slt, (%[\w]+), (%[\w]+) : tensor<128xi32>", r"arith.cmpi sge, \1, \2 : tensor<128xi32>"),
        (r"arith.cmpi slt, (%[\w]+), (%[\w]+) : tensor<64xi32>", r"arith.cmpi sge, \1, \2 : tensor<64xi32>"),
        (r"arith.addf (%[\w]+), (%[\w]+) : tensor<128xf32>", r"arith.subf \1, \2 : tensor<128xf32>"),
        (r"arith.subf (%[\w]+), (%[\w]+) : tensor<128xf32>", r"arith.addf \1, \2 : tensor<128xf32>"),
    ]
    for index, (pattern, replacement) in enumerate(mutations):
        bad, count = re.subn(pattern, replacement, text, count=1)
        assert count == 1
        path = tmp_path / f"semantic-drift-{index}.mlir"
        path.write_text(bad)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        mod.context = ctx
        with pytest.raises(RuntimeError):
            RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(mod, {})


def test_image_plan_cannot_change_tile_carry(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    c = fa_profile(seq_q=128, seq_k=64, logical_head_dim=48, storage_head_dim=48, q_heads=16, kv_heads=16, block_q=32,
                   block_kv=32, batch=2, per_image_ctx=64, layout="head_image", scalar_kind="image_length")
    kernel = compile_flash_attention(c, board=True)
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend

    def parse(text, name):
        path = tmp_path / (name + ".mlir")
        path.write_text(text)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        mod.context = ctx
        return mod

    plan = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(parse(kernel.asm["ttir"], "good"), {})
    text = str(plan.module)
    assert text.count('tile_carry = "f16"') == 1
    with pytest.raises(RuntimeError):
        rpu._emit_rpurc_from_plan(parse(text.replace('tile_carry = "f16"', 'tile_carry = "f32"'), "bad-precision"))


@pytest.mark.parametrize("k,mask", [(96, "none"), (257, "causal")])
def test_large_tile_schedule_preserves_logical_contract(tmp_path, monkeypatch, k, mask):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    contract = active_case(seq_q=129 if k > 129 else 32, seq_k=k, block_q=128, block_kv=128, q_heads=16, kv_heads=2,
                           cores=8, logical_head_dim=256, storage_head_dim=256, mask_kind=mask, scale=False)
    kernel = compile_flash_attention(contract, board=True)
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend

    def parse(text, name):
        path = tmp_path / (name + ".mlir")
        path.write_text(text)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        mod.context = ctx
        return mod

    plan = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(parse(kernel.asm["ttir"], "ttir"), {})
    text = str(plan.module)
    assert 'scheduled_k_block = 64' in text
    assert contract.fa.block_kv == 128 and contract.fa.kv_cache_capacity % 128 == 0
    assert kernel.asm["rpuelf"]
    with pytest.raises(RuntimeError):
        rpu._emit_rpurc_from_plan(
            parse(text.replace('scheduled_k_block = 64', 'scheduled_k_block = 128'), "bad-schedule"))


def test_qk_materialization_cannot_silently_drop_residual(tmp_path, monkeypatch):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=1, seq_k=65, block_q=16, block_kv=32, logical_head_dim=48, storage_head_dim=48, q_heads=1,
                    kv_heads=1, cores=1, scale=False), board=True)
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend

    def parse(text, name):
        path = tmp_path / (name + ".mlir")
        path.write_text(text)
        ctx = ir.context()
        ir.load_dialects(ctx)
        rpu.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        mod.context = ctx
        return mod

    plan = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(parse(kernel.asm["ttir"], "ttir"), {})
    text = str(plan.module)
    assert 'qk_materialization = "f16_residual"' in text
    with pytest.raises(RuntimeError):
        rpu._emit_rpurc_from_plan(
            parse(text.replace('qk_materialization = "f16_residual"', 'qk_materialization = "f16"'), "lost-residual"))


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
def test_additive_full_tiles_compile(tmp_path, monkeypatch, rank):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = compile_flash_attention(
        active_case(seq_q=128, seq_k=256, block_q=32, block_kv=64, logical_head_dim=48, storage_head_dim=48, q_heads=8,
                    kv_heads=2, cores=4, mask_kind=f"additive_{rank}d", scale=True), board=True)
    assert kernel.asm["rpuelf"] and kernel.asm["ttir"]


@pytest.mark.parametrize("contract,error,message", [
    (None, TypeError, "expected RPUProfileContract"),
    (RPUProfileContract(family="unknown"), ValueError, "unknown RPU family"),
    (RPUProfileContract(), TypeError, "requires FAConfig"),
    (dataclasses.replace(active_case(), grid=(0, 1, 1)), ValueError, "positive integer"),
    (dataclasses.replace(active_case(), dtype="fp32"), NotImplementedError, "fp16"),
])
def test_unified_entry_rejects_invalid_contract(contract, error, message):
    with pytest.raises(error, match=message):
        compile_profile(contract)


def test_unified_entry_rejects_invalid_board_flag():
    with pytest.raises(ValueError, match="board must be a boolean"):
        compile_profile(active_case(), board=1)


def test_pl_dispatch_compiles_the_existing_fp16_contract(tmp_path, monkeypatch):
    from triton.backends.rpu.contract import PLFixedTileContract
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    pl = PLFixedTileContract(321, 144, 1024, 8, "row", "fp16", 320, 128)
    contract = RPUProfileContract.from_pl(pl)
    assert contract.grid == (2, 2, 8)
    with pytest.raises(ValueError, match="flash_attention contract"):
        compile_flash_attention(contract, board=True)
    with pytest.raises(ValueError, match="launch"):
        compile_profile(dataclasses.replace(contract, grid=(1, 1, 8)))
    with pytest.raises(TypeError, match="PL payload"):
        compile_profile(dataclasses.replace(active_case(), pl=pl))
    kernel = compile_profile(contract, board=True)
    assert "tt.dot" in kernel.asm["ttir"]
    assert "dot_fp32_half_carry" in kernel.asm["rpuplan"]
    assert kernel.asm["rpuelf"]


@pytest.mark.parametrize("m,n,k,cores,partition,bias,grid", [
    (321, 144, 1024, 8, "row", False, (2, 2, 8)),
    (17, 48, 112, 3, "col", True, (1, 1, 3)),
])
def test_pl_profile_matches_from_pl(tmp_path, monkeypatch, m, n, k, cores, partition, bias, grid):
    from triton.backends.rpu.profile import pl_profile
    from triton.backends.rpu.contract import PLFixedTileContract
    require_rpu_toolchain()
    params = dict(m=m, n=n, k=k, cores=cores, partition=partition, tile_m=320, tile_n=128, bias=bias)
    old = RPUProfileContract.from_pl(PLFixedTileContract(weight_dtype="fp16", **params))
    new = pl_profile(**params)
    assert old == new and old.grid == new.grid == grid
    with pytest.raises(ValueError):
        pl_profile(**dict(params, cores=0))
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "old"))
    a = compile_profile(old, board=True)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "new"))
    b = compile_profile(new, board=True)
    for stage in ("ttir", "rpuplan", "rpurc", "rpuelf"):
        assert a.asm[stage] and a.asm[stage] == b.asm[stage], stage


def test_unified_pl_rejects_other_precision_contracts():
    from triton.backends.rpu.contract import PLFixedTileContract
    with pytest.raises(TypeError, match="PLFixedTileContract"):
        RPUProfileContract.from_pl(None)
    with pytest.raises(NotImplementedError, match="FP16"):
        PLFixedTileContract(288, 128, 1024, 8, "row", "int8", 288, 128)


@pytest.mark.parametrize("name", list(FA_PROFILES))
def test_unified_entry_matches_legacy_fa_artifacts(tmp_path, monkeypatch, name):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    profile = FA_PROFILES[name]
    # Independent caches force both public entrypoints through real compilation.
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "legacy"))
    legacy = compile_flash_attention(profile, board=True)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "unified"))
    unified = compile_profile(profile, board=True)
    for stage in ("ttir", "rpuplan", "rpurc", "rpuelf"):
        assert unified.asm[stage]
        assert unified.asm[stage] == legacy.asm[stage], (name, stage)


@pytest.mark.parametrize("name", [
    "PL-PACKED-C-O",
    "PL-PACKED-C-DOWN",
    "PL-PACKED-C-QKV",
    "PL-PACKED-C-GATEUP",
    "PL-PACKED-C-COL-K32-BIAS",
    "PL-PACKED-C-COL-N32-BIAS",
    "PL-PACKED-B-QKV",
    "PL-PACKED-B-O",
    "PL-PACKED-B-GATEUP",
    "PL-PACKED-B-DOWN",
    "PL-PACKED-A-PATCH",
    "PL-PACKED-A-QKV",
    "PL-PACKED-A-O",
    "PL-PACKED-A-FC1",
    "PL-PACKED-A-FC2",
    "PL-PACKED-A-PROJECTOR",
])
def test_packed_pl_presets_keep_the_accepted_arithmetic(name):
    from triton.backends.rpu.profile import get_pl_profile
    contract = get_pl_profile(name)
    contract.validate()
    assert contract.dtype == "fp16" and contract.pl.accumulation == "full_f32"
    assert contract.pl.k_panel == 128
    assert contract.grid == contract.pl.grid
    assert contract.launch_grid == (contract.grid[0], contract.grid[1], 1)
    assert contract.pl.source_attributes()[(0, )][0] == ["tt.rpu.pl_profile", 2]
    with pytest.raises(ValueError, match="launch"):
        dataclasses.replace(contract, grid=(contract.grid[0] + 1, contract.grid[1], contract.grid[2])).validate()


def test_full_k_pl_geometry_and_rounding_are_not_silently_changed():
    from triton.backends.rpu.profile import pl_profile
    base = dict(m=17, n=96, k=160, tile_m=64, tile_n=48, partition="col", cores=1)
    contract = pl_profile(**base, accumulation="full_f32")
    assert contract.grid == (2, 1, 1)
    assert contract.pl.to_dict()["output_boundary"] == "per_core_column_slice"
    for change in ({"tile_m": 31}, {"k_panel": 64}, {"k": 65536}):
        with pytest.raises(ValueError):
            pl_profile(**dict(base, accumulation="full_f32", **change))
    with pytest.raises(ValueError, match="packed-weight tile"):
        pl_profile(**base, accumulation="panel_half_carry")


@pytest.mark.parametrize("family", ["fa", "pl"])
def test_public_contract_rejects_duplicate_core_dispatch(family):
    from triton.backends.rpu.profile import get_fa_profile, get_pl_profile
    contract = get_fa_profile("packed_a") if family == "fa" else get_pl_profile("PL-PACKED-A-O")
    contract.validate_launch(cores=contract.cores, grid=contract.launch_grid)
    with pytest.raises(ValueError, match="launch requires"):
        contract.validate_launch(cores=1, grid=contract.launch_grid)
    with pytest.raises(ValueError, match="launch requires"):
        contract.validate_launch(cores=contract.cores, grid=(*contract.launch_grid[:2], contract.cores))
