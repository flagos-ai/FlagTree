import json
import os
import math
from pathlib import Path

import pytest

from _rpu_env import make_ast_source, require_rpu_toolchain
from triton.backends.rpu.profile import fa_profile
from triton.backends.rpu.compile import compile_flash_attention


def test_minibatch_storage_mask_scale_graph(tmp_path, monkeypatch):
    import re
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    compiled = _compile('fa_univ_vctxlen_minibatch', tmp_path / 'positive', monkeypatch)
    text = compiled.asm['ttir']

    def parse(body, name):
        path = tmp_path / (name + '.mlir')
        path.write_text(body)
        context = ir.context()
        ir.load_dialects(context)
        rpu.load_dialects(context)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        return module

    recognize = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer
    positive = recognize(parse(text, 'valid'), {})
    assert rpu._emit_rpurc_from_plan(positive.module)['source']
    unmasked, count = re.subn(r'(tt.store %[^,]+, %[^,]+), %[^ :]+( :)', r'\1\2', text)
    assert count == 1
    module = parse(unmasked, 'unmasked_store')
    with pytest.raises(RuntimeError):
        recognize(module, {})
    replacements = [
        ('dense<80> : tensor<1x128xi32>', 'dense<128> : tensor<1x128xi32>'),
        ('dense<256> : tensor<128xi32>', 'dense<768> : tensor<128xi32>'),
        ('dense<0.117851131>', 'dense<0.088388346>'),
        ('arith.muli %pid_h, %c768_i32', 'arith.addi %pid_h, %c768_i32'),
    ]
    for index, (old, new) in enumerate(replacements):
        assert text.count(old) == 1, old
        module = parse(text.replace(old, new), f'drift_{index}')
        with pytest.raises(RuntimeError):
            recognize(module, {})
    plan = str(positive.module)
    for field, value in [('storage_head_dim', 80), ('q_head_stride', 80), ('kv_head_stride', 61440),
                         ('image_batch_count', 3)]:
        old = f'{field} = {value} : i64'
        assert plan.count(old) == (3 if field == 'image_batch_count' else 1), field
        module = parse(plan.replace(old, f'{field} = {value+1} : i64'), field)
        with pytest.raises(RuntimeError):
            rpu._emit_rpurc_from_plan(module)


def test_dp_pointer_strides_are_graph_checked(tmp_path, monkeypatch):
    """Wrong pointers with unchanged profile metadata must not lower."""
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend
    compiled = _compile('fa_univ_dp', tmp_path / 'positive', monkeypatch)
    contract = json.loads(compiled.asm['rpuplan'])['emission']['contract']['shape']
    assert (contract['storage_head_dim'], contract['q_head_stride'], contract['kv_head_stride']) == (128, 128, 65536)
    text = compiled.asm['ttir']

    def recognize(body, name):
        path = tmp_path / (name + '.ttir')
        path.write_text(body)
        context = ir.context()
        ir.load_dialects(context)
        rpu.load_dialects(context)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        return RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(module, {})

    # The unchanged graph is a real positive before any mutation is tested.
    positive = recognize(text, 'valid')
    assert rpu._emit_rpurc_from_plan(positive.module)['source']
    replacements = [
        ('dense<256> : tensor<128x1xi32>', 'dense<128> : tensor<128x1xi32>'),
        ('dense<128> : tensor<128x1xi32>', 'dense<64> : tensor<128x1xi32>'),
        ('arith.muli %pid_h,', 'arith.addi %pid_h,'),
    ]
    for index, (old, new) in enumerate(replacements):
        assert text.count(old) == 1, (index, old)
        with pytest.raises(RuntimeError):
            recognize(text.replace(old, new), f'bad_stride_{index}')
    plan_text = str(positive.module)
    for field, value in [('storage_head_dim', 128), ('q_head_stride', 128), ('kv_head_stride', 65536)]:
        old = f'{field} = {value} : i64'
        assert plan_text.count(old) == 1, field
        path = tmp_path / (field + '.mlir')
        path.write_text(plan_text.replace(old, f'{field} = {value+16} : i64'))
        context = ir.context()
        ir.load_dialects(context)
        rpu.load_dialects(context)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        with pytest.raises(RuntimeError):
            rpu._emit_rpurc_from_plan(module)


# Explicit configurations exercise the generic layout and scalar contracts.
TEST_PROFILES = {
    "univ_dp":
    fa_profile(seq_q=512, seq_k=512, logical_head_dim=128, storage_head_dim=128, q_heads=16, kv_heads=8, block_q=128,
               block_kv=128, mask_kind="causal", scale=False, context_len=512),
    "univ_vctxlen":
    fa_profile(seq_q=128, seq_k=256, logical_head_dim=128, storage_head_dim=128, q_heads=32, kv_heads=8, block_q=64,
               block_kv=128, mask_kind="causal", context_len=256, scalar_kind="total_context"),
    "univ_vctxlen_minibatch":
    fa_profile(seq_q=768, seq_k=256, logical_head_dim=72, storage_head_dim=80, q_heads=16, kv_heads=16, block_q=128,
               block_kv=128, batch=3, context_len=256, per_image_ctx=256, layout="head_image",
               scalar_kind="image_length"),
}

PROFILE_CASES = {
    "fa_" + name:
    dict(
        seq_q=p.fa.seq_q,
        seq_k=p.fa.seq_k,
        head_dim=p.fa.storage_head_dim,
        physical_head_dim=p.fa.tile_head_dim,
        block_q=p.fa.block_q,
        block_kv=p.fa.block_kv,
        kv_prepacked=1,
    )
    for name, p in TEST_PROFILES.items()
}


def test_board_mode_is_explicit_and_cache_distinct(monkeypatch):
    from triton.backends.rpu.compiler import RPUBackend, RPUOptions
    simulation = RPUOptions()
    board = RPUOptions(rpu_board=True)
    assert simulation.hash() != board.hash()
    assert "-DRPU_BOARD=1" not in RPUBackend._compiler_command(simulation)
    assert "-DRPU_BOARD=1" in RPUBackend._compiler_command(board)
    with pytest.raises(ValueError, match="boolean"):
        RPUBackend._compiler_command(RPUOptions(rpu_board="false"))


def _compile(profile, tmp_path, monkeypatch, *, board=False):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / profile))
    return compile_flash_attention(TEST_PROFILES[profile.removeprefix("fa_")], board=board)


@pytest.mark.parametrize("profile", list(PROFILE_CASES))
def test_fa_univ_parameterized_family_emits_fresh_dsl_artifacts(profile, tmp_path, monkeypatch):
    kernel = _compile(profile, tmp_path, monkeypatch)
    artifact_root = os.environ.get("FA_UNIV_ARTIFACT_DIR")
    if artifact_root:
        out_dir = Path(artifact_root) / profile
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, value in kernel.asm.items():
            path = out_dir / name
            if isinstance(value, (bytes, bytearray)):
                path.with_suffix(path.suffix + ".bin").write_bytes(bytes(value))
            else:
                path.with_suffix(path.suffix + ".txt").write_text(str(value))
    plan = json.loads(kernel.asm["rpuplan"])
    c = PROFILE_CASES[profile]
    assert plan["pattern"] == "flashattention"
    contract = plan["emission"]["contract"]
    assert contract["profile"] == profile
    assert contract["shape"]["seq_q"] == c["seq_q"]
    assert contract["shape"]["seq_k"] == c["seq_k"]
    assert contract["shape"]["head_dim"] == c["head_dim"]
    assert contract["shape"]["physical_head_dim"] == c["physical_head_dim"]
    expected_scalar = {
        "fa_univ_dp": "s_qry_acc",
        "fa_univ_vctxlen": "context_len",
        "fa_univ_vctxlen_minibatch": "per_image_ctx",
    }[profile]
    assert contract["abi"]["signature"].split(",")[5] == expected_scalar
    assert contract["layout"]["window"]["kv_prepacked"] == bool(c["kv_prepacked"])
    assert "tt.dot" in kernel.asm["ttir"] and kernel.asm["ttir"].count("tt.dot") == 2
    assert "scf.for" in kernel.asm["ttir"]
    rc = kernel.asm["rpurc"]
    assert "rpu-required-grid" in rc
    if profile == "fa_univ_vctxlen":
        from triton._C.libtriton import ir, rpu
        from triton.backends.rpu.compiler import RPUBackend
        text = kernel.asm['ttir']
        assert rc.count('((int)context_len - (int)SEQ_Q)') == 2
        old = 'arith.subi %scalar, %c128_i32 : i32'
        assert text.count(old) == 1

        def parse(body, name):
            path = tmp_path / (name + '.ttir')
            path.write_text(body)
            context = ir.context()
            ir.load_dialects(context)
            rpu.load_dialects(context)
            module = ir.parse_mlir_module(str(path), context)
            module.context = context
            return module

        positive = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(parse(text, 'context_valid'), {})
        assert rpu._emit_rpurc_from_plan(positive.module)['source']
        for name, new in [('old_offset', 'arith.subi %scalar, %c0_i32 : i32'),
                          ('wrong_sign', 'arith.addi %scalar, %c128_i32 : i32')]:
            # Parse outside the rejection assertion: malformed test IR is not
            # evidence that the recognizer rejected a semantic mutation.
            module = parse(text.replace(old, new), name)
            with pytest.raises(RuntimeError):
                RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(module, {})
        rejected = f'dense<0xFF800000> : tensor<{c["block_q"]}x{c["block_kv"]}xf32>'
        assert text.count(rejected) == 1
        module = parse(text.replace(rejected, rejected.replace('0xFF800000', '0.000000e+00')), 'zero_mask')
        with pytest.raises(RuntimeError):
            RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer(module, {})
        plan_text = str(positive.module)
        assert 'context_len = 256 : i64' in plan_text
        invalid = parse(plan_text.replace('context_len = 256 : i64', 'context_len = 128 : i64'), 'bad_context_plan')
        with pytest.raises(RuntimeError):
            rpu._emit_rpurc_from_plan(invalid)
    if profile == "fa_univ_vctxlen_minibatch":
        assert "explicit KV layout" in rc
        assert "image_idx" in rc
        assert "PER_IMAGE_CTX" in rc
    else:
        assert rc.count("!LOOPLESS_SINGLE_TILE && KV_BLOCKS == 1") == 2
        assert "KVCacheK" in rc and "KVCacheV" in rc
    assert len(kernel.asm["rpuelf"]) > 0
