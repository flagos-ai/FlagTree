import json

import pytest

from _rpu_env import make_ast_source, require_rpu_toolchain
from triton.backends.rpu.profile import FA_PROFILES, get_fa_profile
from triton.backends.rpu.compile import compile_flash_attention

PACKED_FA_PROFILES = {name: p for name, p in FA_PROFILES.items() if p.fa.layout.startswith("packed_")}


@pytest.mark.parametrize("name", sorted(PACKED_FA_PROFILES))
@pytest.mark.parametrize("board", [False, True])
def test_parameterized_family_compiles_each_profile(tmp_path, monkeypatch, name, board):
    require_rpu_toolchain()
    monkeypatch.setenv("TRITON_RPU_ACTIVE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / name))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    profile = get_fa_profile(name)
    contract = profile.fa
    compiled = compile_flash_attention(profile, board=board)
    plan = json.loads(compiled.asm["rpuplan"])
    assert plan["pattern"] == "flashattention"
    assert plan["shape"]["profile"] == contract.kernel_profile
    assert len(compiled.asm["rpuelf"]) > 0
    if board:
        return  # Same TTIR gates; separately compile the real board ABI branch.
    # Verify the compatibility path still recognizes mathematics, and that
    # canonical scheduling aliases cannot drift from the reviewed PACKED plan.
    from triton._C.libtriton import ir, rpu
    from triton.backends.rpu.compiler import RPUBackend

    def parse(body, tag):
        path = tmp_path / (tag + '.mlir')
        path.write_text(body)
        context = ir.context()
        ir.load_dialects(context)
        rpu.load_dialects(context)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        return module

    recognize = RPUBackend._make_rpuplan_stage_from_mlir_module_via_recognizer
    text = compiled.asm['ttir']
    positive = recognize(parse(text, 'valid'), {})
    assert rpu._emit_rpurc_from_plan(positive.module)['source']
    for old, new in [
        (f'tt.rpu.fa_head_dim = {contract.storage_head_dim} : i32',
         f'tt.rpu.fa_head_dim = {contract.storage_head_dim+16} : i32'),
        ('arith.divf ', 'arith.mulf '),
    ]:
        assert text.count(old) == 1
        module = parse(text.replace(old, new), 'invalid_graph')
        with pytest.raises(RuntimeError):
            recognize(module, {})
    plan_text = str(positive.module)
    old = f'q_block = {contract.block_q} : i64'
    assert plan_text.count(old) == 1
    module = parse(plan_text.replace(old, f'q_block = {contract.block_q+16} : i64'), 'invalid_plan')
    with pytest.raises(RuntimeError):
        rpu._emit_rpurc_from_plan(module)
