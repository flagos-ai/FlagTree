# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Optional developer tests; put the EVAS build's bin directory on PATH."""

import json
import shutil
import subprocess

import pytest
from evas_test_support.frontend import FRONTEND_CASES, add_kernel, atomic_kernel, compile_frontend


@pytest.fixture
def frontend_tool():
    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH to run CLI tests")
    return tool


def run_cli(ttir, tool, tmp_path, *, local=False):
    source, output = tmp_path / "cli-input.mlir", tmp_path / "cli-output.mlir"
    access = tmp_path / "cli-access.json"
    source.write_text(ttir)
    pipeline = (f"evas-export-local-access{{output={access}}}," if local else "") + "triton-to-evas"
    result = subprocess.run([tool, str(source), f"--pass-pipeline=builtin.module({pipeline})", "-o",
                             str(output)], capture_output=True, text=True)
    return result, output, access


CLI_CASES = [
    case for case in FRONTEND_CASES if case[0].__name__ in {
        "add_kernel", "modular_pointer_kernel", "integer_scan_kernel", "matmul_kernel", "topk_kernel",
        "scalar_load_condition_kernel"
    }
]


@pytest.mark.parametrize("fn,signature,constexprs,expected", CLI_CASES, ids=[case[0].__name__ for case in CLI_CASES])
def test_cli_jit_to_linalg(fn, signature, constexprs, expected, tmp_path, frontend_tool):
    ttir, lowered, metadata = compile_frontend(fn, signature, constexprs, tmp_path)
    assert expected in lowered
    result, output, _ = run_cli(ttir, frontend_tool, tmp_path)
    assert result.returncode == 0, result.stderr
    assert output.read_text().strip() == lowered.strip()


def test_cli_access_metadata(tmp_path, frontend_tool):
    ttir, lowered, metadata = compile_frontend(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"},
                                               {"BLOCK": 64}, tmp_path)
    assert metadata["local_access"]["abi"]
    result, output, access = run_cli(ttir, frontend_tool, tmp_path, local=True)
    assert result.returncode == 0, result.stderr
    assert output.read_text().strip() == lowered.strip()
    assert json.loads(access.read_text()) == {k: v for k, v in metadata["local_access"].items() if k != "abi"}


@pytest.mark.parametrize("prefix,suffix", [
    ("expand-tt-ops,ev-fix-bitcast-ptr-analysis,ev-normalize-triton-patterns,", ""),
    ("", ",ev-lower-byte-buffer-views,ev-eliminate-transpose,ev-verify-pointer-boundary"),
])
def test_cli_transform_composition_matches_jit(tmp_path, frontend_tool, prefix, suffix):
    # Independent pass registration and the shared pipeline use the same EVAS
    # factories. Reapplying these normalizations must preserve the JIT result.
    ttir, lowered, _ = compile_frontend(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"},
                                        {"BLOCK": 64}, tmp_path)
    source = tmp_path / "composed.mlir"
    source.write_text(ttir)
    result = subprocess.run(
        [frontend_tool, str(source), f"--pass-pipeline=builtin.module({prefix}triton-to-evas{suffix})"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == lowered.strip()


def test_cli_atomic_reports_unsupported(tmp_path, frontend_tool):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        compile_frontend(atomic_kernel, {"out": "*fp32"}, {}, tmp_path)
    result, _, _ = run_cli((tmp_path / "atomic_kernel.ttir").read_text(), frontend_tool, tmp_path)
    assert result.returncode != 0
    assert "EVAS FLIR does not support atomic operations yet" in result.stderr


@pytest.mark.parametrize("sink", ["store", "if", "for", "pointer"])
def test_expand_shared_arithmetic_graph(tmp_path, frontend_tool, sink):
    # Thirty reconvergent layers have only 90 operations but billions of use
    # paths. Reachability must visit values once, while preserving scalar
    # conditions, loop bounds and pointer offsets.
    element = "f32" if sink in ("store", "if") else "i32"
    add, mul = ("addf", "mulf") if element == "f32" else ("addi", "muli")
    lines = [
        "module {",
        f"  tt.func @shared_graph(%input: !tt.ptr<{element}>, %output: !tt.ptr<{element}>, %offset: i32) {{",
        f"    %ptr = tt.addptr %input, %offset : !tt.ptr<{element}>, i32",
        f"    %v0 = tt.load %ptr : !tt.ptr<{element}>",
    ]
    for index in range(30):
        lines.extend([
            f"    %a{index} = arith.{add} %v{index}, %v{index} : {element}",
            f"    %b{index} = arith.{mul} %v{index}, %v{index} : {element}",
            f"    %v{index + 1} = arith.{add} %a{index}, %b{index} : {element}",
        ])
    if sink == "store":
        lines.append("    tt.store %output, %v30 : !tt.ptr<f32>")
    elif sink == "if":
        lines.extend([
            "    %zero = arith.constant 0.0 : f32",
            "    %condition = arith.cmpf ogt, %v30, %zero : f32",
            "    scf.if %condition {",
            "      tt.store %output, %v30 : !tt.ptr<f32>",
            "      scf.yield",
            "    }",
        ])
    elif sink == "for":
        lines.extend([
            "    %zero = arith.constant 0 : i32",
            "    %one = arith.constant 1 : i32",
            "    scf.for %index = %zero to %v30 step %one : i32 {",
            "      tt.store %output, %index : !tt.ptr<i32>",
            "      scf.yield",
            "    }",
        ])
    else:
        lines.extend([
            "    %target = tt.addptr %output, %v30 : !tt.ptr<i32>, i32",
            "    tt.store %target, %offset : !tt.ptr<i32>",
        ])
    lines.extend(["    tt.return", "  }", "}"])
    source = tmp_path / "shared-graph.mlir"
    output = tmp_path / "expanded.mlir"
    source.write_text("\n".join(lines) + "\n")
    result = subprocess.run(
        [frontend_tool, str(source), "--expand-tt-ops", "-o",
         str(output)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    if sink in ("if", "for"):
        assert f"scf.{sink}" in output.read_text()
