# ruff: noqa: F821
import os

import lit.formats
from lit.llvm import llvm_config

config.name = "TRITON-HCU"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir", ".ll"]
config.test_source_root = os.path.dirname(__file__)
config.excludes = ["Inputs", "lib"]
if not config.pipeline_enhance:
    config.excludes.extend(["pipeline-index-prefetch.mlir", "pipeline-merge-duplicate-loads.mlir"])

llvm_config.with_system_environment(["HOME", "TMP", "TEMP"])
llvm_config.with_environment("FILECHECK_OPTS", "--enable-var-scope")
tool_dirs = [
    os.path.join(config.triton_obj_root, "third_party", "hcu", "bin"),
    os.path.join(config.triton_obj_root, "bin"),
    config.llvm_tools_dir,
    config.llvm_lib_bin_dir,
]
llvm_config.with_environment("PATH", tool_dirs, append_path=True)
llvm_config.add_tool_substitutions(["triton-opt", "FileCheck"], tool_dirs)
