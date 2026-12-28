# -*- Python -*-
# ruff: noqa: F821

import os

import lit.formats
from lit.llvm import llvm_config
from lit.llvm.subst import ToolSubst

config.name = "TRITON-ILUVATAR"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".ll"]

if getattr(config, "flagtree_common_ir_enabled", False):
    config.available_features.add("flagtree-common-ir")

config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.test_source_root
config.substitutions.append(("%PATH%", config.environment["PATH"]))
config.substitutions.append(("%shlibdir", config.llvm_shlib_dir))
config.substitutions.append(("%shlibext", config.llvm_shlib_ext))

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])

# C++ test helpers live next to the MLIR tests and are not lit inputs.
config.excludes = ["Inputs", "Examples", "lib", "CMakeLists.txt", "README.txt", "LICENSE.txt"]

config.triton_tools_dir = os.path.join(config.triton_obj_root, "bin")
config.filecheck_dir = os.path.join(config.triton_obj_root, "bin", "FileCheck")
config.environment["FILECHECK_OPTS"] = "--enable-var-scope"

tool_dirs = [config.triton_tools_dir, config.llvm_tools_dir, config.filecheck_dir]
for d in tool_dirs:
    if d:
        llvm_config.with_environment("PATH", d, append_path=True)

llvm_config.add_tool_substitutions([
    "triton-opt",
    "triton-llvm-opt",
    "mlir-translate",
    "llc",
    ToolSubst("%PYTHON", config.python_executable, unresolved="ignore"),
], tool_dirs)

if config.mlir_binary_dir:
    llvm_config.with_environment("PYTHONPATH", [
        os.path.join(config.mlir_binary_dir, "python_packages", "triton"),
    ], append_path=True)
