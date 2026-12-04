# Relocatable lit entry for Iluvatar MLIR tests.
# triton-opt and FileCheck are picked up from PATH, the same way test_triton.sh
# launches this suite.

import os
import sys

this_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))

config.triton_obj_root = repo_root
config.llvm_src_root = ""
config.llvm_obj_root = ""
config.llvm_tools_dir = ""
config.llvm_lib_dir = ""
config.llvm_shlib_dir = ""
config.llvm_shlib_ext = ""
config.llvm_exe_ext = ""
config.lit_tools_dir = ""
config.mlir_binary_dir = ""
config.python_executable = sys.executable
config.enable_bindings_python = 0
config.flagtree_common_ir_enabled = 0

import lit.llvm

lit.llvm.initialize(lit_config, config)
lit_config.load_config(config, os.path.join(this_dir, "lit.cfg.py"))
