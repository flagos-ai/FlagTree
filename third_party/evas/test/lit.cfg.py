# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""config for llvm lit test"""

import lit.formats
from lit.llvm import llvm_config
import os

config.name = "FlagTree-EVAS"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [
    ".mlir",
]
config.test_source_root = os.path.join(os.path.dirname(__file__), "lit")
config.test_exec_root = config.CMAKE_CURRENT_BINARY_DIR

config.excludes = []
llvm_config.use_default_substitutions()
llvm_config.with_environment("PATH", [config.evas_tools_dir, config.llvm_tools_dir], append_path=True)
