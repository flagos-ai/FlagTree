# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Isolated SDK-script environments, without downloading Python packages."""

import sys
import venv

import pytest


@pytest.fixture
def python_venv(tmp_path):
    if not ((3, 10) <= sys.version_info[:2] <= (3, 14)):
        pytest.skip("Packaging tests require a Python 3.10-3.14 test interpreter")
    directory = tmp_path / "environment with spaces"
    # Reuse only the test runner's build tools; never modify its environment.
    venv.EnvBuilder(system_site_packages=True, with_pip=False, symlinks=True).create(directory)
    return directory
