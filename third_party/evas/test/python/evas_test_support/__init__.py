# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Shared EVAS test data and source paths; importing this package needs no Triton."""

from pathlib import Path

EVAS_ROOT = Path(__file__).resolve().parents[3]
FLAGTREE_ROOT = EVAS_ROOT.parents[1]
BACKEND_ROOT = EVAS_ROOT / "backend"
TEST_ROOT = EVAS_ROOT / "test"
