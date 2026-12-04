# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Launcher metadata shared by Python routing and native SDK-stub tests."""


def metadata(*, effects=None, graph=None):
    return (0, 0, 0, 1, 1, 1, "kernel", effects, graph)
