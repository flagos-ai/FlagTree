# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT


def pytest_configure(config):
    config.addinivalue_line("markers", "multi_gpu: requires execution across multiple physical GPUs")
