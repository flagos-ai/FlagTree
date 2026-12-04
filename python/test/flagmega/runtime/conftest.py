# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT

import os

import pytest


@pytest.fixture(scope='module')
def fresh_tp4_device_group():
    import torch
    import torch.distributed as dist

    device = f"cuda:{os.environ['LOCAL_RANK']}"
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('requires SM90')
    dist.init_process_group('gloo')
    yield device
    dist.destroy_process_group()
