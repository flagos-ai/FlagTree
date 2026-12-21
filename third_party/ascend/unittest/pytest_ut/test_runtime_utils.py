# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from triton.backends.ascend import utils


def test_get_logger():
    logger = utils.get_logger("test_utils", "INFO")
    assert logger.level == logging.INFO


def test_get_ascend_arch_from_env(monkeypatch):
    monkeypatch.setenv("TRITON_ASCEND_ARCH", "Ascend910_9599")
    result = utils.get_ascend_arch_from_env()
    assert result == "Ascend910_9599"


@pytest.fixture
def unloaded_kernel(monkeypatch):
    from triton.backends.ascend import driver
    from triton.compiler import compiler

    monkeypatch.delenv("TRITON_COMPILE_ONLY", raising=False)
    monkeypatch.delenv("TRITON_REGISTER_TENSOR_MSPROF", raising=False)
    active = Mock(launcher_cls=driver.NPULauncher)
    active.utils.get_arch.return_value = "Ascend910B4"
    active.utils.load_binary.return_value = (1, 2, 0, 0, 0)
    active.get_current_target.return_value = SimpleNamespace(warp_size=0)
    monkeypatch.setattr(compiler.driver, "_active", active)
    monkeypatch.setattr(compiler, "max_shared_mem", lambda _: 1)
    kernel = compiler.CompiledKernel.__new__(compiler.CompiledKernel)
    kernel.module = kernel.function = kernel._run = None
    kernel.src = SimpleNamespace(signature={})
    kernel.kernel = b"binary"
    kernel.metadata = SimpleNamespace(arch="Ascend910B4", mix_mode="aiv", shared=1, kernel_name="test", num_warps=1)
    kernel.name = kernel.metadata.kernel_name
    kernel.metadata_group = {}
    kernel.hash = "test"
    return kernel, active


@pytest.mark.parametrize("compiled,physical", [
    ("Ascend910B4", "Ascend910_9579"),
    ("Ascend910_9599", "Ascend910_9391"),
    ("Ascend950PR_9579", "Ascend910_9391"),
])
def test_launcher_rejects_incompatible_binary(unloaded_kernel, compiled, physical):
    kernel, active = unloaded_kernel
    kernel.metadata.arch = compiled
    active.utils.get_arch.return_value = physical
    with pytest.raises(RuntimeError, match=f"{compiled}.*{physical}"):
        kernel.run()
    active.utils.load_binary.assert_not_called()
    assert kernel._run is None


def test_compile_only_does_not_cache_launcher(monkeypatch, unloaded_kernel):
    from triton.backends.ascend import driver

    kernel, active = unloaded_kernel
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "1")
    monkeypatch.setattr(driver, "get_cache_manager", lambda _: SimpleNamespace(cache_dir="cache"))
    kernel.run(1, 1, 1, None, None, {"hash": "test"})
    assert kernel._run is None
    active.utils.get_arch.assert_not_called()
    active.utils.load_binary.assert_not_called()

    monkeypatch.delenv("TRITON_COMPILE_ONLY")
    launcher = Mock(compile_only=False)
    active.launcher_cls = Mock(return_value=launcher)
    kernel.run()
    launcher.assert_called_once_with()
    active.utils.load_binary.assert_called_once()
    assert kernel.run is launcher
