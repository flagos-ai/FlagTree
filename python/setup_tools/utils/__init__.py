# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from pathlib import Path
import importlib.util
import os
from . import tools, default
from .tools import flagtree_configs, OfflineBuildManager, is_skip_cuda_toolkits
from .default import DIST_DEV_MODE


class SubmoduleRegistrar:

    def __init__(self, name=None, url=None, commit_id=None, relative_path=None, update=False,
                 submodules: dict | tuple | list = None):
        self._registered = dict()
        if submodules is not None:
            for submodule in submodules:
                self._register_submodule(submodule)
        else:
            self._register_submodule(
                {"name": name, "url": url, "commit_id": commit_id, "relative_path": relative_path, "update": update})

    def append(self, name, url, commit_id=None, relative_path=None, update=False):
        self._register_submodule(
            {"name": name, "url": url, "commit_id": commit_id, "relative_path": relative_path, "update": update})

    def _register_submodule(self, submodule):
        sub_dir = flagtree_configs.flagtree_submodule_dir
        name = submodule["name"]
        url = submodule["url"]
        commit_id = submodule.get("commit_id", None)
        relative_path = submodule.get("relative_path", None)
        dst_path = os.path.join(sub_dir, relative_path) if relative_path else os.path.join(sub_dir, name)
        module = tools.Module(name=name, url=url, commit_id=commit_id, dst_path=dst_path)
        self._registered[name] = module


_flagcx_backend = flagtree_configs.flagtree_backend or "nvidia"
_flagcx_commit = ("a53e18eaf22446216e1b3528526a9fce6f853a8a"
                  if _flagcx_backend == "mthreads" else "36bf2c56a1de599d4fd09ad134f0593babd0ae16")

global submodule_registrar
submodule_registrar = SubmoduleRegistrar(submodules=(
    {
        "name": "triton_shared", "url": "https://github.com/microsoft/triton-shared.git", "commit_id":
        "5842469a16b261e45a2c67fbfc308057622b03ee"
    },
    {
        "name":
        "flir", "url":
        "https://github.com/flagos-ai/flir.git", "commit_id":
        "4ad96efad2f890c2b1d6135674775787d6c7f363" if flagtree_configs.flagtree_backend ==
        "evas" else "d5645bfd747c85d2cd177922940494304f200e8f"
    },
    {
        "name": "flagmega", "url": "https://github.com/flagos-ai/FlagMega.git", "commit_id":
        "98cfb6f76ea7495a7af83a0f29aff113b4ecfa8e"
    },
    {"name": "FlagPrism", "url": "https://github.com/flagos-ai/FlagPrism.git"},
    {
        "name": "AscendNPU-IR", "url": "https://gitcode.com/Ascend/AscendNPU-IR.git", "relative_path":
        "ascend/AscendNPU-IR", "commit_id": "efb7141581c009bbd1d676b18941ed15ede62a68"
    },
    {
        "name": "flagcx", "url": "https://github.com/flagos-ai/FlagCX.git", "relative_path":
        f"tle/third_party/flagcx-{_flagcx_backend}-{_flagcx_commit[:8]}", "commit_id": _flagcx_commit
    },
    {
        # PPU needs the `bindings/ir/ppu` Device IR bitcode, which the shared
        # `flagcx` pin does not provide.  Keep this checkout separate so the
        # NVIDIA/Iluvatar/HCU communication backends keep their validated
        # FlagCX revision.
        "name": "flagcx_ppu", "url": "https://github.com/flagos-ai/FlagCX.git", "relative_path":
        "ppu/third_party/flagcx", "commit_id": "4879b88dafb631cef9361cc7eae5b0449d5b63ac"
    },
    {
        "name": "cuda-tile", "url": "https://github.com/NVIDIA/cuda-tile.git", "relative_path":
        "tileir/third_party/cuda-tile", "commit_id": "7e8e2e68fa219716103824c01f7303367cf7df8d"
    },
))


def get_submodules(name):
    return submodule_registrar._registered.get(name)


flagtree_submodules = submodule_registrar._registered


def activate(backend, suffix=".py"):
    backend = backend or "default"
    module_path = Path(os.path.dirname(__file__)) / backend
    module_path = str(module_path) + suffix
    spec = importlib.util.spec_from_file_location("module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


__all__ = [
    "default", "activate", "flagtree_submodules", "OfflineBuildManager", "tools", "submodule_registrar", "DIST_DEV_MODE"
]
