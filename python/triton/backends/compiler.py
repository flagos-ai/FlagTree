# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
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

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Union  # flagtree
from types import ModuleType


@dataclass(frozen=True)
class GPUTarget(object):
    # Target backend, e.g., cuda, hip
    backend: str
    # Target architecture, e.g., 90 (for cuda compute capability), gfx940 (for hip)
    arch: Union[int, str]
    warp_size: int


# flagtree dot capability contract
class DotSupport(Enum):
    """How a backend supports a dot dtype/format combination."""
    NATIVE = "native"
    NON_NATIVE = "non-native"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class DotCap:
    """Result of a backend's optional `resolve_dot` or `resolve_dot_scaled` query.

    When a backend omits a resolver, its lookup returns `None` and the default
    semantic rules apply. A registered resolver must return a DotCap for every query.
    NATIVE proceeds silently, NON_NATIVE emits a compile-time warning, and
    UNSUPPORTED raises ValueError. A backend can supply its own message in `diag`.
    """
    support: DotSupport
    diag: Optional[str] = None

    @property
    def supported(self) -> bool:
        return self.support is not DotSupport.UNSUPPORTED

    @property
    def native(self) -> bool:
        return self.support is DotSupport.NATIVE


class Language(Enum):
    """The input language being compiled by the backend."""
    TRITON = 0
    GLUON = 1


# flagtree pipeline enhance
class ReplaceLowering(Exception):
    """Raised by a backend stage to replace the lowering with one made with adjusted options.

    `products` maps stage extensions (ttgir, llir, ...) to the outputs of that
    lowering and `metadata` is its metadata; the compiler records them in place
    of the outputs of the stages it ran. The cache key keeps the options the
    user asked for. The NVIDIA backend uses it to revert the wgmma carry
    (pipeline_wgmma_carry) when ptxas spills more registers with it.
    """

    def __init__(self, products, metadata, reason=""):
        super().__init__(reason)
        self.products = products
        self.metadata = metadata
        self.reason = reason


class BaseBackend(metaclass=ABCMeta):
    supports_native_tensor_specialization = True
    # Legacy-only allowlist for names consumed by parse_options or safe to
    # ignore. Each entry bypasses keyword validation and can hide caller mistakes.
    legacy_launch_options = frozenset()

    def __init__(self, target: GPUTarget) -> None:
        self.target = target
        assert self.supports_target(target)

    @classmethod
    def route_target(cls, target: GPUTarget, jit_fn):
        """Return an alternate per-kernel target, or ``None`` to keep ``target``."""
        return None

    @classmethod
    def get_language_extension(cls):
        """Return an optional module contributing symbols to ``triton.language.ext``."""
        return None

    def make_ir(self, src, options, codegen_fns, module_map, context):
        """Create the initial IR module for this backend."""
        return src.make_ir(self.target, options, codegen_fns, module_map, context)

    # flagtree tle-distributed: resolve FlagCX options before JIT cache lookup.
    def set_env_option_defaults(self, options: dict) -> None:
        """Resolve environment-dependent options before checking the JIT cache."""

    # flagtree tileir: allow backend-specific TensorDescriptor cache specialization.
    @staticmethod
    def get_tensor_descriptor_specialization(arg):
        """Return backend-specific TensorDescriptor cache-key attributes."""
        return None

    @staticmethod
    @abstractmethod
    def supports_target(target: GPUTarget):
        raise NotImplementedError

    @abstractmethod
    def hash(self) -> str:
        """Returns a unique identifier for this backend"""
        raise NotImplementedError

    @abstractmethod
    def parse_options(self, options: dict) -> object:
        """
        Converts an `options` dictionary into an arbitrary object and returns it.
        This function may contain target-specific heuristics and check the legality of the provided options
        """
        raise NotImplementedError

    @abstractmethod
    def add_stages(self, stages: dict, options: object) -> None:
        """
        Populates `stages` dictionary with entries of the form:
        ir_name [str] => Function[(src: str, metadata: dict) -> str|bytes]
        The value of each entry may populate a `metadata` dictionary.
        Stages will be run sequentially (in inseriton order) and can communicate using `metadata`.
        All stages are expected to return a `str` object, except for the last stage which returns
        a `bytes` object for execution by the launcher.
        """
        raise NotImplementedError

    @abstractmethod
    def load_dialects(self, context):
        """
        Load additional MLIR dialects into the provided `context`
        """
        raise NotImplementedError

    @abstractmethod
    def get_module_map(self) -> Dict[str, ModuleType]:
        """
        Return a map of interface modules to their device-specific implementations
        """
        raise NotImplementedError

    @staticmethod
    def parse_attr(desc):
        assert isinstance(desc, str)
        ret = []
        if "D" in desc:
            ret += [["tt.divisibility", 16]]
        return ret

    @staticmethod
    def get_int_specialization(arg, **kwargs):
        if arg % 16 == 0 and kwargs.get("align", False):
            return "D"
        return ""

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        if arg.data_ptr() % 16 == 0 and kwargs.get("align", False):
            return "D"
        return ""
