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
"""MetaX FlagCX runtime discovery and device-library linking."""

from pathlib import Path
from triton.experimental._flagcx_config import (
    CudaFlagCXBackendAdapter,
    Distributed as _Distributed,
    FlagcxRuntimeConfig as _FlagcxRuntimeConfig,
)


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):
    # The MACA device bitcode is architecture specific (xcore1000, ...), and
    # the shared artifact cache is not keyed by the target arch.
    use_cache = False

    def __init__(self):
        super().__init__(Path(__file__).parent)


flagcx_rt_conf = FlagcxRuntimeConfig()


class MetaxFlagCXBackendAdapter(CudaFlagCXBackendAdapter):
    """MetaX exposes the CUDA torch surface (torch.cuda / NCCL / MVCCL)."""

    @property
    def window_registration_flags(self):
        # MACA's MCCL has no window API, so FlagCX registers windows through its
        # default device-API backend, which only implements the asymmetric mode.
        # The communicator must also be created with FLAGCX_USE_HETERO_COMM=1.
        from triton.experimental.tle.language.flagcx_wrapper import FLAGCX_WIN_ASYMMETRIC
        return FLAGCX_WIN_ASYMMETRIC


backend_adapter = MetaxFlagCXBackendAdapter()


class Distributed(_Distributed):

    def __init__(self):
        super().__init__(flagcx_rt_conf)
