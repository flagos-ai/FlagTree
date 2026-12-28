# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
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

__all__ = ["scope"]

from triton.language.core import _unwrap_if_constexpr


def _scope_mode_marker(mode):
    """Build the ``scope.<mode>`` attribute-form marker.

    ``with tle.scope.cube():`` / ``.vector()`` / ``.simd()`` are the documented
    spellings. The code generator intercepts them by object identity (see
    ``ASCEND_WITH_DISPATCH``), so the marker itself must never run; calling it
    outside a kernel is a user error and says so.
    """

    def marker(*args, **kwargs):
        raise RuntimeError(f"tle.scope.{mode}() is only valid as a with-statement "
                           "inside a @triton.jit kernel")

    marker.__name__ = mode
    marker.__qualname__ = f"scope.{mode}"
    marker.__doc__ = (f"Scope mode marker for ``{mode}``. Use as "
                      f"``with tle.scope.{mode}():``.")
    return marker


class scope:
    """
    Context manager for entering and exiting a scope, where operations within a scope shares some common characteristics.

    Preferred spellings::

        with tle.scope.cube():      # run the region on the cube core
        with tle.scope.vector():    # run the region on the vector core
        with tle.scope.simd():      # vector-register (AVE) region, Ascend 950 only

    The attribute forms are sugar for the keyword form
    ``with tle.scope(core_mode="cube" | "vector"): ...``; the positional
    ``tle.scope("cube" | "vector" | "simd")`` remains accepted as a
    compatibility alias. ``simd`` is not a core mode: it implies
    ``core_mode="vector"`` plus ``hivm.vf_mode = SIMD``, so combining it with an
    explicit ``core_mode`` is rejected.

    :param core_mode: Allows explicitly specifying which core type should be used
        for operations within a code block, helping the compiler generate
        appropriate code for cube or vector cores. Either ``"cube"`` or
        ``"vector"``.
    """

    cube = staticmethod(_scope_mode_marker("cube"))
    vector = staticmethod(_scope_mode_marker("vector"))
    simd = staticmethod(_scope_mode_marker("simd"))

    def __init__(self, core_mode: str, _builder=None, _semantic=None, **kwargs):
        """
        :param core_mode: Either "cube" or "vector" to specify the core type
        :param _builder: Internal builder object (set by code_generator)
        :param _semantic: Internal semantic object (set by code_generator)
        :param kwargs: Additional internal parameters
        """
        # Convert constexpr to value if not being called from code generator
        self.core_mode = _unwrap_if_constexpr(core_mode) if _builder is None else core_mode
        self._builder = _builder
        self._semantic = _semantic

        # Validate core_mode
        if self.core_mode not in ("cube", "vector"):
            raise ValueError(f'core_mode must be "cube" or "vector", got {self.core_mode}')

    def __enter__(self):
        if self._builder is None:
            raise RuntimeError("scope can only be used inside a Triton kernel")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False
