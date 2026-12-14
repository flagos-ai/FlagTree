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
"""GCU cluster primitives for TLE GPU buffers."""

import triton.language.core as tl

from .. import types as tle_types


@tl.builtin
def mesh_shared(buffer, _semantic=None):
    """Mark a shared-memory allocation as shared across a cluster.

    By default a cluster launch allocates one shared-memory buffer per SIP.
    Marking a buffer as mesh-shared makes GCU allocate one buffer shared by
    all SIPs in the cluster.
    """
    if not isinstance(buffer, tle_types.buffered_tensor):
        raise ValueError(f"tle.gpu.gcu.mesh_shared expects a buffered_tensor, got {type(buffer)}")
    if buffer.type.storage is not tle_types.smem:
        raise ValueError(f"tle.gpu.gcu.mesh_shared supports only smem buffers, got {buffer.type.storage}")
    buffer.handle.set_attr("gcu_tle.mesh_shared", _semantic.builder.get_bool_attr(True))
    return buffer
