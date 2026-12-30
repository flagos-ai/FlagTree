"""Physical wave allocation for gfx938 TLE warp specialization."""

from triton.language import core


def replica_count(num_warps):
    """Number of equal power-of-two layouts in one physical default group."""
    if type(num_warps) is not int or not 0 < num_warps < 16:
        raise ValueError("gfx938 default_warps must be an integer in [1, 15]")
    return num_warps // (num_warps & -num_warps)


@core.builtin
def replica_id(_semantic=None):
    """Index of this layout replica inside the WS default partition.

    All waves of a replica see the same scalar. Use it for disjoint data
    ownership, never to skip CTA barriers. Lowered before layout inference.
    """
    builder = _semantic.builder
    value = builder.create_extern_elementwise("", "", "__hcu_ws_replica_id", [], core.int32.to_ir(builder), True)
    return core.tensor(value, core.int32)
