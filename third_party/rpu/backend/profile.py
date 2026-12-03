"""Public compile-time entry for the RPU kernel families.

This module is a thin facade: contract types live in ``contract`` and the
compile paths live in ``compile``. Callers describe shape, layout, tiling and
core count through one contract; ``compile_profile`` validates it once and
dispatches to the family compiler. Runtime tensor storage and the launch grid
must follow the selected contract.
"""
from .contract import (
    FA_PROFILE_REGISTRY,
    FAConfig,
    FAProfileSpec,
    PLFixedTileContract,
    RPU_FAMILIES,
    RPUProfileContract,
    W16_TILES,
)


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def compile_profile(contract: RPUProfileContract, *, board=False):
    """Compile the checked profile with the RPU backend; board selects the launch ABI."""
    if not isinstance(contract, RPUProfileContract):
        raise TypeError("expected RPUProfileContract")
    if type(board) is not bool:
        raise ValueError("board must be a boolean")
    contract.validate()
    if contract.family == "flash_attention":
        from .compile import compile_flash_attention
        return compile_flash_attention(contract, board=board)
    if contract.family == "parallel_linear":
        from .compile import compile_parallel_linear
        return compile_parallel_linear(contract, board=board)
    raise NotImplementedError(f"no compiler registered for RPU family {contract.family!r}")


def fa_profile(*, cores=8, warps_per_core=8, grid=None, **kwargs):
    """Construct a parameterized FA configuration with a derived launch grid."""
    fa = FAConfig(**kwargs)
    _positive("cores", cores)
    _positive("block_q", fa.block_q)
    if grid is None:
        grid = ((fa.seq_q + fa.block_q - 1) // fa.block_q, fa.q_heads // cores, 1)
    result = RPUProfileContract(fa=fa, cores=cores, grid=grid, warps_per_core=warps_per_core)
    result.validate()
    return result


def pl_profile(*, m, n, k, tile_m, tile_n, partition, cores=8, bias=False, accumulation="panel_half_carry",
               k_panel=128) -> RPUProfileContract:
    """Build an FP16 ParallelLinear profile; accumulation selects the rounding contract."""
    pl = PLFixedTileContract(m=m, n=n, k=k, cores=cores, partition=partition, weight_dtype="fp16", tile_m=tile_m,
                             tile_n=tile_n, bias=bias, accumulation=accumulation, k_panel=k_panel)
    return RPUProfileContract.from_pl(pl)


def get_pl_profile(name):
    from .presets import PL_PROFILES
    return PL_PROFILES[name]


def get_fa_profile(name):
    from .presets import FA_PROFILES
    return FA_PROFILES[name]


def __getattr__(name):
    # Preserve v1 preset imports without loading model configurations for
    # callers that only use the generic factories or compilation entry.
    if name in ("FA_PROFILES", "PL_PROFILES"):
        from . import presets
        return getattr(presets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FA_PROFILES",
    "PL_PROFILES",
    "get_pl_profile",
    "FAProfileSpec",
    "FA_PROFILE_REGISTRY",
    "FAConfig",
    "PLFixedTileContract",
    "RPU_FAMILIES",
    "RPUProfileContract",
    "W16_TILES",
    "compile_profile",
    "fa_profile",
    "get_fa_profile",
    "pl_profile",
]
