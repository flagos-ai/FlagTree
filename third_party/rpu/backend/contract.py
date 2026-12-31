"""Compile-time contracts for all RPU kernel families.

This module is the single source of truth for family selection, launch
geometry and the per-family arithmetic contract. FA and ParallelLinear
payloads live here as plain data; validation is a single entry point that
dispatches on the family. Nothing in this module imports Triton, matcher or
emitter code, so it stays unit-testable without a toolchain.
"""
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Optional, Tuple

RPU_FAMILIES = MappingProxyType({
    "flash_attention": "implemented",
    "parallel_linear": "implemented",
})

# Accepted tiles for the historical K128-panel rounding contract.
W16_TILES = ((320, 128), (352, 112), (384, 96), (432, 80), (480, 64), (528, 48), (608, 32))


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def tile_chunks(size):
    """Decompose a 16-aligned hardware tile into real Triton power-of-two tiles."""
    if type(size) is not int or not 16 <= size <= 1024 or size % 16:
        raise ValueError("tile must be 16-aligned and between 16 and 1024")
    parts, base = [], 0
    for width in (1024, 512, 256, 128, 64, 32, 16):
        if size & width:
            parts.append((base, width))
            base += width
    return tuple(parts)


@dataclass(frozen=True)
class FAProfileSpec:
    """Stable family/profile mapping shared by config and compiler dispatch.

    The profile name is a semantic lowering choice; the numeric value is the
    ABI tag emitted on the Triton function and must not be inferred from a
    test or model name.
    """

    name: str
    triton_profile: int
    layout: str
    scalar_kind: str


FA_PROFILE_REGISTRY = MappingProxyType({
    "univ_dp":
    FAProfileSpec("univ_dp", 101, "kv_cache", "query_offset"),
    "univ_vctxlen":
    FAProfileSpec("univ_vctxlen", 102, "kv_cache", "total_context"),
    "univ_vctxlen_minibatch":
    FAProfileSpec("univ_vctxlen_minibatch", 103, "head_image", "image_length"),
    "packed_a":
    FAProfileSpec("packed_a", 2, "packed_a", "image_length"),
    "packed_b":
    FAProfileSpec("packed_b", 3, "packed_b", "query_offset"),
    "packed_c":
    FAProfileSpec("packed_c", 4, "packed_c", "query_offset"),
})

# Support domain of the fixed packed-layout matcher and emitter
# (RPUProfileMatcher.h: kPackedLayoutRows / *Required). These are backend
# constraints; workload presets are optional and live separately.
_FIXED_FA_LAYOUTS = {
    "packed_a":
    dict(seq_q=768, seq_k=256, logical_head_dim=72, storage_head_dim=80, q_heads=16, kv_heads=16, block_q=128,
         block_kv=256, batch=3, per_image_ctx=256, cache_len=0, physical_q=768, physical_k=256, mask_kind="none",
         scale=True),
    "packed_b":
    dict(seq_q=400, seq_k=800, logical_head_dim=256, storage_head_dim=256, q_heads=8, kv_heads=8, logical_kv_heads=1,
         block_q=128, block_kv=80, batch=1, per_image_ctx=0, cache_len=0, physical_q=400, physical_k=800,
         mask_kind="additive_2d", scale=True),
    "packed_c":
    dict(seq_q=50, seq_k=850, logical_head_dim=256, storage_head_dim=256, q_heads=8, kv_heads=8, logical_kv_heads=1,
         block_q=64, block_kv=176, batch=1, per_image_ctx=0, cache_len=800, physical_q=64, physical_k=864,
         mask_kind="additive_2d", scale=True),
}


@dataclass(frozen=True)
class FAConfig:
    seq_q: int
    seq_k: int
    logical_head_dim: int
    storage_head_dim: int
    q_heads: int
    kv_heads: int
    block_q: int
    block_kv: int
    mask_kind: str = "none"
    scale: bool = True
    batch: int = 1
    context_len: int = 0
    per_image_ctx: int = 0
    cache_len: int = 0
    physical_seq_q: int = 0
    physical_mask_k: int = 0
    logical_kv_heads: int = 0
    # Packed-cache and head-image layouts are parameterized. The packed_*
    # layouts select the fixed packed-layout contracts checked below.
    layout: str = "kv_cache"
    scalar_kind: str = "query_offset"

    @property
    def physical_q(self):
        return self.physical_seq_q or self.seq_q

    @property
    def physical_k(self):
        return self.physical_mask_k or self.seq_k

    @property
    def kv_cache_capacity(self):
        """Required sequence capacity of the packed KV cache (finite padding)."""
        return ((self.seq_k + self.block_kv - 1) // self.block_kv) * self.block_kv

    @property
    def tile_head_dim(self):
        return 1 << (self.storage_head_dim - 1).bit_length()

    @property
    def profile_name(self):
        """Return the registered semantic profile for this FA layout/ABI."""
        for spec in FA_PROFILE_REGISTRY.values():
            if self.layout == spec.layout and self.scalar_kind == spec.scalar_kind:
                return spec.name
        raise ValueError(f"no registered FA profile for layout={self.layout!r}, "
                         f"scalar_kind={self.scalar_kind!r}")

    @property
    def kernel_profile(self):
        return FA_PROFILE_REGISTRY[self.profile_name].triton_profile

    def validate(self, cores):
        for name in ("seq_q", "seq_k", "logical_head_dim", "storage_head_dim", "q_heads", "kv_heads", "block_q",
                     "block_kv", "batch"):
            _positive(name, getattr(self, name))
        for name in ("context_len", "per_image_ctx", "cache_len", "physical_seq_q", "physical_mask_k",
                     "logical_kv_heads"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(self.scale) is not bool:
            raise ValueError("scale must be a boolean")
        if self.logical_head_dim > self.storage_head_dim:
            raise ValueError("logical_head_dim cannot exceed storage_head_dim")
        if self.storage_head_dim % 16:
            raise ValueError("FP16 storage_head_dim must be a multiple of 16")
        if self.physical_q < self.seq_q or self.physical_k < self.seq_k:
            raise ValueError("physical sequence storage cannot be smaller than logical extent")
        if self.q_heads % self.kv_heads:
            raise ValueError("q_heads must be divisible by kv_heads for GQA")
        if self.q_heads % cores:
            raise ValueError("q_heads must partition evenly across cores")
        if self.mask_kind not in ("none", "causal", "additive_1d", "additive_2d", "additive_3d", "additive_4d"):
            raise ValueError("unsupported mask_kind; expected none, causal, or additive_1d through additive_4d")
        if self.block_q & (self.block_q - 1):
            raise ValueError("block_q must be a power of two for the Triton row tile")
        if self.layout not in ("kv_cache", "head_image", "packed_a", "packed_b", "packed_c"):
            raise ValueError("unknown FA storage layout")
        if self.scalar_kind not in ("query_offset", "total_context", "image_length"):
            raise ValueError("unknown FA scalar ABI")
        if self.layout in ("kv_cache", "head_image"):
            heads_per_core = self.q_heads // cores
            if self.seq_q > 32767 or heads_per_core * self.storage_head_dim > 32767:
                raise ValueError("FA query length and per-core row stride must fit signed 16-bit indices")
            kv_rows = self.seq_q if self.layout == "head_image" else self.kv_cache_capacity
            if kv_rows * self.kv_heads * self.storage_head_dim * 2 > 0x7fffffff:
                raise ValueError("FA packed KV byte span must fit signed 32-bit offsets")
            if self.mask_kind.startswith("additive_"):
                mask_rows = 1 if self.mask_kind == "additive_1d" else self.seq_q
                if self.mask_kind in ("additive_3d", "additive_4d"):
                    mask_rows *= heads_per_core
                if mask_rows * self.physical_k * 2 > 0x7fffffff:
                    raise ValueError("FA additive mask byte span must fit signed 32-bit offsets")
        if self.layout == "kv_cache":
            if cores > 8 or self.kv_heads > cores or cores % self.kv_heads:
                raise NotImplementedError("packed-cache FA requires 1..8 cores and KV heads dividing cores")
            if not (16 <= self.storage_head_dim <= 256):
                raise NotImplementedError("packed-cache FA currently supports storage D16..D256")
            if not (16 <= self.block_q <= 128 and 16 <= self.block_kv <= 128) or self.block_kv & (self.block_kv - 1):
                raise NotImplementedError("packed-cache FA requires power-of-two Q/KV tiles16..128")
            if self.scalar_kind == "image_length" or self.batch != 1 or self.per_image_ctx:
                raise ValueError("kv_cache expects one batch and query/context scalar")
            if self.context_len not in (0, self.seq_k):
                raise ValueError("context_len must equal seq_k")
            if self.scalar_kind == "total_context" and self.mask_kind == "causal" and self.seq_k < self.seq_q:
                raise ValueError("total context cannot be shorter than query")
        elif self.layout in ("head_image", "packed_a"):
            if self.scalar_kind != "image_length" or self.per_image_ctx <= 0:
                raise ValueError("image layout requires positive per_image_ctx and image_length scalar")
            if self.seq_q != self.batch * self.per_image_ctx or self.seq_k != self.per_image_ctx:
                raise ValueError("image layout requires Q=batch*context and K=context")
            if self.q_heads != self.kv_heads:
                raise ValueError("image layout requires equal Q/KV heads")
            if self.mask_kind != "none":
                raise NotImplementedError("image layout with mask is not implemented yet")
            if self.layout == "head_image":
                if cores != 8:
                    raise NotImplementedError("head_image FA requires 8 cores")
                if self.block_q < 16 or self.block_kv < 16 or self.block_kv & (self.block_kv - 1):
                    raise NotImplementedError("head_image Q and KV tiles must be powers of two of at least 16")
                if self.per_image_ctx % self.block_q or self.per_image_ctx // self.block_q < 2:
                    raise NotImplementedError("head_image requires at least two whole Q tiles per image")
                if self.per_image_ctx % self.block_kv:
                    raise NotImplementedError("head_image requires whole KV tiles per image")
        elif self.mask_kind != "additive_2d" or self.scalar_kind != "query_offset":
            raise ValueError("packed layout requires additive_2d and query_offset ABI")
        fixed = _FIXED_FA_LAYOUTS.get(self.layout)
        if fixed is not None:
            mismatches = [
                f"{name}={getattr(self, name)!r} (expected {value!r})" for name, value in fixed.items()
                if getattr(self, name) != value
            ]
            if mismatches:
                raise NotImplementedError(f"{self.layout} requires its fixed packed-layout contract: " +
                                          ", ".join(mismatches))


@dataclass(frozen=True)
class PLFixedTileContract:
    m: int
    n: int
    k: int
    cores: int
    partition: str
    weight_dtype: str
    tile_m: int
    tile_n: int
    bias: bool = False
    # Both variants use FP16 tensors and packed board weights. Their Triton
    # source ABI and accumulator rounding are checked separately by the matcher.
    accumulation: str = "panel_half_carry"
    k_panel: int = 128

    def __post_init__(self):
        for name in ('m', 'n', 'k', 'cores', 'tile_m', 'tile_n'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name}: positive integer required')
        if type(self.bias) is not bool:
            raise ValueError('bias: boolean required')
        if self.cores > 8 or self.partition not in ('row', 'col'):
            raise ValueError('unsupported core count or partition')
        if self.weight_dtype != "fp16":
            raise NotImplementedError("ParallelLinear requires FP16 packed weights")
        if self.accumulation not in ("panel_half_carry", "full_f32"):
            raise ValueError("accumulation must be panel_half_carry or full_f32")
        if (type(self.k_panel) is not int or self.k_panel < 16 or self.k_panel > 512
                or self.k_panel & (self.k_panel - 1)):
            raise ValueError("k_panel must be a power of two between 16 and 512")
        if self.accumulation == "panel_half_carry" and self.k_panel != 128:
            raise ValueError("the accepted K128-panel contract requires k_panel=128")
        if self.accumulation == "panel_half_carry":
            if (self.tile_m, self.tile_n) not in W16_TILES:
                raise ValueError("unsupported packed-weight tile")
        else:
            if self.k_panel != 128:
                raise ValueError("full_f32 requires k_panel=128")
            tile_chunks(self.tile_m)
            tile_chunks(self.tile_n)
            if self.local_n > 65520 or self.local_k > 65520:
                raise ValueError("local extent exceeds versioned uint16 interface")
            if self.m * self.k > 0x7fffffff:
                raise ValueError("signed i32 tensor index overflow")
        pack = 16
        if self.partition == 'row':
            if self.n % 16 or self.k % (pack * self.cores):
                raise ValueError('row requires N%16=0, K%(pack*cores)=0')
        elif self.n % (16 * self.cores) or self.k % pack:
            raise ValueError('col requires N%(16*cores)=0, K%pack=0')
        if self.m > 65535 or self.local_k > 65535 or self.local_n > 0xffffffff:
            raise ValueError('native local M/K u16 or N u32 ABI overflow')
        if max(self.local_k * 2, self.local_n * 2) > 0xffffffff:
            raise ValueError('native byte stride u32 overflow')
        if max(self.grid) > 65535:
            raise ValueError('native grid u16 overflow')
        if max(self.n * self.k * 2, self.m * self.cores * max(self.local_n, self.local_k)) > 0x7fffffff:
            raise ValueError('signed i32 packed-weight offset or tensor index overflow')
        # X, Y and optional bias must fit each core's local SPM after the launcher prefix.
        # The swizzle contract aligns every row and every bias vector to 32 bytes.
        if self.spm_bytes > 8 * 1024**2:
            raise ValueError('per-core input/output/bias exceed local SPM capacity')

    @property
    def local_k(self):
        return self.k // self.cores if self.partition == 'row' else self.k

    @property
    def local_n(self):
        return self.n // self.cores if self.partition == 'col' else self.n

    @property
    def grid(self):
        return ((self.local_n + self.tile_n - 1) // self.tile_n, (self.m + self.tile_m - 1) // self.tile_m, self.cores)

    @property
    def spm_bytes(self):
        align = lambda size: (size + 31) // 32 * 32
        size = 256 + align(2 * self.m * self.local_k) + align(2 * self.m * self.local_n)
        if self.bias:
            size += align(2 * self.local_n)
        # The full-K adapter's accepted ABI reserves a trailing 32-byte guard.
        return size + (32 if self.accumulation == "full_f32" else 0)

    def to_dict(self):
        """Serializable shape, arithmetic and per-core output boundary."""
        return dict(asdict(self), dtype="fp16", local_shape=[self.m, self.local_n, self.local_k], grid=list(self.grid),
                    spm_bytes=self.spm_bytes, tile_k=self.k_panel, weight_layout="rhino_w16_tp_16x16",
                    output_boundary="per_core_partial" if self.partition == "row" else "per_core_column_slice",
                    bias_mapping="core0_only" if self.partition == "row" else "column_slice")

    def source_attributes(self):
        """Bind logical W addressing to the full-K packed-weight launch ABI."""
        if self.accumulation != "full_f32":
            raise ValueError("logical source attributes require full_f32")
        row = self.partition == "row"
        fields = {
            "pl_profile": 2, "pl_accumulation": 1, "pl_m": self.m, "pl_n": self.local_n, "pl_k_local": self.local_k,
            "pl_k_full": self.k, "pl_cores": self.cores, "pl_tile_m": self.tile_m, "pl_tile_n": self.tile_n,
            "pl_tile_k": self.k_panel, "pl_grid_x": self.grid[0], "pl_grid_y": self.grid[1], "pl_partition": int(row),
            "pl_bias": int(self.bias)
        }
        if self.bias:
            fields["pl_out_alignment"] = 32
        attrs = {(0, ): [["tt.rpu." + key, value] for key, value in fields.items()],
                 (2, ): [["tt.rpu.memory_space", 1], ["tt.rpu.prepacked_layout", 1 if row else 2],
                         ["tt.rpu.logical_n", self.n], ["tt.rpu.logical_k", self.k]]}
        if self.bias:
            attrs[(3, )] = [["tt.rpu.pl_bias_alignment", 32]]
        return attrs


@dataclass(frozen=True)
class RPUProfileContract:
    fa: Optional[FAConfig] = None
    family: str = "flash_attention"
    dtype: str = "fp16"
    cores: int = 8
    grid: Tuple[int, int, int] = (1, 1, 1)
    # Physical hardware capacity, independent of Triton num_warps=1.
    warps_per_core: int = 8
    pl: Optional[PLFixedTileContract] = None

    @classmethod
    def from_pl(cls, pl: PLFixedTileContract):
        """Use the existing PL contract as the source of launch and layout fields."""
        if not isinstance(pl, PLFixedTileContract):
            raise TypeError("parallel_linear requires PLFixedTileContract")
        contract = cls(family="parallel_linear", pl=pl, cores=pl.cores, grid=pl.grid)
        contract.validate()
        return contract

    @property
    def launch_grid(self):
        """Per-core hardware grid; PL's logical pid(2) is the selected core."""
        self.validate()
        return (self.grid[0], self.grid[1], 1)

    def validate_launch(self, *, cores, grid):
        """Reject runtime geometry that differs from the compiled partition."""
        self.validate()
        _positive("launch cores", cores)
        if not isinstance(grid, tuple) or len(grid) != 3:
            raise ValueError("launch grid must be a three-integer tuple")
        for dimension in grid:
            _positive("launch grid dimension", dimension)
        if cores != self.cores or grid != self.launch_grid:
            raise ValueError(f"launch requires cores={self.cores}, grid={self.launch_grid}")

    def validate_common(self):
        """Check shared fields without imposing FA's precision or launch rules."""
        if not isinstance(self.family, str) or self.family not in RPU_FAMILIES:
            raise ValueError(f"unknown RPU family: {self.family!r}")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError("dtype must be a non-empty string")
        _positive("cores", self.cores)
        _positive("warps_per_core", self.warps_per_core)
        if not isinstance(self.grid, tuple) or len(self.grid) != 3:
            raise ValueError("grid must be a three-integer tuple")
        for value in self.grid:
            _positive("grid dimension", value)
        if max(self.grid) > 65535:
            raise ValueError("grid dimensions must fit the 16-bit launch ABI")

    def validate(self):
        self.validate_common()
        if self.family == "parallel_linear":
            if self.fa is not None or not isinstance(self.pl, PLFixedTileContract):
                raise TypeError("parallel_linear requires only a PLFixedTileContract payload")
            if self.dtype != "fp16" or self.pl.weight_dtype != "fp16":
                raise NotImplementedError("compile_profile supports only FP16 ParallelLinear")
            if (self.cores, self.grid, self.warps_per_core) != (self.pl.cores, self.pl.grid, 8):
                raise ValueError("parallel_linear launch disagrees with its PL contract")
        else:
            if self.pl is not None:
                raise TypeError("flash_attention does not accept a PL payload")
            self._validate_fa()

    def _validate_fa(self):
        if self.dtype != "fp16":
            raise NotImplementedError("FA currently requires fp16 input/output")
        if self.cores > 8 or self.warps_per_core != 8:
            raise NotImplementedError("FA requires at most8 cores and8 hardware warps per core")
        if not isinstance(self.fa, FAConfig):
            raise TypeError("flash_attention requires FAConfig")
        if self.fa.layout in ("packed_a", "packed_b", "packed_c") and self.cores != 8:
            raise NotImplementedError("packed FA layouts require 8 cores")
        self.fa.validate(self.cores)
        expected = ((self.fa.seq_q + self.fa.block_q - 1) // self.fa.block_q, self.fa.q_heads // self.cores, 1)
        if self.grid != expected:
            raise ValueError(f"grid {self.grid} does not cover the FA launch; expected {expected}")
