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

# flagtree tle
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass, asdict
from functools import cached_property
from itertools import product
from typing import Any, Iterable, Mapping, Sequence, List, Tuple, Union, Optional, Dict, TYPE_CHECKING
from enum import Enum
import triton.language.core as tl

try:
    from triton._C.libtriton.tle import attr, utils
except ImportError:
    try:
        # mthreads builds keep the standalone tle plugin disabled and expose
        # FlagCX attr/utils under the backend module instead.
        from triton._C.libtriton.mthreads.tle import attr, utils
    except ImportError:
        pass
if TYPE_CHECKING:
    from . import TLESemantic

Axis = Tuple[str, int]
AxesLike = Union[int, List[Axis]]

try:
    from triton._flagtree_backend import FLAGTREE_BACKEND
except ModuleNotFoundError:
    FLAGTREE_BACKEND = os.environ.get("FLAGTREE_BACKEND", "nvidia")


def _prod(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _as_positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{label} must be int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{label} must be > 0, got {value}")
    return value


def _parse_src_arg(builder, src, index=0):
    src = tl._unwrap_if_constexpr(src)
    if isinstance(src, tl.tuple):
        if len(src) != 2:
            raise ValueError("a runtime device context requires a memory handle and a communicator handle")
        handle = src[index]
        if not isinstance(handle, tl.tensor) or handle.shape or handle.dtype not in (tl.int64, tl.uint64):
            raise TypeError("a runtime device context requires scalar 64-bit integer handles")
        return handle.handle
    try:
        from triton.runtime import DistributedRtContext
        # Runtime (mem, comm) tensor pair — required on MUSA where constexpr
        # absolute device addresses illegally fault inside kernels.
        # tl.tuple is handled above; also accept Python tuple/list (and ints).
        is_pair = isinstance(src, (tuple, list))
        if is_pair and len(src) >= 2:
            el = tl._unwrap_if_constexpr(src[index])
            if isinstance(el, tl.tensor):
                return el.handle
            if isinstance(el, int):
                return builder.get_int64(el)
        if isinstance(src, DistributedRtContext):
            # MUSA rejects baking absolute device VAs as inttoptr immediates.
            # With FLAGTREE_LITE_DIST, omit the operand so FlagCX lowering reads
            # the lite-injected leading i64 args instead. Other backends still bake.
            from triton._flagtree_backend import FLAGTREE_BACKEND
            if FLAGTREE_BACKEND in ("mthreads", "musa", "mtgpu"):
                if DistributedRtContext().is_lite_mode:
                    return None
                raise TypeError("On MUSA/mthreads, pass DistributedRtContext as "
                                "tl.constexpr device_dptr only with FLAGTREE_LITE_DIST=1 "
                                "so runtime injects device_comm/mem instead of baking VA.")
            return builder.get_int64(src[index])
        elif src:
            return src.handle
        else:
            return None
    except TypeError:
        raise
    except Exception:
        return src.handle


# Get the current device id
@tl.builtin
def _get_local_rank(device_dptr, _semantic: TLESemantic | None = None, ret_dtype=tl.int32):
    builder = _semantic.builder
    ret_ir_ty = ret_dtype.to_ir(builder)
    ptr = _parse_src_arg(builder, device_dptr, 1)
    result = builder.get_device_id(ret_ir_ty, ptr)
    return tl.tensor(result, ret_dtype)


# Get the current world rank
@tl.builtin
def _get_world_rank(device_dptr, _semantic=None, ret_dtype=tl.int32):
    builder = _semantic.builder
    ret_ir_ty = ret_dtype.to_ir(builder)
    ptr = _parse_src_arg(builder, device_dptr, 1)
    result = builder.get_world_rank(ret_ir_ty, ptr)
    return tl.tensor(result, ret_dtype)


# The number of devices on the current node
@tl.builtin
def n_pes(dev_mem_ptr, _semantic: TLESemantic | None = None, ret_dtype=tl.int32):
    builder = _semantic.builder
    ret_ir_ty = ret_dtype.to_ir(builder)
    ptr = _parse_src_arg(builder, dev_mem_ptr, 1)
    result = builder.get_n_pes(ret_ir_ty, ptr)
    return tl.tensor(result, ret_dtype)


class BarrierKind(str, Enum):
    ARRIVE = "arrive"
    WAIT = "wait"
    SYNC = "sync"


class MemoryOrder(str, Enum):
    RELAXED = "relaxed"
    ACQUIRE = "acquire"
    RELEASE = "release"
    ACQ_REL = "acqrel"


class MemoryScope(str, Enum):
    SYSTEM = "system"
    DEVICE = "device"
    BLOCK = "block"
    THREAD = "thread"


class GroupKind(str, Enum):
    THREAD = "thread"
    WARP = "warp"
    BLOCK = "block"
    TILE_SPAN = "tile_span"
    LANES = "lanes"
    GRID = "grid"


_SPACE_TO_TEAM_KIND = {
    "intra": 0,
    "intra_node": 0,
    "device": 0,
    "inter": 1,
    "inter_node": 1,
    "world": 2,
}


def _normalize_signal_scalar(value, name: str, dtype: tl.dtype, _semantic) -> tl.tensor:
    if dtype is None or not dtype.is_int() or dtype.is_bool():
        raise TypeError(f"{name}: target dtype must be a non-bool integer, got {dtype}")

    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer scalar, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
        max_value = dtype.get_int_max_value()
        if value > max_value:
            raise ValueError(f"{name} {value} exceeds {dtype} range [0, {max_value}]")
    value_tensor = value if isinstance(value, tl.tensor) else _semantic.to_tensor(value)
    if not value_tensor.dtype.is_int() or value_tensor.dtype.is_bool():
        raise TypeError(f"{name} must be an integer scalar, got {value_tensor.dtype}")
    if value_tensor.shape != ():
        raise ValueError(f"{name} must be scalar, got shape {value_tensor.shape}")
    if value_tensor.dtype != dtype:
        value_tensor = tl.cast(
            value_tensor,
            dtype,
            _semantic=_semantic,
        )
    return value_tensor


@tl.builtin
def signal(
    device_dptr,
    peer,
    slot_id,
    value: int | None = None,
    op: str | attr.SignalOpKind = "inc",
    space: str | attr.FlagCXTeamKind = "intra_node",
    group_kind: str | GroupKind | attr.FlagCXCoopKind = GroupKind.BLOCK,
    context_id: int = 0,
    scope: MemoryScope | str = MemoryScope.SYSTEM,
    _semantic=None,
):
    """Atomically update a synchronization slot owned by a remote FlagCX peer.

    ``op="inc"`` increments the selected signal slot by one. ``op="add"``
    adds ``value`` to the selected signal slot.
    The primitive only sends a signal; it neither transfers data nor
    waits for completion on the receiving peer.

    ``space`` selects the FlagCX team (``intra_node``, ``inter_node``, or
    ``world``), while ``peer`` is a rank within that team. ``context_id``
    selects a pre-allocated FlagCX network context. ``slot_id`` selects the
    signal slot to update.

    For ``group_kind="block"`` (the default), every thread in the CTA must
    execute this operation convergently; the group collectively emits one
    remote update. FlagCX S-Path signal supports thread, warp, and block groups.
    """
    builder = _semantic.builder
    if not hasattr(builder, "create_signal"):
        raise NotImplementedError("tle.signal requires rebuilt TLE builder support")

    signal_op = attr.SignalOpKind.from_str(str(tl._unwrap_if_constexpr(op)).lower())
    if signal_op is None:
        raise ValueError(f"op must be 'inc' or 'add', got {signal_op!r}")

    signal_space = str(tl._unwrap_if_constexpr(space)).lower()
    if signal_space not in _SPACE_TO_TEAM_KIND:
        expected = "intra_node, inter_node, or world"
        raise ValueError(f"space must be {expected}, got {signal_space!r}")
    signal_space = attr.FlagCXTeamKind.from_int(_SPACE_TO_TEAM_KIND[signal_space])

    group_kind = tl._unwrap_if_constexpr(group_kind)
    group_kind = group_kind.value if isinstance(group_kind, GroupKind) else str(group_kind).lower()
    group_kind = attr.FlagCXCoopKind.from_str(group_kind)
    if group_kind is None:
        expected = "thread, warp, or block"
        raise ValueError(f"group_kind must be {expected}, got {group_kind!r}")

    context_id = tl._unwrap_if_constexpr(context_id)
    if not isinstance(context_id, int):
        raise TypeError(f"context_id must be a compile-time int, got {type(context_id).__name__}")
    if context_id < 0 or context_id > 0x7FFFFFFF:
        raise ValueError(f"context_id must be in int32 range, got {context_id}")

    scope = tl._unwrap_if_constexpr(scope)
    scope = scope if isinstance(scope, attr.SyncScope) else attr.SyncScope.from_str(scope)
    if scope is None:
        raise ValueError(f"scope must be 'system' or 'device', got {scope!r}")

    peer_tensor = _normalize_signal_scalar(peer, "peer", tl.int32, _semantic)
    slot_tensor = _normalize_signal_scalar(slot_id, "slot_id", tl.uint32, _semantic)
    value_value = value.value if isinstance(value, tl.constexpr) else value
    value_tensor = (_normalize_signal_scalar(value_value, "value", tl.uint64, _semantic)
                    if value_value is not None else None)

    utils.verify_signal(signal_op, None if value_tensor is None else value_tensor.handle, scope)

    comm = _parse_src_arg(builder, device_dptr, 1)
    builder.create_signal(
        comm,
        peer_tensor.handle,
        slot_tensor.handle,
        None if value_tensor is None else value_tensor.handle,
        signal_op,
        signal_space,
        group_kind,
        context_id,
        scope,
    )
    return None


@tl.builtin
def signal_wait(
    device_dptr,
    slot_id,
    wait_kind: str | attr.SignalWaitKind,
    target: int | None = None,
    group_kind: str | GroupKind = GroupKind.BLOCK,
    context_id: int = 0,
    order: MemoryOrder | str = MemoryOrder.ACQUIRE,
    _semantic=None,
):
    """Wait until a local FlagCX synchronization slot reaches its target.

    ``target`` is required for ``wait_kind="signal"`` and
    ``wait_kind="counter"``.  ``wait_kind="shadow"`` instead reads the target
    from FlagCX's locally maintained shadow buffer, so ``target`` must be
    omitted. ``slot_id`` is interpreted in the signal slot namespace.
    """
    builder = _semantic.builder

    wait_kind = tl._unwrap_if_constexpr(wait_kind)
    wait_kind_val = (wait_kind if isinstance(wait_kind, attr.SignalWaitKind) else attr.SignalWaitKind.from_str(
        str(wait_kind).lower()))
    if wait_kind_val is None:
        expected = "signal, counter, or shadow"
        raise ValueError(f"wait kind must be {expected}, got {wait_kind!r}")

    group_kind = tl._unwrap_if_constexpr(group_kind)
    group_kind = group_kind.value if isinstance(group_kind, GroupKind) else str(group_kind).lower()
    group_kind = attr.FlagCXCoopKind.from_str(group_kind)
    if group_kind is None:
        expected = "thread, warp, or block"
        raise ValueError(f"group kind must be {expected}, got {group_kind!r}")

    context_id = tl._unwrap_if_constexpr(context_id)
    if not isinstance(context_id, int):
        raise TypeError(f"context_id must be a compile-time int, got {type(context_id).__name__}")
    if context_id < 0 or context_id > 0x7FFFFFFF:
        raise ValueError(f"context_id must be in int32 range, got {context_id}")

    order = tl._unwrap_if_constexpr(order)
    order = order if isinstance(order, attr.MemoryOrder) else attr.MemoryOrder.from_str(order)
    if order is None:
        raise ValueError(f"order must be 'relaxed' or 'acquire', got {order!r}")

    comm = _parse_src_arg(builder, device_dptr, 1)
    slot_tensor = _normalize_signal_scalar(slot_id, "slot_id", tl.int32, _semantic)
    target_value = target.value if isinstance(target, tl.constexpr) else target
    target_tensor = (_normalize_signal_scalar(target_value, "target", tl.int64, _semantic)
                     if target_value is not None else None)

    utils.verify_signal_wait(wait_kind_val, None if target_tensor is None else target_tensor.handle, order)

    builder.create_signal_wait(
        comm,
        slot_tensor.handle,
        wait_kind_val,
        None if target_tensor is None else target_tensor.handle,
        group_kind,
        context_id,
        order,
    )


@dataclass
class MeshConfig:
    """
    Represents a hierarchical mesh topology configuration.

    Fields:
        node:          Inter-node topology (e.g., multi-host layout)
        device:        Intra-node device topology (e.g., GPUs per node)
        chiplet:       Inter-die topology within a device
        block_cluster: Cluster-level partitioning within a device
        block:         Finest-grained block-level partitioning

    Fields set to None are ignored when exporting.
    """
    node: Optional[AxesLike] = None
    device: Optional[AxesLike] = None
    chiplet: Optional[AxesLike] = None
    block_cluster: Optional[AxesLike] = None
    block: Optional[AxesLike] = None

    def to_dict(self) -> Dict[str, Any]:
        _dict = asdict(self)
        _dict = {k: v for k, v in _dict.items() if v is not None}
        return _dict

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v}" for k, v in self.to_dict().items())
        return f"MeshConfig({fields})"


class device_mesh:
    """
    Logical view of a physical device topology.
    """

    def __init__(
        self,
        topology: Mapping[str, Any] | MeshConfig | None = None,
        *,
        _shape: Sequence[int] | None = None,
        _dim_names: Sequence[str] | None = None,
        _physical_ids: Sequence[int] | None = None,
        _launch_shape: Sequence[int] | None = None,
        _launch_dim_names: Sequence[str] | None = None,
        _physical_cluster_shape: Sequence[int] | None = None,
        _physical_cluster_dim_names: Sequence[str] | None = None,
        _physical_shape: Sequence[int] | None = None,
        _device_layout: tuple[int, int] | None = None,
        _physical_dim_names: Sequence[str] | None = None,
        _grid_group_axes: Sequence[int] | None = None,
        _grid_group_shape: Sequence[int] | None = None,
    ):
        if topology is None:
            if _shape is None or _dim_names is None or _physical_ids is None:
                raise ValueError("internal mesh constructor requires shape/names/physical ids")
            self._shape = tuple(_shape)
            self._dim_names = tuple(_dim_names)
            self._physical_ids = tuple(_physical_ids)
            self._device_layout = _device_layout
            self._launch_shape = tuple(_launch_shape if _launch_shape is not None else _shape)
            self._launch_dim_names = tuple(_launch_dim_names if _launch_dim_names is not None else _dim_names)
            self._physical_shape = tuple(_physical_shape if _physical_shape is not None else self._launch_shape)
            self._physical_dim_names = tuple(
                _physical_dim_names if _physical_dim_names is not None else self._launch_dim_names)
            self._physical_cluster_shape = tuple(_physical_cluster_shape or ())
            self._physical_cluster_dim_names = tuple(_physical_cluster_dim_names or ())
            self._grid_group_axes = None if _grid_group_axes is None else tuple(_grid_group_axes)
            self._grid_group_shape = None if _grid_group_shape is None else tuple(_grid_group_shape)
            return

        if not isinstance(topology, Mapping) and not isinstance(topology, MeshConfig):
            raise TypeError(f"topology must be a Mapping or MeshConfig, got {type(topology).__name__}")
        if not topology:
            raise ValueError("topology cannot be empty")
        if isinstance(topology, MeshConfig):
            topology = topology.to_dict()
        shape = []
        dim_names = []
        launch_shape = []
        launch_dim_names = []
        device_end = device_count = 0
        physical_cluster_shape = []
        physical_cluster_dim_names = []

        for level_name, level_desc in topology.items():
            if not isinstance(level_name, str) or not level_name:
                raise ValueError(f"invalid topology level name: {level_name!r}")
            level_shape, level_names = self._parse_level(level_name, level_desc)
            shape.extend(level_shape)
            dim_names.extend(level_names)
            if level_name == "device":
                device_end = len(shape)
                device_count = _prod(level_shape)
            if level_name == "block_cluster":
                physical_cluster_shape.extend(level_shape)
                physical_cluster_dim_names.extend(level_names)

            # Device and node coordinates identify the owning rank; they are
            # supplied by FlagCX and therefore are not dimensions of the
            # per-rank Triton launch grid.  Cluster and block coordinates are
            # materialized by program_id(0) and remain launch dimensions.
            if level_name not in {"node", "device"}:
                launch_shape.extend(level_shape)
                launch_dim_names.extend(level_names)

        if len(set(dim_names)) != len(dim_names):
            raise ValueError(f"dimension names must be unique, got {dim_names}")

        self._shape = tuple(shape)
        self._dim_names = tuple(dim_names)
        self._physical_ids = tuple(range(_prod(shape)))
        # Preserve the device stride and extent in the original row-major
        # topology, even when slicing or reshaping removes the device axes.
        self._device_layout = (_prod(shape[device_end:]), device_count) if device_count else None
        self._physical_shape = self._shape
        self._physical_dim_names = self._dim_names
        self._physical_cluster_shape = tuple(physical_cluster_shape)
        self._physical_cluster_dim_names = tuple(physical_cluster_dim_names)
        self._launch_shape = tuple(launch_shape)
        self._launch_dim_names = tuple(launch_dim_names)
        self._grid_group_axes = None
        self._grid_group_shape = None

    @staticmethod
    def _parse_level(level_name: str, level_desc: Any) -> tuple[list[int], list[str]]:
        if isinstance(level_desc, int):
            return [_as_positive_int(level_desc, level_name)], [level_name]
        if not isinstance(level_desc, (tuple, list)):
            raise TypeError(f"topology[{level_name!r}] must be int or list/tuple of (name, size), "
                            f"got {type(level_desc).__name__}")
        if not level_desc:
            raise ValueError(f"topology[{level_name!r}] cannot be empty")

        shape = []
        names = []
        for item in level_desc:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"topology[{level_name!r}] entries must be (name, size), got {item!r}")
            dim_name, dim_size = item
            if not isinstance(dim_name, str) or not dim_name:
                raise ValueError(f"invalid dimension name in {level_name!r}: {dim_name!r}")
            shape.append(_as_positive_int(dim_size, f"{level_name}.{dim_name}"))
            names.append(dim_name)
        return shape, names

    def __deepcopy__(self, memo):
        # device_mesh is an immutable topology descriptor; sharing the instance
        # keeps JIT global-change checks (which capture deepcopy'd values) stable.
        return self

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def dim_names(self) -> tuple[str, ...]:
        return self._dim_names

    @property
    def physical_ids(self) -> tuple[int, ...]:
        return self._physical_ids

    @property
    def launch_shape(self) -> tuple[int, ...]:
        return self._launch_shape

    @property
    def launch_dim_names(self) -> tuple[str, ...]:
        return self._launch_dim_names

    @property
    def size(self) -> int:
        return len(self._physical_ids)

    @property
    def grid_group_axes(self) -> tuple[int, ...] | None:
        return self._grid_group_axes

    @property
    def grid_group_shape(self) -> tuple[int, ...] | None:
        return self._grid_group_shape

    def axis_group(
        self,
        axes: str | Sequence[str],
        *,
        group_shape: Sequence[int] | None = None,
    ) -> "device_mesh":
        """Return dynamic per-coordinate groups spanning selected block axes."""

        if isinstance(axes, str):
            axes = (axes, )
        elif isinstance(axes, (tuple, list)):
            axes = tuple(axes)
        else:
            raise TypeError(f"axes must be a string or sequence, got {type(axes).__name__}")
        if not axes:
            raise ValueError("grid axis group must select at least one axis")
        if len(set(axes)) != len(axes):
            raise ValueError(f"grid axis group axes must be unique, got {axes}")
        unknown = tuple(axis for axis in axes if axis not in self._launch_dim_names)
        if unknown:
            raise ValueError(f"unknown grid axis group names {unknown}; launch axes are {self._launch_dim_names}")
        axis_indices = tuple(self._launch_dim_names.index(axis) for axis in axes)
        if any("block" not in self._launch_dim_names[index] for index in axis_indices):
            raise ValueError("grid axis groups require block launch axes")
        domain_extents = tuple(self._launch_shape[index] for index in axis_indices)
        if group_shape is None:
            extents = domain_extents
        else:
            if not isinstance(group_shape, (tuple, list)):
                raise TypeError("group_shape must be a list or tuple")
            extents = tuple(_as_positive_int(value, "grid axis group extent") for value in group_shape)
            if len(extents) != len(axis_indices):
                raise ValueError(f"group_shape rank {len(extents)} must match axes rank {len(axis_indices)}")
        for axis, extent, domain in zip(axes, extents, domain_extents):
            if domain % extent:
                raise ValueError(f"grid axis group extent {extent} must divide {axis!r} domain {domain}")
        return device_mesh(
            None,
            _shape=extents,
            _dim_names=axes,
            _physical_ids=tuple(range(_prod(extents))),
            _launch_shape=self._launch_shape,
            _launch_dim_names=self._launch_dim_names,
            _physical_shape=self._physical_shape,
            _device_layout=self._device_layout,
            _physical_dim_names=self._physical_dim_names,
            _physical_cluster_shape=self._physical_cluster_shape,
            _physical_cluster_dim_names=self._physical_cluster_dim_names,
            _grid_group_axes=axis_indices,
            _grid_group_shape=extents,
        )

    def flatten(self) -> "device_mesh":
        return self.reshape(self.size)

    def reshape(self, *shape: int | Sequence[int]) -> "device_mesh":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = tuple(shape[0])
        else:
            new_shape = tuple(shape)
        if not new_shape:
            raise ValueError("new shape cannot be empty")
        new_shape = tuple(_as_positive_int(v, "shape dimension") for v in new_shape)
        if _prod(new_shape) != self.size:
            raise ValueError(f"cannot reshape mesh of size {self.size} into shape {new_shape}")
        if len(new_shape) == self.ndim:
            new_dim_names = self._dim_names
        elif len(new_shape) == 1:
            new_dim_names = ("flat", )
        else:
            new_dim_names = tuple(f"dim{i}" for i in range(len(new_shape)))
        return device_mesh(
            None,
            _shape=new_shape,
            _dim_names=new_dim_names,
            _physical_ids=self._physical_ids,
            _launch_shape=self._launch_shape,
            _launch_dim_names=self._launch_dim_names,
            _physical_shape=self._physical_shape,
            _device_layout=self._device_layout,
            _physical_dim_names=self._physical_dim_names,
            _physical_cluster_shape=self._physical_cluster_shape,
            _physical_cluster_dim_names=self._physical_cluster_dim_names,
        )

    def _normalize_key(self, key: Any) -> tuple[Any, ...]:
        if not isinstance(key, tuple):
            key = (key, )

        if any(item is Ellipsis for item in key):
            if key.count(Ellipsis) > 1:
                raise IndexError("an index can only have a single ellipsis")
            ellipsis_pos = key.index(Ellipsis)
            missing = self.ndim - (len(key) - 1)
            if missing < 0:
                raise IndexError("too many indices for device_mesh")
            key = key[:ellipsis_pos] + (slice(None), ) * missing + key[ellipsis_pos + 1:]

        if len(key) > self.ndim:
            raise IndexError("too many indices for device_mesh")

        return key + (slice(None), ) * (self.ndim - len(key))

    def _linear_index(self, coords: Sequence[int]) -> int:
        index = 0
        for coord, dim_size in zip(coords, self._shape):
            index = index * dim_size + coord
        return index

    def __getitem__(self, key: Any) -> "device_mesh":
        key = self._normalize_key(key)
        selected_per_dim: list[list[int]] = []
        keep_dim: list[bool] = []

        for dim_size, dim_key in zip(self._shape, key):
            if isinstance(dim_key, int):
                idx = dim_key + dim_size if dim_key < 0 else dim_key
                if idx < 0 or idx >= dim_size:
                    raise IndexError(f"index {dim_key} out of range for dim size {dim_size}")
                selected_per_dim.append([idx])
                keep_dim.append(False)
            elif isinstance(dim_key, slice):
                indices = list(range(*dim_key.indices(dim_size)))
                if not indices:
                    raise ValueError("empty sub-mesh is not supported")
                selected_per_dim.append(indices)
                keep_dim.append(True)
            else:
                raise TypeError(f"device_mesh indices must be int/slice/ellipsis, got {type(dim_key).__name__}")

        new_shape = tuple(len(indices) for indices, keep in zip(selected_per_dim, keep_dim) if keep)
        new_dim_names = tuple(dim_name for dim_name, keep in zip(self._dim_names, keep_dim) if keep)

        new_physical_ids = []
        for coords in product(*selected_per_dim):
            new_physical_ids.append(self._physical_ids[self._linear_index(coords)])

        return device_mesh(
            None,
            _shape=new_shape,
            _dim_names=new_dim_names,
            _physical_ids=tuple(new_physical_ids),
            _launch_shape=self._launch_shape,
            _launch_dim_names=self._launch_dim_names,
            _physical_shape=self._physical_shape,
            _device_layout=self._device_layout,
            _physical_dim_names=self._physical_dim_names,
            _physical_cluster_shape=self._physical_cluster_shape,
            _physical_cluster_dim_names=self._physical_cluster_dim_names,
        )

    def _identity(self):
        return (
            self._shape,
            self._dim_names,
            self._physical_ids,
            self._physical_shape,
            self._physical_dim_names,
            self._device_layout,
            self._physical_cluster_shape,
            self._physical_cluster_dim_names,
            self._launch_shape,
            self._launch_dim_names,
            self._grid_group_axes,
            self._grid_group_shape,
        )

    @cached_property
    def _topology_key(self):
        # Both JIT and ASTSource stringify constexpr meshes. Equal-shaped slices
        # can bake different peer ranks into the kernel.
        return hashlib.sha256(repr(self._identity()).encode()).hexdigest()

    def __repr__(self):
        return f"DeviceMesh(shape={self._shape}, names={self._dim_names}, topology={self._topology_key})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, device_mesh):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())


class _BroadcastSpec:

    def __repr__(self) -> str:
        return "B"


B = _BroadcastSpec()


@dataclass(frozen=True)
class S:
    axis: str | Sequence[str]


@dataclass(frozen=True)
class P:
    axis: str | Sequence[str]


def _normalize_axis_group(spec: Any, label: str) -> tuple[str, ...]:
    if spec is None or spec is B:
        return tuple()

    if isinstance(spec, S):
        spec = spec.axis
    if isinstance(spec, P):
        spec = spec.axis

    if isinstance(spec, str):
        if not spec:
            raise ValueError(f"{label} axis name cannot be empty")
        return (spec, )

    if isinstance(spec, (tuple, list)):
        if not spec:
            return tuple()
        axes = []
        for axis in spec:
            if not isinstance(axis, str) or not axis:
                raise ValueError(f"{label} axis name must be non-empty str, got {axis!r}")
            axes.append(axis)
        if len(set(axes)) != len(axes):
            raise ValueError(f"{label} axis names must be unique, got {axes}")
        return tuple(axes)

    raise TypeError(f"{label} axis spec must be str/list/tuple/S/P/B, got {type(spec).__name__}")


def _normalize_partial_specs(partial: Any) -> tuple[str, ...]:
    if partial is None:
        return tuple()
    if isinstance(partial, (str, S, P)):
        partial = [partial]
    if not isinstance(partial, (tuple, list)):
        raise TypeError(f"partial must be a list/tuple, got {type(partial).__name__}")

    axes = []
    for item in partial:
        axes.extend(_normalize_axis_group(item, "partial"))
    if len(set(axes)) != len(axes):
        raise ValueError(f"partial axes must be unique, got {axes}")
    return tuple(axes)


@dataclass(frozen=True)
class ShardingSpec:
    mesh: device_mesh
    split: tuple[tuple[str, ...], ...]
    partial: tuple[str, ...]
    broadcast: tuple[str, ...]

    def axis_state(self, axis: str) -> str:
        if axis in self.partial:
            return "P"
        for split_axes in self.split:
            if axis in split_axes:
                return "S"
        return "B"


@dataclass(frozen=True)
class ShardedTensor:
    handle: Any
    sharding: ShardingSpec
    shape: tuple[int, ...] | None = None


def _to_python_container(value):
    """Convert ``language.tuple`` values built inside @triton.jit to Python.

    Tuple/list literals written in a kernel become ``language.tuple`` nodes, and
    their elements can be constexpr wrappers, so neither plain ``isinstance``
    checks nor the axis normalizers below can consume them directly.
    """
    if isinstance(value, tl.tuple):
        return [_to_python_container(item) for item in value.values]
    if isinstance(value, list):
        return [_to_python_container(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_python_container(item) for item in value)
    return tl._unwrap_if_constexpr(value)


def sharding(
    mesh: device_mesh,
    split: Sequence[Any] | None = None,
    partial: Sequence[Any] | None = None,
) -> ShardingSpec:
    """
    Construct a sharding spec bound to a device mesh.

    This is annotation metadata today. Communication lowering is added in later
    phases.
    """
    # Inside a @triton.jit kernel a constexpr parameter carries the mesh, so the
    # annotation helper has to peel that wrapper before validating.
    mesh = tl._unwrap_if_constexpr(mesh)
    if not isinstance(mesh, device_mesh):
        raise TypeError(f"mesh must be device_mesh, got {type(mesh).__name__}")
    split = _to_python_container(split)
    partial = _to_python_container(partial)

    split_specs: list[tuple[str, ...]] = []
    if split is None:
        split = tuple()
    if not isinstance(split, (tuple, list)):
        raise TypeError(f"split must be a list/tuple, got {type(split).__name__}")
    for split_item in split:
        split_specs.append(_normalize_axis_group(split_item, "split"))

    partial_axes = _normalize_partial_specs(partial)

    split_axes = [axis for split_item in split_specs for axis in split_item]
    if len(set(split_axes)) != len(split_axes):
        raise ValueError(f"split axes must be unique across tensor dims, got {split_axes}")

    split_set = set(split_axes)
    partial_set = set(partial_axes)

    unknown = [axis for axis in split_axes + list(partial_axes) if axis not in mesh.dim_names]
    if unknown:
        raise ValueError(f"unknown mesh axis names: {unknown}; mesh axes are {mesh.dim_names}")

    overlap = split_set.intersection(partial_set)
    if overlap:
        raise ValueError(f"mesh axis cannot be both split and partial: {sorted(overlap)}")

    broadcast = tuple(axis for axis in mesh.dim_names if axis not in split_set and axis not in partial_set)
    return ShardingSpec(
        mesh=mesh,
        split=tuple(split_specs),
        partial=tuple(axis for axis in mesh.dim_names if axis in partial_set),
        broadcast=broadcast,
    )


# ``sharding`` is also called from inside @triton.jit kernels (for example
# ``tle.gpu.alloc(..., sharding=tle.sharding(mesh, ...))``). The JIT dependency
# finder rejects references to plain Python callables, so mark it as a Triton
# builtin. Only the flag is set: the ``@builtin`` decorator would also demand a
# ``_semantic`` argument and break the host-side API (Thrive, make_sharded_tensor).
setattr(sharding, tl.TRITON_BUILTIN, True)


def make_sharded_tensor(
    handle: Any,
    sharding: ShardingSpec,
    shape: Sequence[int] | None = None,
) -> ShardedTensor:
    if not isinstance(sharding, ShardingSpec):
        raise TypeError(f"sharding must be ShardingSpec, got {type(sharding).__name__}")
    if FLAGTREE_BACKEND == "thrive":
        from .dsa.thrive.distributed import make_sharded_tensor_impl
        return make_sharded_tensor_impl(handle, sharding, shape)
    normalized_shape = None
    if shape is not None:
        if not isinstance(shape, (tuple, list)):
            raise TypeError(f"shape must be list/tuple, got {type(shape).__name__}")
        normalized_shape = tuple(_as_positive_int(v, "tensor shape") for v in shape)
        if sharding.split and len(sharding.split) != len(normalized_shape):
            raise ValueError(f"split rank ({len(sharding.split)}) must match tensor rank ({len(normalized_shape)})")
    return ShardedTensor(handle=handle, sharding=sharding, shape=normalized_shape)


def reshard(tensor: ShardedTensor, spec: ShardingSpec) -> ShardedTensor:
    """
    M4 entrypoint. Deferred by roadmap priority.
    """
    raise NotImplementedError("reshard is deferred to M4")


def _shape_to_cluster_dims(shape: Sequence[int]) -> tuple[int, int, int]:
    if not shape:
        return (1, 1, 1)
    dims = tuple(int(v) for v in shape)
    if len(dims) == 1:
        return (dims[0], 1, 1)
    if len(dims) == 2:
        return (dims[0], dims[1], 1)
    if len(dims) == 3:
        return dims
    return (_prod(dims), 1, 1)


def _mesh_to_cluster_dims(mesh: device_mesh) -> tuple[int, int, int]:
    # Prefer explicit cluster axes, then block axes, then fallback to full mesh.
    cluster_axes = [size for name, size in zip(mesh.launch_dim_names, mesh.launch_shape) if "cluster" in name]
    if not cluster_axes:
        cluster_axes = [size for name, size in zip(mesh.launch_dim_names, mesh.launch_shape) if "block" in name]
    if not cluster_axes:
        cluster_axes = list(mesh.launch_shape)
    return _shape_to_cluster_dims(cluster_axes)


def _mesh_has_axis(mesh: device_mesh, axis_token: str, *, use_launch_dims: bool = False) -> bool:
    dim_names = mesh.launch_dim_names if use_launch_dims else mesh.dim_names
    return any(axis_token in name for name in dim_names)


def _collect_cluster_members_by_outer_coord(
    mesh: device_mesh, ) -> tuple[tuple[int, ...], dict[tuple[int, ...], set[tuple[int, ...]]]]:
    cluster_axes = tuple(axis for axis, name in enumerate(mesh.launch_dim_names) if "cluster" in name)
    if not cluster_axes:
        return cluster_axes, {}

    # Physical IDs retain the complete topology domain after slicing/reshape.
    # Decode that domain first; node/device axes are outer coordinates, never
    # per-rank program_id dimensions.
    physical_shape = mesh._physical_shape
    physical_cluster_axes = tuple(mesh._physical_dim_names.index(mesh.launch_dim_names[axis]) for axis in cluster_axes)
    cluster_axis_set = set(physical_cluster_axes)
    outer_axes = tuple(axis for axis in range(len(physical_shape)) if axis not in cluster_axis_set)
    launch_size = _prod(physical_shape)
    cluster_members_by_outer_coord: dict[tuple[int, ...], set[tuple[int, ...]]] = {}

    # Inspect membership in the original launch domain so reshape()/flatten()
    # cannot turn an outer-axis slice into a false cluster-axis slice.
    for raw_physical_id in mesh.physical_ids:
        physical_id = int(raw_physical_id)
        if physical_id < 0 or physical_id >= launch_size:
            raise ValueError(f"mesh physical id {physical_id} is out of range for physical shape {physical_shape}")

        coords = [0] * len(physical_shape)
        remainder = physical_id
        for axis in range(len(physical_shape) - 1, -1, -1):
            coords[axis] = remainder % physical_shape[axis]
            remainder //= physical_shape[axis]

        outer_coord = tuple(coords[axis] for axis in outer_axes)
        cluster_coord = tuple(coords[axis] for axis in physical_cluster_axes)
        cluster_members_by_outer_coord.setdefault(outer_coord, set()).add(cluster_coord)

    return cluster_axes, cluster_members_by_outer_coord


@dataclass(frozen=True)
class _ClusterMeshAnalysis:
    cluster_axes: tuple[int, ...]
    cluster_members_by_outer_coord: dict[tuple[int, ...], set[tuple[int, ...]]]


def _is_cluster_submesh(mesh: device_mesh) -> _ClusterMeshAnalysis | None:
    """Return the cluster-submesh analysis, or ``None`` if this is not one."""
    if _mesh_uses_grid_barrier(mesh):
        return None

    cluster_axes, cluster_members_by_outer_coord = _collect_cluster_members_by_outer_coord(mesh)
    if not cluster_axes:
        return None

    cluster_size = _prod(mesh.launch_shape[axis] for axis in cluster_axes)
    if not any(len(cluster_members) < cluster_size for cluster_members in cluster_members_by_outer_coord.values()):
        return None

    return _ClusterMeshAnalysis(
        cluster_axes=cluster_axes,
        cluster_members_by_outer_coord=cluster_members_by_outer_coord,
    )


def _mesh_uses_grid_barrier(mesh: device_mesh) -> bool:
    # Heuristic for auto mode:
    # - explicit cluster axes in the barrier mesh => cluster/submesh barrier
    # - block-only axes in the barrier mesh => grid barrier
    # - empty mesh dims (scalar) fallback to launch mesh naming
    use_launch_dims = not mesh.dim_names
    return (not _mesh_has_axis(mesh, "cluster", use_launch_dims=use_launch_dims)
            and _mesh_has_axis(mesh, "block", use_launch_dims=use_launch_dims))


@dataclass(frozen=True)
class _BarrierGroupDescriptor:
    kind: str
    rank: int
    shape: tuple[int, ...]
    axes: tuple[int, ...]
    mask: tuple[int, ...]


def _infer_submesh_barrier_group(
    mesh: device_mesh,
    cluster_dims: Sequence[int],
    analysis: _ClusterMeshAnalysis | None = None,
) -> _BarrierGroupDescriptor:
    if not mesh.physical_ids:
        raise ValueError("cannot infer barrier group from an empty mesh")

    if not mesh.dim_names:
        raise NotImplementedError("scalar sub-mesh barrier is not implemented yet; provide at least one sliced axis")

    if analysis is None:
        cluster_axes, cluster_members_by_outer_coord = _collect_cluster_members_by_outer_coord(mesh)
    else:
        cluster_axes = analysis.cluster_axes
        cluster_members_by_outer_coord = analysis.cluster_members_by_outer_coord

    launch_name_to_axis = {name: i for i, name in enumerate(mesh.launch_dim_names)}
    if any(name not in mesh._physical_dim_names for name in mesh.dim_names):
        raise NotImplementedError("sub-mesh barrier currently supports slicing-derived meshes with "
                                  "axis names inherited from launch mesh")

    cluster_axis_to_local = {axis: i for i, axis in enumerate(cluster_axes)}
    axes = tuple(
        int(cluster_axis_to_local[launch_name_to_axis[name]])
        for name in mesh.dim_names
        if launch_name_to_axis.get(name) in cluster_axis_to_local)
    if len(set(axes)) != len(axes):
        raise ValueError(f"invalid subgroup axes (duplicate cluster axes): {axes}")

    shape = tuple(
        int(size)
        for name, size in zip(mesh.dim_names, mesh.shape)
        if launch_name_to_axis.get(name) in cluster_axis_to_local)
    if not shape or any(v <= 0 for v in shape):
        raise NotImplementedError(
            "scalar sub-mesh barrier is not implemented yet; provide at least one sliced cluster axis")

    member_sets = list(cluster_members_by_outer_coord.values())
    reference_members = member_sets[0]
    if any(members != reference_members for members in member_sets[1:]):
        members_by_outer_coord = {
            outer_coord: tuple(sorted(members))
            for outer_coord, members in cluster_members_by_outer_coord.items()
        }
        raise ValueError("sub-mesh barrier cannot use one mask for different cluster member selections "
                         "at different outer mesh positions (the non-cluster dimensions): "
                         f"{members_by_outer_coord}")

    cluster_shape = tuple(int(mesh.launch_shape[axis]) for axis in cluster_axes)

    def _flatten_cluster_coord(coord: tuple[int, ...]) -> int:
        member_id = 0
        for value, extent in zip(coord, cluster_shape):
            member_id = member_id * extent + int(value)
        return member_id

    # physical_ids are linear ids in the full launch mesh. The lowering
    # compares group_mask with the CTA id inside one cluster, so convert the
    # common cluster-coordinate set into cluster-local linear ids first.
    mask = tuple(sorted(_flatten_cluster_coord(coord) for coord in reference_members))
    if not mask:
        raise ValueError("sub-mesh barrier group mask cannot be empty")

    cluster_size = _prod(cluster_dims)
    if any(v < 0 or v >= cluster_size for v in mask):
        raise ValueError("sub-mesh barrier group mask contains out-of-range cluster member ids: "
                         f"mask={mask}, cluster_size={cluster_size}")
    if _prod(shape) != len(mask):
        raise ValueError("sub-mesh barrier group shape does not match the number of cluster members: "
                         f"shape={shape}, mask={mask}")

    return _BarrierGroupDescriptor(
        kind="submesh",
        rank=len(shape),
        shape=shape,
        axes=axes,
        mask=mask,
    )


def _apply_mesh_cluster_launch(mesh: device_mesh, _semantic: TLESemantic | None) -> tuple[int, int, int]:
    cluster_dims = _mesh_to_cluster_dims(mesh)
    options = getattr(_semantic.builder, "options", None)
    if options is None:
        return cluster_dims

    num_ctas = int(getattr(options, "num_ctas", 1))
    # Backends may report num_ctas=0 as "unset / default single CTA"; only
    # actively-multi-CTA launches conflict with mesh-inferred cluster dims.
    if num_ctas > 1:
        raise ValueError("mesh-driven cluster launch requires num_ctas=1; cluster size is inferred from mesh")

    existing = tuple(getattr(options, "cluster_dims", (1, 1, 1)))
    if existing != (1, 1, 1) and existing != cluster_dims:
        raise ValueError(f"conflicting cluster_dims: existing={existing}, inferred_from_mesh={cluster_dims}")

    from triton import _flagtree_backend
    backend = getattr(_flagtree_backend, "FLAGTREE_BACKEND", "")
    arch = getattr(options, "arch", None)
    if backend == "enflame" and arch in ("gcu400", "gcu410"):
        if cluster_dims != (1, 1, 1) and getattr(options, "launch_cooperative_grid", False):
            raise ValueError("mesh-driven grid distributed_barrier requires cluster_dims=(1, 1, 1); "
                             "cannot combine with a cluster launch")
        if getattr(options, "redundant_sip", False) and cluster_dims != (1, 1, 1):
            raise ValueError("redundant_sip launch requires cluster_dims=(1, 1, 1); "
                             f"got {cluster_dims}")
        if cluster_dims[2] != 1:
            raise ValueError("a non-unit Z dimension is not supported on the Enflame (GCU400/410), "
                             f"current cluster_dims is {cluster_dims}")
        if _prod(cluster_dims) > 6:
            raise ValueError("more than six CTAs is not supported on the Enflame (GCU400/410), "
                             f"current used CTAs is {_prod(cluster_dims)}")

    object.__setattr__(options, "cluster_dims", cluster_dims)
    return cluster_dims


def _apply_mesh_grid_launch(mesh: device_mesh, _semantic: TLESemantic | None) -> None:
    options = getattr(_semantic.builder, "options", None)
    if options is None:
        return

    num_ctas = int(getattr(options, "num_ctas", 1))
    if num_ctas > 1:
        raise ValueError("mesh-driven grid distributed_barrier requires num_ctas=1")

    cluster_dims = tuple(getattr(options, "cluster_dims", (1, 1, 1)))
    if cluster_dims != (1, 1, 1):
        raise ValueError("mesh-driven grid distributed_barrier requires cluster_dims=(1, 1, 1)")

    cooperative = bool(getattr(options, "supports_cooperative_grid", True))

    from triton import _flagtree_backend
    backend = getattr(_flagtree_backend, "FLAGTREE_BACKEND", "")
    arch = getattr(options, "arch", None)
    if cooperative and backend == "enflame" and arch in ("gcu400", "gcu410"):
        if getattr(options, "redundant_sip", False):
            raise ValueError("redundant_sip launch does not support cooperative grid launch")

    # Atomic grid barriers can use a resident ordinary launch on backends
    # without the CUDA cooperative-launch API. Honor the backend capability
    # when deriving the mesh contract, before codegen creates launch metadata.
    object.__setattr__(options, "launch_cooperative_grid", cooperative)


def _resolve_launch_axis(mesh: device_mesh, axis: str | int) -> int:
    if isinstance(axis, int):
        ndim = len(mesh.launch_shape)
        axis_idx = axis + ndim if axis < 0 else axis
        if axis_idx < 0 or axis_idx >= ndim:
            raise IndexError(f"axis index {axis} out of range for launch ndim {ndim}")
        return axis_idx

    if isinstance(axis, str):
        if axis not in mesh.launch_dim_names:
            raise ValueError(f"unknown mesh axis {axis!r}; available launch axes: {mesh.launch_dim_names}")
        return mesh.launch_dim_names.index(axis)

    raise TypeError(f"axis must be int or str, got {type(axis).__name__}")


def _launch_shard_id(mesh: device_mesh, axis_idx: int, _semantic):
    launch_shape = tuple(int(v) for v in mesh.launch_shape)
    launch_size = _prod(launch_shape)
    if launch_size <= 0:
        raise ValueError(f"invalid launch mesh shape: {launch_shape}")
    linear = tl.program_id(0, _semantic=_semantic)
    if launch_size > 1:
        linear = _semantic.mod(linear, launch_size)
    stride = _prod(launch_shape[axis_idx + 1:])
    if stride > 1:
        linear = _semantic.floordiv(linear, stride)
    dim = launch_shape[axis_idx]
    if dim == 1:
        return tl.full((), 0, tl.int32, _semantic=_semantic)
    return _semantic.mod(linear, dim)


def _distributed_lowering(_semantic, primitive):
    codegen_fns = getattr(_semantic.builder, "codegen_fns", {}) if _semantic is not None else {}
    return codegen_fns.get(primitive)


@tl.builtin
def shard_id(
    mesh: device_mesh | None = None,
    axis: str | int = -1,
    device_dptr=None,
    _semantic: TLESemantic | None = None,
):
    """
    Return current shard coordinate on the given launch mesh axis.

    `axis` can be axis name (`str`) or axis index (`int`, supports negative).
    `device` returns the intra-node rank; `node` returns the inter-node rank.
    The returned value is a scalar int32 tensor.
    """
    lower = _distributed_lowering(_semantic, "tle.shard_id")
    if lower is not None:
        return lower(mesh, axis, device_dptr=device_dptr, _semantic=_semantic)

    mesh = tl._unwrap_if_constexpr(mesh)
    axis = tl._unwrap_if_constexpr(axis)

    if axis in ("device", "node") and device_dptr is None:
        raise ValueError(f"device_dptr is required for axis {axis!r}")

    if axis in ("chiplet", "device"):
        return _get_local_rank(device_dptr, _semantic=_semantic, ret_dtype=tl.int32)
    if axis == "node":
        world_rank = _get_world_rank(device_dptr, _semantic=_semantic, ret_dtype=tl.int32)
        local_world_size = n_pes(device_dptr, _semantic=_semantic, ret_dtype=tl.int32)
        return _semantic.floordiv(world_rank, local_world_size)

    if not isinstance(mesh, device_mesh):
        raise TypeError(f"mesh must be device_mesh, got {type(mesh).__name__}")
    axis_idx = _resolve_launch_axis(mesh, axis)
    # A block-only launch mesh describes cooperative-grid coordinates.  Only
    # explicit cluster axes are allowed to mutate the hardware cluster launch
    # contract; treating block axes as cluster dimensions makes shard_id()
    # incompatible with distributed_barrier() on the same grid mesh.
    if any("cluster" in name for name in mesh.launch_dim_names):
        _apply_mesh_cluster_launch(mesh, _semantic)
    return _launch_shard_id(mesh, axis_idx, _semantic)


def _normalize_barrier_space(space: str | attr.FlagCXTeamKind | None) -> str | None:
    space = tl._unwrap_if_constexpr(space)
    if space is None:
        return None
    if isinstance(space, str):
        normalized = space.lower()
        if normalized not in _SPACE_TO_TEAM_KIND:
            expected = ", ".join(sorted(_SPACE_TO_TEAM_KIND))
            raise ValueError(f"space must be one of {expected}, got {space!r}")
        team_kind_value = _SPACE_TO_TEAM_KIND[normalized]
    elif isinstance(space, attr.FlagCXTeamKind):
        team_kind_value = int(space)
    else:
        raise TypeError(f"space must be str, attr.FlagCXTeamKind, or None, got {type(space).__name__}")
    if attr.FlagCXTeamKind.from_int(team_kind_value) is None:
        raise ValueError(f"space {space!r} is outside the FlagCX team-kind range")
    return ("device", "inter", "world")[team_kind_value]


def _parse_barrier_enum_arg(arg) -> str:
    # Successor of the base _parse_device_barrier_args: normalize
    # BarrierKind/GroupKind/MemoryOrder enums or raw strings to lowercase str.
    arg = tl._unwrap_if_constexpr(arg)
    if isinstance(arg, (BarrierKind, GroupKind, MemoryOrder)):
        return arg.value
    return str(arg).lower()


def _normalize_memory_order(order) -> attr.MemoryOrder:
    # Normalize MemoryOrder enum / raw string to the builder-side enum attr.
    order = tl._unwrap_if_constexpr(order)
    if isinstance(order, attr.MemoryOrder):
        return order
    if isinstance(order, MemoryOrder):
        return attr.MemoryOrder.from_str(order.value)
    return attr.MemoryOrder.from_str(str(order).lower())


def _require_memory_order(order) -> attr.MemoryOrder:
    normalized = _normalize_memory_order(order)
    if normalized is None:
        raise ValueError(f"order must be 'relaxed', 'acquire', 'release', or 'acqrel', got {order!r}")
    return normalized


def _validate_barrier_space_mesh(mesh: device_mesh | None, space: str, device_dptr=None) -> None:
    if mesh is None:
        raise ValueError(f"space={space!r}: mesh is required")
    required_axis = "device" if space == "device" else "node"
    if not _mesh_has_axis(mesh, required_axis):
        raise ValueError(f"space={space!r} requires mesh to define a '{required_axis}' topology axis")
    if device_dptr is None:
        raise ValueError(f"space={space!r}: device_dptr is required")


def _handle_explicit_space_barrier(mesh: device_mesh | None, space: str | attr.FlagCXTeamKind | None, device_dptr=None,
                                   barrier_kind: BarrierKind | str = BarrierKind.SYNC,
                                   group_kind: str | GroupKind | attr.FlagCXCoopKind = GroupKind.BLOCK,
                                   index: int | None = 0, context_id: int = 0,
                                   order: attr.MemoryOrder | MemoryOrder | str | int | None = MemoryOrder.ACQ_REL,
                                   memory_scope: attr.SyncScope | MemoryScope | str = MemoryScope.SYSTEM,
                                   _semantic=None) -> bool:
    space = tl._unwrap_if_constexpr(space)
    # Thrive chiplet barrier: bypass FlagCX normalization and lower through the
    # device-space create_distributed_barrier path. Same permissiveness as the
    # pre-refactor chiplet path: mesh/device_dptr are optional (None src) so
    # tle.distributed_barrier(space="chiplet") works without a mesh.
    if isinstance(space, str) and space.lower() == "chiplet":
        if mesh is not None and not _mesh_has_axis(mesh, "chiplet", use_launch_dims=True):
            raise ValueError("space='chiplet' requires mesh to define a 'chiplet' topology axis")
        builder = _semantic.builder
        ptr = _parse_src_arg(builder, device_dptr, 1) if device_dptr is not None else None
        builder.create_distributed_barrier(
            src=ptr,
            barrier_index=index or 0,
            space="chiplet",
            group_kind=_parse_barrier_enum_arg(group_kind),
            order=_require_memory_order(order),
            barrier_kind=_parse_barrier_enum_arg(barrier_kind),
            context_id=tl._unwrap_if_constexpr(context_id),
            memory_scope=attr.SyncScope.from_str("system"),
        )
        return True
    space = _normalize_barrier_space(space)
    if space is None:
        return False
    _validate_barrier_space_mesh(mesh, space, device_dptr=device_dptr)
    context_id = tl._unwrap_if_constexpr(context_id)
    if not isinstance(context_id, int):
        raise TypeError(f"context_id must be a compile-time int, got {type(context_id).__name__}")
    if context_id < 0 or context_id > 0x7FFFFFFF:
        raise ValueError(f"context_id must be in int32 range, got {context_id}")
    builder = _semantic.builder
    ptr = _parse_src_arg(builder, device_dptr, 1)

    group_kind = tl._unwrap_if_constexpr(group_kind)
    if isinstance(group_kind, attr.FlagCXCoopKind):
        group_kind = ("thread", "warp", "block")[int(group_kind)]
    elif isinstance(group_kind, GroupKind):
        group_kind = group_kind.value
    else:
        group_kind = str(group_kind).lower()

    order = _require_memory_order(order)

    barrier_kind = tl._unwrap_if_constexpr(barrier_kind)
    if isinstance(barrier_kind, BarrierKind):
        barrier_kind = barrier_kind.value
    else:
        barrier_kind = str(barrier_kind).lower()

    memory_scope = tl._unwrap_if_constexpr(memory_scope)
    if isinstance(memory_scope, attr.SyncScope):
        pass
    elif isinstance(memory_scope, MemoryScope):
        memory_scope = attr.SyncScope.from_str(memory_scope.value)
    else:
        memory_scope = attr.SyncScope.from_str(str(memory_scope).lower())
    if memory_scope is None:
        raise ValueError(f"memory_scope must be 'system', 'device', 'block', or 'thread', got {memory_scope!r}")

    builder.create_distributed_barrier(
        src=ptr,
        barrier_index=index or 0,
        space=space,
        group_kind=group_kind,
        order=order,
        barrier_kind=barrier_kind,
        context_id=context_id,
        memory_scope=memory_scope,
    )
    return True


def _use_dsa_barrier(builder) -> bool:
    # The tsingmicro backend consumes dsa::DistributedBarrierOp in its TLEToMK
    # pass; the tle-dialect barrier only lowers on NVIDIA backends.
    from triton._flagtree_backend import FLAGTREE_BACKEND
    if FLAGTREE_BACKEND != "tsingmicro":
        return False
    return hasattr(builder, "create_dsa_distributed_barrier")


def _emit_cluster_submesh_barrier(subgroup: _BarrierGroupDescriptor, builder) -> None:
    if _use_dsa_barrier(builder):
        builder.create_dsa_distributed_barrier(
            subgroup.kind,
            list(subgroup.shape),
            list(subgroup.axes),
            list(subgroup.mask),
        )
        return
    if not hasattr(builder, "create_distributed_barrier"):
        raise NotImplementedError("sub-mesh distributed_barrier requires TLE builder support; "
                                  f"inferred subgroup descriptor: rank={subgroup.rank}, "
                                  f"shape={subgroup.shape}, axes={subgroup.axes}, size={len(subgroup.mask)}")
    try:
        builder.create_distributed_barrier(
            subgroup.kind,
            list(subgroup.shape),
            list(subgroup.axes),
            list(subgroup.mask),
        )
    except TypeError as exc:
        raise NotImplementedError(
            "sub-mesh distributed_barrier requires rebuilt TLE extension with "
            "group-aware create_distributed_barrier(group_kind, group_shape, group_axes, group_mask); "
            f"inferred subgroup descriptor: rank={subgroup.rank}, "
            f"shape={subgroup.shape}, axes={subgroup.axes}, size={len(subgroup.mask)}") from exc


def _handle_cluster_submesh_barrier(
    mesh: device_mesh,
    _semantic,
    analysis: _ClusterMeshAnalysis | None = None,
) -> None:
    cluster_dims = _mesh_to_cluster_dims(mesh)
    subgroup = _infer_submesh_barrier_group(mesh, cluster_dims, analysis)
    _apply_mesh_cluster_launch(mesh, _semantic)
    _emit_cluster_submesh_barrier(subgroup, _semantic.builder)


@tl.builtin
def distributed_barrier(mesh: device_mesh | None = None, device_dptr=None,
                        space: str | attr.FlagCXTeamKind | None = None,
                        group_kind: str | GroupKind | attr.FlagCXCoopKind = GroupKind.BLOCK,
                        barrier_kind: BarrierKind | str = BarrierKind.SYNC,
                        order: attr.MemoryOrder | MemoryOrder | str | int | None = MemoryOrder.ACQ_REL,
                        _semantic: TLESemantic | None = None, index: int | None = 0, context_id: int = 0,
                        memory_scope: attr.SyncScope | MemoryScope | str = MemoryScope.SYSTEM):
    """
    M3 entrypoint: distributed synchronization primitive.
    Dispatch order:
    - sliced cluster mesh: cluster submesh synchronization
    - explicit space: intra/device, inter/node, world synchronization
    - block-only mesh: cooperative grid synchronization
    - otherwise: full cluster synchronization


    For an explicit-space FlagCX barrier, ``space`` accepts any alias in
    ``_SPACE_TO_TEAM_KIND`` (``intra``/``intra_node``/``device``,
    ``inter``/``inter_node``/``node``, ``world``) or an
    ``attr.FlagCXTeamKind``, and is canonicalized to
    ``device``/``inter``/``world``. ``group_kind`` accepts
    ``thread``/``warp``/``block`` or an ``attr.FlagCXCoopKind``.
    ``memory_scope`` accepts ``system``/``device``/``block``/``thread`` or a
    ``MemoryScope`` value and controls the FlagCX memory scope. It is used only
    for explicit-space barriers.
    ``index`` selects the barrier channel and ``context_id`` selects the
    pre-created FlagCX device context.
    Both values must agree across all participants in the barrier.
    """
    lower = _distributed_lowering(_semantic, "tle.distributed_barrier")
    if lower is not None:
        return lower(mesh, device_dptr, space, group_kind, barrier_kind, order, index=index, context_id=context_id,
                     memory_scope=memory_scope, _semantic=_semantic)

    mesh = tl._unwrap_if_constexpr(mesh)
    if mesh is not None and not isinstance(mesh, device_mesh):
        raise TypeError(f"mesh must be device_mesh or None, got {type(mesh).__name__}")

    if mesh is not None:
        cluster_analysis = _is_cluster_submesh(mesh)
        if cluster_analysis is not None:
            return _handle_cluster_submesh_barrier(mesh, _semantic, cluster_analysis)

    if _handle_explicit_space_barrier(mesh, space, device_dptr=device_dptr, barrier_kind=barrier_kind,
                                      group_kind=group_kind, index=index, context_id=context_id, order=order,
                                      memory_scope=memory_scope, _semantic=_semantic):
        return None

    use_grid = mesh is not None and _mesh_uses_grid_barrier(mesh)
    if use_grid:
        if mesh is not None:
            _apply_mesh_grid_launch(mesh, _semantic)
        builder = _semantic.builder
        if not hasattr(builder, "create_distributed_barrier"):
            raise NotImplementedError("grid distributed_barrier requires TLE builder support")
        group_axes = mesh.grid_group_axes if mesh is not None else None
        group_shape = mesh.grid_group_shape if mesh is not None else None
        try:
            if group_axes is not None and group_shape is not None:
                builder.create_distributed_barrier(
                    "grid_axis",
                    list(group_shape),
                    list(group_axes),
                    [],
                    list(mesh.launch_shape),
                )
            else:
                builder.create_distributed_barrier("grid", [], [], [])
            return None
        except TypeError as exc:
            raise NotImplementedError("grid distributed_barrier requires rebuilt TLE extension with "
                                      "group-aware create_distributed_barrier(group_kind, group_shape, "
                                      "group_axes, group_mask, group_domain_shape)") from exc

    if mesh is not None:
        _apply_mesh_cluster_launch(mesh, _semantic)

    builder = _semantic.builder
    if _use_dsa_barrier(builder):
        builder.create_dsa_distributed_barrier("", [], [], [])
        return None
    if hasattr(builder, "create_distributed_barrier"):
        builder.create_distributed_barrier()
    else:
        # Compatibility fallback for environments where the C++ extension
        # has not been rebuilt yet.
        builder.create_barrier()
    return None


def _unwrap_remote_shard_id(shard_id: Any):
    shard_id = tl._unwrap_if_constexpr(shard_id)
    # Tuple literals in JIT functions are represented as tl.tuple even when
    # every coordinate is compile-time constant. Convert them back to a Python
    # tuple so the shared compile-time coordinate path can process them.
    if isinstance(shard_id, tl.tuple):
        shard_id = tuple(shard_id)
    return shard_id


def _normalize_remote_shard_id(
    shard_id: Any,
    scope: device_mesh | None,
) -> int:
    shard_id = _unwrap_remote_shard_id(shard_id)
    scope = tl._unwrap_if_constexpr(scope)

    if isinstance(shard_id, int):
        if shard_id < 0:
            raise ValueError(f"shard_id must be >= 0, got {shard_id}")
        return shard_id

    if not isinstance(shard_id, (tuple, list)):
        raise TypeError(f"shard_id must be int or tuple/list of ints, got {type(shard_id).__name__}")
    if not shard_id:
        raise ValueError("shard_id tuple cannot be empty")
    if not all(isinstance(v, int) for v in shard_id):
        raise TypeError(f"shard_id tuple must contain ints, got {shard_id!r}")

    if scope is None:
        raise ValueError("tuple shard_id requires scope=device_mesh to linearize coordinates")
    if not isinstance(scope, device_mesh):
        raise TypeError(f"scope must be device_mesh when shard_id is tuple, got {type(scope).__name__}")
    if len(shard_id) != scope.ndim:
        raise ValueError(f"tuple shard_id rank mismatch: got {len(shard_id)}, expected {scope.ndim}")

    linear = 0
    for idx, dim in zip(shard_id, scope.shape):
        if idx < 0 or idx >= dim:
            raise ValueError(f"shard_id coordinate {idx} out of range for dim size {dim}")
        linear = linear * dim + idx
    return linear


def _is_buffered_tensor_like(value: Any) -> bool:
    return (not isinstance(value, tl.tensor) and value.__class__.__name__ == "buffered_tensor"
            and hasattr(value, "handle") and hasattr(value, "type"))


def _normalize_compile_time_remote_shard_id(
    shard_id: int | tuple[int, ...] | list[int],
    scope: device_mesh | None,
    space: str = "cluster",
) -> int:
    linear_shard_id = _normalize_remote_shard_id(shard_id, scope)
    # Integers already name a rank. Only coordinates are relative to the view.
    if isinstance(shard_id, (tuple, list)) and scope is not None:
        if space == "node":
            linear_shard_id = scope.physical_ids[linear_shard_id]
        elif space == "device" and scope._device_layout is not None:
            stride, count = scope._device_layout
            linear_shard_id = (scope.physical_ids[linear_shard_id] // stride) % count
    if linear_shard_id > 0x7FFFFFFF:
        raise ValueError(f"linearized shard_id {linear_shard_id} exceeds int32 range")
    return linear_shard_id


def _normalize_runtime_remote_shard_id_tensor(shard_id_tensor: tl.tensor) -> tl.tensor:
    if not shard_id_tensor.dtype.is_int() or shard_id_tensor.dtype.primitive_bitwidth != 32:
        raise TypeError("runtime shard_id must be a scalar int32 tensor/value")
    if shard_id_tensor.shape:
        raise ValueError("runtime shard_id must be scalar (shape=())")
    return shard_id_tensor


def _create_remote_pointers_tensor(
    tensor: tl.tensor,
    shard_id_tensor: tl.tensor,
    _semantic: TLESemantic | None,
    dtype: tl.dtype = None,
    space: str = "cluster",
    offset: int | tl.tensor | None = None,
) -> tl.tensor:
    builder = _semantic.builder

    if not hasattr(builder, "create_remote_pointers"):
        raise RuntimeError("remote pointer lowering requires TLE remote_pointers support in the active Triton build")
    if not isinstance(space, str):
        space = tl._unwrap_if_constexpr(space)
    if space == "device":
        dtype = dtype
    else:
        dtype = tensor.dtype.element_ty if dtype is None else dtype

    remote_ptr_dtype = tl.pointer_type(*{
        "cluster": (dtype, 7),
        "chiplet": (dtype, 1),
        "device": (dtype, 1),
    }.get(space))
    if space == 'cluster' and tensor and tensor.type.is_block():
        remote_type = tl.block_type(remote_ptr_dtype, list(tensor.shape)).to_ir(builder)
    else:
        remote_type = remote_ptr_dtype.to_ir(builder)

    if space != "device" and offset is not None:
        raise ValueError(f"offset is only supported for device space remote pointers, got space={space!r}")

    if space == "device":
        if offset is None:
            raise ValueError("device space remote pointers require an offset")
        offset_tensor = offset if isinstance(offset, tl.tensor) else _semantic.to_tensor(offset)
        if not offset_tensor.dtype.is_int():
            raise TypeError(f"offset must be an integer scalar, got {offset_tensor.dtype}")
        # flagcxGetIntraPointerC accepts a single int64_t offset, so only
        # scalar offsets (shape == ()) are allowed. Non-scalar tensor offsets
        # are rejected here before reaching the C++ builder.
        if offset_tensor.shape != ():
            raise ValueError(f"offset must be a scalar integer, got shape {offset_tensor.shape}")
        # Normalize to i64 to match the MLIR verifier expectation.
        # Use tl.cast with explicit _semantic because .to() is a builtin and
        # must receive _semantic when called outside the JIT compiler's
        # automatic injection (e.g. inside this helper).
        if offset_tensor.dtype != tl.int64:
            offset_tensor = tl.cast(offset_tensor, tl.int64, _semantic=_semantic)
        # create_dist_tensor exposes registered memory at index 0 and the
        # communicator at index 1.
        ptr = _parse_src_arg(builder, tensor, 0)
        remote_op = builder.create_remote_pointers(remote_type, ptr, shard_id_tensor.handle, space,
                                                   offset_tensor.handle)
    else:
        remote_op = builder.create_remote_pointers(remote_type, tensor.handle, shard_id_tensor.handle, space)
    if space == "cluster" and tensor and tensor.type.is_block():
        return tl.tensor(remote_op.get_result(0), tl.block_type(remote_ptr_dtype, list(tensor.shape)))
    return tl.tensor(remote_op.get_result(0), remote_ptr_dtype)


def _check_cluster_remote_pointer(tensor: tl.tensor, shard_id: int | tuple[int, ...] | list[int],
                                  scope: device_mesh | None) -> None:
    if not isinstance(tensor, tl.tensor):
        raise TypeError(f"tensor must be tl.tensor, got {type(tensor).__name__}")
    if not tensor.dtype.is_ptr():
        raise TypeError(f"{tensor.dtype}, cluster remote pointer internal path requires a pointer tensor")

    if tensor.dtype.address_space == 7:
        # Pointer is already in cluster-shared space. Preserve compatibility
        if isinstance(shard_id, (int, tuple, list)):
            linear_shard_id = _normalize_compile_time_remote_shard_id(shard_id, scope)
            if linear_shard_id == 0:
                return tensor
            raise ValueError("remote(pointer, ...) on cluster-shared pointers only supports shard_id=0")
        raise ValueError("remote(pointer, ...) on cluster-shared pointers requires compile-time shard_id=0")

    if tensor.dtype.address_space != 3:
        raise TypeError(f"{tensor.dtype}, cluster remote pointer internal path requires cluster-shared pointers "
                        "(addrspace=7)")


def _check_device_remote_pointer(tensor: tl.tensor, shard_id: int | tuple[int, ...] | list[int],
                                 scope: device_mesh | None) -> None:
    ...


def _check_chiplet_remote_pointer(tensor: tl.tensor, shard_id: int | tuple[int, ...] | list[int],
                                  scope: device_mesh | None) -> None:
    if not isinstance(tensor, tl.tensor):
        raise TypeError(f"tensor must be tl.tensor, got {type(tensor).__name__}")
    if not tensor.dtype.is_ptr():
        raise TypeError(f"{tensor.dtype}, chiplet remote pointer requires a pointer tensor")


def _remote_pointer(
    tensor: tl.tensor,
    shard_id,
    space: str = "cluster",
    scope: device_mesh | None = None,
    dtype: tl.dtype = None,
    offset: int | tl.tensor | None = None,
    _semantic: TLESemantic | None = None,
) -> tl.tensor:

    if not isinstance(tensor, tl.tensor) and space not in ("chiplet", "device"):
        raise TypeError(f"tensor must be tl.tensor, got {type(tensor).__name__}")

    space = tl._unwrap_if_constexpr(space)
    res = {
        "cluster": _check_cluster_remote_pointer,
        "chiplet": _check_chiplet_remote_pointer,
        "device": _check_device_remote_pointer,
    }[space](tensor, shard_id, scope)
    if isinstance(res, tl.tensor):
        return res
    # Compile-time constant shard id path.
    if isinstance(shard_id, (int, tuple, list)):
        linear_shard_id = _normalize_compile_time_remote_shard_id(shard_id, scope, space)
        shard_id_tensor = _semantic.to_tensor(int(linear_shard_id))
        shard_id_tensor = _normalize_runtime_remote_shard_id_tensor(shard_id_tensor)
        return _create_remote_pointers_tensor(tensor, shard_id_tensor, _semantic, dtype=dtype, space=space,
                                              offset=offset)

    # Runtime shard id path. This materializes a TLE op that carries the
    # runtime i32 shard id through lowering.
    shard_id_tensor = shard_id if isinstance(shard_id, tl.tensor) else _semantic.to_tensor(shard_id)
    shard_id_tensor = _normalize_runtime_remote_shard_id_tensor(shard_id_tensor)

    return _create_remote_pointers_tensor(tensor, shard_id_tensor, _semantic, dtype=dtype, space=space, offset=offset)


def _normalize_transfer_elem_bytes(dtype) -> int:
    dtype = tl._unwrap_if_constexpr(dtype)
    if not isinstance(dtype, tl.dtype):
        raise TypeError(f"remote transfer dtype must be a scalar Triton dtype, got {type(dtype).__name__}")
    elem_bytes = dtype.itemsize
    if elem_bytes <= 0:
        raise ValueError(f"remote transfer dtype must be byte-addressable, got {dtype}")
    return elem_bytes


def _normalize_transfer_peer(shard_id, scope, space, _semantic) -> tl.tensor:
    shard_id = _unwrap_remote_shard_id(shard_id)
    scope = tl._unwrap_if_constexpr(scope)
    if scope is not None and not isinstance(scope, device_mesh):
        raise TypeError(f"{space} space scope must be device_mesh or None, got {type(scope).__name__}")

    if isinstance(shard_id, (int, tuple, list)):
        peer = _normalize_compile_time_remote_shard_id(shard_id, scope, space)
        shard_id = _semantic.to_tensor(peer)
    elif not isinstance(shard_id, tl.tensor):
        shard_id = _semantic.to_tensor(shard_id)
    return _normalize_runtime_remote_shard_id_tensor(shard_id)


def _normalize_transfer_context_id(context_id) -> int:
    context_id = tl._unwrap_if_constexpr(context_id)
    if isinstance(context_id, bool):
        raise TypeError("remote transfer context_id must be an integer, not bool")
    if not isinstance(context_id, int):
        raise TypeError(f"remote transfer context_id must be a compile-time int, got {type(context_id).__name__}")
    if context_id < 0 or context_id > 0x7FFFFFFF:
        raise ValueError(f"remote transfer context_id must be in int32 range, got {context_id}")
    return context_id


def _create_transfer_remote_pointer(ctx, shard_id, scope, space, dtype, coopkind, context_id, order, signal_slot,
                                    local_mem, _semantic) -> tl.tensor:
    from triton.runtime import DistributedRtContext
    if dtype is None:
        raise TypeError(f'tle.remote(..., space="{space}") in copy mode requires dtype')

    ctx = tl._unwrap_if_constexpr(ctx)
    if not isinstance(ctx, (DistributedRtContext, tl.tuple)):
        raise TypeError(f"{space} space requires DistributedRtContext or a (memory, communicator) handle pair")

    builder = _semantic.builder
    if not hasattr(builder, "create_remote_pointers"):
        raise RuntimeError("remote transfer requires TLE remote_pointers support in the active Triton build")

    peer = _normalize_transfer_peer(shard_id, scope, space, _semantic)
    dtype = tl._unwrap_if_constexpr(dtype)
    _normalize_transfer_elem_bytes(dtype)
    context_id = _normalize_transfer_context_id(context_id)
    order = _require_memory_order(order) if order is not None else None
    coop_kind = tl._unwrap_if_constexpr(coopkind)
    if coop_kind is None:
        coop_kind = GroupKind.BLOCK
    coop_kind = coop_kind.value if isinstance(coop_kind, GroupKind) else str(coop_kind).lower()
    coop_kind = attr.FlagCXCoopKind.from_str(coop_kind)
    if coop_kind is None:
        expected = "thread, warp, or block"
        raise ValueError(f"coopkind must be {expected}, got {coop_kind!r}")

    src_mem = _parse_src_arg(builder, ctx, 0)
    comm = _parse_src_arg(builder, ctx, 1)
    if src_mem is None or comm is None:
        raise TypeError("remote copy requires explicit (memory, communicator) handles on this backend")
    options = {}
    if signal_slot is not None:
        if order is not None and order != _require_memory_order("relaxed"):
            raise ValueError("a signaled network PUT requires relaxed order")
        if (isinstance(signal_slot, tl.tensor) and signal_slot.dtype.is_int()
                and signal_slot.dtype.primitive_bitwidth > 32):
            raise TypeError("signal_slot must fit in i32 without truncation")
        options["signal_slot"] = _normalize_signal_scalar(signal_slot, "signal_slot", tl.int32, _semantic).handle
    if local_mem is not None:
        if not isinstance(local_mem, tl.tensor) or local_mem.shape or local_mem.dtype not in (tl.int64, tl.uint64):
            raise TypeError("local_mem must be a scalar 64-bit device memory handle")
        options["local_mem"] = local_mem.handle
    remote_ptr_dtype = tl.pointer_type(dtype, 1)
    remote_op = builder.create_remote_pointers(
        remote_ptr_dtype.to_ir(builder),
        src_mem,
        peer.handle,
        space,
        None,
        comm,
        context_id,
        coop_kind,
        transfer=space == "device",
        order=order,
        **options,
    )
    return tl.tensor(remote_op.get_result(0), remote_ptr_dtype)


_DEFAULT_REMOTE_SPACE = object()


@tl.builtin
def remote(
    tensor=tl.tensor | None,
    shard_id=None,
    scope: device_mesh | None = None,
    space: str | object = _DEFAULT_REMOTE_SPACE,
    dtype: tl.dtype = None,
    offset: int | tl.tensor | None = None,
    coopkind: GroupKind | str | None = None,
    context_id: int = 0,
    mode: str | None = None,
    order: MemoryOrder | attr.MemoryOrder | str | None = None,
    signal_slot: int | tl.tensor | None = None,
    local_mem: tl.tensor | None = None,
    _semantic: TLESemantic | None = None,
):
    """
    M3 entrypoint: mark distributed access target.

    Supported input:
    - tle buffered_tensor: returns a remote-marked buffered tensor; caller
      should then use `tle.gpu.local_ptr(...)` to materialize remote pointers.
    - tl.tensor shared-memory pointer (scalar or tensor): returns remote
      pointer directly.
    - DistributedRtContext or a runtime (memory, communicator) pair in
      copy mode produces a marker for a contiguous load/store copy.

    In cluster space, `shard_id` is the target block id within the cluster.
    In device space, an integer names a node-local rank. Tuple coordinates
    are relative to `scope` and resolve to the original node-local rank even
    when the device mesh has been sliced or reshaped.
    For cluster/device pointer paths, when `scope` is provided, launch cluster
    dimensions are inferred from that mesh and this mode requires `num_ctas=1`
    (one program maps to one block).

    Copy mode is selected by `space="node"`. For `space="device"`, use
    `mode="copy"` or set `FLAGCX_LOAD=ON` on the NVIDIA backend.
    In copy mode, pass a registered-memory `DistributedRtContext` or a pair
    of scalar 64-bit device handles `(memory, communicator)`. MUSA copies
    require the runtime handle pair. A local load
    and a store through the marker perform a put. Reversing the copy
    performs a get. The local buffer must be a kernel pointer argument.
    For `space="node"`, use `local_mem` to supply a separate local
    registration handle for that buffer. The caller is responsible for
    matching runtime handles to registered allocations.

    A node put with `signal_slot` uses one network PUT that increments
    the peer's signal after payload delivery. It requires a network context
    and relaxed order. The caller provides an allocated, in-range slot
    (a nonnegative scalar i32), waits with acquire semantics on the
    receiver, and manages send-buffer completion before reuse.

    Scalar copies transfer one element and default source/destination offsets
    to zero. Tensor copies require the same contiguous range
    `tl.arange(0, N)`. Unmasked copies or a shared prefix mask
    `offsets < valid_n` are supported when `1 <= valid_n <= N`. Constant
    violations are rejected during compilation; dynamic violations trigger a
    device assertion.
    Without `tl.arange`, an unmasked scalar transfer moves one element;
    `valid_n`/scalar masks are rejected. Sparse, multidimensional,
    strided, non-zero-start, or mismatched ranges are rejected.

    `dtype` is required. `coopkind` defaults to `GroupKind.BLOCK`, and
    `context_id` defaults to zero and must be a compile-time integer in
    `[0, INT32_MAX]`, selecting an existing context if FlagCX uses the network
    path. `shard_id` is a world rank for node space and a node-local rank for
    device space. A compile-time mesh coordinate requires `scope=device_mesh`.

    In copy mode, `order` sets the FlagCX put/get memory order. It accepts
    a compile-time `MemoryOrder` or a string (`"relaxed"`, `"acquire"`,
    `"release"`, `"acq_rel"` or `"acqrel"`). The default is `"relaxed"`.
    On the FlagCX peer-to-peer path, `"release"` and `"acq_rel"` fence before
    a put, and `"acquire"` and `"acq_rel"` fence after a get. The network path
    uses FlagCX's transport ordering.

    Use pointer arithmetic for offsets in copy mode. For direct device
    pointer access, `offset` is the required remote-memory element offset and
    may be a Python `int` or scalar integer `tl.tensor`.
    The default space is cluster for GPU shared memory and device for
    Ascend SHMEM.
    """
    signal_slot = tl._unwrap_if_constexpr(signal_slot)
    local_mem = tl._unwrap_if_constexpr(local_mem)
    lower = _distributed_lowering(_semantic, "tle.remote")
    if signal_slot is not None or local_mem is not None:
        if lower is not None or tl._unwrap_if_constexpr(space) != "node":
            raise TypeError("signal_slot and local_mem require node space with FlagCX copy support")
    if lower is not None:
        return lower(tensor, shard_id, scope, None if space is _DEFAULT_REMOTE_SPACE else space, dtype, offset,
                     coopkind=coopkind, context_id=context_id, _semantic=_semantic)

    if space is _DEFAULT_REMOTE_SPACE:
        space = "cluster"
    space = tl._unwrap_if_constexpr(space)
    if not isinstance(space, str):
        raise TypeError(f"space must be str, got {type(space).__name__}")
    if space not in ("cluster", "chiplet", "device", "node"):
        raise ValueError(f"space must be 'cluster', 'chiplet', 'device', or 'node', got {space!r}")
    mode = tl._unwrap_if_constexpr(mode)
    if mode is not None:
        if not isinstance(mode, str) or mode != "copy":
            raise ValueError('mode must be None or "copy"')
        if space not in ("device", "node"):
            raise ValueError(f'{space} space does not support mode="copy"')
    shard_id = _unwrap_remote_shard_id(shard_id)
    scope = tl._unwrap_if_constexpr(scope)
    offset = tl._unwrap_if_constexpr(offset)
    order = tl._unwrap_if_constexpr(order)
    if (space == "node" or mode == "copy"
            or (space == "device" and getattr(_semantic.builder.options, "flagcx_load", False))):
        if offset is not None:
            raise TypeError(f'tle.remote(..., space="{space}") in copy mode does not accept offset; '
                            'add element offsets to the returned pointer')
        remote_ptr = _create_transfer_remote_pointer(tensor, shard_id, scope, space, dtype, coopkind, context_id, order,
                                                     signal_slot, local_mem, _semantic)
        if space == "device" and scope is not None:
            _apply_mesh_cluster_launch(scope, _semantic)
        return remote_ptr
    transfer_only_args = ["coopkind"] if coopkind is not None else []
    unwrapped_context_id = tl._unwrap_if_constexpr(context_id)
    if not isinstance(unwrapped_context_id, int) or unwrapped_context_id != 0:
        transfer_only_args.append("context_id")
    if order is not None:
        transfer_only_args.append("order")
    if transfer_only_args:
        raise TypeError(f'{space} space does not accept copy-only argument(s): '
                        f'{", ".join(transfer_only_args)}')
    if scope is not None and not isinstance(scope, device_mesh):
        raise TypeError(f"scope must be device_mesh or None, got {type(scope).__name__}")
    if scope is not None and space != "chiplet":
        _apply_mesh_cluster_launch(scope, _semantic)

    # Direct pointer path: support local_ptr scalar/tensor values and return
    # remote pointer with preserved shape.
    if isinstance(tensor, tl.tensor) or (space in ("chiplet", "device")):
        return _remote_pointer(tensor, shard_id, scope=scope, space=space, _semantic=_semantic, dtype=dtype,
                               offset=offset)

    # Buffered tensor path: carry remote metadata and let `local_ptr` materialize
    # remote pointers later.
    if _is_buffered_tensor_like(tensor):
        if offset is not None:
            raise NotImplementedError("offset is not supported for buffered_tensor in tle.remote; "
                                      "use tle.remote(in_ptr, ..., offset=...) with a pointer tensor instead")
        if (hasattr(tensor, "_tle_remote_shard_id") or hasattr(tensor, "_tle_remote_scope")
                or hasattr(tensor.type, "_tle_remote_shard_id") or hasattr(tensor.type, "_tle_remote_scope")):
            raise ValueError("remote(buffered_tensor, ...) cannot be applied twice; "
                             "materialize pointer views with tle.gpu.local_ptr(remote_buffer, indices)")
        if isinstance(shard_id, (int, tuple, list)):
            shard_id = _normalize_compile_time_remote_shard_id(shard_id, scope)
        else:
            shard_id_tensor = shard_id if isinstance(shard_id, tl.tensor) else None
            if shard_id_tensor is None:
                if _semantic is None:
                    raise TypeError("runtime shard_id for remote(buffered_tensor, ...) must be scalar int32 "
                                    "and requires JIT semantic context for materialization")
                shard_id_tensor = _semantic.to_tensor(shard_id)
            shard_id = _normalize_runtime_remote_shard_id_tensor(shard_id_tensor)
        # Keep remote metadata on buffered_tensor.type so it survives value
        # reconstruction in JIT interpreter paths (value-level attrs can drop).
        remote_buffer = copy.copy(tensor)
        remote_type = copy.copy(tensor.type)
        try:
            setattr(remote_type, "_tle_remote_shard_id", shard_id)
            setattr(remote_type, "_tle_remote_scope", scope)
            remote_buffer.type = remote_type
        except AttributeError:
            # Type object may be immutable for unit-test stubs.
            pass
        # Keep value-level metadata as a secondary carrier to maximize
        # compatibility with existing JIT object reconstruction paths.
        setattr(remote_buffer, "_tle_remote_shard_id", shard_id)
        setattr(remote_buffer, "_tle_remote_scope", scope)
        return remote_buffer

    raise TypeError(f"tensor must be tle.buffered_tensor, got {type(tensor).__name__}")


def distributed_dot(a: ShardedTensor, b: ShardedTensor, c: ShardedTensor | None = None):
    raise NotImplementedError("distributed_dot is deferred to M5")
