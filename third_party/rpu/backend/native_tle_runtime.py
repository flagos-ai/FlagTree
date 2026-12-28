"""Synchronous native TLE launch over leased RPU DDR allocations."""

import ctypes as ct
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import struct
import tempfile
from threading import Lock

MAX_PACKET = 256 * 1024
_ALIGN = 32
_DEFAULT_STREAM = Lock()


@dataclass(frozen=True)
class Allocation:
    address: int
    size: int


@lru_cache
def _bridge():
    path = Path(os.environ["RPU_BACKEND_SO"]).resolve(strict=True)
    bridge = ct.CDLL(os.fspath(path), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    acquire = bridge.tle_lease_logical_ddr
    acquire.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_size_t),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_void_p),
        ct.c_void_p,
        ct.c_size_t,
    ]
    acquire.restype = ct.c_int
    release = getattr(bridge, "tle_release_live_ddr", None)
    if release is None:
        registry = ct.CDLL(os.environ["TLE_DDR_LEASE_SO"])
        release = registry.tle_release_live_ddr
    release.argtypes = [ct.c_void_p]
    release.restype = None
    return acquire, release


@contextmanager
def _allocations(ranges):
    acquire, release = _bridge()
    count = len(ranges)
    pointers = (ct.c_void_p * count)(*(address for address, _ in ranges))
    lengths = (ct.c_size_t * count)(*(size for _, size in ranges))
    bases = (ct.c_void_p * count)()
    device_bases = (ct.c_uint64 * count)()
    sizes = (ct.c_size_t * count)()
    lease = ct.c_void_p()
    message = ct.create_string_buffer(512)
    if acquire(pointers, lengths, count, bases, device_bases, sizes, ct.byref(lease), message, len(message)):
        raise RuntimeError(message.value.decode("utf-8", errors="replace"))
    try:
        allocations = dict.fromkeys(Allocation(base, size) for base, size in zip(bases, sizes))
        if not allocations or any(not item.address or not 0 < item.size <= MAX_PACKET for item in allocations):
            raise ValueError("invalid RPU DDR allocation or staging footprint")
        yield tuple(allocations)
    finally:
        release(lease)


@lru_cache
def _launcher():
    path = Path(os.environ["RPU_TLE_LAUNCHER_SO"]).resolve(strict=True)
    library = ct.CDLL(os.fspath(path))
    launch = library.rpu_tle_launch_packet
    launch.argtypes = [
        ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32,
        ct.c_void_p, ct.c_size_t
    ]
    launch.restype = ct.c_int
    return launch, os.fsencode(path.with_name("tle_packet_upload.ref")), os.fsencode(
        path.with_name("tle_packet_download.ref"))


def _round_up(size):
    return (size + _ALIGN - 1) & -_ALIGN


def _arguments(kinds, values):
    import torch

    pointer_types = {
        "i8": (torch.uint8, torch.int8),
        "i32": (torch.int32, ),
        "i64": (torch.int64, ),
        "f32": (torch.float32, ),
    }
    if len(values) != len(kinds):
        raise ValueError("argument count does not match the compiled RPU kernel")
    words = []
    tensors = {}
    for index, (kind, value) in enumerate(zip(kinds, values)):
        if kind.startswith("!tt.ptr<"):
            if (not isinstance(value, torch.Tensor) or value.device.type != "rpu" or value.device.index not in (None, 0)
                    or not value.is_contiguous()):
                raise ValueError("expected a contiguous tensor on RPU device 0")
            if value.dtype not in pointer_types.get(kind[8:-1], ()):
                raise ValueError("tensor dtype does not match the compiled pointer element type")
            pointer = value.data_ptr()
            length = value.numel() * value.element_size()
            if not pointer or not 0 < length <= MAX_PACKET or length > (1 << 64) - pointer:
                raise ValueError("invalid or oversized RPU tensor range")
            words.append(pointer)
            tensors[index] = (pointer, length)
        elif kind == "f32":
            words.append(struct.unpack("<I", struct.pack("<f", value))[0])
        elif kind in ("i1", "i8", "i32", "i64") and type(value) in (bool, int):
            bits = int(kind[1:])
            if not -(1 << (bits - 1)) <= value < (1 << bits):
                raise ValueError("integer does not fit the compiled RPU scalar type")
            words.append(value & ((1 << 64) - 1))
        else:
            raise ValueError(f"unsupported RPU JIT argument type {kind}")
    if not tensors:
        raise ValueError("native TLE kernel requires RPU tensor storage")
    return words, tensors


def _packet(spans, words, scratch_words):
    header = bytearray(struct.pack("<4I", len(spans), 0, 0, 0))
    header.extend(struct.pack(f"<{len(words)}Q", *words))
    scratch_start = len(header)
    if not 8 <= scratch_words <= MAX_PACKET // 4:
        raise ValueError("invalid TLE scratch size")
    header.extend(bytes(scratch_words * 4))
    scratch_end = len(header)
    data_start = _round_up(len(header) + 16 * len(spans))
    size = data_start + sum(_round_up(item.size) for item in spans)
    if size > MAX_PACKET:
        raise ValueError("RPU JIT staging footprint exceeds the complete packet limit")
    positions = []
    body = bytearray()
    for item in spans:
        position = data_start + len(body)
        header.extend(struct.pack("<QII", item.address, item.size, position))
        body.extend(ct.string_at(item.address, item.size))
        body.extend(b"\xa7" * (_round_up(item.size) - item.size))
        positions.append((item, position))
    header.extend(bytes(data_start - len(header)))
    return bytes(header + body), positions, scratch_start, scratch_end, data_start


def _run(ref_binary, entry, packet, count, scratch_start, scratch_end, data_start):
    launch, upload, download = _launcher()
    output = ct.create_string_buffer(len(packet))
    error = ct.create_string_buffer(512)
    with tempfile.TemporaryDirectory(prefix="rpu-tle-") as tmp:
        ref = Path(tmp) / "kernel.ref"
        ref.write_bytes(ref_binary)
        updated = packet
        for pid in range(count):
            if launch(os.fsencode(ref), entry.encode("ascii"), upload, download, ct.create_string_buffer(updated),
                      output, len(packet), pid, error, len(error)):
                raise RuntimeError(error.value.decode("utf-8", errors="replace"))
            updated = output.raw
            completed, failed = struct.unpack_from("<II", updated, 4)
            if failed or completed != (1 << (pid + 1)) - 1:
                raise RuntimeError(f"RPU JIT program {pid} failed: completion={completed:#x}, failure={failed:#x}")
            if (updated[:4] != packet[:4] or updated[12:scratch_start] != packet[12:scratch_start]
                    or updated[scratch_end:data_start] != packet[scratch_end:data_start]):
                raise RuntimeError("RPU JIT modified launch metadata")
    return updated


def launch_ref(ref_binary, entry, metadata, values, grid):
    if len(grid) != 3 or tuple(grid[1:]) != (1, 1) or not 1 <= grid[0] <= 32:
        raise ValueError("native TLE supports one-dimensional RPU grids of 1 to 32 programs")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", entry):
        raise ValueError("invalid compiled RPU entry symbol")
    with _DEFAULT_STREAM:
        _launch_sync(ref_binary, entry, metadata, values, grid[0])


def _launch_sync(ref_binary, entry, metadata, values, count):
    words, tensors = _arguments(metadata["argument_types"], values)
    requested = list(tensors.values())
    with _allocations(requested) as spans:
        if any(Allocation(address, length) not in spans for address, length in requested):
            raise ValueError("native TLE requires complete tensor storage for direct arguments")
        fields = metadata["pointer_fields"]
        if fields:
            for index, offset in fields:
                address, length = tensors[index]
                if not 0 <= offset <= length - 8:
                    raise ValueError("pointer field is outside the struct tensor")
                target, = struct.unpack("<Q", ct.string_at(address + offset, 8))
                if not target:
                    raise ValueError("pointer field requires a live RPU DDR allocation")
                requested.append((target, 1))
            with _allocations(requested) as complete:
                _launch_and_write(ref_binary, entry, metadata, words, complete, count)
        else:
            _launch_and_write(ref_binary, entry, metadata, words, spans, count)


def _launch_and_write(ref, entry, metadata, words, spans, count):
    packet, positions, scratch_start, scratch_end, data_start = _packet(spans, words, metadata["scratch_words"])
    output = _run(ref, entry, packet, count, scratch_start, scratch_end, data_start)
    for item, pos in positions:
        end = pos + item.size
        padding_end = pos + _round_up(item.size)
        if output[end:padding_end] != packet[end:padding_end]:
            raise RuntimeError("RPU JIT wrote outside a logical allocation")
    for item, pos in positions:
        end = pos + item.size
        if output[pos:end] != packet[pos:end]:
            ct.memmove(item.address, output[pos:end], item.size)
