"""Read the launch-ABI descriptor out of a bisheng device ELF.

bisheng records the size of the kernel's argument block in a section literally
named `__CCE_KernelArgSize` (a 4-byte little-endian integer). That number is the
only machine-readable statement of *how many bytes the launcher must pass*, and
the two producers disagree:

  * FlagTree's native pipeline declares `0x40` and its launcher fills a packed
    struct (ffts / sync / workspace / args / grid) with `p0,p1` at offset 24;
  * this descent declares `0x10` — two bare `GM_ADDR`s at offset 0.

Feeding the first layout to the second ELF returns 0 from `rtKernelLaunch` and
then hard-faults the device with `507057` on synchronize (measured; see
`waves/wave00/probe/abi/receipt.json`). Nothing in the bytes warns the caller, so
"does this binary have the ABI my launcher speaks?" has to be asked explicitly
rather than assumed — which is what Round-2 P1-4 was about.

Round-3 P1-4a: reading a number out of a section is only meaningful if the
container is a real device ELF. A hand-built blob with `e_machine=62` (x86-64),
an out-of-bounds name table, an `SHT_NOBITS` section named `__CCE_KernelArgSize`
holding the literal 64, or two such sections, all used to yield "0x40 — accept".
Every one of those is now a refusal: the header, the section table, the name
table, each section's declared type and bounds, and the uniqueness of the ABI
note are all checked before the value is trusted.

Measured on real artifacts (both `e_machine=0x1029`):

    addk.o                     e_type=1 (REL)  __CCE_KernelArgSize SHT_NOTE(7), 0x10
    add_kernel.npubin          e_type=2 (EXEC) __CCE_KernelArgSize SHT_NOTE(7), 0x40
"""
from __future__ import annotations

import struct

FLAGTREE_ARG_BYTES = 0x40       # FlagTree native launcher's packed struct
FLAT_ARG_BYTES = 0x10           # this descent: GM_ADDR p0, GM_ADDR p1

# ELF constants (64-bit little-endian only — that is what bisheng emits).
ELFMAG = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EV_CURRENT = 1
EM_AARCH64 = 183
EM_X86_64 = 62
EM_ASCEND_AICORE = 0x1029       # measured: both addk.o and add_kernel.npubin
ET_REL, ET_EXEC, ET_DYN = 1, 2, 3

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_HASH = 5
SHT_DYNAMIC = 6
SHT_NOTE = 7
SHT_NOBITS = 8
SHT_REL = 9
SHT_DYNSYM = 11

# A section that *carries bytes*. NOBITS occupies no file space, so a note that
# claims to be NOBITS is either malformed or a deliberate container for a value
# that is not really there — either way it cannot be trusted as evidence.
_PAYLOAD_TYPES = (SHT_PROGBITS, SHT_NOTE)

SHF_EXECINSTR = 0x4
_ABI_SECTION = b"__CCE_KernelArgSize"
_LAYOUT_SECTION = b"__FlagTree_ArgLayout"
FLAGTREE_LAYOUT_TAG = b"flagtree64:p0@24"


class AbiUnknown(ValueError):
    """The blob is not a device ELF we can read a launch ABI out of."""


def _u(blob: bytes, fmt: str, off: int, what: str):
    size = struct.calcsize(fmt)
    if off < 0 or off + size > len(blob):
        raise AbiUnknown(f"{what} at offset {off} runs past the end of the file "
                         f"({len(blob)} bytes)")
    return struct.unpack_from(fmt, blob, off)


def _header(blob: bytes) -> tuple:
    """Validate the ELF64-LE header; return (e_type, e_machine, shoff, shentsize, shnum, shstrndx)."""
    if len(blob) < 64:
        raise AbiUnknown("shorter than an ELF64 header")
    if blob[:4] != ELFMAG:
        raise AbiUnknown("bad ELF magic")
    ei_class, ei_data, ei_version = blob[4], blob[5], blob[6]
    if ei_class != ELFCLASS64:
        raise AbiUnknown(f"EI_CLASS={ei_class}: only 64-bit ELF is produced by bisheng")
    if ei_data != ELFDATA2LSB:
        raise AbiUnknown(f"EI_DATA={ei_data}: only little-endian ELF is produced by bisheng")
    if ei_version != EV_CURRENT:
        raise AbiUnknown(f"EI_VERSION={ei_version} is not EV_CURRENT")
    e_type, e_machine = _u(blob, "<HH", 16, "e_type/e_machine")
    if e_type not in (ET_REL, ET_EXEC, ET_DYN):
        raise AbiUnknown(f"e_type={e_type}: not a relocatable object or executable image")
    # Round-3 P1-4a: a foreign machine means the bytes are not a device artifact
    # at all — an x86-64 blob with the right section name is a forgery or a
    # mistake, and either way its note says nothing about an Ascend launch ABI.
    if e_machine != EM_ASCEND_AICORE:
        known = {EM_X86_64: "x86-64", EM_AARCH64: "AArch64"}.get(e_machine, "unknown")
        raise AbiUnknown(
            f"e_machine={e_machine} ({known}): not an Ascend AICore device image "
            f"(expected {EM_ASCEND_AICORE:#x})")
    e_version, = _u(blob, "<I", 20, "e_version")
    if e_version != EV_CURRENT:
        raise AbiUnknown(f"e_version={e_version} is not EV_CURRENT")
    e_ehsize, e_phentsize, e_phnum = _u(blob, "<HHH", 0x34, "e_ehsize/ph")
    if e_ehsize != 64:
        raise AbiUnknown(f"e_ehsize={e_ehsize}: not a valid ELF64 header size (expected 64)")
    if e_phnum and e_phentsize != 56:
        raise AbiUnknown(f"e_phentsize={e_phentsize}: not a valid ELF64 program header size (expected 56)")
    e_shoff, = _u(blob, "<Q", 0x28, "e_shoff")
    e_shentsize, e_shnum, e_shstrndx = _u(blob, "<HHH", 0x3A, "section-table header")
    if not e_shoff or not e_shnum:
        raise AbiUnknown("ELF has no section table")
    if e_shentsize != 64:
        raise AbiUnknown(f"e_shentsize={e_shentsize}: not an ELF64 section header size")
    if e_shoff + e_shnum * e_shentsize > len(blob):
        raise AbiUnknown(
            f"section table ({e_shnum} x {e_shentsize} B at {e_shoff}) runs past the "
            f"end of the file ({len(blob)} bytes)")
    if e_shstrndx >= e_shnum:
        raise AbiUnknown(f"e_shstrndx={e_shstrndx} is outside the section table "
                         f"({e_shnum} sections)")
    return e_type, e_machine, e_shoff, e_shentsize, e_shnum, e_shstrndx


def _sections(blob: bytes) -> list:
    """Every section as (name, sh_type, sh_offset, sh_size), names resolved and bounds-checked."""
    e_type, e_machine, shoff, shentsize, shnum, shstrndx = _header(blob)
    raw = []
    for i in range(shnum):
        off = shoff + i * shentsize
        name, sh_type, sh_flags, _addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", blob, off)
        raw.append((name, sh_type, sh_flags, sh_offset, sh_size))
    str_name, str_type, _str_flags, str_off, str_size = raw[shstrndx]
    # Round-3 P1-4a: the name table must itself be a real, in-bounds string
    # section. An out-of-bounds `sh_offset` here is how a name was made to point
    # at arbitrary file bytes (including the text "__CCE_KernelArgSize" planted
    # in a non-string section).
    if str_type != SHT_STRTAB:
        raise AbiUnknown(f"section-name table has sh_type={str_type}, not SHT_STRTAB")
    if str_off + str_size > len(blob):
        raise AbiUnknown(
            f"section-name table at {str_off} (+{str_size}) runs past the end of the "
            f"file ({len(blob)} bytes)")
    names = blob[str_off:str_off + str_size]
    out = []
    for name, sh_type, sh_flags, sh_offset, sh_size in raw:
        if name >= len(names):
            raise AbiUnknown(f"section-name offset {name} is outside the name table")
        end = names.find(b"\0", name)
        if end < 0:
            raise AbiUnknown(f"section name at {name} is not NUL-terminated")
        if sh_type != SHT_NOBITS and sh_offset + sh_size > len(blob):
            raise AbiUnknown(
                f"section {names[name:end]!r} (offset {sh_offset}, size {sh_size}) runs "
                f"past the end of the file ({len(blob)} bytes)")
        out.append((bytes(names[name:end]), sh_type, sh_flags, sh_offset, sh_size))
    return out


def _abi_section(blob: bytes) -> tuple:
    """The single, well-formed __CCE_KernelArgSize section; refuses 0 or >1."""
    hits = [s for s in _sections(blob) if s[0] == _ABI_SECTION]
    if not hits:
        raise AbiUnknown("no __CCE_KernelArgSize section")
    if len(hits) > 1:
        raise AbiUnknown(
            f"{len(hits)} __CCE_KernelArgSize sections; a unique argument-block size "
            f"cannot be established from a binary that declares several")
    name, sh_type, _sh_flags, sh_offset, sh_size = hits[0]
    # Round-3 P1-4a: NOBITS occupies no file space, so a value "read" from one is
    # a coincidence of the layout, not evidence. Require a real payload section.
    if sh_type not in _PAYLOAD_TYPES:
        raise AbiUnknown(
            f"__CCE_KernelArgSize has sh_type={sh_type}, not a payload type "
            f"(SHT_PROGBITS={SHT_PROGBITS} or SHT_NOTE={SHT_NOTE})")
    if sh_size != 4:
        raise AbiUnknown(f"__CCE_KernelArgSize is {sh_size} B; expected exactly 4")
    if sh_offset + 4 > len(blob):
        raise AbiUnknown("__CCE_KernelArgSize section data is outside the file")
    return name, sh_type, sh_offset, sh_size


def kernel_arg_bytes(blob: bytes) -> int:
    """The `__CCE_KernelArgSize` value, or `AbiUnknown` if it cannot be trusted.

    A 64-bit little-endian ELF section table is parsed directly (no `readelf`
    subprocess, so this works in a read-only sandbox and inside the compiler).
    """
    _name, _type, off, _size = _abi_section(blob)
    return struct.unpack_from("<I", blob, off)[0]


def abi_name(blob: bytes) -> str:
    """`flat16` / `flagtree64` / `arg<N>` — the layout the launcher must use.

    `flagtree64` is not one size: the packed launch struct is
    `align8(24 + 8*P + 12)` for `P` user pointers, so 0x38 for two and 0x40 for
    three. Both are the FlagTree layout (`p0` at offset 24); the size alone never
    distinguishes them from an arbitrary `arg<N>`, so the whole family is named
    `flagtree64` and `assert_flagtree_npubin` still proves the exact `P` and the
    `__FlagTree_ArgLayout` tag.
    """
    n = kernel_arg_bytes(blob)
    if n == FLAT_ARG_BYTES:
        return "flat16"
    # align8(36 + 8*P) == 40 + 8*P for every P >= 1, so a FlagTree argument block
    # is an odd-numbered multiple of 8 at or above 0x30; 0x38 is P=2, 0x40 is P=3.
    if n >= 0x30 and n % 8 == 0 and (n - 40) % 8 == 0:
        return "flagtree64"
    return f"arg{n}"


def describe(blob: bytes) -> dict:
    """What was established about an artifact, for receipts and error messages."""
    return {"arg_bytes": kernel_arg_bytes(blob), "abi": abi_name(blob)}


def assert_flagtree_npubin(blob: bytes, *, num_user_ptrs: int | None = None) -> None:
    """Refuse unless this binary is a device ELF with a verified FlagTree launch layout.

    Round-4 P1-4a: patching only the 4-byte `__CCE_KernelArgSize` from 16 to 64 in
    a relocatable `flat16` object (`addk.o`), or crafting a synthetic ELF without
    executable code, must NOT pass. Require:
      1. Valid ELF64-LE Ascend AICore header (`e_ehsize==64`, `e_machine==0x1029`);
      2. A device ELF that can be launched — either the relocatable object bisheng
         emits (`ET_REL`; this is the artifact `NPUUtils.load_binary` actually
         starts, proven on 910C) or a linked image (`ET_EXEC`). A synthetic
         `ET_DYN`/executable crafted from nothing is still refused below;
      3. At least one non-empty executable code section (`SHT_PROGBITS` + `SHF_EXECINSTR`);
      4. Unique payload `__CCE_KernelArgSize == align8(24 + 8*P + 12)` for the
         kernel's `P` user pointers (0x38 for 2, 0x40 for 3) — the exact `sizeof`
         of driver.py's packed launch struct, *not* a fixed 0x40;
      5. Unique payload `__FlagTree_ArgLayout` matching `FLAGTREE_LAYOUT_TAG`,
         establishing argument offsets (`p0/p1` at offset 24) rather than size alone.
    """
    rep = validation_report(blob, num_user_ptrs=num_user_ptrs)
    if not rep["ok"]:
        raise AbiUnknown(rep["reason"])


def validation_report(blob: bytes, *, num_user_ptrs: int | None = None) -> dict:
    """The evidence behind `assert_flagtree_npubin`, as data (never raises on doubt)."""
    want = FLAGTREE_ARG_BYTES if num_user_ptrs is None else \
        (24 + 8 * num_user_ptrs + 12 + 7) // 8 * 8
    try:
        e_type = _header(blob)[0]
        secs = _sections(blob)
        got = kernel_arg_bytes(blob)
    except AbiUnknown as err:
        return {"ok": False, "arg_bytes": None,
                "reason": f"cannot establish the launch ABI of this artifact ({err}); "
                          f"refusing to hand back a binary whose argument layout is unknown"}
    base = {"arg_bytes": got, "expected": want, "e_type": e_type}
    if got != want:
        return {**base, "ok": False, "reason":
                f"artifact declares a {got}-byte argument block, the flagtree64 launcher "
                f"passes {want} (p0 at offset 24). Launching this pair returns 0 from "
                f"rtKernelLaunch and then faults on synchronize (measured 507057), so it "
                f"is refused instead of being returned as an npubin"}
    # Round-4 P1-4a: an ET_REL device object is launcher-loadable (proven on 910C);
    # a bare ET_DYN is a host shim, and an ET_EXEC that de-links back to nothing is
    # not a device image. Both a relocatable and a linked device ELF are accepted,
    # but the executable-code proof below is what actually distinguishes them.
    if e_type not in (ET_REL, ET_EXEC):
        return {**base, "ok": False, "reason":
                f"e_type={e_type}: FlagTree launches a relocatable device object "
                f"(ET_REL={ET_REL}) or a linked image (ET_EXEC={ET_EXEC}); a host "
                f"shared object (ET_DYN) carries no launchable aicore entry"}
    has_exec = any(
        sh_type == SHT_PROGBITS and (sh_flags & SHF_EXECINSTR) and sh_size > 0
        for _name, sh_type, sh_flags, _off, sh_size in secs
    )
    if not has_exec:
        return {**base, "ok": False, "reason":
                "ELF has no non-empty executable code section (SHT_PROGBITS + SHF_EXECINSTR)"}
    layout_hits = [s for s in secs if s[0] == _LAYOUT_SECTION]
    if len(layout_hits) != 1:
        return {**base, "ok": False, "reason":
                f"argument-block size {want} B alone does not prove FlagTree argument "
                f"offsets (found {len(layout_hits)} __FlagTree_ArgLayout section(s)); "
                f"refusing to assume p0/p1 sit at offset 24"}
    _lname, ltype, _lflags, loff, lsize = layout_hits[0]
    if ltype not in _PAYLOAD_TYPES or blob[loff:loff + lsize] != FLAGTREE_LAYOUT_TAG:
        return {**base, "ok": False, "reason":
                "__FlagTree_ArgLayout payload does not prove the FlagTree 64B offset layout"}
    return {**base, "ok": True, "reason": "", "abi": "flagtree64"}
