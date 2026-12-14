"""C++ entry selection and headers shared by the CUDA and HIP raw compilers."""

import hashlib
import re
from pathlib import Path

RAW_INCLUDE = Path(__file__).with_name("include")
if not RAW_INCLUDE.is_dir():
    # Source checkout and editable installs use the canonical header tree.
    source_file = Path(__file__).resolve()
    if source_file.parts[-6:] == ("python", "triton", "experimental", "tle", "raw", "cpp.py"):
        RAW_INCLUDE = source_file.parents[5] / "third_party" / "tle" / "raw_headers"


def eager_entry_reference(name: str) -> tuple[str, str]:
    marker = "__tle_raw_remove_after_ir_parse__entry_" + hashlib.sha256(name.encode()).hexdigest()
    entry = f"::tle_raw::internal::call_impl::Entry<&::{name.removeprefix('::')}>::fn"

    source = (f'\n#include <tle_raw/call.hpp>\n'
              f'extern "C" {{ extern __attribute__((device, used)) auto const {marker} = {entry}; }}\n')
    return source, marker


def resolve_entry_reference(ir: str, marker: str) -> str:
    # LLVM identifiers can be quoted and contain hex-escaped bytes.
    symbol = r'(?:"((?:[^"\\]|\\[0-9A-Fa-f]{2})*)"|([-A-Za-z$._0-9]+))'
    match = re.search(rf'^@{marker} = [^\n@]*\bconstant\b[^\n@]*@{symbol}', ir, re.MULTILINE)
    if not match:
        raise RuntimeError(f"could not resolve raw entry from LLVM marker @{marker}")
    if match[2] is not None:
        return match[2]
    return re.sub(rb"\\([0-9A-Fa-f]{2})", lambda m: bytes.fromhex(m[1].decode()), match[1].encode()).decode()
