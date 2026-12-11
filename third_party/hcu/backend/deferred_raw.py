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
"""Compile the current module's deferred raw sources and materialize them."""

from __future__ import annotations

from typing import Any

from triton._C.libtriton import hcu, tle


def _compile_pending_raw_sources(mod: Any, pending: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tle.load_dialects(mod.context)
    from triton.experimental.tle.raw.hcu.runtime import compile_deferred_pending_source

    wrappers = {}
    for metadata in tle.raw_passes.register_raw_wrappers(mod, ["hcu", "hip"]):
        wrappers.setdefault(metadata["source_id"], []).append(metadata)

    compiled = {}
    for source_id, entry in pending.items():
        region_dialect = entry.get("region_dialect")
        if region_dialect not in ("hcu", "hip"):
            detail = f"unsupported region_dialect={region_dialect!r}"
            raise RuntimeError(f"deferred raw source {source_id}: {detail}")
        try:
            payload = dict(entry, required_wrappers=wrappers.get(source_id, []))
            llvm_ir = compile_deferred_pending_source(payload, context=mod.context)
            compiled[source_id] = {
                "region_dialect": payload["region_dialect"],
                "extern_func_name": payload["extern_func_name"],
                "llvm_ir": llvm_ir,
            }
        except Exception as exc:
            raise RuntimeError(f"failed to compile deferred raw source {source_id} "
                               f"({entry.get('dsl_file_name', '<missing file>')}): {exc}") from exc
    return compiled


def deferred_raw_materialize(pm: Any, mod: Any) -> None:
    pending = tle.raw_passes.collect_pending_sources(mod)
    if not pending:
        return
    compiled = _compile_pending_raw_sources(mod, pending)
    hcu.passes.tle_raw.deferred_raw_materialize(compiled, pm)
