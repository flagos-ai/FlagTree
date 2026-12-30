TLE_PRIMITIVES = frozenset({
    # TLE-Lite
    "load",
    "range",
    "scope",
    "pipe",
    "pipe.reader",
    "pipe.reader.wait",
    "pipe.reader.release",
    "pipe.writer",
    "pipe.writer.acquire",
    "pipe.writer.commit",

    # TLE-Struct DSA
    "dsa.pipeline",
    "dsa.parallel",
    "dsa.hint",
    "dsa.alloc",
    "dsa.copy",
    "dsa.to_tensor",
    "dsa.to_buffer",
    "dsa.add",
    "dsa.sub",
    "dsa.mul",
    "dsa.max",
    "dsa.min",
    "dsa.div",
    "dsa.extract_slice",
    "dsa.insert_slice",
    "dsa.extract_element",
    "dsa.subview",
    "dsa.workspace",

    # Ascend DSA
    "dsa.ascend.rint",
})

__all__ = ["TLE_PRIMITIVES"]
