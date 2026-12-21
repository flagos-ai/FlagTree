TLE_SUPPORTED_PRIMITIVES = [
    "load",
    ## TLE-Raw
    "raw.call",
    "raw.call_smem",

    ## TLE-Lite
    "load",
    "range",
    "extract_tile",
    "cumsum",

    ## TLE-Struct GPU
    "gpu.alloc",
    "gpu.buffered_tensor.load",
    "gpu.buffered_tensor.store",
    "gpu.buffered_tensor.slot",
    "gpu.buffered_tensor.subslice",
    "gpu.copy",
    "gpu.to_tensor",
    "gpu.store_tensor",
    "gpu.local_ptr",
    "gpu.warp_specialize",
    "gpu.set_layout",

    ## TLE distributed
    "device_mesh",
    "distributed_barrier",
    "sharding",
    "shard_id",
    "remote",
    "signal",
    "signal_wait",
]
