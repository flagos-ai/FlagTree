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
    "gpu.copy",
    "gpu.to_tensor",
    "gpu.store_tensor",
    "gpu.local_ptr",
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
