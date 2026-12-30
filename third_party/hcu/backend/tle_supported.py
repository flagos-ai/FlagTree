TLE_SUPPORTED_PRIMITIVES = [
    "load",
    ## TLE-Raw
    "raw.call",
    "raw.call_smem",

    ## TLE-Lite
    "range",
    "extract_tile",
    "cumsum",

    ## TLE-Struct GPU
    "gpu.alloc",
    "gpu.warp_specialize",
    "gpu.buffered_tensor.slot",
    "gpu.buffered_tensor.subslice",
    "gpu.async_commit_group",
    "gpu.async_wait_group",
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
