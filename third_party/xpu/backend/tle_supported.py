from .distributed import flagcx_rt_conf

TLE_SUPPORTED_PRIMITIVES = [
    ## TLE-Raw
    "raw.call",
    "raw.call_smem",

    ## TLE-Struct GPU
    "gpu.alloc",
    "gpu.copy",
    "gpu.local_ptr",
    "gpu.memory_space",

    ## TLE-Struct DSA
    "dsa.alloc",
    "dsa.copy",
    "dsa.to_buffer",
    "dsa.subview",
]

if flagcx_rt_conf.bitcode_path:
    TLE_SUPPORTED_PRIMITIVES += [
        "get_device_id", "n_pes", "shard_id", "distributed_barrier", "remote", "init", "signal", "signal_wait"
    ]
