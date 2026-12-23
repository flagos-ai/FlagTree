from triton._common_ir import ENABLED as COMMON_IR_ENABLED

TLE_SUPPORTED_PRIMITIVES = [
    ## TLE-Lite
    "range",
    "extract_tile",
    "insert_tile",

    ## TLE distributed
    "device_mesh",
    "distributed_barrier",
    "sharding",
    "shard_id",
    "remote",
    "signal",
    "signal_wait",

    ## TLE-Struct GPU
    "gpu.alloc",
    "gpu.copy",
    "gpu.metax.barrier",
    "gpu.metax.barrier_shared",
    "gpu.metax.sched_bound",
    "gpu.metax.iglp",
    "gpu.buffered_tensor.load",
    "gpu.buffered_tensor.store",
    "gpu.buffered_tensor.slot",
    "gpu.local_ptr",
    "gpu.to_tensor",
    "gpu.store_tensor",
]

if COMMON_IR_ENABLED:
    TLE_SUPPORTED_PRIMITIVES.extend(
        ["gpu.set_layout", "gpu.buffered_tensor.subslice", "gpu.async_commit_group", "gpu.async_wait_group"])
