"""Optional packed workload configurations for the generic profile API."""
from .profile import fa_profile, pl_profile

# packed FlashAttention workload presets.
FA_PROFILES = {
    "packed_a":
    fa_profile(seq_q=768, seq_k=256, logical_head_dim=72, storage_head_dim=80, q_heads=16, kv_heads=16, block_q=128,
               block_kv=256, batch=3, context_len=256, per_image_ctx=256, layout="packed_a",
               scalar_kind="image_length"),
    "packed_b":
    fa_profile(seq_q=400, seq_k=800, logical_head_dim=256, storage_head_dim=256, q_heads=8, kv_heads=8,
               logical_kv_heads=1, block_q=128, block_kv=80, mask_kind="additive_2d", layout="packed_b"),
    "packed_c":
    fa_profile(seq_q=50, seq_k=850, logical_head_dim=256, storage_head_dim=256, q_heads=8, kv_heads=8,
               logical_kv_heads=1, block_q=64, block_kv=176, physical_seq_q=64, physical_mask_k=864, cache_len=800,
               mask_kind="additive_2d", layout="packed_c"),
}

# packed ParallelLinear workload presets use FP16 input/output and a full-K
# FP32 accumulator. The contract validates shapes and partitioning.
PL_PROFILES = {
    'PL-PACKED-C-O':
    pl_profile(m=50, n=1024, k=2048, cores=8, partition='row', bias=False, tile_m=608, tile_n=32,
               accumulation="full_f32"),
    'PL-PACKED-C-DOWN':
    pl_profile(m=50, n=1024, k=4096, cores=8, partition='row', bias=False, tile_m=320, tile_n=128,
               accumulation="full_f32"),
    'PL-PACKED-C-QKV':
    pl_profile(m=50, n=2048, k=1024, cores=8, partition='col', bias=False, tile_m=64, tile_n=256,
               accumulation="full_f32"),
    'PL-PACKED-C-GATEUP':
    pl_profile(m=50, n=4096, k=1024, cores=8, partition='col', bias=False, tile_m=64, tile_n=512,
               accumulation="full_f32"),
    'PL-PACKED-C-COL-K32-BIAS':
    pl_profile(m=50, n=1024, k=32, cores=1, partition='col', bias=True, tile_m=64, tile_n=256, accumulation="full_f32"),
    'PL-PACKED-C-COL-N32-BIAS':
    pl_profile(m=50, n=32, k=1024, cores=1, partition='col', bias=True, tile_m=64, tile_n=32, accumulation="full_f32"),
    'PL-PACKED-B-QKV':
    pl_profile(m=400, n=2048, k=2048, cores=8, partition='col', bias=False, tile_m=528, tile_n=96,
               accumulation="full_f32"),
    'PL-PACKED-B-O':
    pl_profile(m=400, n=2048, k=2048, cores=8, partition='row', bias=False, tile_m=400, tile_n=256,
               accumulation="full_f32"),
    'PL-PACKED-B-GATEUP':
    pl_profile(m=400, n=16384, k=2048, cores=8, partition='col', bias=False, tile_m=480, tile_n=64,
               accumulation="full_f32"),
    'PL-PACKED-B-DOWN':
    pl_profile(m=400, n=2048, k=16384, cores=8, partition='row', bias=False, tile_m=480, tile_n=64,
               accumulation="full_f32"),
    'PL-PACKED-A-PATCH':
    pl_profile(m=256, n=1152, k=3136, cores=1, partition='col', bias=False, tile_m=256, tile_n=256,
               accumulation="full_f32"),
    'PL-PACKED-A-QKV':
    pl_profile(m=768, n=1280, k=1152, cores=8, partition='col', bias=True, tile_m=480, tile_n=96,
               accumulation="full_f32"),
    'PL-PACKED-A-O':
    pl_profile(m=768, n=1152, k=1280, cores=8, partition='row', bias=True, tile_m=384, tile_n=256,
               accumulation="full_f32"),
    'PL-PACKED-A-FC1':
    pl_profile(m=768, n=4352, k=1152, cores=8, partition='col', bias=True, tile_m=480, tile_n=64,
               accumulation="full_f32"),
    'PL-PACKED-A-FC2':
    pl_profile(m=768, n=1152, k=4352, cores=8, partition='row', bias=True, tile_m=384, tile_n=256,
               accumulation="full_f32"),
    'PL-PACKED-A-PROJECTOR':
    pl_profile(m=768, n=2048, k=1152, cores=8, partition='col', bias=True, tile_m=384, tile_n=96,
               accumulation="full_f32"),
}
