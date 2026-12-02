# FP16/BF16 and signed INT8 casts on Ascend 910B4

This benchmark compares ordinary Triton casts before and after [PR #1805](https://github.com/flagos-ai/FlagTree/pull/1805). Both compilers were built from source with the same toolchain. The base was `7dcd6917d835cb7bccc1e50d95c0e112d2c2fa06` and the tested PR revision was `cc148d90f84ec0b3c151c0f171a0ec2cd415c3e9`. Device tests used an Ascend910B4-1 with CANN 9.1.0, PyTorch 2.10.0+cpu and torch_npu 2.10.0.post2.

## Cast latency

Each time below includes the global memory load and store for 1,048,576 contiguous elements. Speedup is base latency divided by PR latency. Both timed implementations produced the expected output.

| Direction and mode | Base implementation | Base (µs) | PR (µs) | Speedup |
|---|---|---:|---:|---:|
| INT8 → FP16 | Default cast | 19.425 | 19.416 | 1.00× |
| FP16 → INT8 | Default cast | 20.106 | 20.001 | 1.01× |
| INT8 → BF16 | Default cast | 19.605 | 19.485 | 1.01× |
| BF16 → INT8 | Default cast | 20.174 | 20.004 | 1.01× |
| FP16 → INT8, saturate | FP32 clamp, truncate | 22.681 | 19.753 | 1.15× |
| BF16 → INT8, saturate | FP32 clamp, truncate | 22.679 | 19.758 | 1.15× |
| FP16 → INT8, nearest-even saturation | FP32 clamp, libdevice.rint | 679.308 | 19.419 | 34.98× |
| BF16 → INT8, nearest-even saturation | FP32 clamp, libdevice.rint | 679.331 | 19.659 | 34.55× |
| FP16 → INT8, nearest-even saturation | FP32 clamp, floor and parity check | 28.756 | 19.637 | 1.46× |
| BF16 → INT8, nearest-even saturation | FP32 clamp, floor and parity check | 28.730 | 19.669 | 1.46× |

INT8 → FP16, INT8 → BF16 and BF16 → INT8 each produced byte-identical device binaries before and after the PR. The FP16 → INT8 default cast changed by about 0.5% at this size.

The base frontend ignored the saturating overflow mode on ordinary casts. To compare correct outputs across the full input domain, the base kernel widened to FP32, replaced NaN with zero, clamped to [−128, 127], applied the requested rounding and cast to INT8. The PR kernel requested saturation directly. For nearest-even saturation, it used `libdevice.rint(x).to(tl.int8, overflow_mode="saturate")`. The roughly 35× speedup uses the base revision’s `libdevice.rint`. A second base implementation used floor, a comparison with 0.5, and the low bit of the floored integer to resolve ties. Against that implementation the PR achieved 1.46× for both input types.

## Workloads that previously used custom cast ops

**Marlin dequantization fragment.** The ordinary Triton kernel converted INT8 to FP16, multiplied in FP32 by one BF16 scale per 128 values, and stored BF16. Forty programs processed 5,120 tiles. At 4,096 elements per tile, latency was 58.339 → 58.328 µs. At 8,192 it was 100.279 → 100.265 µs. Each configuration produced the same binary on both revisions. These measurements cover the fragment only.

**FA2 packed attention.** This case used eight single-token queries, KV length 1,024 each, 32 query heads, eight KV heads and head dimension 128. The packed kernel used N=512 and a grid of 16 programs. Only its FP16 → INT8 pack expression was varied. The other operators and synchronization settings were held fixed.

| Ordinary FP16 → INT8 expression | Base | PR |
|---|---|---|
| `x.to(tl.int8)` | UB overflow | UB overflow |
| `x.to(tl.int8, overflow_mode="saturate")` | UB overflow | Compiled and passed the output check |

All three compile failures requested 484.5625 KiB of unified buffer (UB) on a device with 192 KiB available. In the passing case all three pack conversions carried the saturation attribute in TTIR. The attention output was finite with maximum absolute error 0.0009765625 against the `torch_npu.npu_fused_infer_attention_score` reference, at `atol=rtol=0.03`. The five device round means were 25.9224, 25.9359, 26.0239, 25.9986 and 25.7051 µs (median 25.9359 µs). The base compile failure precludes a latency ratio for this shape.

## Measurement and sample data

- Each revision used its own Python frontend, compiler binaries and cache. The correctness check covered all 256 signed bytes for widening and all 65,536 FP16 or BF16 encodings for full-domain saturating conversions. For default narrowing, inputs were restricted to finite values whose truncated result fits INT8. Cases ending in `_fit` used finite inputs in [−128, 127].
- Each standalone cast used 2,048 elements per program. Both compiled kernels ran in the same process on the same device buffers with the same grid. Outputs were checked against the CPU reference again at each timed size. Timing used six rounds in alternating execution order, five warmups and 30 measured launches per side per round. Reported latencies are medians of the six device round means with no explicit L2 flush.
- The 47 primary comparisons cover three standalone sizes (2,048, 1,048,576 and 8,388,608 elements) and the two Marlin fragment configurations. Six additional comparisons use the floor-and-parity baseline. In both files, `samples_us` contains the six base round means followed by the six PR round means in separate arrays. In the primary file, `base_explicit` identifies the FP32 workaround, and `same_binary` compares the two device binary SHA-256 digests. [Primary samples](timings.jsonl) · [Additional nearest-even samples](rint-control.jsonl)
