# TLE SIMD memory primitives: covering TLA `vlds/vsts/pld/pst/vgather/vld/vsstb` with `tle.vload` / `tle.vstore`

Status: design proposal (companion to [`TLE_TLA原语兼容.md`](./TLE_TLA原语兼容.md))
Scope: Ascend 950DT / SIMD (AVE / `ave.hir.*`) only. SIMT and cube paths are untouched.

---

## 0. TL;DR (摘要)

* TLA 的 7 个 SIMD 访存原语本质上是 **同一件事的 7 种参数化**：把 2048-bit 向量寄存器
  和 UB 之间搬数据，区别只在 `dist`（硬件后处理分布）、是否有 index、是否有 mask、
  以及搬运的粒度（整寄存器 / 谓词寄存器 / 32B 块）。
* 覆盖方案：`tle.vload` / `tle.vstore` 只表达 **逻辑元素序** 的搬入搬出，
  把 `dist` 的所有权从用户手里收回到编译器。7 个原语中 6 个可以在 tensor 语义下
  写出 **canonical（未融合）形式**，再由编译器融合回单条 AVE 指令；
  第 7 个（`pld/pst`）需要给 `tile.buf` 增加"谓词 tile（i1，UB 内按位打包）"的概念。
* 关键工程结论：**底层几乎不需要新写 AVE lowering**。把 `tile.vload/vstore` 降到
  MLIR `vector` 方言（`vector.transfer_read / gather / transfer_write`）即可复用
  AscendNPU-IR 已有的 `convert-vector-to-hivmave`、`analyze-vector-layout`、
  `ave-normalize-ops`。经核对，`vsstb`、`vscatter`、`ONEPT`、`BRC`、`E2B/BLK`、`UNPK`、
  `PK`、`vgather`、`plds/psts` **全部已经实现**；真正要新写的只有 **`DINTLV` 双结果
  load**，以及"把 strided load 合成为 `vector.gather`"（读侧没有写侧那套 stride 支持）。
  谓词 tile 只需要 `i1` 类型 + `pb*` 密度属性。
* 需要 cost model，但**只需要局部选择型 cost model**（在若干等价合法 lowering 之间挑选），
  不是全局调度器；分三阶段落地，M1 阶段完全不依赖 cost model 也能正确运行。

---

## 1. Ground truth: what the TLA primitives actually mean

Sources of truth used below (all in sibling repos):

| What | Where |
|---|---|
| Frontend semantics + docstrings | `triton-ascend/third_party/ascend/language/tla/simd.py` |
| Accepted `dist`/`part`/`mode` whitelists | `.../tla/simd_semantic.py` |
| IR construction (exact op + attrs) | `.../tla/cpp/tla_builder.cc` |
| AVE ops & attrs | `AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVMAVE/IR/{HIVMAVEOps,HIVMAVEAttrs,HIVMAVETypes}.td` |
| AVE → hardware intrinsic | `.../lib/Conversion/HIVMAVEToAVEIntrin/HIVMAVEToAVEIntrin.cpp` |
| Generic vector → AVE (dist classifier) | `.../lib/Conversion/VectorToHIVMAVE/VectorToHIVMAVE.cpp` |
| Layout solving + dist materialization | `.../lib/Dialect/HIVMAVE/Analyze/AnalyzeVectorLayout.cpp`, `.../Transforms/AVENormalizeOps.cpp` |
| Usage evidence | `triton-ascend/third_party/ascend/unittest/tla_ut/{simd,vector,kernels}/` |

### 1.1 The register model (this is what TLE has to hide)

```
VL_BITS        = 2048        (one vector register, V-register)
VL             = 256 bytes
BL             = 32 bytes    (hardware "block"; UB access granularity + alignment)
BLOCK_NUM_PER_VL = 8         (a VL is 8 blocks)
PREDICATE_BITS = 256         (predicate register, 1 bit per lane)
lanes(T)       = 2048 / bits(T)        -> i8:256, bf16/f16:128, f32:64
i64/u64        : TLA frontend reports 64 lanes (4096 bits), but `AveVector` is constrained to
                 <= 2048 bits and the load lowering forces 32 lanes (`vldsx1.v32u64`), so the
                 4096-bit form is NOT lowerable today. Excluded from TLE v1 (rule V3).
```

Element dtypes accepted by the AVE SIMD path:
`i8 i16 i32 i64 bf16 f16 f32 f8e4m3fn f8e5m2`.

A **predicate** is `vector<Lxi1>` (L ≤ 256) or `!hivm.mask<...>`. AVE ops take it as an
explicit operand; there is no implicit "active mask" state. That is a fundamental
difference from TLA, which passes masks explicitly to every op, and from stock Triton,
which has no register-level mask at all.

A vreg additionally carries a **sub-lane layout** (`ave.vector_layout<{mem = ...}>`,
`VecMemType = TOP/ANY/B8/B16/B32/B8_2VL/B16_2VL/B8_4VL/BOTTOM`). This is the state a
`dist` leaves behind: e.g. after `UNPK_B16` the 64 payload b16 values live in the *even*
halfwords of a 128-lane b16 register. `analyze-vector-layout` solves this state across the
whole SSA chain and `ave-normalize-ops` materializes it by flipping `dist` on
loads/stores. **TLE's tensor form carries no such state, so it must be re-derived — and it
already is, by that pass pair.** See §4.5.

### 1.2 The seven primitives

Reading `simd.py` + `tla_builder.cc` + the AVE lowering, the facts are:

| TLA | IR built | HW | reads | writes | mask | returns |
|---|---|---|---|---|---|---|
| `vlds(ptr, off, dist=NORM, elem=None)` | `ave.hir.vload <dist> %buf[off] : memref → vector<LxT>` | `hivm.vldsx1.v{L}{T}` | 1 VL (256B, less for BRC/E2B/BLK) | – | none | 1 vreg |
| `vsts(ptr, off, val, dist=NORM_B32, mask)` | `ave.hir.masked_store <dist>` | `hivm.vsts…` | – | 1 VL (or less: ONEPT/PK) | yes (per-lane) | – |
| `pld(ptr, off, width=8/16/32, dist=NORM/US/DS)` | `ave.hir.vload <NORM/US/DS>` + `functionType=#ave.func_dist_type<pb8/16/32>` on an **i1** result | `hivm.plds.b8` | 32B (64B for DS) | – | none | predicate (256/128/64 lanes) |
| `pst(ptr, off, pred)` | `ave.hir.masked_store <NORM_B8>` + `functionType=pb*` | `hivm.psts.b8` | – | 32/16/8 B | implicit all-true | – |
| `vgather(ptr, index, mask, mode)` | `ave.hir.vgather %buf[off][idx], mask` | `hivm.vgather.v{64,128}{…}` | L elements | – | yes (suppresses the read) | 1 vreg |
| `vld(ptr, index, mask, mode)` | **identical to `vgather`** (`return vgather(...)`) | same | same | – | yes | 1 vreg |
| `vsstb(src, dst[row,col], stride, mask)` | `ave.hir.store_with_stride %buf[r,c], stride, mask, val` | `hivm.vsstb.v{L}{T}` | – | 1 VL as 8×32B blocks, block *k* at `k*stride` elements | yes | – |

Not in the list but part of the same family, and relevant to `tle.vstore`:
`vscatter` (`ave.hir.vscatter`, 32-bit element indices) and `vgatherb`
(`ave.hir.vgatherb`, 8×32B block gather via 8 byte-offsets).

### 1.3 Per-primitive notes that matter for the mapping

**`vlds`.**
`dist` is a *hardware post-processing pattern* applied on the way into the register.
The authoritative in-tree semantics (not the header comment, which is stale) is
`classifyTransferReadDist` in `VectorToHIVMAVE.cpp`, which can only ever produce four of them:

* `NORM` — contiguous elements in lane order (`isContiguousRange`).
* `BRC_B8/16/32/64` — the whole vector is one broadcast element (all lane strides 0, or a
  single-element source). Result: every lane reads the same UB element **and the read is
  only 1 element wide**.
* `E2B_B16/E2B_B32` — contiguous prefix of `blockElements` (32B) replicated: "element to
  block". Requires the vector size to divide into whole 32B blocks.
* `BLK` — broadcast prefix + contiguous suffix: a single 32B block broadcast.

The rest of the `LOAD_DIST` enum (`US_B8/B16`, `DS_B8/B16`, `DINTLV_B8/B16/B32`,
`BDINTLV`, `UNPK_B8/B16/B32`, `UNPK4_B8`, `SPLT2CHN_*`, `SPLT4CHN_B8`, `PK`) is *not*
reachable through the generic vector path — they encode a fused layout change that a plain
`transfer_read` cannot express. They are reachable only through the layout state
(`functionType`) that `analyze-vector-layout` derives, or through an explicit frontend.
⚠ Their exact lane mapping (especially `US_*`/`DS_*`, `SPLT*CHN`) is currently
**unprobed** in-tree: no TLA test uses them. Do not design TLE semantics around them
before a hardware probe.

**`vsts`.**
Masked natively (unlike the load) — this is where `pst`'s "no mask" and `vsts`'s mask
differ. `dist` on the store side does the inverse rearrange: `ONEPT_*` (one element),
`PK_B16/B32`, `PK4_B32` (pack 2×/4× wider→narrower), `INTLV_*`, `MRG2CHN/MRG4CHN`,
`NORM_B8/16/32/64`. **The `B` suffix is the element bit width, not bytes, and for `NORM_*` it
is not a data transform**: the bytes written are identical, it selects the *mask/lane
granularity* (`NORM_B32` = 64 lanes of 4 bytes, `NORM_B16` = 128 lanes of 2 bytes). The
instruction variant comes from the value's element type; `dist` is passed as an operand.
Default in the frontend is `NORM_B32`, which is a **latent bug** for any non-f32 value: an
all-true mask happens to write the same 256 B, but a partial mask writes the wrong 2-byte
groups. In TLE the store dist must be derived from the value's dtype, never defaulted.

**`pld` / `pst`.**
These are not "data movement" in the tensor sense; they are **predicate spill/fill**
between the 256-bit predicate register and a packed bit-stream in UB.

* `pld` always reads a 32-byte block (64 bytes for `DS`), 32-byte aligned.
* `pld width=8/16/32` selects the **density**: 256/128/64 result lanes, i.e. how many bits
  of the block are meaningful and how the 32B grid maps onto the lane grid.
* `pld dist=US/DS` selects bit-stride: NORM reads bit *i*, US reads bit *i/2*, DS reads bit
  *2i* (probed by `tla_ut/simd/pld.py`). `NORM` covers every use in the test suite; US/DS
  only matter when the predicate belongs to a 2×/4×-sparse data layout.
* `pst` writes exactly 32/16/8 bytes for 256/128/64 lanes. It is *unmasked* — every lane is
  written. It also only writes the meaningful bytes, so a `pld`→`pst` round trip on a
  pb32 mask touches 8 bytes.
* `mode` is accepted and ignored by both (documented as "no destination-preserving merging").

**`vgather` / `vld`.**
On 950 these are literally one instruction class (`hivm.vgather.v64f32` / `v128s16` / …):
one element per result lane, index vector of `L × u32` (32-bit data) or `L × u16`
(16-bit data), **same lane count as the result**, so it always fills exactly one VL.
Inactive lanes read 0 in both `ZEROING` and `MERGING`; `MERGING` is emulated with a
`vsel`. The frontend's `vld` is currently a pure alias of `vgather` — the design doc's
"16-bit 散读" distinction is historical (it comes from another arch where `vld` is a
distinct 16-bit gather). For TLE we treat gather as one thing with two index widths.

**`vsstb`.**
The only store whose destination is not described by a plain contiguous span: the register
is cut into `VL/32 = 8` consecutive 32-byte blocks, and block *k* is written at
`dst_start + k * stride` **elements**. Constraints (`check_vsstb_stride`):
`stride % (32 / sizeof(T)) == 0` and `stride // (32/sizeof(T)) < 2^16`, `update=True`
unsupported. This is exactly a **2-D view `[8, 32/sizeof(T)]` with row stride `stride`** —
the transposed-scale-store idiom (`kernels/dsa/dsa_kernel.py`, `tla_ut/simd/vsstb.py`).

**Cross-cutting rules:**

1. **32-byte alignment** is the UB access contract (`getHWAlignBytes(UB) = BL = 32`). A
   misaligned `vlds` is legal only through `vldas + vldus`, and the source says outright:
   *"The vldus instruction is unstable."* ⇒ TLE should treat 32B alignment as a *contract*,
   not a runtime fallback (§2.2, V4).
2. **Loads cannot be masked.** A masked load is `load + vsel` (`VectorToHIVMAVE` does this
   for rank>1 masks). Gather/scatter masks do suppress memory access; plain loads do not.
3. **Intra-pipe hazard exists.** A `vsts` followed by a `vlds` from the same address needs
   `ave.hir.membar` kind `VST_VLD` (TLA exposes `tla.simd.membar`; see
   `vector/norm_forward.py`). `ave-process-membar` only *lowers* an annotation — it does not
   discover hazards. TLE must either insert it itself or expose a barrier (§2.4).
4. **`res1` exists but is unused.** `ave.hir.vload <DINTLV_B32>` is defined with a second
   result and lowers to `hivm.vldsx2…` (`HIVM2VLLoadOpLowering`). The TLA frontend never
   produces it: `vld2` is emulated as 2×`vlds` + `vdintlv`. So the **fused deinterleave
   load is available in the IR but not yet used by anyone** — TLE can be the first consumer.
5. **A load always reads a whole register, not a whole tile.** `HIVMLoadOpLowering` rewrites
   the result vector type to `VL_BITS / elemWidth` lanes before emitting `vldsx1`, so a
   `vload` of a *half*-VL tile still executes a full 256-byte read (the mask only gates which
   lanes are consumed). Read extent per dist: `NORM` = 256 B, `UNPK_B16` = 128 B,
   `BRC_*` = 1 element, `E2B/BLK` = one 32 B block, `vgather` = L scattered elements.
   => **TLE must define a padding/bounds contract**: a `tle.vload` source needs one full VL
   (256 B) of readable, in-bounds UB behind its base, or a `dist` whose read extent fits the
   tile. This is the bug class that becomes a silent UB overflow, and it is the second reason
   the cost model has to track *bytes*, not just instruction count.

---

## 2. How the two new primitives cover all seven

### 2.1 Principles

**P1 — logical order only.** `tle.vload/tle.vstore` are defined purely in terms of *logical
element order*: lane *i* of the result is element *i* of the tile, row-major. No `dist` at
the surface. Any hardware rearrangement is a compiler decision.

**P2 — shape is the API.** The distinctions TLA expresses with `dist` are expressed in TLE
by the **shape, dtype and strides of the tile** plus the **shape of the value**:
`[1]`→broadcast, `[L/2, 2]`→deinterleave, `[8, block]`+stride→vsstb, `[1]`-store→onept.

**P3 — one register is the atom, sub-VL is allowed.** The result of `tle.vload` must satisfy
`numel × sizeof(T) ≤ 2048 bits`, exactly like `ave.hir.vload`. A *sub*-register tile is legal:
the tensor type says how many lanes are meaningful and every AVE op is masked with
`pge<VLL>`, so the unused lanes are unobservable by construction (they are *not* zeroed — see
R2 in §6). A tile *bigger* than one register is a loop (the design doc's `add_mul_bf16` already
writes it that way). This keeps masks, tails and spills local, and makes "1 op = 1 register"
true by construction, which is what makes the cost model tractable later.

**P4 — residency rule.** Inside `tle.scope.simd()`:
* the result of `tle.vload` is **vreg-resident**;
* the result of any op all of whose operands are vreg-resident is vreg-resident;
* a tensor live-in must be *explicitly* brought in with `tle.vload` (no implicit UB→vreg);
* **no value leaves the scope**: the region has no results, so results are written out with
  `tle.vstore`, and rebinding an outer name is rejected (the outer value would silently
  vanish). Buffers may be captured freely — they are handles, not values.
This is exactly what makes the region lowerable and what `simd-zsm`'s `SimdScope.cpp`
enforces in its whitelist. Make it a verifier rule instead of an accident.

**P5 — canonical form is unfused.** Every TLE program has a correct "no-fusion" lowering
(`NORM` load/store + explicit AVE rearrange op). Fusion to a `dist` is an *optimization*
with a *cost*, never a correctness requirement. This is the property that lets us ship M1
without a cost model.

**P6 — escape hatch, not a second API.** For the few cases where the intent is not
recoverable (and for testing/benchmarking against TLA), allow an optional
`dist=` hint on both ops. It is a hint: the verifier rejects it only if illegal, otherwise
it forces the lowering. Nothing else in the surface API changes.

### 2.2 Proposed API

```python
# Inside `with tle.scope.simd():` only.
#   tle.scope.simd()  -> scope.scope {tcore_type=VECTOR, vf_mode=SIMD}
#   tle.scope("simd") stays as a compatibility alias (same op, same attributes).
#   `tle.scope.cube()` / `tle.scope.vector()` are the core-mode spellings of
#   the pre-existing `tle.scope(core_mode=...)`.

tle.vload(src,                     # tile.buf / tile.subview, UB, <= 1 VL (sub-VL allowed)
          index=None,              # optional tensor<Lxi32> offsets -> gather (rank-1 tiles)
          *,
          dist=None)               # optional side-specific hint, e.g. "NORM"/"BRC_B32" (P6)

    -> tl.tensor                   # shape == src.shape, dtype == src.dtype, vreg-resident

tle.vstore(dst,                    # tile.buf / tile.subview, UB, <= 1 VL
           value,                  # tensor, shape/dtype must match dst (see ONEPT note)
           index=None,             # optional -> scatter (rank-1 tiles)
           *,
           mask=None,              # optional, native masked store / scatter predicate
           dist=None)              # optional hint (mutually exclusive with index)
    -> None
```

Notes that the sub-VL decision and the backend make necessary:

* **`tle.vload` has no `mask`/`other`.** A load reads a register; the tensor type says
  how many lanes are meaningful, and every downstream AVE op gets `pge<VLL>` as its mask, so
  the extra lanes are unobservable by construction. Masking lanes is `tl.where` (→ `vsel`),
  and masking a *tail* is done on the store. This also avoids a real trap: the backend does
  **not** zero inactive lanes for a rank-1 masked `transfer_read` — it pushes the mask into the
  consumers (`arith-vector-mask-analyze`), so offering `other=` on `vload` would silently
  break its own contract.
* **`mask` is an optional `tle.vstore` operand, independent of `index`.** Without an index it
  is the native masked store (this is where tails go); with an index it is the scatter
  predicate. Inactive store lanes leave the buffer untouched. A masked gather is not exposed
  on `tle.vload` yet (the lowered `vector.gather` uses an all-true mask). A scalar ONEPT store
  takes no mask or index.
* **`index` and `dist` are mutually exclusive** on both ops, and indexed ops require a rank-1
  tile (flatten the view first). A rank-N tile with `dist` is supported: the AVE op takes one
  zero index per memref dimension and the mask/value are flattened to the register form.
  Scatter (`vstore` with `index`) currently requires 32-bit element types with `i32` indices,
  a tensor value, and a full-register tile/index; gather indices are `i32`, or `i16` for
  16-bit elements. The frontend and verifier reject the unsupported combinations before
  lowering.
* **A `dist` value belongs to one side and must be supported by the direct hint path.**
  `tle.vload` takes load distributions; `tle.vstore` takes store distributions, and the
  `tile.vload` / `tile.vstore` verifiers keep the two sets separate and reject cross-side
  hints. The `_B<width>` suffix must match the tile element width (e.g. `NORM_B8` on f32 is
  rejected), `BRC_*`/`ONEPT_*` require a one-element tile, and two-result `DINTLV_*` load
  hints are rejected until the fused lowering handles both results. The pass's direct hint
  path currently supports `NORM`, `BRC_*`, `E2B_B16/B32`, `BLK`, `UNPK_*` loads and
  `NORM_B*`/`ONEPT_B*` stores; block hints also must divide into whole 32-byte blocks (1..8).
  Other known enum names (for example `PK_*`, `INTLV_*`, `MRG*`, `SPLT*`, `US/DS`) still pass
  the frontend/name checks for propagation tests, but are rejected by lowering with a
  diagnostic until their layout contracts are validated.
* **Tile layouts and readable extent.** `tile.subview` offsets stay SSA values in
  dynamic-offset result layouts, so subviews at different constant offsets share a memref
  type and can be loop-carried. The V4 alignment and V4b readable-extent checks resolve
  constant offsets by walking constant `memref.subview` chains. The check only runs when the
  root and tile have the same element type and a zero-based contiguous root layout (so
  `memref.view`/`reinterpret_cast` unit changes cannot skew the byte math).
  `memref.view`/`reinterpret_cast` chains are therefore conservatively treated as the dynamic
  contract; a future byte-normalized trace could retain static offsets across same-size views.
  Zero-element tiles are rejected by the frontend and verifier.
* **Broadcasts and scalar ops.** `tt.broadcast` lowers through `vector.broadcast` after
  shaping the flat register to the source tile and casting back (so BRC loads plus
  `tl.broadcast_to` and rank-N implicit broadcasts work). Pure scalar ops with no regions
  and no side effects (scalar arithmetic, casts, comparisons, selects, views) are kept and
  have their operands remapped after reductions/loops; scalar math emits the same arith ops
  inside the outlined SIMD region.
* **Gather is full-register and 16-/32-bit.** `tle.vload(..., index=...)` supports 16- and
  32-bit elements and requires both the tile and the index vector to fill one 2048-bit
  register (i16 indices for 16-bit elements, i32 otherwise). 8-bit and sub-register gathers
  are rejected until the gather lowering supports them; rank-1 indexed tiles must also be
  contiguous (stride 1), since hardware gather/scatter indices are linear element offsets.
* **Reductions and max/min.** The AVE reduction pipeline lowers `add`, `max`, `min`, and
  `xor` combiners (plus the signed/unsigned and NaN-propagating variants). `mul`/`and`/`or`
  reductions (`tl.prod` or custom bitwise reducers) are rejected instead of emitting an
  unsupported `vector.reduction`. Integer elementwise `tl.maximum`/`tl.minimum` lower to
  `maxsi`/`maxui`/`minsi`/`minui`; default floating-point forms emit `maxnumf`/`minnumf`,
  which the AVE register lowering does not implement, so they are rejected with a
  diagnostic — use `propagate_nan=tl.PropagateNan.ALL` (`maximumf`/`minimumf`) or
  `tl.where`.
* **`vf_mode` is internal.** `tle.scope(core_mode="vector", vf_mode="simd")` is rejected;
  the SIMD marker pair is only produced by `tle.scope.simd()` / `tle.scope("simd")` after
  the full SIMD-scope validation. The public optional arguments of `tle.vload`/`tle.vstore`
  after `index` are keyword-only, matching the signature block above.
* **Scatter needs no `index` argument.** A strided `dst` subview is enough: the backend already
  turns a general strided `vector.transfer_write` into `ave.hir.vscatter` with a synthesized
  offset vector, and a `[≤8, one 32B block]` strided subview into `vsstb`. Keep `index` for the
  case where the destination really is an arbitrary element-index vector (and note that the
  `vector.scatter` op itself has no lowering, so this path would emit `ave.hir.vscatter`
  directly).
* **ONEPT is the one shape exception.** `tle.vstore(slot, s)` accepts a *scalar* value
  (e.g. a whole-tile reduction result) when the destination tile has exactly one element
  (`[1]`, `[1,1]`, ...); only that element is written. The full-register tensor form is not
  exposed: `tle.vstore` requires a tensor value to match the tile shape. `dist="ONEPT_B32"`
  is optional on the scalar form; a one-element source is also recognized automatically by
  the backend and mapped to `ONEPT_B*`.
* **Predicate tiles (`pld`/`pst`) are bit-packed `i1` tiles.** A rank-1
  `!tile.buf<[L], i1, UB>` with `L` in `{256, 128, 64}` maps to predicate density
  `pb8`/`pb16`/`pb32`. `tle.vload(pred_tile)` lowers directly to
  `ave.hir.vload <NORM/US/DS>` with `functionType = pb*`; `tle.vstore(pred_tile, pred)`
  lowers directly to `ave.hir.masked_store <NORM_B8>` with an all-true predicate mask.
  Loads accept `NORM`, `US`, or `DS`; stores are unmasked (`mask=` is rejected) and
  accept no dist hint (or `NORM_B8`). Predicate tiles take no `index`, require a
  contiguous 32-byte-aligned layout, and read 32 bytes for `NORM`/`US` or 64 bytes for
  `DS`. Because the `i1` storage format is packed, only `tile.vload`, `tile.vstore`,
  `tile.alloc`, and `tile.subview` may touch `i1` UB buffers; DMA/copy/to_tensor paths
  reject them.

### 2.3 Verifier rules (all static, all with their own diagnostic)

| # | Rule | Rationale |
|---|---|---|
| V1 | `src/dst` is a `tile.buf` in `UB`; rank ≥ 1; all dims static and positive (zero-element tiles rejected) | `ave.hir.vload` needs a static 1-D memref |
| V2 | `src/dst` is a `tile.subview` (or a whole `tile.buf`), never a raw pointer | DMA is `tile.load/tile.store`'s job |
| V3 | `numel × sizeof(T) ≤ 2048` bits (≤ one VL, P3/R1); sub-VL is allowed and needs no mask | `ave.hir.vload`'s result is one register; the tensor type bounds the observable lanes |
| V4 | base address is 32B aligned (root UB allocations are 32B-aligned), and each non-unit, non-size-1 stride is a multiple of `32/sizeof(T)` — checked statically from the layout and constant memref.subview offsets; a dynamic tile offset remains the documented contract (like V4b) and dynamic non-unit strides are rejected | avoids the unstable `vldas/vldus` path |
| V4b | the source buffer provides a full readable VL (256 B) behind the tile base, or the selected `dist`'s read extent fits (§1.3 rule 5). Verifier checks static type offsets and falls back to constant subview-chain offsets against the root allocation (same element type required); UB allocs are rounded to 256 B | a sub-VL tile still triggers a 256 B read; this is a UB-overflow class of bug |
| V5 | the value type of `vstore` equals the tile's element type and shape — **except** the scalar ONEPT form (a scalar value into a static one-element tile) | no implicit convert on store (TLA's `PK_*` misuse is a real bug class) |
| V6 | `vload` has no `mask`; `vstore` `mask` is optional and independent of `index`; `index` requires a rank-1, contiguous tile and has the same shape as the result/value; gather requires a full-register tile/index (16-/32-bit elements; i16 indices only for 16-bit elements; index fits one SIMD register), scatter requires a full-register 32-bit value and i32 index; scalar stores take no index/mask; `index` and `dist` are mutually exclusive; inactive gather lanes read 0 | matches the shipped API and `hivm.vgather`/`hivm.vscatter`; `vector.gather` lowering rejects non-zero passthru |
| V7 | only inside `tle.scope.simd()`; no nesting; no `return` inside | as in `simd-zsm`'s code generator |
| V8 | `dist` hint, if given, is legal for this op side and supported by the direct hint path, its `_B<width>` suffix matches the tile element width, `BRC_*`/`ONEPT_*` are used on one-element tiles, `E2B`/`BLK` divide into 1..8 whole 32-byte blocks, two-result `DINTLV_*` hints and unvalidated hint patterns are rejected, and strided dist-hinted stores are rejected | hint must not be able to produce invalid or wrong AVE IR |

### 2.4 Coverage matrix

`Canonical` = what the user writes in TLE. `Fused AVE` = what the backend should end up
with. `Owner` = who performs the fusion; **existing** means it works today in
`convert-vector-to-hivmave` / `ave-normalize-ops`, **new** means we add it.

| TLA | Canonical TLE form | Fused AVE form | Owner |
|---|---|---|---|
| `vlds NORM` | `tle.vload(t[i:i+L])` | `ave.hir.vload <NORM>` | existing |
| `vlds BRC_*` | `tle.vload(t[i:i+1])` → `tl.broadcast_to([L])` | `ave.hir.vload <BRC_B{8,16,32}>` | existing (broadcast perm-map ⇒ BRC via `classifyTransferReadDist`) |
| `vlds E2B_* / BLK` | `tle.vload(t[i:i+block])` + broadcast/reshape to `[L]` | `<E2B_B16/B32>`, `<BLK>` | existing |
| `vlds UNPK_B8/B16`, `UNPK4_B8` | `tle.vload(t_narrow[i:i+L])` then `.to(wide)` | `<UNPK_*>` + `ave.hir.vextf` | existing (`analyze-vector-layout` sets `functionType=PK`, `ave-normalize-ops` flips NORM→UNPK) |
| `vlds DINTLV_B8/16/32` | `tl.split(tle.vload(t[i:i+2L]).reshape([L, 2]))` | `ave.hir.vload <DINTLV_B*> : … into v, v1` (2 results, `vldsx2`) | **new** (pattern on `split(reshape(vload))`) |
| `vlds SPLT2CHN/SPLT4CHN/BDINTLV` | `tl.reshape` + `tl.split`/`trans` | ⚠ unprobed; keep as `dist` hint only | new/optional |
| `vlds US_B*/DS_B*` | `tl.reshape`+`broadcast` (US) / strided subview (DS) | ⚠ unprobed; hint only | optional |
| `vsts NORM_B*` | `tle.vstore(t[i:i+L], v)` | `ave.hir.masked_store <NORM_B{dtype}>` | existing (derive dist from dtype!) |
| `vsts ONEPT_*` | `tle.vstore(t[i:i+1], s)` (scalar value, one-element tile; `dist` optional) | `<ONEPT_B*>` | **existing** — a one-element source selects ONEPT automatically |
| `vsts PK_B16/B32`, `PK4_B32` | `tle.vstore(t_bf16, v_f32.to(bf16))` | `<NORM_B16>` + `functionType=PK` → `<PK_B32>` + `vdintlv` | existing (`analyze-vector-layout` + `AVEStorePattern`) |
| `vsts INTLV_*`, `MRG2CHN/MRG4CHN` | `tl.interleave(a,b)` then `tle.vstore` | `<INTLV_B*>`, `<MRG2CHN_B*>` via layout solve | existing/partial |
| `pld` | `tle.vload(mask_tile[i:i+32B])` where `mask_tile : !tile.buf<[256],i1,UB>` | `ave.hir.vload <NORM>` + `functionType=pb*` → `hivm.plds.b8` | **existing** store/load path; **new** = the `i1` tile type + the `pb*` attr for `L<256` (§2.5) |
| `pst` | `tle.vstore(mask_tile[i:i+32B], mask)` | `ave.hir.masked_store <NORM_B8>` + `functionType=pb*` → `hivm.psts.b8` | **existing** for `L=256` (pb8 default); **new** = `pb16/pb32` density attr |
| `vgather` / `vld` | `tle.vload(t, index=idx)` (masked gather not exposed) | `ave.hir.vgather` | existing via `vector.gather` |
| `vsstb` | `tle.vstore(dst2d[r, c], v)` where `dst2d : [≤8, 32/sizeof(T)]`, row stride `S`, `S % (32/sizeof(T)) == 0`, `S != 32/sizeof(T)` | `ave.hir.store_with_stride %buf[r,c], S, mask, v` | **existing** — `lowerStridedTransferWrite` / `transferWriteWithStride` on a strided `vector.transfer_write` |
| (`vscatter`) | `tle.vstore(t, v)` on a general strided subview | `ave.hir.vscatter` (offset vector synthesized by the pass) | **existing** — general strided `vector.transfer_write` |

Reading of the matrix: **13 of the 16 rows are already implemented in the shared AVE pipeline**
once the tile is expressed as a vector op — `NORM`, `BRC`, `E2B/BLK`, `UNPK` on the load side;
`NORM_B*`, `ONEPT`, `PK`, `INTLV`, `vsstb` and `vscatter` on the store side; `vgather`; and the
`plds/psts` instruction pair itself. Caveats: `INTLV` still needs the layout solver verified,
`pld/pst` need the `i1` tile type plus a `pb*` density attribute, and `SPLT`/`US`/`DS` are
unprobed (no TLA test exercises them).

**Only one row needs a genuinely new backend pattern: `DINTLV`** (the 2-result `vload`), plus
the read-side counterpart of the strided-store machinery (§4.6). This is materially less work
than a from-scratch lowering — which is the whole point of routing through the `vector`
dialect instead of hand-emitting `ave.hir.*` as `simd-zsm` does.

### 2.5 Predicate tiles

`pld/pst` cannot be expressed by element-wise tensor ops because they change the *bit
density* (1 bit per lane). **Status: implemented** using option (A) below; the lowering
emits the direct AVE predicate ops described here.

**(A) `i1`-element tiles, bit-packed by definition** (recommended)

```mlir
//! tile.buf<[L], i1, UB> means ceil(L/8) bytes, bit-packed, LSB-first, per-lane bit i = bit i
%m = tile.vload %mtile[%c0] : !tile.buf<[256], i1, #tile.UB> -> tensor<256xi1>
tile.vstore %mtile[%c0], %m : !tile.buf<[256], i1, #tile.UB>, tensor<256xi1>
```

* The **lane count** of the predicate value selects the density, which is exactly `pld`'s
  `width`: `L=256 → pb8`, `L=128 → pb16`, `L=64 → pb32`. Required byte extent: a *load*
  reads a full 32 B block (hence the verifier's ≥ 32 B rule), a *store* writes exactly
  `L/8` bytes. This maps 1:1 onto the existing `functionType=#ave.func_dist_type<pb*>` +
  `StoreDist/NORM_B8` mechanism in `tla_builder.cc::create_simd_{pld,pst}`, so the backend
  needs nothing new.
* `US/DS` become an optional `dist` hint (P6) on the predicate tile. Default NORM.
* Consequence: `tensor<Lxi1>` in UB is *not* byte-per-lane (unlike mlir memrefs of `i1`),
  so `tile.buf<[L],i1,UB>` must be documented as a packed format and `tile.load/tile.store`
  (DMA) must reject it, or convert.

**(B) a separate `!tile.pred` type.** Cleaner typing, but it creates a second type system
inside CommonIR and a second buffer kind for `tile.alloc/subview/copy`. Rejected for v1.

Why we need it at all: mask spill/fill is a real, repeatedly used idiom
(`per_token_cast_fp4` in the design doc, `vsstb`'s `pset`, `rope`, `topk_gate`), and TLE's
auto-generated tails (§4.4) will produce masks that need to be materialized when a computed
mask is reused across the loop or shared between two `tle.scope` regions.

**Most kernels never need `pld`/`pst` at all.** A mask that is computed and consumed
in-register stays in a predicate register and costs nothing to move:

```python
with tle.scope.simd():
    v = tle.vload(x_sub)                      # vreg
    p = v > 0.0                               # tensor<64xi1> -> vcmp -> predicate register
    tle.vstore(o_sub, v, mask=p)              # ave.hir.masked_store <NORM_B32>
    s = tl.max(v, axis=0)                     # scalar reduction result
    tle.vstore(slot, s, dist="ONEPT_B32")     # scalar -> one-element tile
```

Predicate tiles only appear when the mask itself must live in UB (loaded from GM, spilled, or
shared across scopes). Design the default path around register-resident masks and treat
predicate tiles as the explicit, rare case.

### 2.6 What is deliberately *not* covered

* `elem=` dtype reinterpretation on load (`vlds(..., elem=tl.float8e4nv)`). TLE expresses it
  as a bitcast view of the buffer (`tile.reinterpret`), which we do not have yet. Workaround
  today: allocate the buffer with the wire dtype. Low priority (no test uses it).
* `i64/u64` vregs (4096 bits, two registers). Excluded by V3 for v1; the lowering can split
  them into two 32-lane chunks later.
* TLA's per-op mask/mode (`MODE_ZEROING/MERGING`) is *not* part of `tle.vload/vstore`. In TLE
  masks are tensor values; merging is `tl.where`. This is already the TLE model and it is
  strictly more expressive for the elementwise ops — no need to import TLA's mask surface.

---

## 3. Do we need a cost model?

### 3.1 The decisions that need one

| # | Decision | Candidate set | Needed? |
|---|---|---|---|
| D1 | load lowering | NORM / BRC / E2B / BLK / UNPK / DINTLV / gather / scalar loop | **yes** |
| D2 | store lowering | NORM / ONEPT / PK / INTLV / vsstb / scatter / scalar | **yes** |
| D3 | fusion of a rearrange into the load/store (UNPK after load, PK before store, BRC of a 1-element read, DINTLV of a split, vsstb of a block-strided store) | fused vs unfused | **yes** (this is the main payoff) |
| D4 | partial-VL handling | pad the buffer / `load+select` / dynamic `pltm` predicate / scalarize | yes, but the candidate set is tiny |
| D5 | register pressure: spill to UB and reload, vs. recompute, vs. reorder | spill CP, reload, recompute | later (needs the whole region as a DAG) |
| D6 | gather vs. reorganize-to-contiguous | `vgather` / `trans`+`vlds` / scalar | yes, but rare |
| D7 | global scheduling / pipe overlap (MTE2 vs V) | – | **no** — out of scope |

So: D1–D4 and D6 are *local, per-op* choices among a handful of legal alternatives with
mostly **structural** costs (bytes read, instruction count) — a table-driven selection is
sufficient and robust. D5 needs a region-level model → defer.

### 3.2 Staging

**M1 — no model.** Legality + fixed priority; the fusion patterns of §2.4 that are
*unambiguous* run unconditionally:
```
NORM load + elementwise            -> NORM
1-element load + broadcast         -> BRC           (free, existing)
narrow load + widening cast        -> UNPK          (free, existing)
widen store after narrow           -> PK            (free, existing)
split(reshape(v, (N,2)))           -> DINTLV        (1 instr saved)
strided [8,block] store            -> vsstb         (8 -> 1 instr)
1-element store                    -> ONEPT/onept-mask
otherwise                          -> NORM + explicit rearrange op
```
Every rule here is a **dominance** argument, not a cost argument: the fused form is never
worse in instructions *or* bytes. No weights needed. This is the recommended first delivery.

**M2 — local table-driven selection.** Add the model for D1/D2/D4/D6 where dominance does
not hold (gather vs. transpose+load; unaligned handling; pad-vs-mask). This is where the
table below gets filled with measured numbers.

**M3 — pressure model (D5).** Only after we have a region-level register allocator for
vregs. Note that TLA itself has no such allocator — it is the user's job there; TLE
promises to do better, but it is a separate project.

### 3.3 Model shape

Per candidate lowering `l` of a node `n`, compute

```
cost(l) = wI  * instrs(l)              # static AVE op count (incl. fixups)
        + wB  * bytes(l) / 32          # UB bytes actually moved
        + wX  * extra_ops(l)           # vsel/vintlv/vdintlv/vextf added or removed
        + wP  * pressure(l)            # extra live vregs (vldsx2 = +1)
        + wG  * gather_class(l)        # 0 for non-gather, 1 for vgather, k for scalar
        + penalty(l)                   # e.g. unaligned path (vldas+vldus), unstable => BIG
subject to  legal(l)                   # §2.3 rules + alignment + dtype support
```

with `w*` in a single tuning table (`SimdCostModel.td`, one row per arch:
`950DT`, later `960`), and `penalty(unaligned) = ∞` until we have evidence the
`vldas/vldus` path is stable.

Only the **relative** order matters. Suggested initial values, all "measure me":

| Quantity | Order of magnitude | Note |
|---|---|---|
| `wI` | 1 per AVE instr | all V-pipe ops are ~1 slot |
| `bytes/32` | 1 per 32B block | a NORM f32 load = 8 blocks |
| `vgather` | 4–8× a `vlds` in cycles | ⚠ **must be measured**; if it is ~1, D6 disappears |
| `vsstb` | 8 blocks, 1 instr | vs 8 `masked_store` |
| unaligned (`vldas`+`vldus`) | ≥ 3 instr + instability | treat as illegal |
| `vintlv/vdintlv` | 1 instr | the thing fusion saves |
| `vextf` | 1 instr | kept even in the fused UNPK form |
| half-VL mask | 1 `pge` (often hoisted/free) | |

Correctness invariant: **a wrong table must only produce slower code, never wrong code**,
because all candidates are semantics-preserving by construction. Enforce with
`-tle-simd-select=first-legal` (M1 behaviour) as the reference implementation, plus a
differential test (both selections must pass the same numeric tests).

### 3.4 Where it lives / how it is controlled

* Pass: `TileSimdLegalize` (see §4), a `ModuleOp` pass in flagtree's
  `third_party/ascend/lib/CommonIRToHIVM/` (next to `SimdScope.cpp`).
* Table: `.../lib/CommonIRToHIVM/SimdCostModel.td` (TableGen, per-arch rows).
* Knobs: `-tle-simd-select=first-legal|cost`, `-tle-simd-force-dist=<enum>` (debug),
  `TRITON_TLE_SIMD_COST=off` env for CI bisection.
* Debug: emit the chosen candidate + its cost as an op attribute
  (`tle.simd.choice = "UNPK_B16, cost=3.0, alt=NORM+vextf, cost=5.0"`) so a failing
  benchmark is diagnosable from the IR dump. This is worth the 20 lines.

### 3.5 What we must measure before M2

1. `vgather` throughput vs `vlds` (f32, bf16) — decides D6 and whether the fp4 kernel's
   `gather` broadcast path is right.
2. `vsstb` vs 8×`masked_store` (the fp4 scale-store case) — validates the vsstb fusion.
3. `vldsx2 <DINTLV>` vs `2×vlds + vdintlv` — validates the DINTLV pattern.
4. UNPK load (128B read + vextf) vs NORM (256B read + vcvt) — bytes-vs-ops trade-off.
5. `plds`/`psts` cost vs keeping the mask in a register (decides spill policy for D5).
6. Unaligned `vldas+vldus` on 950DT: is it actually unstable? If it is fine, V4 can be
   relaxed to a warning and the cost model gains a real candidate.

---

## 4. Concrete lowering path

### 4.1 Stage map

```
 ┌─ flagtree (Triton frontend) ───────────────────────────────────────────────┐
 │ 1  python: tle.vload/vstore builtins, scope('simd') AST hook, residency     │
 │ 2  TTIR:   scope.scope (vf_mode=SIMD) { tile.vload ; tensor ops ; vstore } │
 └────────────────────────────────────────────────────────────────────────────┘
 ┌─ flir (CommonIR / TileIR) ─────────────────────────────────────────────────┐
 │ 3  CommonIR: tile.vload/tile.vstore ODS + verifier (V1..V8)                 │
 │ 4  TileSimdLegalize:   residency + op whitelist + tile<->vector form        │
 │ 5  TileSimdSelect:     fusion / dist selection (cost model lives here)      │
 │ 6  outline:            scope.scope{outline,no_inline,vf_mode=SIMD}          │
 └────────────────────────────────────────────────────────────────────────────┘
 ┌─ AscendNPU-IR (AVE) ──── mostly reused ────────────────────────────────────┐
 │ 7  convert-vector-to-hivmave : transfer_read/masked_load/gather -> ave.hir  │
 │ 8  convert-arith-to-hivmave  : arith on vector -> ave.hir.v*                │
 │ 9  analyze-vector-layout + ave-normalize-ops : dist/funcDist materialize    │
 │10  ave-process-vsstb / combine-ave-ops / ave-loop-optimize / membar         │
 │11  convert-hivmave-to-ave-intrin : ave.hir -> hivm.vldsx1/plds/vsstb/...    │
 │12  existing LLVM translation                                              │
 └────────────────────────────────────────────────────────────────────────────┘
```

Repo ownership: 1–2 flagtree, 3–6 flir, 7–12 AscendNPU-IR. The AscendNPU-IR side needs
essentially **one new pattern** (`DINTLV` 2-result load); `vsstb`, `vscatter`, `ONEPT`,
`BRC`, `E2B/BLK`, `UNPK`, `PK`, `vgather` and `plds/psts` already exist. `bishengir-compile`
for the regbase (950) target runs `buildLowerAVEPipelines` unconditionally
(`regbase/PassPipeline.cpp:368`), so `vector.*` ops inside the outlined scope are converted by
the normal driver pipeline — no new flag, no pipeline change.

### 4.2 ODS (M1, implemented in flir)

The M1 shape is deliberately smaller than the full API: no `index`, no `mask`, no typed dist
enum. Those land in M2 together with their lowering, so the dialect never carries an operand
that no pass consumes. `dist` is a **string hint**, not an enum, so flir does not mirror a
target enum it cannot own.

```tablegen
// flir: include/mlir-ext/Dialect/CommonIR/IR/CommonIROps.td
def CommonIR_VLoadOp : CommonIR_Op<"vload", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins
      Arg<CommonIR_BufType, "source", [MemRead]>:$src,
      OptionalAttr<StrAttr>:$dist);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def CommonIR_VStoreOp : CommonIR_Op<"vstore", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins
      Arg<CommonIR_BufType, "destination", [MemWrite]>:$dst,
      AnyRankedTensor:$value,
      OptionalAttr<StrAttr>:$dist);
  let assemblyFormat = "$dst `,` $value attr-dict `:` type($dst) `,` type($value)";
}
```

The verifiers (in `CommonIROps.cpp`) implement the rules that are decidable from types alone:

* buffer is in `UB`;
* the tensor is static and matches the tile's shape and element type — **any rank**, so the
  strided `[8, block]` store for `vsstb` is expressible;
* `numel × element-bits ≤ 2048` (rule V3), with a diagnostic that names the loop;
* `dist`, if present, is a known name (the lowering owns the semantics).

Not in flir's verifier, on purpose: **the enclosing SIMD scope** (flir must not depend on the
`scope` dialect — the Ascend pass checks it), and **alignment** (it depends on the subview
offset, which the buffer type does not carry — the pass checks it, rule V4).

Still to come in M2: `index` (gather/scatter) and `mask` (masked store). Both are additive
operands; adding them now would mean carrying operands the M1 lowering cannot consume.

Notes:
* `!tile.buf` is unchanged; `i1` element types are accepted so predicate tiles can be
  expressed, but nothing emits them yet (§2.5).
* `stride` is not an operand: it is the row stride of a strided `tile.subview`, which the
  lowering already turns into `vsstb` (or `vscatter` for a general stride). Adding a separate
  attribute would give two ways to say the same thing.
* Memory effects: `MemRead`/`MemWrite` on a `UB` buffer only. **Do not** mark them `Pure` —
  the explicit effects are what lets `RecursiveMemoryEffects` on `scope.scope` do CSE/DCE
  correctly across the boundary.

### 4.3 Stage 4 — `TileSimdLegalize` (implemented)

Input: `scope.scope` marked `vf_mode=SIMD`, containing tensors. Output: the same region with
register types, plus the outlining attributes.

Steps, as implemented:

1. **Find** the scope by `(scope.scope, vf_mode=SIMD)`; reject a region with results.
2. **Walk the block in order**, mapping every logical tensor to a register value:
   * `tile.vload` → `vector.transfer_read` (`in_bounds = [true]`, zero padding);
   * `arith` elementwise → the same op cloned onto `vector<LxT>`;
   * tensor constants → register constants;
   * `tile.vstore` → `vector.transfer_write`;
   * address arithmetic, views and scalar constants are left alone.
3. **Insert `VST_VLD` barriers**: a `transfer_write` and a later `transfer_read` whose root
   buffers (after walking subviews/casts) match get an `ave.hir.membar` between them.
4. **Mark** the scope for outlining (`outline`, `no_inline`, `vector_mode`, `hivm.*`).

Three things that only show up once it runs on real IR, worth knowing before touching it:

* **The ODS accessors cannot be used here.** `VLoadOp::getSrc()` casts the operand to
  `BufType`, but `TileAllocToMemRef` has already run, so the operand is a `memref`. Use
  `op->getOperand(0)`.
* **The inliner hoists tensor constants out of the scope**, so `v * 2.0` arrives as a tensor
  live-in. That is legal (a constant is free to rebuild), so the pass materialises it in the
  register rather than rejecting it — otherwise every scalar literal would need a `vload`.
* **An `scf.for` with tensor iter_args** is rebuilt with register iter_args and results, its
  body rewritten by the same sequence logic. The rewrite is re-entrant, so nested loops work;
  loop-local names live in a copy of the value map, so live-ins stay visible and loop-locals do
  not leak. A carried tensor that is not register-resident is a diagnostic.
* **Whitelist**: `arith` elementwise plus exactly the `math.*` ops `ArithToHIVMAVE` lowers
  (`sqrt`, `rsqrt`, `exp`, `log`, `absf`, `absi`, `round`, `fma`). A wider list would only move
  the failure downstream.
* A **masked store** is a real operand of the `transfer_write`, not a select, so inactive lanes
  leave the buffer untouched. Masking in practice needs `tt.make_range` (a lane index vector —
  the identity form is what `ArithToHIVMAVE` folds into the hardware index generator) and
  `tt.splat` (`vector.broadcast`), so both are supported.
* **Implemented tensor forms** include `tt.reduce` (full rank-1 reductions over supported
  add/max/min/xor combiners), `tt.join`/`tt.split` (`vector.interleave`/`deinterleave`),
  `tt.broadcast` (including BRC + `tl.broadcast_to` and rank-N broadcasts), `tt.make_range`,
  `tt.splat`, and pure scalar operations on reduction/loop results. Unsupported forms are
  rejected with diagnostics rather than silently lowered.

### 4.4 Stage 5 — `TileSimdSelect` (fusion, cost-driven)

Patterns, each with the IR before/after. All patterns are *local* and *dominance-checked*.

**(a) broadcast → BRC** (already works, shown for completeness)
```mlir
%v = vector.transfer_read %t[%c0], %pad : memref<1xf32> -> vector<1xf32>
%w = vector.broadcast %v : vector<1xf32> to vector<64xf32>
=>
%w = vector.transfer_read %t[%c0], %pad : memref<1xf32> -> vector<64xf32>  // perm map (0)
// convert-vector-to-hivmave  =>  ave.hir.vload <BRC_B32>
```

**(b) deinterleave split → DINTLV** (new; 1 instruction instead of 3)
```mlir
%v = ave.hir.vload <NORM> %t[%c0] : … into vector<128xbf16>
%r = vector.shape_cast %v : vector<128xbf16> to vector<64x2xbf16>
%a, %b = … // even/odd extraction
=>
%a, %b = ave.hir.vload <DINTLV_B16> %t[%c0] : … into vector<64xbf16>, vector<64xbf16>
```

**(c) narrowing store → PK** (already works via `analyze-vector-layout`)
```mlir
%f = ave.hir.vtruncf %x : vector<64xf32> -> vector<64xbf16>     // even-halfword layout
ave.hir.masked_store <NORM_B16> %t[%c0], %all, %f                // + functionType=PK
// ave-normalize-ops => <PK_B32> + operand widened to vector<64xf32> bitcast
```

**(d) block-strided 2-D store → vsstb** — **already implemented**; TLE only has to emit the
strided `transfer_write` (no pattern to write):
```mlir
// tle.vstore(dst[r, c], v)  where dst : !tile.buf<[16, STRIDE], f8, UB>, slice [8, 32] stride STRIDE
// lowerStridedTransferWrite -> replaceWithBlockStridedStore
ave.hir.store_with_stride %dst[%r, %c], %S, %mask, %v : memref<16xSTRIDExf8>, vector<256xf8e5m2>
```
Gate (`isTransferWriteSuitForStoreWithStride`): rank ≥ 2, `shape[0] ≤ 8`, middle dims == 1,
last dim == one 32 B block, `strides[0] != product(lower dims)`, dtype ∈
{i8,i16,i32,bf16,f16,f32,f8e4,f8e5}. A general (non-block) strided write instead becomes
`ave.hir.vscatter` with a compiler-synthesized offset vector.

**(e) 1-element store → ONEPT** — **already implemented**; a scalar value stored into a
one-element tile is the shipped TLE ONEPT form (`tle.vstore(slot, s)`, optionally with
`dist="ONEPT_B32"`):
```mlir
// s is a scalar (e.g. a whole-tile reduction result), slot has one element
tile.vstore %slot, %s : !tile.buf<[1], f32, UB>, f32
// backend selects ONEPT_B32 from the one-element source (or a pge<VL1> mask)
ave.hir.masked_store <ONEPT_B32> %slot[%c0], %mask, %v
```
Note this is the one place where V5 (value shape == tile shape) is relaxed: the value is a
scalar and the tile is static one-element. A full-register tensor into a one-element tile is
not accepted by the frontend or verifier.

**(f) a strided `tle.vload`** has **no** existing counterpart: a permuted/strided
`vector.transfer_read` is a hard error (`kPermutedReadNotGatheredMsg`), and the
`TransferReadToGatheringLoadPattern` referenced in a comment no longer exists. So the TLE
lowering must synthesize a `vector.gather` with an index vector (see §4.6) — the read side is
the only asymmetric one.

Pattern (b) is the only one that needs the **2-result** `ave.hir.vload`; if AscendNPU-IR
prefers not to expose it through the vector path, emit `ave.hir.vload <DINTLV_*>` directly
from `TileSimdSelect` (the verifier and lowering already exist) and skip a flir→vector
round-trip for it. Same for (d) and scatter: emitting `ave.hir.*` directly is acceptable and
avoids touching AscendNPU-IR at all in M1.

### 4.5 Stage 9–11 — what we get for free, and the two things we must not fight

`analyze-vector-layout` solves the sub-lane state over `VFMaskedStoreOp`, `VFLoadOp`,
`VFTruncFOp`, `VFStoreWithStrideOp`, `unrealized_conversion_cast`, loops and calls, and
attaches `functionType` (`PK`, `PK4`, `PB8/16/32`, `DINTLV2/4`). `ave-normalize-ops` then
flips `NORM`→`UNPK_*` on loads and `NORM`→`PK_*` on stores, inserting `vintlv/vdintlv` as
needed.

⇒ **The TLE lowering should emit plain `NORM` and let those passes attach the dist.**
Do *not* hand-set `functionType` from the frontend. (The `simd-zsm` prototype hand-sets
`functionType=PK` on the bf16 store — verify whether that is still needed now that the
layout solver handles `VFTruncFOp → VFMaskedStoreOp`; if it is, that is a solver bug worth
fixing in AscendNPU-IR, not a TLE-side hack. ⚠ open item.)

The two things we must respect:
* **Alignment.** `convert-vector-to-hivmave` sets `unaligned_ub_access` when the index is
  not 32B-aligned and the lowering then takes `vldas+vldus`. The pass now rejects statically
  provable V4 violations: non-unit strides/strides not a multiple of the 32-byte block, and
  constant memref.subview base offsets that are not 32-byte aligned. Dynamic tile offsets
  remain the documented contract (like V4b); keep the backend check as a safety net and add a
  `-tle-simd-warn-unaligned` diagnostic.
* **Membar.** After `tle.vstore` to a buffer that is later `tle.vload`ed in the same scope,
  the pass must insert `ave.hir.membar <VST_VLD>`. Do it in `TileSimdSelect` with a simple
  may-alias check on the buffer values (they are all `tile.subview` of `tile.alloc`s in the
  same function, so this is exact, not conservative). Recommendation: **do not** expose a
  user barrier primitive for v1 — TLE users have no vocabulary for `VST_VLD`.

### 4.6 Fallback ladder (must be explicit, in this order)

1. fused dist (M2 best candidate) →
2. NORM + explicit rearrange op →
3. gather instead of NORM (when the tile is a permutation) →
4. `tile.load` into a scratch UB buffer + NORM (materialize a contiguous copy; 1 MTE +
   1 vlds) →
5. reject with a diagnostic naming the fix (change the tile shape/alignment, or write the
   loop). **Never** silently scalarize, never take the unaligned path.

Step 4 is worth having: it turns "unsupported layout" from a compile error into a slightly
slower kernel, and it is the reason we can keep V4 strict.

### 4.7 Diagnostics

Every rejection must name (a) the op, (b) the violated rule id (V1..V8), (c) the fix.
The three messages users will hit most:
```
tle.vload: tile is 4096 bits (128 x f32); a SIMD register holds 64 f32 lanes.
  Write a loop over 64-element subviews (see tle.dsa.subview).
tle.vload: base offset 96 is not 32-byte aligned (rule V4). Pad the UB buffer or
  shift the subview; the unaligned hardware path is not used by TLE.
tle.vstore: value type f32 does not match tile type bf16 (rule V5). Convert
  explicitly: tle.vstore(dst, x.to(tl.bfloat16)).
```

### 4.8 Worked example A — the design doc's `add_mul_bf16`

```python
with tle.scope.simd():
    for off in tl.static_range(0, N, TILE):        # TILE = 64
        x_tile = tle.dsa.subview(src0, (off,), (TILE,), (1,))
        y_tile = tle.dsa.subview(src1, (off,), (TILE,), (1,))
        o_tile = tle.dsa.subview(dst,  (off,), (TILE,), (1,))
        a = tle.vload(x_tile)                      # vector<64xf32>  <NORM>
        b = tle.vload(y_tile)
        c = a + b                                  # ave.hir.vadd  %all
        d = c * a                                  # ave.hir.vmul
        e = d.to(tl.bfloat16)                      # ave.hir.vtruncf (even halfwords)
        tle.vstore(o_tile, e)                      # masked_store <NORM_B16> + PK -> PK_B32
```
IR after stage 4 (the SIMD `scope.scope` gets outlined):
```mlir
%a  = vector.transfer_read %x[%c0], %zero : memref<64xf32, strided<[1],offset:?>, #hivm.address_space<ub>> -> vector<64xf32>
%b  = vector.transfer_read %y[%c0], %zero : … -> vector<64xf32>
%c  = arith.addf %a, %b : vector<64xf32>
%d  = arith.mulf %c, %a : vector<64xf32>
%e  = arith.truncf %d : vector<64xf32> to vector<64xbf16>
vector.transfer_write %e, %o[%c0] {mask} : vector<64xbf16>, memref<64xbf16,…>
```
after stage 7–10:
```mlir
%a = ave.hir.vload <NORM> %x[%c0] : … into vector<64xf32>
%b = ave.hir.vload <NORM> %y[%c0] : … into vector<64xf32>
%c = ave.hir.vadd %a, %b, %all : vector<64xf32>
%d = ave.hir.vmul %c, %a, %all : vector<64xf32>
%e = ave.hir.vtruncf %d, %all {round = rint} : vector<64xf32> -> vector<64xbf16>
ave.hir.masked_store <PK_B32> %o[%c0], %all, %e {functionType = #ave.func_dist_type<pk>} : …
```
i.e. **6 AVE instructions**, which is the hardware minimum (2 loads + 2 ops + 1 cvt +
1 store). No cost model required.

### 4.9 Worked example B — deinterleave load (the fp4 kernel's `tle.vload(..., deintlv=True)`)

Canonical TLE (no new API):
```python
x = tle.vload(x_tile)                       # tensor<128xbf16>, 1 VL
ev, ov = tl.split(x.reshape(64, 2))          # even/odd channels
```
Stage 5 fusion (pattern (b)) yields
```mlir
%ev, %ov = ave.hir.vload <DINTLV_B16> %x[%c0] : memref<128xbf16,…> into vector<64xbf16>, vector<64xbf16>
```
If the fusion does not fire (M1), the fallback is `vlds NORM` + `ave.hir.vdintlv` — still
correct, one extra instruction, **2 registers read either way**. This is why the design
doc's `deintlv=True` flag is unnecessary; delete it from the API sketch and keep it only as
`dist="DINTLV_B16"` (P6) for testing.

### 4.10 Worked example C — transposed scale store (`vsstb`)

```python
s_ub = tle.dsa.alloc((ROWS, STRIDE), tl.uint8, tle.dsa.ascend.UB)
...
with tle.scope.simd():
    sw  = (lo | (hi << 8)).to(tl.uint8)                 # tensor<8x32xu8>  (one VL of b8)
    out = tle.dsa.subview(s_ub, (row0, col0), (8, 32), (STRIDE, 1))
    tle.vstore(out, sw)                                  # -> ave.hir.store_with_stride
```
`stride = STRIDE` elements; V4 requires `STRIDE % 32 == 0`; the fused form is 1 instruction
vs 8 `masked_store`s. This is the single biggest win in the fp4 kernel.

---

## 5. Work breakdown, risks, open questions

### 5.1 Milestones

| M | Content | Exit criteria |
|---|---|---|
| **M0** (have) | `simd-zsm`: `tile.vload/vstore` → hand-whitelisted AVE rewrite, f32/64 only | `add_mul_bf16` numeric pass on 950 |
| **M1** | ODS + verifier V1–V8; `TileSimdLegalize` (residency, whitelist, flatten, mask synthesis); lower to vector ops; **no cost model**; reuse AVE pipeline; assert 6-instruction IR for `add_mul_bf16` | **done**: ODS/verifier, parameters, the rewrite + membar, `math.*`, register loop-carried values, rank-N tiles, masked store, `tt.make_range`/`tt.splat`, `tt.reduce`, `tt.join`/`tt.split`, and `add_mul_bf16` → six ops. |
| **M2** | predicate tiles (i1 + `pb*` density) → pld/pst; gather via index; vsstb/ONEPT/vscatter; DINTLV fusion; membar insertion | **partial**: gather ✅, scatter ✅, masked store ✅, ONEPT ✅ (scalar store), vsstb preconditions ✅ (rank-N strided store), membar ✅, register-readable bounds check ✅. Owed: predicate tiles, DINTLV fusion (§7.2). |
| **M3** | cost model (§3) for the non-dominant choices; spill model deferred | **blocked on hardware**: the selection mechanisms are in place (dist hint, escape hatches, structural dominance rules) but the table needs the six §3.5 measurements; parity cannot be checked without a 950DT. See §7.3. |
| **M4** | i64, `elem=` reinterpret, US/DS/SPLT/BDINTLV (probe first) | optional |

Acceptance split (R18): this host builds but cannot run kernels, so an M1 step is "done" when
the IR assertions hold — for `add_mul_bf16`, exactly the six AVE ops of §4.8 and nothing else
left in the region; for the rejections, the diagnostics of §4.7; plus "no `linalg`/`llvm.`
dialect survives inside the outlined VF". Numerics are a later gate on real hardware, so tests
must be written so the IR half runs here and the numeric half is skipped, not failed.

### 5.2 Risks

1. **Load side has no strided/gather path** (the store side does). A permuted
   `vector.transfer_read` is a hard error (`kPermutedReadNotGatheredMsg`), and
   `TransferReadToGatheringLoadPattern` no longer exists. So `tle.vload` on a strided tile
   must be lowered by us into `vector.gather` with a synthesized index vector — or we add the
   read-side counterpart of `lowerStridedTransferWrite` in AscendNPU-IR. (The `vector.scatter`
   pattern being a `return failure()` stub does **not** matter: strided `transfer_write`
   already produces `ave.hir.vscatter`.)
2. **`vector.transfer_read` alignment mis-dispatch.** If V4 does not hold (a dynamic
   subview offset), the backend silently selects the unstable `vldas/vldus` path. Guard
   with a hard diagnostic, not a warning.
3. **Layout-solver coverage.** The solver may not propagate `PK` through
   `arith.truncf → transfer_write` for every dtype. The `simd-zsm` `functionType` hack is
   evidence it might not. Verify with the §4.8 IR before committing to "we get PK for free".
4. **Cost-model numbers.** All of §3.5 is unmeasured. Mitigation: M1/M2 are dominance-only,
   so an unmeasured table cannot hurt until M3.
5. **`i1` in `tile.buf`.** If `tile.load/tile.store` (DMA) or bufferization treats `i1`
   memrefs as byte-per-element, predicate tiles become a two-format hazard. Add a verifier
   rule: `i1` UB buffers may only be touched by `tile.vload/vstore` (and `tile.alloc/subview`).
6. **Scope interaction with `lane-vectorize`.** Already handled in `simd-zsm`
   (`has_simd_scope` disables it). Keep: two vectorization models in one module is a
   debugging nightmare.
7. **Over-read past the tile (V4b).** Every `vload` reads a whole register (256 B for NORM),
   so a tile that is not at least one VL from the end of its UB buffer reads out of bounds.
   Nothing in the backend checks this today. Mitigate with the documented contract, a
   `-tle-simd-warn-bounds` diagnostic driven by the known `tile.alloc` shapes, and (M3) a
   cost-model preference for smaller-read-extent dists on short tiles.

### 5.3 Open questions for review

1. Do we accept "one VL per `tle.vload`" (P3) as the hard contract, or do we auto-unroll
   larger tiles? (Recommendation: hard contract, better diagnostics, matches
   `ave.hir.vload` exactly.)
2. Is `tle.vstore(dst, v, index=…)` (scatter) in scope for M2, or can the fp4 scale-store
   be written as `vsstb` only? (The design doc's fp4 IR uses *both*.)
3. Do we expose the `dist`/`stride` hints in the public `tle` namespace, or keep them
   `tle.dsa`-internal? (Recommendation: hidden/underscore-prefixed, documented as
   debugging + benchmarking only.)
4. Predicate tiles: `tile.buf<[L],i1,UB>` (option A) — is flir OK with `i1` in `BufType`,
   or should it be `!tile.buf<[L], i8, UB>` + a `#tile.packed_bits` layout attr? The latter
   avoids changing the type's element semantics at the cost of one more attribute.

---

## 6. Resolved decisions

Locked after review. Anything marked **M1** is a hard requirement for the first milestone;
anything marked **deferred** is explicitly out of scope until noted.

| # | Decision | Resolution |
|---|---|---|
| R1 | Register granularity of `tle.vload` | **Sub-VL allowed.** `numel × sizeof(T) ≤ 2048` bits; the tensor type declares how many lanes are meaningful and every AVE op is masked with `pge<VLL>`. Larger than one VL is still an error (with the "write a loop" hint). **M1** |
| R2 | `mask`/`other` on `tle.vload` | **Removed**: `tle.vload` has no mask parameter (the backend does not zero inactive lanes for rank-1 masked reads; it pushes the mask into consumers). `tle.vstore` accepts an optional `mask` independently of `index` (native masked store / scatter predicate); inactive store lanes are untouched. Tails are masked on the store. **M1** |
| R3 | Sub-VL bounds contract | A load reads one full VL (256 B) regardless of the tile's logical size ⇒ the source needs 256 B of readable, in-bounds UB behind the base, or a `dist` whose read extent fits. Verifier checks static cases against the `tile.alloc` shape; UB allocations are rounded to 256 B. **M1** |
| R4 | Tiles larger than one VL | **Rejected** in M1 (no auto-unroll). **M1** |
| R5 | Pass ownership | ODS + verifier in **flir**; `TileSimdLegalize` in **flagtree** (`third_party/ascend/lib/CommonIRToHIVM/SimdScope.cpp`). **Revised**: the pass has to recognise a `hivm.vf_mode` attribute and insert `ave.hir.membar`, so it cannot live in a target-neutral repo. **M1, implemented** |
| R6 | Predicate tiles | `!tile.buf<[L], i1, UB>` = bit-packed, LSB-first, `L=256/128/64 → pb8/pb16/pb32`; only `tile.vload/vstore` may touch them. **M1** (type) / M2 (codegen) |
| R7 | Semantic `dist` values | `dist` stays in the API and is now honoured: a hint builds the AVE op directly with that pattern, bypassing the classifier (§4.3). **implemented** |
| R8 | Alignment provability | Static constants **and** affine reasoning over loop IVs (modulo the 32 B requirement). `tle.assume_aligned` as a later escape hatch. **M1** |
| R9 | Scope spelling | `tle.scope.simd()` is the documented form. **All three modes emit the same op** — a plain `scope.scope` — distinguished by attributes: `cube`/`vector` by `hivm.tcore_type`, `simd` by `hivm.tcore_type=VECTOR` **plus** `hivm.vf_mode=SIMD`. `tle.scope("simd"|"cube"|"vector")` and `tle.scope(core_mode=...)` remain working aliases; contradictions are rejected. **M1, implemented** |
| R10 | Primitive names | `tle.vload` / `tle.vstore`, unchanged. One doc line distinguishes them from `tle.load`/`tle.dsa.copy` (GM↔UB) — these are UB↔register. **M1** |
| R11 | `index=` on `tle.vstore` (element scatter) | Kept in the ODS, not implemented in M1; strided subviews cover the real cases. **deferred** |
| R12 | v1 dtype set | f32 / bf16 / f16; f8e4/f8e5 and i8/i16 with the vsstb work. **M1** / M2 |
| R13 | Fallback ladder step 4 (scratch UB copy) | Error in M1, implement in M2. **deferred** |
| R14 | `scf.for` iter_args carrying vregs | **Required in M1** — every real kernel is an accumulator loop. |
| R15 | `simd-zsm`'s `SimdScope.cpp` | Deleted once the new path lands; the commit stays as the M0 reference. **M1** |
| R16 | `DINTLV` pattern owner | flir emits `ave.hir.vload <DINTLV_*>` (2 results) directly in M1; upstream pattern later. **M1** |
| R17 | Verification bar vs TLA | Bit-exact on the four `tla_ut/vector/*` kernels. **M1** |
| R18 | M1 acceptance on a build-only host | Development happens against **IR-shape assertions** — op counts and `dist` selection for `add_mul_bf16` (§4.8), the verifier rejections of §2.3, and "no `llvm.` / no `linalg` leakage" in the outlined VF. Numeric comparison against TLA is deferred until a 950DT is available; nothing in M1 depends on running. **M1** |

Consequences of R9 that the implementation must respect:

* Dispatch is keyed by the object obtained from visiting `call.func`
  (`code_generator.py:1178`), and `visit_Attribute` is a plain `getattr`, so
  `scope.cube` / `scope.vector` / `scope.simd` are three distinct marker objects on the
  `scope` class, all registered in `ASCEND_WITH_DISPATCH` against one handler. The handler
  recovers the mode from the AST (`_resolve_scope_mode`), so there is exactly one code path.
* Declaring the mode twice with different values (`tle.scope("vector", core_mode="cube")`) is a
  contradiction and is rejected, not resolved by precedence.
* `tle.scope("cube" | "vector")` used to be **silently dropped** — `_extract_scope_attributes`
  only reads keywords, so the positional form produced a scope with no core type at all. Now it
  sets `core_mode` like the keyword form. (This was a pre-existing bug, fixed while adding the
  attribute spelling.)
* `vec_mode="simd"` is **not** used: it writes a free-form string attribute with zero consumers
  in AscendNPU-IR. The real attributes are `hivm.tcore_type` and `hivm.vf_mode`.
* All three modes share one op and one code path (`_build_scope`). The SIMD region therefore
  gets the standard live-in threading, but its **result list is forced empty**: registers do
  not escape, and a name defined inside cannot be rebound or read after the region. `scope.scope`
  is matched downstream by `(tcore_type=VECTOR, vf_mode=SIMD)`, so `--outline-scope` and
  `lane-vectorize` need no new vocabulary.

Implemented in this tree: `cann/extension/scope.py` (markers), `cann/extension/dispatch.py`
(registration), `cann/extension/code_generator.py` (`_resolve_scope_mode`,
`_scope_attrs_for_mode`, `_simd_scope_attrs`, shared `_build_scope`), the `vf_mode` attribute
in `_build_mlir_attrs_from_scope_attrs`, `triton_ascend.cc::has_simd_scope`, the
`SimdScope.cpp` matcher (now `scope.scope` + `vf_mode=SIMD`, rewritten in place), plus tests in
`unittest/pytest_ut/test_scope.py` covering both spellings, the composed attributes, and the
two rejection cases.

The `tile.simd_scope` / `tile.simd_yield` ODS entries in flir are now unused (nothing emits
them, and the builder bindings are gone); delete them in the flir repo when convenient.

---

## 7. Status and handover

### 7.1 What is implemented

| Area | State |
|---|---|
| Scope spelling / IR | `tle.scope.cube|vector|simd()`, one `scope.scope` op, distinguished by attributes; call-form arity/types validated and malformed spellings rejected |
| `tile.vload`/`tile.vstore` | ODS + verifier (type-level rules), `dist` hint, gather/scatter index (rank-1 tiles only, mutually exclusive with `dist`), scalar (ONEPT) store, masked store, bit-packed predicate tiles (`i1`, 64/128/256 lanes → `pb32/pb16/pb8`, NORM/US/DS loads, unmasked stores, 32-byte alignment/read extent), register-readable bounds check for sub-register loads with per-`dist` read extent, non-contiguous load rejection |
| Lowering | `tile.vload` → `vector.transfer_read` / `vector.gather` / `ave.hir.vload` (hint or predicate tile), `tile.vstore` → `vector.transfer_write` / masked store / `ave.hir.vscatter` / `ave.hir.masked_store` (hint or predicate tile), `arith`/`math` cloned onto vectors, `tt.reduce` → `vector.reduction`, `tt.join`/`tt.split` → `vector.interleave`/`deinterleave`, `tt.make_range`/`tt.splat`, constants, `scf.for` with register/scalar iter_args (body ops cloned and loop attributes preserved), `VST_VLD` barrier insertion over both vector and direct AVE memory ops across loops and regions |
| Tests | 108 IR-level tests (`test_scope.py`, `test_simd_scope_lowering.py`), all green on a build-only host |

### 7.2 What M2 still owes

* **Strided loads.** The read side has no equivalent of the store-side strided lowering; a
  `tle.vload` of a non-contiguous tile is currently rejected with a diagnostic instead of
  emitting an unsupported `transfer_read`. Synthesizing a `vector.gather` (or adding the
  read-side counterpart upstream) remains owed.
* **Predicate-tile GM transfer.** Predicate tiles now lower end-to-end through
  `ave.hir.vload`/`ave.hir.masked_store` with `pb8/pb16/pb32`, and `i1` UB buffers are
  restricted to `tile.vload`/`tile.vstore`/`tile.alloc`/`tile.subview` so packed storage
  cannot be confused with byte-per-element DMA/copy/to_tensor paths. Loading or storing a
  packed mask from GM (or reinterpreting it as `i8`/`u16`) still needs an explicit
  byte-level layout path.
* **Fused `DINTLV` load.** `split(reshape(vload))` already lowers correctly as
  `transfer_read` + `vector.deinterleave` (two instructions). Fusing it into the two-result
  `ave.hir.vload <DINTLV_*>` saves one instruction and needs provenance tracking in the pass
  (map register value → originating `tile.vload`, check single use, erase the first form). It is
  an optimisation, not a correctness gap — P5's canonical form is the unfused one.

### 7.3 M3: what the cost model actually is here

The milestone as written asks for selection plus benchmark parity with TLA. The parity half
cannot be done without a 950DT (R18). What the work established about the selection half:

* **Distribution selection is not TLE's decision.** The `dist` that a load or store ends up
  with is chosen by `analyze-vector-layout` + `ave-normalize-ops` from the SSA chain's layout
  constraints. It is a constraint solver over the whole region, not a per-op cost comparison —
  a better model than anything local we could write, and the reason §2.4 can claim 13 of 16
  cases for free. TLE's job is to keep the tensor semantics that let it work (P1, P5).
* **What TLE still chooses** is small and mostly dominance, not cost: which form to emit at a
  boundary (`transfer_read` vs `gather` vs `ave.hir.vload` when hinted), and whether a construct
  is legal at all. Every one of those is decided structurally today (§3.2's M1 rules).
* **So the honest M3 deliverable in this environment** is: the mechanisms are in place (dist
  hint, escape hatches, diagnostics), the *table* is not populated, and populating it needs the
  six measurements of §3.5. Until then `-tle-simd-select=first-legal` and the structural rules
  are the reference behaviour, and a wrong table could only have made code slower — which is
  exactly the invariant §3.3 asked for.

### 7.4 The one risk that must not ship silently

**A sub-register tile load reads a whole 256-byte register (unless its `dist` reads less).**
`HIVMLoadOpLowering` coerces the result vector to `VL_BITS / elemBits` lanes, so a 32-lane
`f32` tile still issues `vldsx1.v64f32` for NORM. The tile base therefore needs the selected
distribution's read extent behind it: 2048 bits for NORM, 128 B for `UNPK_B16`, one element
for `BRC_*`, one 32 B block for `E2B/BLK` (rule V4b, §1.3 rule 5). The pass enforces this
**statically when it is provable**: a contiguous tile in a contiguous zero-based root
allocation whose static offset leaves fewer readable bits than required is rejected with a
diagnostic that asks for a padded UB buffer. A dynamic subview offset, a dynamic root shape,
or a non-contiguous root remains the documented contract; non-contiguous tile loads are
rejected separately (see §7.2).

---

## Appendix A — TLA → AVE → TLE quick reference

| TLA call | `ave.hir.*` | attr that carries the intent | final instruction | TLE expression |
|---|---|---|---|---|
| `vlds(b, o)` | `vload <NORM>` | – | `hivm.vldsx1.v{L}{T}` | `tle.vload(t[o:o+L])` |
| `vlds(b, o, BRC_B32)` | `vload <BRC_B32>` | – | `hivm.vldsx1…` | `tle.vload(t[o:o+1])` + `broadcast` |
| `vlds(b, o, UNPK_B16)` | `vload <UNPK_B16>` | `functionType=pk` (auto) | `hivm.vldsx1…` | `tle.vload(bf16t)` + `.to(f32)` |
| `vlds(b, o, DINTLV_B16)` | `vload <DINTLV_B16>` (2 results) | – | `hivm.vldsx2…` | `tl.split(vload(...).reshape(L,2))` |
| `vld2(b, o)` | `vload NORM ×2` + `vdintlv` | – | 2×`vldsx1`+`vdintlv` | same as DINTLV row (or unchanged) |
| `vsts(b, o, v)` | `masked_store <NORM_B{dtype}>` | – | `hivm.vsts…` | `tle.vstore(t[o:o+L], v)` |
| `vsts(..., ONEPT_B32)` | `masked_store <ONEPT_B32>` | – | `hivm.vsts…` | `tle.vstore(t[i:i+1], s)` (scalar, 1-element tile) |
| `vsts(..., PK_B32)` | `masked_store <PK_B32>` | `functionType=pk` (auto) | `hivm.vsts…` | `tle.vstore(bf16t, x.to(bf16))` |
| `pld(b, o, w)` | `vload <NORM>` on i1 | `functionType=pb{8,16,32}` | `hivm.plds.b8` | `tle.vload(mask_tile[o:o+32B])` |
| `pst(b, o, p)` | `masked_store <NORM_B8>` on i1 | `functionType=pb*` | `hivm.psts.b8` | `tle.vstore(mask_tile[o:o+32B], p)` |
| `vgather(b,o,i,m)` | `vgather` | – | `hivm.vgather.v{L}{T}` | `tle.vload(t[o:], index=i)` (masked gather not exposed) |
| `vld(b,o,i,m)` | `vgather` (alias) | – | same | same |
| `vsstb(v,b[r,c],S,m)` | `store_with_stride` | – | `hivm.vsstb.v{L}{T}` | `tle.vstore(t2d[r,c] [8,B] stride S, v)` |
| `vscatter(v,b,o,i,m)` | `vscatter` | – | `hivm.vscatter…` | `tle.vstore(strided t, v)` |
| `membar("VST_VLD")` | `membar` | – | barrier | **inserted by compiler** |

## Appendix B — file / symbol index

| Symbol | Path |
|---|---|
| `classifyTransferReadDist` | `AscendNPU-IR/bishengir/lib/Conversion/VectorToHIVMAVE/VectorToHIVMAVE.cpp:563` |
| `TransferReadOpPattern` | same file, `:654` |
| `VecGatherOpPattern` | same file, `:1196` |
| `VecScatterOpPattern` (stub → failure, unused by us) | same file, `:1406` |
| `TransferWriteOpPattern` (NORM/ONEPT/PK by dtype & mask) | same file, `:953` |
| `lowerStridedTransferWrite` → vsstb / vscatter | same file, `:829` |
| `replaceWithBlockStridedStore` | same file, `:815` |
| `isTransferWriteSuitForStoreWithStride` (vsstb gate) | `.../lib/Dialect/Utils/Util.cpp:2046` |
| `isPlainLoadableTransferRead` + permuted-read rejection | `VectorToHIVMAVE.cpp:515`, used `:1849` |
| `HIVM2VLLoadOpLowering` (DINTLV 2-result) | `.../Conversion/HIVMAVEToAVEIntrin/HIVMAVEToAVEIntrin.cpp:1357` |
| `HIVMLoadOpLowering` (i1 → `plds`, unaligned path) | same file, `:1391`, `:1536` |
| `HIVMStoreOpLowering` (psts) | same file, `:1581`, `:1772` |
| `HIVMGatherOpLowering` | same file, `:1897` |
| `HIVMStoreWithStrideOpLowering` | same file, `:1795` |
| `AVELoadPattern` / `AVEStorePattern` (NORM→UNPK/PK) | `.../Dialect/HIVMAVE/Transforms/AVENormalizeOps.cpp:247`, `:322` |
| layout solver (`functionType` attachment) | `.../Dialect/HIVMAVE/Analyze/AnalyzeVectorLayout.cpp:299`, `:532` |
| AVE pipeline order | `.../Dialect/HIVMAVE/Pipelines/HIVMAVEPipelines.cpp:47` |
| 950 driver runs the AVE pipeline | `.../lib/Tools/bishengir-compile/regbase/PassPipeline.cpp:368` |
| `simd-zsm` prototype lowering | `flagtree/third_party/ascend/lib/CommonIRToHIVM/SimdScope.cpp` |
| TLE frontend hooks | `flagtree/python/triton/experimental/tle/language/{__init__,primitives}.py`, `dsa/ascend/compat.py`, `third_party/ascend/tle_dsa/tle_ir.cc` |
| code-gen hook (`scope('simd')`) | `flagtree/third_party/ascend/language/cann/extension/code_generator.py:153` |

## Appendix C — corrections to the current design doc / prototype

1. `TLE_TLA原语兼容.md` line 7 says `IR conversion: tle.vload->pst` — a typo; there is no
   such path (a `vload` never becomes a predicate store).
2. The doc's `tle.vload(..., deintlv=True)` returning a tuple: unnecessary. `vload +
   tl.split` is the canonical form and fuses to `DINTLV` (§4.9). A tuple return would
   make `vload` the only multi-result op in TLE and complicate stage 4.
3. The doc's `dst_space=dsa.VREG` on `vload`: redundant with P4's residency rule; keep
   `dst_space` for `tile.load` (GM→UB) only.
4. `vld` and `vgather` are the *same* op today (§1.3); the "16-bit 散读" distinction in the
   compatibility table should be dropped or marked "same on 950".
5. `vsts`'s frontend default `dist="NORM_B32"` is dtype-wrong for non-f32 values; TLE must
   derive the store dist from the value dtype and must not copy that default.
6. `SimdScope.cpp` hand-sets `functionType=PK` and the store predicate; both should come
   from `analyze-vector-layout`. Verify, and if it fails, fix the solver rather than
   hard-coding in the TLE path.
7. `SimdScope.cpp` forbids loop-carried values. The SIMD scope must support
   `scf.for` iter_args carrying **vreg** tensors (accumulators: rmsnorm's `ss`, softmax's
   running max/sum). Restricting it to `tl.static_range` would exclude every real kernel.
8. The prototype has no `VST_VLD` membar and no live-in handling; both are required before
   any real kernel (see §4.5, P4).
9. **Rev-2 corrections after reading the store-side patterns in `VectorToHIVMAVE.cpp`:**
   `vsstb`, `vscatter`, `ONEPT` and the `plds/psts` instruction pair are *already*
   implemented. Only `DINTLV` needs a new backend pattern. The read side, by contrast, rejects
   permuted/strided `transfer_read` outright, so strided loads must be turned into
   `vector.gather` by the TLE lowering.
10. `NORM_B32`'s `B32` is the **element bit width**, not bytes, and for `NORM_*` it only
    selects the mask/lane granularity — it does not transform data. Copying the frontend's
    `dist="NORM_B32"` default into TLE would be a silent partial-store bug for bf16/f16.
11. `i64`: TLA's 4096-bit i64 vreg (64 lanes) is not lowerable — `AveVector` is ≤ 2048 bits and
    the lowering forces 32 lanes. Do not promise i64 support in TLE v1.
12. `tle.vstore(slot, s, dist="ONEPT_*")` uses the shipped scalar-into-one-element-tile
    form. The one-element source already selects `ONEPT_B*`; the `dist` hint is optional.
    A full-register tensor into a one-element tile is not part of the API.

---

## Appendix D — build notes (verified on a build-only x86_64 host)

No 950DT is required to *build*; it is required to *run*. The recipe that works:

* `nix develop --impure <flagtree-build-f6>` — the `flake.nix` from the `flake` branch, with the
  LLVM input pinned to `f6ded0be` (the tarball already in the store). `--impure` is required
  because that variant references the store path directly.
* `MAX_JOBS=4 python -m pip install -e . --no-build-isolation -v`
* **Set the NVIDIA toolchain paths to skip the unconditional download.** `setup.py` fetches
  `cuda_nvcc`/`cudart`/`cupti`/`cuobjdump`/`nvdisasm` on *every* build, even for the ascend
  backend, and that download is the slowest and flakiest part of a rebuild. Each is skipped
  when its `TRITON_*_PATH` variable is already set, so pointing them anywhere existing makes
  the build network-free:

  ```
  C=$HOME/.triton/nvidia
  TRITON_PTXAS_PATH=$C TRITON_PTXAS_BLACKWELL_PATH=$C TRITON_CUOBJDUMP_PATH=$C \
  TRITON_NVDISASM_PATH=$C TRITON_CUDACRT_PATH=$C TRITON_CUDART_PATH=$C \
  TRITON_CUPTI_INCLUDE_PATH=$C TRITON_CUPTI_LIB_PATH=$C
  ```

* `TRITON_OFFLINE_BUILD=ON` is **not** the way to do this: it also sends
  `download_flagtree_third_party` down an offline-copy path that requires
  `FLAGTREE_OFFLINE_BUILD_DIR` and fails without it.
* `AscendNPU-IR` must exist at `third_party/ascend/AscendNPU-IR`; the branch pins
  `f76cedc6`. It is *not* vendored in the tree, and `setup.py` will otherwise fetch it.
* flagtree sets `BISHENGIR_BUILD_STANDALONE_IR_ONLY=ON` (`cmake/FlagTreeOptions.cmake:118`),
  so AscendNPU-IR builds only its IR dialects — the list in its `CMakeLists.txt` omits `BMU`,
  `AscendDPX` and `HIVMRegbaseIntrins`.

**Upstream bug at the pinned commit:** `bishengir/InitAllDialects.h` guards `AscendDPX` and
`HIVMRegbaseIntrins` behind `#if !BISHENGIR_BUILD_STANDALONE_IR_ONLY` but leaves **BMU**
unguarded, so `triton-opt` / `triton-mlir-opt` (the only consumers of that header) fail with
`BMUDialect.h.inc file not found`. Two-line fix, worth sending upstream:

```cpp
// move into the !STANDALONE block:
#include "bishengir/Dialect/BMU/IR/BMU.h"
// and into the guarded registry.insert<...>:
mlir::bmu::BMUDialect,
```

(The `tle-simd-base` attempt — adding `BMU` to `STANDALONE_IR_BUILD_DIALECT` — was reverted in
`d3ad18708`; guarding the header is the correct direction, since the opt tools link only the
standalone dialect libraries.)

---
