# TLE 架构设计

## 1. 引言

Triton 是一种 Python DSL 形式的算子编程语言。它基于 Block 的编程理念，屏蔽了存储层级、Layout、流水线、同步等硬件细节，并通过编译器优化实现较高性能的算子。Triton 的这些优点吸引了大量开发者，形成了庞大的社区和生态。

但近年来 Triton 的进一步发展遇到一些困难：

- 在 DSA 和新 GPU 架构上的适配进展较慢。
- 相比 TileLang 等新兴语言，Triton 在细粒度控制存储层级和并行粒度方面缺少抽象，导致部分场景性能落后。

针对这些问题，我们提出 TLE（Triton Language Extentions），从三个层级扩展 Triton，满足不同层次用户对算子编程语言的需求。

## 2. 观察和解决方案

我们对业界主流 DSL（Triton、TileLang、cuTile）进行了分析，并总结了理想的语言设计。

### 2.1 Pythonic

三种语言都基于 Python 语法，说明开发者更倾向于使用类 Python 的语法编写算子，即使只用到 Python 的一个子集。

### 2.2 Tile 编程

三种语言都支持 Block 级编程，本质上当前的 Block 编程就是在 Global Memory 上做 Tiling。cuTile 更进一步支持多层次 Tiling，这为统一多种内存层级架构的编程语言提供了可能。

而 Triton 缺少 Tile 和 Slice 的概念，程序员只能在 Global Memory 做 Tiling，制约了语言进一步发展。

TileLang 与 Triton 类似，也未显式提供 Tiling 原语；此外，TileLang 除了 copy 和 gemm 外，缺少高层 Tensor Ops，在 GPU 上编程有不便；再加上没有自动 Vectorize，导致要充分利用 SIMD 需要额外扩展大量 SIMD Ops。

### 2.3 存储层级抽象

为解决“存储墙”问题，现代硬件通常具备多级存储。

- Triton/cuTile 只暴露两层：Global Memory 和 Local Tensor。
- TileLang 直接暴露硬件原生存储层级，缺少抽象。

问题：

- 暴露层级过少，意味着编译器需要承担 Tiling 与 Buffer Promotion。
- 直接暴露原生层级，会显著降低可移植性。

倾向方案：

- 程序员只做 Tiling，不显式指定存储层级。
- 编译器负责 Buffer Promotion。
- 允许程序员提供 hints，tile size 作为超参数。

这样既保持兼容性，也为进一步性能优化留出空间。

### 2.4 并行性抽象

- Triton/cuTile 只暴露 Block 级并行，Block 内并行由编译器控制。
- TileLang 允许程序员显式控制 Block 内并行（Parallel、Vectorize），表达能力更强，但可复用性下降。

### 2.5 分布式抽象

现有语言都未覆盖跨 Block、跨 Node 通信，限制了通算融合能力（已有外部探索如 Triton Distributed、TileScale）。

### 2.6 理想的语言设计

- Level 1：类 Numpy/PyTorch 算法级编程。用户无需关心实现细节，由编译器负责硬件映射和通信。
- Level 2：类 cuTile 的 Tile 级编程 + 分布式描述。用户显式做 Tiling 和 Sharding，存储层级、并行与通信由编译器负责，并可提供硬件/场景 hints。
- Level 3：硬件特定扩展（存储层级、Thread Binding、Vectorize 等）。该层限制在特定 region，定义好与 Level 2 的交互，编译器仅做基础优化。

细节建议：

- 引入 Tile 语义，避免程序员手写地址计算。
- 不限制 Tensor Shape 必须为 2 的幂。

开放问题：还有哪些好的设计？

## 3. 架构设计

### 3.1 架构概览

TLE 位于 AI 生态中间层：

- 上层通过图编译器与算子库承接 AI 框架。
- 下层对接各类硬件 Runtime。

> 暂时无法在飞书文档外展示此内容

TLE 分为三层：

- **TLE-Lite**：对 Triton 的轻量扩展。特性兼容多后端，对原 Triton kernels 只需少量修改即可获得较大性能收益。面向算法工程师和快速优化场景。
- **TLE-Struct**：按硬件架构聚类抽象（如 GPGPU、DSA）提供扩展，满足更深入优化需求。需要一定硬件理解。
- **TLE-Raw**：提供最直接硬件控制，可使用厂商原生编程语言追求极致性能。面向性能优化专家。

Lowering 路径：

- TLE-Lite / TLE-Struct：通过 FLIR 最终 Lowering 到 LLVM IR。
- TLE-Raw：通过对应语言编译管线（如厂商私有编译器）Lowering 到 LLVM IR。
- 最终统一 Link 成完整 kernel，供 Runtime 加载执行。

#### 3.1.1 可选的 GPU CommonIR Lowering

默认的 NVIDIA 构建保留原生 TLE GPU Lowering 路径。显式开启 CommonIR 后，
前端先将结构化 buffer 操作保留为 CommonIR TileIR，再转换为原生 TTGIR：

```text
tle.gpu.* -> tile.* / !tile.buf -> CommonIRToTTGIR -> 原生 TTGIR
```

该路径显式表达前端 buffer 语义，不改变 NVIDIA 后端最终接收的 IR 约定。
`CommonIRToTTGIR` pass 必须在进入后续 TTGIR 管线前，消除全部 `tile.*`、
`!tile.buf` 以及临时的 buffer-to-memdesc 桥接。

默认情况下，`enflame` / `hcu` / `iluvatar` / `metax` / `mthreads` 构建会自动下载
[FLIR](https://github.com/flagos-ai/flir) 到 `third_party/flir`，并编译 CommonIR 支持。
`ascend` 和 `tsingmicro` 构建也依赖 FLIR。NVIDIA 与 AMD 构建默认不编译 CommonIR；如需在 NVIDIA 上启用，
请在安装时设置 `FLAGTREE_COMMON_IR=1`：

```bash
FLAGTREE_COMMON_IR=1 python -m pip install -e . --no-build-isolation
python test/CommonIR/native_matmul_gpu.py
```

- **构建期**：`FLAGTREE_COMMON_IR=0` 可跳过 CommonIR 的编译（NVIDIA / AMD 默认即为关闭）。
- **运行期**：构建中已包含 CommonIR 支持时，**默认走 CommonIR 路径**；如需退回原生
  TTGIR 路径，请在启动进程前设置 `FLAGTREE_COMMON_IR=0`。若构建未包含 CommonIR，
  运行期始终走原生路径，该变量不起作用。

> 注：NVIDIA 的 CommonIR 适配仍在进行中，当前暂未默认开启，后续 PR 会恢复。

支持的 GPU buffer 形式如下：

| TLE / 前端形式 | CommonIR 形式 | 原生 TTGIR 结果 |
| --- | --- | --- |
| `tle.gpu.alloc`（SMEM，无 alias） | `tile.alloc` / `!tile.buf<..., #shared>` | `ttg.local_alloc` / `!ttg.memdesc` |
| `tle.gpu.copy`（整个 buffer 的指针拷贝） | `tile.copy` | 同步或异步 TTGIR 拷贝操作 |
| `buf.load()` | `tile.to_tensor` | `ttg.local_load` |
| `buf.store(value)` | `tile.store_tensor` | `ttg.local_store` |
| buffered-tensor 的 slot / view | `tile.subview` | memdesc subview |
| 本地 buffer 上的 `tle.gpu.local_ptr` | 临时的 `!tile.buf` 到 `!ttg.memdesc` 桥接 | 已有 TLE local-pointer 操作 |
| `tle.gpu.wgmma` 的共享内存操作数，包括转置 | buffer-to-memdesc 桥接 | 已有 descriptor view 和 WGMMA Lowering |

`buf` 是 `tle.gpu.buffered_tensor`，其 `load()` / `store(value)` 方法在原生与 CommonIR
构建中使用相同写法。原生构建通过 `tle.gpu.local_ptr` 和 `tl.load` / `tl.store` 实现；
CommonIR 构建保留整个 buffer 的 TileIR 操作，直到 conversion 阶段。
原实验接口 `tle.gpu.to_tensor(buf)` / `tle.gpu.store_tensor(value, buf)` 改用这两个方法，
不保留旧名称别名。

TMA descriptor 拷贝经过 buffer-to-memdesc 桥接后，保留已有 TMA 操作。
GM 到 shared 的 TMA 拷贝还会保留用户提供的完成屏障和预期字节数，
屏障参数校验沿用原生路径。

CommonIR 构建目前会对下列形式给出明确的前端错误，而不是静默绕过 CommonIR：

- 带 alias 的 `tle.gpu.alloc` buffer；
- 带 mask 的 `tle.gpu.copy`，或在 GM 到 shared 的 TMA 拷贝之外使用完成屏障；
- CUDA SM90 及以上线程块集群以外的远端缓冲区 `tle.gpu.local_ptr`；
- 普通指针拷贝携带 offsets（应改为对指针操作数本身添加偏移）。

构建完成后，可运行以下针对性检查：

```bash
python -m pytest -q test/CommonIR/test_gpu_semantics.py
python -m pytest -q test/CommonIR/test_gpu_wgmma_bridge.py python/test/tle/integration/test_tle_tma_copy.py
python -m pytest -q python/test/tle/unit/test_tle_whitelist.py
python -m pytest -q python/test/tle/unit/test_tle_gpu_buffer_access.py
lit -sv --filter='gpu-tileir' build/cmake.*/test
```

lit 用例同时检查中间 TileIR 约定，以及最终 TTGIR 中不存在 CommonIR 操作或未消除的桥接 cast。

### 3.2 TLE-Lite

- 设计哲学：一次编写，到处运行。
- 核心理念：通过高层语义 hint（而非强制约束）引导编译器做启发式优化，强调向后兼容，在不破坏 Triton 编程范式前提下，以最小侵入实现跨平台性能提升。

#### 3.2.1 内存管理

##### 3.2.1.1 `tle.load`

`tl.load` 扩展，支持异步 hint：

```python
x = tle.load(..., is_async=True)
```

#### 3.2.2 Tensor 切片

##### 3.2.2.1 `tle.extract_tile`

使用子 tile 的 shape 将输入 tensor 切分为子 tile 网格，并提取指定坐标子 tile。

- GPU：支持 register 与 shared_memory 提取。

```python
# x is [4, 4]
# z is [2, 2]
# 将 x 切分为 shape=[2, 2] 的子 tile 网格，取 [0, 0] 子 tile
z = x.extract_tile(index=[0, 0], shape=[2, 2])
```

##### 3.2.2.2 `tle.insert_tile`

使用子 tile 的 shape 将输入 tensor 切分为子 tile 网格，并更新指定坐标子 tile。

- GPU：支持 register 与 shared_memory 更新。

```python
# x is [4, 4], y is [2, 2], z is [4, 4]
# 将 x 切分为 shape=[2, 2] 子 tile，使用 y 更新 [0, 0] 子 tile，返回完整 [4, 4]
z = x.insert_tile(y, index=[0, 0])
```

#### 3.2.3 流水线

##### 3.2.3.1 `tle.pipe`

`tle.pipe` 是 TLE 的显式数据流边：writer 把一组 shared-memory buffer 的某个 stage 填满并 `commit`，reader 通过 `wait` 等待该 stage ready，读完后 `release`。它把“数据在哪个 buffer stage 中”和“producer/consumer 之间何时可见”合并成一个 typed pipe 描述，适合表达 CTA 内的加载-计算重叠、single-producer/single-consumer（SPSC）或 single-producer/multi-consumer（SPMC）流水。

自动软件流水仍可由 `tl.range(..., num_stages=...)` 触发：

```python
for yoff in tl.range(0, ynumel, YBLOCK, num_stages=2):
    Q = tl.load(...)
    K = tl.load(...)
    KT = tl.trans(K)
    V = tl.dot(Q, KT)
```

显式 pipe 适用于 producer/consumer 拆分更清晰的场景：

```python
stage_buf = tle.gpu.alloc([2, BLOCK], dtype=tl.float32, scope=tle.gpu.smem)
pipe = tle.pipe(capacity=2, scope="cta", name="x_pipe", x=stage_buf)
writer = pipe.writer()
reader = pipe.reader()
offs = tl.arange(0, BLOCK)

# producer partition
for k in tl.range(0, n_tiles):
    slot = writer.acquire(k)
    tl.store(tle.gpu.local_ptr(slot.x), tl.load(x_ptr + k * BLOCK + offs))
    writer.commit(k)

# consumer partition
for k in tl.range(0, n_tiles):
    wait = reader.wait(k)
    x = tl.load(tle.gpu.local_ptr(wait.slot.x))
    acc += x
    reader.release(k)
```

mixed pipe 仍然使用同一个 `tle.pipe` 抽象，只是一个 payload 里有多个 field，
这些 field 的字节可以由不同机制产生。例如，一个 field 由 TMA copy 写入，
另一个 field 由 `cp.async` 写入，还有一个 field 由 CUDA core 通过
`tle.gpu.local_ptr` + `tl.store` 写入。用户仍然按 chunk 生命周期创建一条
逻辑 pipe，并在所有 field 生产完成后执行一次 `commit`。每个 field 的
transport 由编译器根据 producer 侧 IR 推导，不是用户需要填写的 pipe 属性。

mixed pipe 的动机是让同步粒度对齐逻辑数据流，而不是对齐底层搬运方式。没有
mixed pipe 时，一个逻辑 chunk 往往要拆成 `q_pipe`、`v_pipe`、`scale_pipe`
等按 transport 区分的多条 pipe，这会复制 ready/free barrier，也会让
warp-specialized 代码偏离算法本身的数据流。mixed pipe 让这些 field 共享同一个
slot、phase、reader set 和 ready/free 协议，同时保留 field 级 provenance 和
编译期 hazard 检查。

#### 3.2.4 分布式

Triton 分布式 API 包含四个核心部分：设备网格定义、分片规格描述、重分片（集合通信）、远程访问（点对点通信）。

##### 3.2.4.1 设备网格

`tle.device_mesh` 定义物理设备拓扑，是所有分布式操作的上下文基础。

```python
class device_mesh:
    def __init__(self, topology: dict):
        """
        初始化 DeviceMesh。

        Args:
            topology (dict): 描述硬件层级的字典。
                             键为层级名称，值为整数(1D)或元组列表(多维)。
        """
        self._physical_ids = ... # 内部存储：扁平化的物理 ID 列表 (0..N-1)
        self._shape = ...        # 当前视图形状，例如 (2, 2, 4, 2, 2, 4)
        self._dim_names = ...    # 当前维度名称

    @property
    def shape(self):
        """返回当前 Mesh 的逻辑形状。"""
        return self._shape

    @property
    def ndim(self):
        """返回维度数量。"""
        return len(self._shape)

    def flatten(self):
        """将 Mesh 展平为 1D，常用于 Ring 通信。"""
        return self.reshape(prod(self._shape))

    def __getitem__(self, key):
        """
        支持切片，返回 Sub-Mesh。
        支持标准 slice 和整数索引。
        """
        return sub_mesh

    def __repr__(self):
        return f"DeviceMesh(shape={self._shape}, names={self._dim_names})"


# 定义复杂硬件层级
topology = {
    # 跨节点层级 (2x2 = 4 nodes)
    "node": [("node_x", 2), ("node_y", 2)],
    # 节点内 GPU (4 devices)
    "device": 4,
    # GPU 内 Cluster (2x2)
    "block_cluster": [("cluster_x", 2), ("cluster_y", 2)],
    # Cluster 内 Block (4 blocks)
    "block": 4,
}

# mesh.shape -> (2, 2, 4, 2, 2, 4)
# 总大小 = 256
mesh = tle.device_mesh(topology=topology)
```

##### 3.2.4.2 分片规格

`tle.sharding` 用于声明 Tensor 在 Device Mesh 上的分布状态：

- `splits`：每个 Tensor 维度如何在 Mesh 上切分。
- `partials`：Tensor 是否为 Partial Sum。
- 未指明 Mesh 轴默认 Broadcast。

符号：

- `tle.S(axis)`：Split。
- `tle.B`：Broadcast/Replicate。
- `tle.P(axis)`：Partial，需要在指定 axis 上 Reduce。

```python
def sharding(tensor, splits, partials):
    """
    Annotation：仅标记状态，不直接产生命令，指导编译器后续优化/检查。
    """
    return tensor

# 在 cluster 上 split axis0、device 上 split axis1，在 block 维度 partial
x_shard = tle.sharding(
    mesh,
    split=[["cluster_x", "cluster_y"], "device"],
    partial=["block"],
)

# 定义 sharded_tensor
x = tle.make_sharded_tensor(x_ptr, sharding=x_shard, shape=[4, 4])
```

##### 3.2.4.3 `同步`
复杂分布式算子中（如 Ring-AllReduce、行列独立流水线）通常只需对子网格同步，而不是整个 Cluster。全局同步会引入额外等待。

`tle.distributed_barrier` 是集合式同步原语，返回 `None`。默认 `barrier_kind="sync"` 会让所选同步组中的所有参与者先在此处会合，再继续执行后续操作。

同一个 barrier 实例中的所有参与者必须以相同顺序调用匹配的 barrier。若分支或循环次数不同，导致部分参与者跳过某次调用，其余参与者会一直等待，kernel 可能死锁。若只需要 producer 向 consumer 的单向通知，而不需要所有参与者会合，请使用 `tle.signal` 和 `tle.signal_wait`。

```python
def distributed_barrier(
    mesh=None,                    # 可选 device_mesh；省略时为完整 cluster barrier；
                                  # 显式传 space 时必填；cluster 切片 mesh 会优先选择 sub-mesh
    device_dptr=None,             # 通常可选；显式传 space 时必填；
                                  # create_dist_tensor 返回的 DistributedRtContext
    space=None,                   # 可选 FlagCX 通信组；None 表示 mesh/本地 barrier 路径；
                                  # "device" | "inter" | "world"（别名见下文）
    group_kind="block",           # 可选，仅跨设备/跨节点通信组路径生效；"thread" | "warp" | "block"
    barrier_kind="sync",          # 可选，仅跨设备/跨节点通信组路径生效；"arrive" | "wait" | "sync"
    order="acqrel",               # 可选，仅跨设备/跨节点通信组路径生效；
                                  # "relaxed" | "acquire" | "release" | "acqrel"
    index=0,                      # 可选，仅跨设备/跨节点通信组路径生效；非负 barrier 通道编号
    context_id=0,                 # 可选，仅跨设备/跨节点通信组路径生效；编译期 int32 context 索引
    memory_scope="system",        # 可选，仅跨设备/跨节点通信组路径生效；
                                  # "system" | "device" | "block" | "thread"
):
    ...
```

所有公开参数都有缺省值，因此不存在无条件必填参数；必填关系由所选路径决定：

- `tle.distributed_barrier()` 是合法调用，生成缺省的完整 cluster barrier。
- `tle.distributed_barrier(mesh)` 用 `mesh` 选择或推导 cluster、cluster sub-mesh 或 cooperative-grid barrier，不需要 `device_dptr`。
- 显式使用 FlagCX 通信组 barrier 时，`space`、`mesh` 和 `device_dptr` 三者都必须提供；其他参数可省略并采用上面列出的缺省值。

`mesh` 和 `space` 按以下优先级选择同步模式：

- 由 cluster mesh 静态切片得到的子 mesh 会选择 cluster sub-mesh barrier。例如 `full_mesh[0, :]` 只同步选中的 cluster 成员。当前实现支持由 launch mesh 切出的非标量 mesh；该 sub-mesh 的每个成员都必须调用 barrier，子 mesh 外的 CTA 不应调用同一个 sub-mesh barrier。
- 设置 `space` 会选择 FlagCX 通信组 barrier，并且必须同时提供 `mesh` 和 `device_dptr`。`"device"`（也可写作 `"intra"`、`"intra_node"`）选择节点内通信组，要求 mesh 有 `device` 拓扑轴。`"inter"`（也可写作 `"inter_node"`）选择跨节点通信组，`"world"` 选择 world 通信组；后二者要求 mesh 有 `node` 拓扑轴。
- 只包含 `block` 轴的 mesh 会选择 cooperative-grid barrier。它同步完整的 grid，而不是任意子集；该模式会启用 cooperative-grid launch。
- 其他情况会选择完整 cluster barrier，包括传入完整 cluster mesh 或省略 `mesh`。传入 mesh 时，启动所需的 cluster 维度会由 mesh 推导。

由 cluster mesh 切出的子 mesh 优先于 `space`；除此以外，显式 `space` 优先于 cooperative-grid 和完整 cluster 模式。

示例：在同一 barrier 调用中同时传入 cluster sub-mesh 和分布式上下文：

```python
# Host 侧。
full_mesh = tle.device_mesh({
    "block_cluster": [("cluster_x", 2), ("cluster_y", 2)],
})
row_mesh = full_mesh[0, :]
device_dptr = tle.create_dist_tensor(buffer)

# 在 JIT kernel 中。`device_dptr` 也可用于该 kernel 的其他 FlagCX 操作。
tle.distributed_barrier(row_mesh, device_dptr=device_dptr, space = "device")
```

由于 `row_mesh` 是由 cluster mesh 切出的子 mesh，该调用会命中 submesh 分派规则，生成 cluster sub-mesh barrier。`device_dptr` 虽可传入，但不会被这条 barrier 路径使用；即使额外传入 `space=...`，该调用也不会变成 FlagCX 通信组 barrier。

跨设备/跨节点通信组路径（由 FlagCX 实现）的参数含义如下：

- `mesh`：必填，用于校验所选通信组的拓扑。`"device"` 通信组要求 launch mesh 有 `device` 轴；`"inter"` 和 `"world"` 通信组要求有 `node` 轴。
- `device_dptr`：`tle.create_dist_tensor(...)` 返回的分布式运行时上下文。
- `space`：选择参与者；`"device"`/`"intra"`/`"intra_node"` 表示节点内通信组，`"inter"`/`"inter_node"` 表示跨节点通信组，`"world"` 表示 world 通信组。
- `group_kind`：集合式调用的执行粒度，可为 `"thread"`、`"warp"` 或 `"block"`（默认）。
- `barrier_kind`：可为 `"arrive"`、`"wait"` 或 `"sync"`（默认）。`"arrive"` 只报告已到达，不等待；`"wait"` 等待匹配的到达；`"sync"` 同时完成到达和等待。
- `order`：控制 barrier 前后访存的内存序，仅跨设备/跨节点通信组路径生效。各可选值的含义如下：

  - `"relaxed"`：只执行 barrier 操作，不额外提供 barrier 前后访存的 acquire/release 排序约束。
  - `"acquire"`：阻止 barrier 之后的访存被重排到 barrier 之前；通常用于等待方，使其能观察到释放方在 barrier 之前发布的数据。
  - `"release"`：阻止 barrier 之前的访存被重排到 barrier 之后；通常用于到达方，在通知其他 rank 前发布本 rank 已完成的写入。
  - `"acqrel"`：同时提供 acquire 和 release 语义，是默认值，通常与完整的 `"sync"` barrier 配合使用。

  常用搭配是 `barrier_kind="arrive"` 配 `order="release"`、`barrier_kind="wait"` 配 `order="acquire"`、`barrier_kind="sync"` 配 `order="acqrel"`。这些是语义上的推荐搭配，并非参数组合限制。
- `memory_scope`：指定内存序保证的可见范围，仅跨设备/跨节点通信组路径生效；它不决定哪些 rank 参与同步，参与者由 `space` 指定。各可选值的接口语义如下：

  - `"system"`：系统级作用域，对系统内所有线程可见；这是默认值，也是分布式 barrier 的常用选择。
  - `"device"`：设备级作用域，对当前设备内的所有线程可见。
  - `"block"`：线程块（CTA）级作用域，只对当前线程块内的线程可见。
  - `"thread"`：线程级作用域，只对当前线程可见。

- `index`：非负的 barrier 通道编号。`context_id`：预创建的 FlagCX context 编号（尤其用于 `"inter"` 和 `"world"` 的网络 context），必须是非负的编译期 int32。所有参与者的这两个值必须一致。

示例：用 node/device mesh 同步 FlagCX world 通信组：

```python
# Host 侧：ctx = tle.create_dist_tensor(buffer)
mesh = tle.device_mesh({"node": 2, "device": 8})

# 在 JIT kernel 中，`ctx` 和 `mesh` 作为编译期参数传入。
tle.distributed_barrier(
    mesh,
    device_dptr=ctx,
    space="world",
    group_kind="block",
    barrier_kind="sync",
    index=0,
    context_id=0,
    order="acqrel",
    memory_scope="system",
)
```

cluster/sub-mesh 和 cooperative-grid 模式当前使用 NVIDIA lowering。FlagCX 模式还要求 TLE 的构建和运行时启用 FlagCX。

##### 3.2.4.4 远程访问

`tle.remote` 获取其他设备上数据分片的访问句柄，对应点对点通信或直接内存访问（RDMA/NVLink Load）。当前实现按 `space` 区分三种目标域：

```python
def remote(
    tensor,                    # 必填；cluster 路径：shared-memory 指针或 buffered_tensor；
                               # device/node 路径：create_dist_tensor 返回的 DistributedRtContext
    shard_id,                  # 必填；编译期 int 或运行时 int32 标量；
                               # cluster 路径：目标 Block id；device 路径：节点内 peer rank；
                               # node 路径：world rank；编译期 mesh 坐标必须配合 scope
    scope=None,                # device_mesh；mesh 坐标形式的 shard_id 必填；
                               # 其他情况可选；还可设置 cluster/device launch 维度
    space="cluster",           # 可选字符串；"cluster" | "device" | "node"；
                               # 缺省为 "cluster"
    dtype=None,                # tl.dtype；cluster 路径可选，省略时从输入推导；
                               # device/node 路径必填
    offset=None,               # Python int 或整数标量 tensor；device 路径必填；
                               # cluster/node 路径不支持（省略）
    coopkind=None,             # node 路径可选："thread" | "warp" | "block" 或 GroupKind；
                               # 缺省为 GroupKind.BLOCK；cluster/device 路径不支持（省略）
    context_id=0,              # node 路径可选：[0, INT32_MAX] 内的编译期整数，缺省为 0；
                               # cluster/device 路径不支持（省略）
):
    """
    cluster 指针输入返回 cluster remote pointer，buffered_tensor 输入返回
    remote-marked buffer；device/node 路径返回 global remote pointer。
    指针结果可参与 tl.load / tl.store；cluster buffer 需先用 tle.gpu.local_ptr 物化指针。
    """
```

###### Cluster 路径（Cluster 内通信，DSMEM）

cluster 路径面向同一线程块 cluster（CTA cluster）内跨 Block 的共享内存访问（Hopper 及以上架构的 DSMEM），`space` 缺省时即此路径。输入支持两种：

- shared-memory 指针（标量或 tensor）：直接返回 cluster 地址空间的远端指针，可参与 `tl.load` / `tl.store`，输入为 block tensor 时保留 shape；
- tle buffered_tensor：返回 remote-marked buffer，再用 `tle.gpu.local_ptr(...)` 物化远端指针视图。

`shard_id` 是 cluster 内目标 Block 的 id；传 `scope` 时由 mesh 线性化坐标，并会按 mesh 推断 launch cluster 维度（要求 `num_ctas=1`，一个 program 映射一个 Block）。对已是 cluster-shared 空间的指针，`shard_id=0` 时直接返回本地访问。cluster / device 路径不支持 node 专用参数 `coopkind` / `context_id`。

示例（读邻居 Block 的 SMEM tile）：

```python
# 此处 smem 是 buffered_tensor，例如由 tle.gpu.alloc 返回
remote_smem = tle.remote(smem, shard_id=(node_rank, next_device), scope=mesh)
remote_ptr = tle.gpu.local_ptr(remote_smem, (rows, cols))
vals = tl.load(remote_ptr)
```

###### Device 路径（节点内跨 GPU 通信，NVLink P2P）

device 路径面向同一节点内 GPU 之间、经 FlagCX 注册窗口（对称内存）的直接内存访问（NVLink P2P）。与 node 路径类似，`tensor` 传 `create_dist_tensor` 返回的 `DistributedRtContext`，但返回的是普通全局地址空间的远端指针，`offset` 参数**必填**——指定远端窗口内的元素偏移（Python int 或标量整数 tensor，内部归一为 i64）。

与 node 路径的关键区别：device 路径的远端指针就是普通全局指针，后续 `tl.load` / `tl.store` 支持任意的 tiled / 多维访存，**没有"仅连续传输"的限制**；偏移基准由 `offset` 一次固定，之后的指针运算按普通全局指针处理。

示例（把本地输入分片 scatter 到节点内对端 GPU）：

```python
remote_base = tle.remote(scatter_ctx, space="device",
                         dtype=input_ptr.dtype.element_ty,
                         shard_id=target_rank,
                         offset=SCATTER_NODE_SLICE_OFFSET_ELEMS + source_slot_offset_elems)
scatter_ptrs = (remote_base +
                (scatter_row + row_offs[:, None]) * N + input_col + col_offs[None, :])
tl.store(scatter_ptrs, values, mask=scatter_row_mask & col_mask)
```

###### Node 路径（node 间通信，FlagCX/RDMA）

node 路径面向跨节点点对点传输，数据面基于 FlagCX 注册内存（对称窗口）。

**HCU 后端：通信接口选择与环境连通性。** 在 HCU 后端使用 FlagCX/RDMA 通信时，应确保各 rank 所选的 SHCA 接口之间具备任务所需的网络连通性。在采用网络平面隔离的部署环境中，仅按 GPU 就近选择通信接口，可能选到无法互通的 SHCA，从而导致通信失败。

例如，在本地测试环境中，由于网络隔离配置，`{shca_0, shca_3}` 与 `{shca_1, shca_2}` 分别组内互通、组间不通。该现象与具体部署环境有关，并非 HCU 后端的普遍限制；其他用户环境可能不存在此问题。下表中行表示发送端，列表示接收端（`PASS`：可通信；`FAIL`：不通）。

| 发送端 / 接收端 | `shca_0` | `shca_1` | `shca_2` | `shca_3` |
| --- | --- | --- | --- | --- |
| `shca_0` | PASS | FAIL | FAIL | PASS |
| `shca_1` | FAIL | PASS | PASS | FAIL |
| `shca_2` | FAIL | PASS | PASS | FAIL |
| `shca_3` | PASS | FAIL | FAIL | PASS |

若遇到类似情况，应验证实际选用接口的连通性，并调整接口选择或检查网络配置。具体接口编号与分组应以实际环境为准。

当前版本**仅支持连续数据传输**，使用前请注意：

- Host 侧必须先用 `tle.create_dist_tensor(comm_buf)` 把通信 buffer 注册到 FlagCX 对称内存窗口，返回的 `DistributedRtContext` 作为 kernel 参数传入；device 间 scatter 与 node 间 P2P 可共用同一注册窗口。本地侧使用的 buffer 必须是该 context 所注册的同一个 buffer，并作为全局指针参数直接传给 kernel。
- `dtype` 必填；**不支持 `offset` 参数**——偏移要加在返回的指针上。
- 传输形状受限：标量拷贝一次传一个元素；tensor 拷贝两侧必须复用同一个连续区间 `tl.arange(0, N)`，mask 只支持无 mask 或复用同一个共享前缀 mask `offsets < valid_n`（`1 <= valid_n <= N`）。
- 单次传输的数据量受编译器 tensor 大小限制：一次传输的元素个数 N 必须是 2 的幂且不超过 `33554432`（2^25），超出会在编译期直接报错。要传输更多数据，需要把数据拆成多块，用循环多次调用 load/store，每次传输一块：

```python
for start in range(0, nelems, CHUNK_N):           # 每次循环传输一块
    chunk_n = tl.minimum(nelems - start, CHUNK_N) # 最后一块可能不满 CHUNK_N
    offsets = tl.arange(0, CHUNK_N)               # CHUNK_N 为 2 的幂且 <= 33554432
    mask = offsets < chunk_n                      # 必须写成 arange 结果 < 标量
    vals = tl.load(comm_buf + src_offset + start + offsets, mask=mask)
    tl.store(remote_dst + dst_offset + start + offsets, vals, mask=mask)
```

  循环时需要注意：mask 必须写成 `offsets < 标量` 的形式——`offsets` 就是 `tl.arange` 的结果本身，不要写成 `start + offsets < nelems` 这类表达式，否则编译失败；标量可以是运行期计算的值（如上面用 `tl.minimum` 处理最后不满的一块）。
- load 的结果必须直接且仅供配对的 store 使用；二者必须位于同一 basic block，load 在前、store 在后，期间不能插入访存、原子操作、barrier 或其他通信操作；并且恰好一侧使用 node remote pointer。
- 不支持稀疏访问、多维 tiled load/store、strided 访问、非零起点区间、两侧范围不一致——编译期直接拒绝，动态违规则触发 device assert。
- `coopkind` 支持 `thread` / `warp` / `block`，默认 `block`（整个 CTA 收敛地发出一次传输）；`context_id` 遵循上面的网络 context 规则。
- 由于 device 侧没有 `rank()` / `num_ranks()`，拓扑由 host 以 constexpr 传入 kernel；`shard_id` 推荐直接传 host 预计算的 world rank int，也可以传 mesh 坐标 tuple + `scope`（经 `physical_ids` 解析为 world rank）。node 路径下 `scope` 不影响 launch 配置。

使用方式：先用 `tle.remote` 拿到指向对端节点的远端指针，再用一对 load/store 完成传输，传输方向由 load/store 的位置决定：

- **PUT（本地 → 远程）**：先从本地 buffer load，再 store 到远端指针，数据即从本节点写入远程节点。
- **GET（远程 → 本地）**：写法与 PUT 完全对称，方向相反——从远端指针 load，再 store 进本地 buffer，数据即从远程节点读回本地。

PUT 示例（本地 load + 远端 store）：

```python
remote_dst = tle.remote(ctx, space="node", dtype=DTYPE,
                        shard_id=remote_rank, coopkind=tle.GroupKind.BLOCK,
                        context_id=0)
offsets = tl.arange(0, BLOCK_SIZE)
mask = offsets < nelems
vals = tl.load(comm_buf + src_offset + offsets, mask=mask)     # 本地 load
tl.store(remote_dst + dst_offset + offsets, vals, mask=mask)   # 远端 store = PUT：数据写到远程节点
```

GET 示例（远端 load + 本地 store），用法与 PUT 相同，只是 load/store 方向反过来：

```python
remote_src = tle.remote(ctx, space="node", dtype=DTYPE,
                        shard_id=remote_rank, coopkind=tle.GroupKind.BLOCK,
                        context_id=0)
offsets = tl.arange(0, BLOCK_SIZE)
mask = offsets < nelems
vals = tl.load(remote_src + src_offset + offsets, mask=mask)   # 远端 load = GET：从远程节点读数据
tl.store(comm_buf + dst_offset + offsets, vals, mask=mask)     # 本地 store
```

常见错误写法：

```python
# 错：多维 / tiled 访问
vals = tl.load(remote_dst + rows[:, None] * N + cols[None, :])  # 编译期拒绝
# 原因：node 路径把 load/store 对整体 lowering 为一次 RDMA put/get，
# 接口只支持连续数据（1D 线性区间），无法表达 2D tile 的离散地址。
# 需要传输二维数据时，先在本地 buffer 中按连续布局排好，再整体传输。

# 错：把偏移传给 remote
remote_dst = tle.remote(ctx, space="node", dtype=DTYPE, shard_id=r, offset=1024)  # 报错
# 原因：node 路径下 tle.remote 只负责解析目标 peer，返回的是指向对端
# 窗口基址的指针；源/目的偏移由后续 load/store 时的 src_offset / dst_offset 表达。

# 对：偏移加到返回的指针上
tl.store(remote_dst + dst_offset + offsets, vals, mask=mask)

# 错：两侧区间不一致，或 mask 不是共享前缀
vals = tl.load(local + tl.arange(0, N), mask=mask)             # arange(0, N)
tl.store(remote + tl.arange(0, M), vals, mask=mask2)           # 另一个 range → 拒绝
# 原因：传输长度和两侧偏移是从 load/store 的指针表达式共同推导的，
# arange 区间表达的就是本次传输的数据量（mask 表达有效长度）；
# 两侧 range / mask 不一致时，传多少、从哪传到哪无法确定，编译期拒绝。
```

##### 3.2.4.5 重分片

`tle.reshard` 是集合通信入口。编译器比较源 spec 与目标 spec，自动插入通信原语。

```python
def reshard(tensor, spec):
    """
    Action：将 Tensor 转换到新的分布状态。

    常见转换:
    1. [ ] -> [S]: Scatter
    2. [S] -> [ ]: Gather
    3. [P] -> [ ]: Reduce
    4. [B] -> [S]: Local Slice (无通信)
    5. [S] -> [B]: All-Gather
    6. [P] -> [B]: All-Reduce
    7. [B] -> [P]: 错误
    """
```

##### 3.2.4.6 分布式 GEMM

在 NVIDIA Hopper（H100）及更新架构中，引入了 Thread Block Cluster，可通过 DSMEM 在 Block 间进行高速低延迟交换。

`tle.distributed_dot` 旨在利用该能力，实现跨 Block 矩阵乘法，并屏蔽 DSMEM 屏障和搬运细节。

```python
def distributed_dot(a, b, c=None):
    """
    在当前 Thread Block Cluster 范围内执行分布式矩阵乘法。

    行为取决于输入 a/b 在 Cluster Mesh 上的 Sharding Spec。

    Args:
        a (Tensor): 左操作数，需带 Cluster 级 Sharding。
        b (Tensor): 右操作数，需带 Cluster 级 Sharding。
        c (Tensor, optional): 累加器。

    Returns:
        Tensor: 计算结果，分布状态由输入推导。
    """
```

开放问题：还需要哪些分布式原语？

##### 3.2.4.7 `tle.signal`

`tle.signal` 原子更新远端 peer 的同步 slot。该原语仅发送信号，不传输数据，也不在接收端等待完成。

```python
def signal(device_dptr, peer, slot_id, value=None, op="inc",
          space="intra_node", group_kind="block", context_id=0,
          scope="system"):
    """
    原子更新远端 peer 的同步 slot。

    :param device_dptr: 分布式通信器句柄（必填）
    :param peer: 目标 peer rank（int32 标量）（必填）
    :param slot_id: 信号 slot 索引（uint32 标量）（必填）
    :param value: 可选 uint64 标量；op="add" 时必填，其他情况必须省略
    :param op: 可选；"inc" 加一，"add" 加上 value；默认 "inc"
    :param space: 可选；"intra_node"、"inter_node" 或 "world"；默认 "intra_node"
    :param group_kind: 可选；"thread"、"warp" 或 "block"；默认 "block"
    :param context_id: 可选；编译期 int，选择预分配的网络上下文；默认 0
    :param scope: 可选；操作的可见性作用域（"system" 或 "device"）；默认 "system"
    """
    pass
```

`op="inc"` 将目标信号 slot 加一。`op="add"` 将 `value` 加到目标信号 slot；后者必须提供 `value`，前者必须省略。`space` 选择通信范围（`intra_node`、`inter_node` 或 `world`），`peer` 是该范围内的 rank。`context_id` 选择预分配的网络上下文。

`scope` 控制信号操作对节点上线程的可见性：`"system"` 表示对所有设备上的所有线程可见，`"device"` 表示仅对当前设备上的线程可见。`"device"` 仅在单节点场景下有意义，大多数情况下 `"system"` 是正确选择。

`group_kind="block"`（默认）时，CTA 内所有线程必须收敛执行该操作；整个 group 集合发出一次远端更新。

##### 3.2.4.8 `tle.signal_wait`

`tle.signal_wait` 等待本地同步 slot 达到目标值。

```python
def signal_wait(device_dptr, slot_id, wait_kind, target=None,
               group_kind="block", context_id=0, order="acquire"):
    """
    等待本地同步 slot 达到目标值。

    :param device_dptr: 分布式通信器句柄（必填）
    :param slot_id: 信号 slot 索引（int32 标量）（必填）
    :param wait_kind: "signal"、"counter" 或 "shadow"（必填）
    :param target: 可选；"signal"/"counter" 时必填，"shadow" 时必须省略
    :param group_kind: 可选；"thread"、"warp" 或 "block"；默认 "block"
    :param context_id: 可选；编译期 int，选择预分配的网络上下文；默认 0
    :param order: 可选；内存序约束（"relaxed" 或 "acquire"）；默认 "acquire"
    """
    pass
```

`order` 约束等待操作的内存序。由于 `tle.signal_wait` 是读取操作，仅允许 `"relaxed"` 和 `"acquire"`，大多数情况下默认值 `"acquire"` 是正确选择。

`wait_kind` 选择等待模式：`"signal"` 等待 slot 值达到 `target`；`"counter"` 等待 slot 中的计数器达到 `target`；`"shadow"` 从运行时本地维护的 shadow buffer 读取目标值，因此必须省略 `target`。`slot_id` 与 `tle.signal` 共享同一信号 slot 命名空间。`group_kind` 和 `context_id` 的语义与 `tle.signal` 一致。

#### 3.2.5 API 说明与实战示例

##### 3.2.5.1 `tle.load`

- Signature: `tle.load(ptr, mask=None, other=None, is_async=False)`
- 用途：保持 `tl.load` 语义不变，同时增加异步调度 hint。
- 实践建议：
  - 对后续会被多次复用的全局内存数据，优先尝试 `is_async=True`。
  - 在边界 tile 上显式写 `mask/other`，避免读取到未定义值。

示例：带边界保护的异步加载

```python
offs = base + tl.arange(0, BLOCK)
mask = offs < n_elements
x = tle.load(x_ptr + offs, mask=mask, other=0.0, is_async=True)
```

示例：异步加载与计算重叠

```python
for k in tl.range(0, K, BK, num_stages=2):
    a = tle.load(a_ptr + k * stride_a, is_async=True)
    b = tle.load(b_ptr + k * stride_b, is_async=True)
    acc = tl.dot(a, b, acc)
```

##### 3.2.5.2 `tle.extract_tile` 与 `tle.insert_tile`

- `extract_tile`：从大 tile 中提取子 tile 视图。
- `insert_tile`：把处理后的子 tile 写回大 tile。
- 典型场景：对子区域做激活、量化/反量化、归一化等局部变换，避免手写地址计算。

示例：在寄存器中对子 tile 做后处理

```python
# x: [4, 4]
sub = x.extract_tile(index=[1, 0], shape=[2, 2])  # rows [2:4], cols [0:2]
sub = tl.maximum(sub, 0.0)  # 对子 tile 做 ReLU
x = x.insert_tile(sub, index=[1, 0])
```

##### 3.2.5.3 `tle.pipe`

- Signature: `tle.pipe(*, capacity, scope="cta", name=None, readers=None, one_shot=False, **fields)`
- 用途：创建 typed pipe，用于显式描述 CTA 内 producer/consumer 数据流、ring buffer stage 复用和同步边。
- 参数：
  - `capacity`: 编译期正整数，表示 pipe stage 数量；每个 payload field 的第 0 维必须等于 `capacity`。
  - `scope`: 当前 MVP 支持 `"cta"`。
  - `name`: 可选 pipe 名称，用于 IR/诊断；传入时必须是字符串。
  - `readers`: 可选 reader 名称列表；省略时是默认 SPSC reader，传入如 `("left", "right")` 时表示 SPMC。
  - `one_shot`: 是否为单次 ready/full 边；适合一次性广播的启动数据。`one_shot=True` 不支持 `close`。
  - `**fields`: 一个或多个 payload buffer，必须是 `tle.gpu.alloc(..., scope=tle.gpu.smem)` 返回的 shared-memory buffered tensor，或其静态 `subslice`，rank 必须 >= 2。
- Endpoint API:
  - `pipe.writer() -> pipe_writer`
  - `pipe.reader(name=None, fields=None) -> pipe_reader`
  - `writer.acquire(iter) -> pipe_slot`
  - `writer.commit(iter) -> None`
  - `writer.close(iter) -> None`
  - `reader.wait(iter) -> pipe_wait_result`
  - `reader.release(iter) -> None`
- 语义：
  - `iter` 映射到 `stage = iter % capacity`，并用 phase bit 区分环形 buffer 复用轮次。
  - `writer.acquire` 返回当前 stage 的 slot，slot 上按 field 名暴露 buffer（如 `slot.kv`）。
  - `reader.wait` 返回 `{slot, is_closed}`；正常读写使用 `wait.slot`，需要处理 producer close 时检查 `is_closed`。
  - `reader(..., fields=("kv_r",))` 可只订阅部分 field，降低不必要的依赖。
  - 当前 lowering 将 CTA-scoped SMEM pipe 转成 GPU NVWS token/mbarrier 同步。
  - NVIDIA lowering 可识别一种受限的 multi-writer 形式：每个 writer 只通过 TMA 写入互不重叠的 field 集合，所有 writer 使用相同的 acquire/commit 节奏，并且这些集合的并集覆盖全部 field。不同 field 可以是同一 SMEM allocation 上可静态证明互不重叠的 `subslice`；若 subview 重叠或无法证明不重叠，编译器会拒绝。

示例 1：SPSC 双缓冲加载-计算

```python
smem = tle.gpu.alloc([2, BLOCK], dtype=tl.float32, scope=tle.gpu.smem)
pipe = tle.pipe(capacity=2, scope="cta", name="tile_pipe", tile=smem)
writer = pipe.writer()
reader = pipe.reader()
offs = tl.arange(0, BLOCK)

# producer partition
for i in tl.range(0, n_tiles):
    slot = writer.acquire(i)
    ptr = tle.gpu.local_ptr(slot.tile)
    tl.store(ptr, tl.load(gmem_ptr + i * BLOCK + offs))
    writer.commit(i)

# consumer partition
for i in tl.range(0, n_tiles):
    ready = reader.wait(i)
    tile = tl.load(tle.gpu.local_ptr(ready.slot.tile))
    acc += tile
    reader.release(i)
```

示例 2：SPMC reader 和部分 field 订阅

```python
kv = tle.gpu.alloc([PIPE_CAPACITY, BK, D], dtype=tl.float16, scope=tle.gpu.smem)
meta = tle.gpu.alloc(
    [PIPE_CAPACITY, BK],
    dtype=tl.int32,
    scope=tle.gpu.smem,
    nv_mma_shared_layout=False,
)
pipe = tle.pipe(
    capacity=PIPE_CAPACITY,
    scope="cta",
    name="kv_pipe",
    readers=("qk", "value"),
    kv=kv,
    meta=meta,
)

writer = pipe.writer()
qk_reader = pipe.reader("qk")
value_reader = pipe.reader("value", fields=("kv",))

slot = writer.acquire(k)
tl.store(tle.gpu.local_ptr(slot.kv), kv_tile)
tl.store(tle.gpu.local_ptr(slot.meta), valid_mask.to(tl.int32))
writer.commit(k)

qk_slot = qk_reader.wait(k).slot
qk = tl.dot(q, tl.trans(tl.load(tle.gpu.local_ptr(qk_slot.kv))))
qk_reader.release(k)

value_slot = value_reader.wait(k).slot
acc = tl.dot(prob, tl.load(tle.gpu.local_ptr(value_slot.kv)), acc)
value_reader.release(k)
```

示例 3：mixed pipe，TMA 和 local-store transport 由编译器推导

```python
q = tle.gpu.alloc([PIPE_CAPACITY, BM, BK], dtype=tl.float16, scope=tle.gpu.smem)
scale = tle.gpu.alloc(
    [PIPE_CAPACITY, BM],
    dtype=tl.float32,
    scope=tle.gpu.smem,
    nv_mma_shared_layout=False,
)

pipe = tle.pipe(
    capacity=PIPE_CAPACITY,
    scope="cta",
    name="mixed_inputs",
    readers=("mma", "epilogue"),
    q=q,
    scale=scale,
)

writer = pipe.writer()
mma_reader = pipe.reader("mma", fields=("q",))
epilogue_reader = pipe.reader("epilogue", fields=("q", "scale"))

slot = writer.acquire(k)
tle.gpu.copy(q_desc, slot.q, [BM, BK], [q_block, k_block])
tl.store(tle.gpu.local_ptr(slot.scale, (tl.arange(0, BM),)), scale_values)
writer.commit(k)

q_ready = mma_reader.wait(k).slot
q_tile = tl.load(tle.gpu.local_ptr(q_ready.q))
mma_reader.release(k)

epilogue_ready = epilogue_reader.wait(k).slot
scale_tile = tl.load(tle.gpu.local_ptr(epilogue_ready.scale, (tl.arange(0, BM),)))
epilogue_reader.release(k)
```

上面的例子是一条逻辑 pipe，而不是一条 TMA pipe 加一条 local-store pipe。
`slot.q` 是 `tle.gpu.copy` 的 destination，因此被归类为 TMA-produced field；
`slot.scale` 通过 `tle.gpu.local_ptr` 和 `tl.store` 写入，因此被归类为
local-store field。两个 field 在同一个 `writer.commit(k)` 之后对订阅它们的
reader 可见，reader 通过各自的 `wait(k)` 获取对应 slot view。

mixed pipe 的使用规则：

- 按逻辑生命周期和 reader 协议切 pipe，不按 transport 切 pipe。
- 每个 payload component 分配一个 shared-memory field；所有 field 使用相同的
  leading `capacity` 维度。
- 每个 field 都必须在匹配的 `writer.acquire(iter)` 和 `writer.commit(iter)`
  之间完成生产。
- 每个 field 使用自然的生产操作：descriptor/TMA copy、cp.async 风格 copy，或
  `tle.gpu.local_ptr` + `tl.store`。
- 让编译器推导 transport，不要把 transport 编进 pipe 名、field 名或用户属性。
- reader 只消费部分 field 时，用 `pipe.reader(name, fields=(...))` 收窄 view；
  这不会创建新的 token。
- 保持 pipe-field provenance 可见。opaque shared-memory pointer escape、
  未跟踪的 shared store、无法证明安全的重叠写入会直接报错，不会 silent
  fallback。

当前 NVIDIA lowering 会把可接受的 mixed pipe 映射到 NVWS/mbarrier 同步。
当前支持的是在 pipe-field root 粒度可证明的 TMA/local-store 和
TMA/cp.async mixed payload；如果 payload window、field ownership、
participant count 或源码顺序安全性无法证明，则 fail fast。

##### 3.2.5.4 `tle.device_mesh` + `tle.sharding` + `tle.reshard`

- 推荐流程：
  1. 用 `tle.device_mesh` 定义拓扑。
  2. 用 `tle.sharding` 标注分布状态。
  3. 用 `tle.reshard` 做分布状态转换。
  4. 计算 kernel 保持在逻辑 tensor 视角。

示例：先按 device 切分，再 all-gather 到完整视图

```python
mesh = tle.device_mesh({"node": 2, "device": 4})
x_spec = tle.sharding(mesh, split=["device"], partial=[])
x = tle.make_sharded_tensor(x_ptr, sharding=x_spec, shape=[M, K])

# [S] -> [B]（device 轴上的 all-gather）
x_full = tle.reshard(x, spec=tle.sharding(mesh, split=[], partial=[]))
```

##### 3.2.5.5 `tle.shard_id`

- Signature: `tle.shard_id(mesh, axis)`
- 含义：返回当前 program 在指定 mesh 轴上的坐标。
- `axis` 可以是轴名称（如 `"node"`、`"device"`、`"cluster_x"`）或轴序号。
- 典型用途：构造 ring 交换、分阶段 all-reduce、cluster 协同计算中的对端 shard ID。

示例：查询当前 program 在 node/device 轴上的坐标

```python
mesh = tle.device_mesh({"node": 2, "device": 4})
node_rank = tle.shard_id(mesh, "node")      # 0..1
device_rank = tle.shard_id(mesh, "device")  # 0..3
```

##### 3.2.5.6 `tle.remote` + `tle.distributed_barrier`

- `tle.remote`：显式读取/写入远端分片。
- `tle.distributed_barrier`：仅同步传入 mesh/sub-mesh 对应的设备集合。

示例：读取相邻 shard（ring 风格交换）

```python
node_rank = tle.shard_id(mesh, "node")
device_rank = tle.shard_id(mesh, "device")
next_device = (device_rank + 1) % mesh.shape[1]
remote_x = tle.remote(x, shard_id=(node_rank, next_device), scope=mesh)
tle.distributed_barrier(mesh)
neighbor_vals = tl.load(remote_x)
```

##### 3.2.5.7 `tle.signal` + `tle.signal_wait`

- `tle.signal`：原子更新远端 peer 的同步 slot，不传输数据。
- `tle.signal_wait`：阻塞等待本地 slot 达到目标值。
- 典型用途：在流水线生产者/消费者内核中进行轻量级跨设备同步，无需使用完整的集合 barrier 开销。
- `wait_kind="signal"` 等待 slot 中的信号达到目标值。`wait_kind="shadow"` 从运行时本地维护的 shadow buffer 读取目标值，无需显式指定 `target`。

示例：跨设备一次性同步

```python
@triton.jit
def signal_kernel(device_dptr, peer: tl.constexpr):
    # ... 执行计算 ...
    tle.signal(
        device_dptr, peer, slot_id=0,
        op="inc", space="inter_node",
    )


@triton.jit
def wait_kernel(device_dptr):
    tle.signal_wait(
        device_dptr, slot_id=0,
        wait_kind="signal", target=1,
    )
    # ... 安全继续 ...
```

### 3.3 TLE-Struct

- 设计哲学：架构感知，精细调优。
- 核心理念：按硬件拓扑将后端聚类为 GPGPU、DSA 等，暴露通用层次化并行与存储结构。允许开发者显式定义计算/数据的结构化映射（如 Warp Group 控制、流水线编排），在抽象层面解耦算法逻辑与硬件物理实现。

#### 3.3.1 GPU

##### 3.3.1.1 内存管理

###### 3.3.1.1.1 `tle.gpu.memory_space`

指定 Tensor 的 `memory_space`：

```python
x = ...
x = tle.gpu.memory_space(x, "shared_memory")
```

###### 3.3.1.1.2 `tle.gpu.alloc`

分配内存：

```python
a_smem = tle.gpu.alloc(
    [XBLOCK, YBLOCK],
    dtype=tl.float32,
    layout=None,
    scope=tle.gpu.storage_kind.smem,
)
```

###### 3.3.1.1.3 `tle.gpu.local_ptr`

获取内存指针：

```python
# 取 a_smem[0, :] 的 pointers: [(0, 0), (0, 1), ..., (0, YBLOCK-1)]
a_smem_ptrs = tle.gpu.local_ptr(
    a_smem,
    indices=(tl.broadcast(0, [YBLOCK]), tl.arange(0, YBLOCK)),
)
```

- Signature: `tle.gpu.local_ptr(buffer, indices=None) -> tl.tensor | tl.ptr`
- Purpose: 在 shared memory buffer 上构建任意形状 pointer view，可用于 `tl.load/tl.store/tl.atomic*`。
- Parameters:
  - `buffer`: 由 `tle.gpu.alloc` 返回的 buffered_tensor（SMEM/TMEM）。
  - `indices`: 可选整数 tensor 元组，长度必须等于 `rank(buffer)`，且每个 tensor 形状相同；若省略/传 `None`，由后端按 full indices 语义处理。
- Semantics:
  - 当显式传入 `indices` 时，输出 pointer tensor 形状等于 indices 的公共形状。
  - 对输出形状中每个逻辑索引 `(i0, i1, ...)`，指针对应 `buffer[indices0(i0,...), indices1(i0,...), ...]`。
  - 当 `indices=None` 时，返回覆盖整个 `buffer` 的 full-view 指针（rank>0 返回 `shape(buffer)` 的 pointer tensor，rank=0 返回标量 pointer）。
  - 返回指针位于 shared memory 地址空间（LLVM addrspace=3）。索引需为整数类型（i32/i64 等，lowering 时规约到 i32）。
  - 线性化为 row-major（最后一维最快）。共享内存布局/encoding 跟随 buffer memdesc。

Example 1：1D slice

```python
smem = tle.gpu.alloc([BLOCK], dtype=tl.float32, scope=tle.gpu.smem)
# Slice [offset, offset + SLICE)
idx = offset + tl.arange(0, SLICE)
slice_ptr = tle.gpu.local_ptr(smem, (idx,))
vals = tl.load(slice_ptr)
```

Example 2：K 维切片（矩阵）

```python
smem_a = tle.gpu.alloc([BM, BK], dtype=tl.float16, scope=tle.gpu.smem)
# Slice (BM, KW), KW 是 K 维子切片
rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, KW))
cols = tl.broadcast_to(tl.arange(0, KW)[None, :] + k_start, (BM, KW))
a_slice = tle.gpu.local_ptr(smem_a, (rows, cols))
a_vals = tl.load(a_slice)
```

Example 3：任意 gather view

```python
smem = tle.gpu.alloc([H, W], dtype=tl.float32, scope=tle.gpu.smem)
# 每行取偏移列
rows = tl.broadcast_to(tl.arange(0, H)[:, None], (H, SLICE))
cols = tl.broadcast_to(1 + tl.arange(0, SLICE)[None, :], (H, SLICE))
gather_ptr = tle.gpu.local_ptr(smem, (rows, cols))
out = tl.load(gather_ptr)
```

支持的下游操作：

- `tl.load`
- `tl.store`
- `tl.atomic_add/and/cas/max/min/or/xchg/xor`

实践说明：

- 原子操作是否可用取决于元素 dtype 和后端硬件能力，建议优先使用目标硬件已验证支持的整数/浮点类型。
- 对于 local_ptr 的 load-after-store hazard，TLE 后端 pass `TleInsertLocalPointerBarriers` 会自动插入 barrier；只有在超出该 pass 覆盖范围的自定义同步模式下，才需要手动加 barrier。

Example 4：同一 `local_ptr` 上执行 load/store/atomic

```python
smem_i32 = tle.gpu.alloc([BLOCK], dtype=tl.int32, scope=tle.gpu.smem)
ptr = tle.gpu.local_ptr(smem_i32, (tl.arange(0, BLOCK),))

tl.store(ptr, tl.zeros([BLOCK], dtype=tl.int32))
tl.atomic_add(ptr, 1)
vals = tl.load(ptr)
```

###### 3.3.1.1.4 `tle.gpu.local_ptr`（for remote）

- Signature: `tle.gpu.local_ptr(remote_buffer, indices=None) -> tl.tensor | tl.ptr`
- 用途：对 `tle.remote(...)` 返回的远端 shared/local buffer 构建指针视图。
- 输入：
  - `remote_buffer`：由 `tle.remote(buffer, shard_id, scope)` 返回，`buffer` 通常来自 `tle.gpu.alloc`。
  - `indices`：与本地模式一致（`None` 代表 full-view，或传入同形状整数 tensor 元组）。
- 语义：
  - 指针形状、索引和线性化规则与本地 `tle.gpu.local_ptr` 完全一致。
  - 地址解析会路由到 `shard_id` 指定的远端分片。
  - 跨分片读写若需要顺序保证，需配合 `tle.distributed_barrier(...)`。

Example：读取邻居分片上的远端 SMEM tile

```python
smem = tle.gpu.alloc([BM, BK], dtype=tl.float16, scope=tle.gpu.storage_kind.smem)
remote_smem = tle.remote(smem, shard_id=(node_rank, next_device), scope=mesh)

rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, BK))
cols = tl.broadcast_to(tl.arange(0, BK)[None, :], (BM, BK))
remote_ptr = tle.gpu.local_ptr(remote_smem, (rows, cols))

vals = tl.load(remote_ptr)
```

###### 3.3.1.1.5 `tle.gpu.copy`

内存拷贝：

```python
tle.gpu.copy(a_ptrs + ystride_a * yoffs[None, :], a_smem, [XBLOCK, YBLOCK])
```

- Signature: `tle.gpu.copy(src, dst, shape, offsets=None, barrier=None, mask=None, cache_policy=None, other=None, is_async=False, eviction_policy="")`
- `cache_policy` 接收各后端原生缓存策略对象，作用于当前 copy 的 global-memory 一侧（不可与非空字符串 `eviction_policy` 同时传入）。`tle.gpu.CachePolicy(cache_modifier=None, l1=None, l2=None, l2_prefetch_size=None)` 仅适用于 NVIDIA，使用原生 PTX 修饰符与 eviction 控件。
- 省略 `cache_policy` 或传入 `None` 保持原有默认行为。NVIDIA `CachePolicy()` 不接受空请求；其余后端的默认构造器保持各自 SDK 默认语义。MThreads `"none"` 是持久化枚举值，与 Python `None` 不同。
- 静态策略对象不可变，支持在 host 或 JIT 内构造、按值特化，以及通过 `tl.constexpr` 向 worker 转发。所有策略字段必须为编译期常量，且不改变拷贝同步语义。
- 后端、架构、读写方向、搬运路径或指令组合不匹配时直接报错。正式 `cache` 与 `evict` 字段在改写 pass 中原样透传；最终 lowering 保留目标指令支持的控制项，对其余控制项按指令能力转换或省略，并可通过 `MLIR_ENABLE_DIAGNOSTICS=remarks` 输出 MLIR remark。

| 后端／路径 | 策略类型 | 可控字段 |
| --- | --- | --- |
| NVIDIA TMA | `tle.gpu.CachePolicy` | 静态 L2 eviction（`fraction=1`） |
| NVIDIA 普通指针 copy | `tle.gpu.CachePolicy` | cache modifier、L1 eviction 或静态 L2 eviction；允许 modifier + L2 |
| MThreads TME | `tle.gpu.mthreads.TMECachePolicy` | `inner` 0–5、`outer` 0–3（0–3 归一化为 `none`/`once`/`normal`/`persist`）；load `prefetch_size` |
| MThreads LSU | `tle.gpu.mthreads.LSUCachePolicy` | `inner_persistence`/`outer_persistence` `None` 或 0–5；`l2_policy` `None` 或 0/1 |
| PPU LSU | `tle.gpu.ppu.CachePolicy` | 原生 modifier 或 load `kp` 1/2/4/5/6、store `kp` 2/4/6 |
| PPU AIU | `tle.gpu.ppu.AIUCachePolicy` | `kp` 1–6（`kp3` 按 SDK 映射为 `kp2`）；支持 descriptor 与 block-pointer load |
| 海光／沐曦普通指针 copy | `tle.gpu.hcu.CachePolicy` / `tle.gpu.metax.CachePolicy` | 按读写方向校验的原生 modifier |

```python
# NVIDIA TMA: 每个 copy 可独立配置各自的 L2 eviction 策略
tle.gpu.copy(a_desc, a_tile, [BM, BK], [m, k],
             cache_policy=tle.gpu.CachePolicy(
                 l2=tle.gpu.FractionalEvictionPolicy("evict_last")))
tle.gpu.copy(b_desc, b_tile, [BK, BN], [k, n],
             cache_policy=tle.gpu.CachePolicy(
                 l2=tle.gpu.FractionalEvictionPolicy("evict_first")))
```

NVIDIA 策略要求 `fraction=1`、`secondary="evict_unchanged"`；非默认 `l2_prefetch_size`、同时设置 `l1`/`l2`，或同时设置 modifier 与显式 L1 eviction 均会报错。NVIDIA TMA 旁路 L1 并访问 L2，策略类型统一由 `tle.gpu` 导出。

PPU `.ba`（`kp7`）与 LSU `kp3` 在前端与后端均显式拒绝。各后端的字符串及整数编码保持各自 SDK 原生语义。完整转换矩阵、方向／架构限制与用法示例见[原生 Cache Policy 指南](docs/tle-copy-cache-policy.md)。

###### 3.3.1.1.6 `tl.load` 与 `tl.store` 的原生 `cache_policy`

`tl.load(..., cache_policy=policy)` 与 `tl.store(..., cache_policy=policy)` 复用普通指针 copy 的原生策略对象（NVIDIA `tle.gpu.CachePolicy`、MThreads `tle.gpu.mthreads.LSUCachePolicy`、海光 `tle.gpu.hcu.CachePolicy`、沐曦 `tle.gpu.metax.CachePolicy`、PPU `tle.gpu.ppu.CachePolicy`），保持寄存器 tensor 读写语义，不额外分配或中转 shared memory：

```python
x = tl.load(x_ptr + offsets, mask=mask, other=0.0,
            cache_policy=tle.gpu.ppu.CachePolicy(".lu"))
tl.store(y_ptr + offsets, y, mask=mask,
         cache_policy=tle.gpu.mthreads.LSUCachePolicy(
             inner_persistence=3, outer_persistence=3, l2_policy=1))
```

- 省略参数或传入 `None` 保持原有默认行为；显式 `cache_policy` 对象不能与非空 `cache_modifier` 或 `eviction_policy` 同时使用。
- 仅用于特定 copy 引擎的 `TMECachePolicy` 和 `AIUCachePolicy`，以及非 global 地址空间（address space $\ne 1$）指针在前端直接报错。
- 策略对象在 op 创建前直接编码为正式 `cache` / `evict` 字段，并复用与 `tle.gpu.copy` 相同的中端透传与后端指令转换规则。完整转换表与字段说明见[原生 Cache Policy 指南](docs/tle-copy-cache-policy.md)。

##### 3.3.1.2 执行编排

###### 3.3.1.2.1 `tle.gpu.warp_specialize`

`tle.gpu.warp_specialize` 用于在同一个 CTA 内显式创建 warp-specialized region，把不同 JIT 函数放进不同 warp partition。典型用途是把 TMA/cp.async producer、WGMMA consumer、epilogue/reduction 等任务拆开执行，并通过 `tle.pipe` 或其它显式同步原语传递 shared-memory 数据。

- Signature: `tle.gpu.warp_specialize(functions_and_args, worker_num_warps, worker_num_regs)`
- 参数：
  - `functions_and_args`: `[(fn0, args0), (fn1, args1), ...]`。第 0 项进入 default partition；后续项进入 worker partitions。
  - `worker_num_warps`: worker partition 的 warp 数列表，长度必须等于 `len(functions_and_args) - 1`。
  - `worker_num_regs`: worker partition 的 requested register 数列表，长度必须等于 `len(functions_and_args) - 1`。
- 语义：
  - 每个 `args` 必须是 tuple；普通 Python `int/float/bool/str/tuple/tl.dtype`，以及 `.type` 为 `tl.constexpr_type` 的对象，会按 constexpr 传入。
  - default partition 可以返回值，`tle.gpu.warp_specialize(...)` 的返回值来自 default partition；worker partition 只执行副作用并以 warp return 结束。
  - worker partition 的 callee 会带上对应 `"ttg.num-warps"` 属性，region 上会记录 `requestedRegisters`。
  - 捕获到的 worker 参数会在 IR 中去重，多个 worker 可共享同一个 pipe endpoint 或 buffer handle。
  - `warp_specialize` 本身不提供数据可见性保证；producer/consumer 顺序应通过 `tle.pipe` 的 `commit/wait/release`、barrier 或其它同步原语表达。

示例：一个 producer partition 加载 shared memory，一个 consumer worker 计算。

```python
@triton.jit
def producer(writer, x_ptr, n_tiles: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.range(0, n_tiles):
        slot = writer.acquire(i)
        vals = tl.load(x_ptr + i * BLOCK + offs)
        tl.store(tle.gpu.local_ptr(slot.tile), vals)
        writer.commit(i)


@triton.jit
def consumer(reader, out_ptr, n_tiles: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.range(0, n_tiles):
        ready = reader.wait(i)
        tile = tl.load(tle.gpu.local_ptr(ready.slot.tile))
        acc += tile
        reader.release(i)
    tl.store(out_ptr + offs, acc)


@triton.jit
def kernel(x_ptr, out_ptr, n_tiles: tl.constexpr, BLOCK: tl.constexpr):
    smem = tle.gpu.alloc([2, BLOCK], dtype=tl.float32, scope=tle.gpu.smem)
    pipe = tle.pipe(capacity=2, scope="cta", name="x_pipe", tile=smem)

    tle.gpu.warp_specialize(
        [
            (producer, (pipe.writer(), x_ptr, n_tiles, BLOCK)),
            (consumer, (pipe.reader(), out_ptr, n_tiles, BLOCK)),
        ],
        [4],      # consumer worker 使用 4 个 warps
        [168],    # consumer worker requested registers
    )
```

示例：多 worker 与 SPMC pipe 搭配。

```python
tile = tle.gpu.alloc([2, BM, BK], dtype=tl.float16, scope=tle.gpu.smem)
pipe = tle.pipe(
    capacity=2,
    scope="cta",
    name="spmc_tile",
    readers=("qk", "value"),
    tile=tile,
)

tle.gpu.warp_specialize(
    [
        (load_tile_producer, (pipe.writer(), a_desc, b_desc)),
        (qk_consumer, (pipe.reader("qk"), acc_qk)),
        (value_consumer, (pipe.reader("value", fields=("tile",)), acc_v)),
    ],
    [4, 4],
    [240, 168],
)
```

#### 3.3.2 DSA

本节基于 `triton_v3.2.x` 中 `python/triton/experimental/tle/language/dsa` 及其 README 重写。
DSA API 分为两层：

- 通用 DSA API：`tle.dsa.*`
- 后端特定地址空间：`tle.dsa.ascend.*`

##### 3.3.2.1 内存与数据搬运

###### 3.3.2.1.1 `tle.dsa.alloc`

- Signature: `tle.dsa.alloc(shape, dtype, mem_addr_space)`
- 用途：在目标地址空间分配 DSA 本地 buffer。

源码中 Ascend 暴露的地址空间：

- `tle.dsa.ascend.UB`
- `tle.dsa.ascend.L1`
- `tle.dsa.ascend.L0A`
- `tle.dsa.ascend.L0B`
- `tle.dsa.ascend.L0C`

```python
a_ub = tle.dsa.alloc([XBLOCK, YBLOCK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
b_l1 = tle.dsa.alloc([XBLOCK, YBLOCK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.L1)
```

###### 3.3.2.1.2 `tle.dsa.copy`

- Signature: `tle.dsa.copy(src, dst, shape, inter_no_alias=False)`
- 用途：在 GMEM 指针与 DSA 本地 buffer 之间做显式搬运（双向）。

```python
tle.dsa.copy(x_ptrs, a_ub, [tail_m, tail_n])          # GMEM -> 本地 buffer
tle.dsa.copy(a_ub, out_ptrs, [tail_m, tail_n])        # 本地 buffer -> GMEM
```

###### 3.3.2.1.3 `tle.dsa.local_ptr`

- Signature: `tle.dsa.local_ptr(buffer, indices=None) -> tl.tensor | tl.ptr`
- 用途：在 DSA 本地 buffer（如 UB/L1）上构建指针视图，用于显式本地访存路径。
- 参数：
  - `buffer`：DSA buffered tensor，通常由 `tle.dsa.alloc` 分配。
  - `indices`：可选整数 tensor 元组；省略/传 `None` 时按 full indices 语义处理。
- 语义：
  - 指针视图模型与 `tle.gpu.local_ptr` 一致（形状和索引规则相同）。
  - 适用于需要显式 materialize 指针的 DSA 本地访问流程。

Example：

```python
a_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, BK))
cols = tl.broadcast_to(tl.arange(0, BK)[None, :], (BM, BK))
a_ptr = tle.dsa.local_ptr(a_ub, (rows, cols))
a_val = tl.load(a_ptr)
```

###### 3.3.2.1.4 `tle.dsa.local_ptr`（for remote）

- Signature: `tle.dsa.local_ptr(remote_buffer, indices=None) -> tl.tensor | tl.ptr`
- 用途：对 `tle.remote(...)` 返回的远端 DSA 本地 buffer 构建指针视图。
- 输入：
  - `remote_buffer`：由 `tle.remote(dsa_buffer, shard_id, scope)` 返回。
  - `indices`：与本地 DSA 模式一致。
- 语义：
  - 与本地 DSA 模式保持相同的指针视图规则。
  - 指针解引用会路由到 `shard_id` 指定的远端分片。
  - 需要跨分片时序保证时，配合 `tle.distributed_barrier` 使用。

Example：

```python
a_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
remote_a_ub = tle.remote(a_ub, shard_id=peer_rank, scope=mesh)

rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, BK))
cols = tl.broadcast_to(tl.arange(0, BK)[None, :], (BM, BK))
remote_ptr = tle.dsa.local_ptr(remote_a_ub, (rows, cols))
remote_val = tl.load(remote_ptr)
```

###### 3.3.2.1.5 `tle.dsa.to_tensor` / `tle.dsa.to_buffer`

- `tle.dsa.to_tensor(buffer, writable=True)`：把 DSA buffer 转成 tensor 视图以参与 tensor 表达式。
- `tle.dsa.to_buffer(tensor, space)`：把 tensor 值转回指定地址空间的 DSA buffer。

```python
c_val = tle.dsa.to_tensor(c_ub, writable=True)
result = c_val * 0.5
d_ub = tle.dsa.to_buffer(result, tle.dsa.ascend.UB)
tle.dsa.copy(d_ub, out_ptrs, [tail_m, tail_n])
```

##### 3.3.2.2 向量算子（buffer 形态）

源码内置：

- `tle.dsa.add`
- `tle.dsa.sub`
- `tle.dsa.mul`
- `tle.dsa.div`
- `tle.dsa.max`
- `tle.dsa.min`

- 通用签名：`tle.dsa.<op>(lhs, rhs, out)`
- 计算模型：对 DSA 本地 buffer 做逐元素二元运算。
- 形状规则：
  - `lhs`、`rhs`、`out` 的 rank 和 shape 应一致。
  - 该 API 层不默认做隐式 broadcast。
- 类型规则：
  - 三个操作数在实践中建议使用相同 dtype。
  - 整数类型常用于索引/计数路径，浮点类型常用于激活/数值计算路径。
- 地址空间规则：
  - buffer 应分配在后端支持的兼容 DSA 本地地址空间（例如 UB/L1 组合）。
  - 热数据尽量留在本地空间，避免额外 GMEM 往返。

各算子语义：

- `tle.dsa.add(lhs, rhs, out)`：`out = lhs + rhs`
- `tle.dsa.sub(lhs, rhs, out)`：`out = lhs - rhs`
- `tle.dsa.mul(lhs, rhs, out)`：`out = lhs * rhs`
- `tle.dsa.div(lhs, rhs, out)`：`out = lhs / rhs`（精度与舍入行为取决于后端实现）
- `tle.dsa.max(lhs, rhs, out)`：`out = max(lhs, rhs)`
- `tle.dsa.min(lhs, rhs, out)`：`out = min(lhs, rhs)`

原地/复用建议：

- 可以在多步计算中复用输出 buffer，例如 `tle.dsa.mul(tmp, b, tmp)`。
- 除非后端明确保证别名安全，否则不要让输入输出随意别名。

Example 1：算术链路 `((a - b) * b) / scale`

```python
a_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
b_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
scale_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
tmp_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
out_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)

tle.dsa.copy(a_ptrs, a_ub, [BM, BK])
tle.dsa.copy(b_ptrs, b_ub, [BM, BK])
tle.dsa.copy(scale_ptrs, scale_ub, [BM, BK])

tle.dsa.sub(a_ub, b_ub, tmp_ub)        # tmp = a - b
tle.dsa.mul(tmp_ub, b_ub, tmp_ub)      # tmp = tmp * b
tle.dsa.div(tmp_ub, scale_ub, out_ub)  # out = tmp / scale

tle.dsa.copy(out_ub, out_ptrs, [BM, BK])
```

Example 2：用 `max` + `min` 做 clamp

```python
x_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
floor_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
ceil_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
tmp_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
y_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)

tle.dsa.copy(x_ptrs, x_ub, [BM, BK])
tle.dsa.copy(floor_ptrs, floor_ub, [BM, BK])
tle.dsa.copy(ceil_ptrs, ceil_ub, [BM, BK])

tle.dsa.max(x_ub, floor_ub, tmp_ub)    # tmp = max(x, floor)
tle.dsa.min(tmp_ub, ceil_ub, y_ub)     # y = min(tmp, ceil)

tle.dsa.copy(y_ub, y_ptrs, [BM, BK])
```

##### 3.3.2.3 循环与 Hint API

源码包含：

- `tle.dsa.pipeline(...)`
- `tle.dsa.parallel(...)`
- `tle.dsa.hint(...)`（以 `with tle.dsa.hint(...)` 形式提供编译期 hint）

```python
with tle.dsa.hint(inter_no_alias=True):
    tle.dsa.copy(x_ptr + offs, a_ub, [tail_size], inter_no_alias=True)
```

##### 3.3.2.4 切片与视图 API

源码包含：

- `tle.dsa.extract_slice`
- `tle.dsa.insert_slice`
- `tle.dsa.extract_element`
- `tle.dsa.subview`

```python
sub = tle.dsa.extract_slice(full, offsets=(0, k0), sizes=(BM, BK), strides=(1, 1))
full = tle.dsa.insert_slice(full, sub, offsets=(0, k0), sizes=(BM, BK), strides=(1, 1))
elem = tle.dsa.extract_element(sub, indice=(i, j))
```

#### 3.3.3 Struct API 组合示例

##### 3.3.3.1 Shared Memory 预取流水（`alloc` + `copy` + `local_ptr`）

适用于同一 tile 会被多次复用的场景。

```python
# 1) 分配 SMEM tile
a_smem = tle.gpu.alloc([BM, BK], dtype=tl.float16, scope=tle.gpu.storage_kind.smem)

# 2) GMEM -> SMEM
tle.gpu.copy(a_ptrs, a_smem, [BM, BK])

# 3) 构建本地指针视图并加载
rows = tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, BK))
cols = tl.broadcast_to(tl.arange(0, BK)[None, :], (BM, BK))
a_ptr_local = tle.gpu.local_ptr(a_smem, (rows, cols))
a_tile = tl.load(a_ptr_local)
```

##### 3.3.3.2 基于 `local_ptr` 的 Shared Memory 原子操作

适用于直方图、分桶统计、radix-select 计数等模式。

```python
bins = 256
counts = tle.gpu.alloc([bins], dtype=tl.int32, scope=tle.gpu.storage_kind.smem)
idx = tl.arange(0, BLOCK) % bins
count_ptr = tle.gpu.local_ptr(counts, (idx,))
tl.atomic_add(count_ptr, 1)
```

##### 3.3.3.3 DSA 本地缓冲流程（`dsa.alloc` + `dsa.copy` + `dsa.to_tensor/to_buffer`）

适用于暴露专用本地缓冲空间的 DSA 后端。

```python
a_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
b_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)
c_ub = tle.dsa.alloc([BM, BK], dtype=tl.float16, mem_addr_space=tle.dsa.ascend.UB)

tle.dsa.copy(a_ptrs, a_ub, [BM, BK])
tle.dsa.copy(b_ptrs, b_ub, [BM, BK])
tle.dsa.add(a_ub, b_ub, c_ub)

c_val = tle.dsa.to_tensor(c_ub, writable=True)
out_ub = tle.dsa.to_buffer(c_val, tle.dsa.ascend.UB)
tle.dsa.copy(out_ub, out_ptrs, [BM, BK])
```

### 3.4 TLE-Raw

- 设计哲学：原生透传，极致掌控。
- 核心理念：打破 DSL 抽象边界，支持内联厂商原生代码。通过厂商私有编译管线直接生成目标指令，绕过通用编译器中间层开销，为专家用户提供对指令调度、寄存器分配与底层同步原语的强控制能力。

> 暂时无法在飞书文档外展示此内容

开放问题：Raw 接入语言是否仅限于 Python DSL？

#### 3.4.1 语言扩展

##### 3.4.1.1 MLIR

```python
from typing import Annotated
from mlir import ir
from mlir.dialects import arith, nvvm, tensor
import triton.language as tl
from triton.experimental.flagtree.edsl import dialect
import triton.experimental.flagtree.language as fl

# 1. 方言声明
@tle.raw.language(name="mlir")
# 2. 硬件约束
@tle.hardware_constraint(threads_dim=1, sync_scope="block")
# 3. 函数实现
def vector_add_tile(
    x: Annotated[ir.RankedTensorType, "tensor<1024xf32>"],
    y: Annotated[ir.RankedTensorType, "tensor<1024xf32>"],
    output: Annotated[ir.RankedTensorType, "tensor<1024xf32>"]
):
    tidx = nvvm.ThreadIdXOp(ir.IntegerType.get_signless(32)).res
    bidx = nvvm.BlockIdXOp(ir.IntegerType.get_signless(32)).res
    bdimx = nvvm.BlockDimXOp(ir.IntegerType.get_signless(32)).res
    idx = arith.addi(arith.muli(bidx, bdimx), tidx)
    idx = arith.index_cast(ir.IndexType.get(), idx)
    xval = tensor.extract(x, [idx])
    yval = tensor.extract(y, [idx])
    result = arith.addf(xval, yval)
    tensor.insert(result, output, [idx])

@tle.jit
def add_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = tl.zeros_like(x)

    # 4. 函数调用
    tle.call(
        vector_add_tile,
        args=[x, y, output],
        hardware={
            "threads": (BLOCK_SIZE,),
        },
        layout={
            x: {"space": "shared", "order": [0]},
            y: {"space": "shared", "order": [0]},
            output: {"space": "shared", "order": [0]},
        }
    )
    tl.store(output_ptr + offsets, output, mask=mask)
```

## 4. 示例和评估

### 4.1 SparseMLA

当前已在 H800 上针对 DSA 中 SparseMLA 算子做优化和测试。

- TileLang 版本：`v0.1.7`
- 示例代码：[`python/tutorials/tle/deepseek_v32/02-sparse-mla.py`](python/tutorials/tle/deepseek_v32/02-sparse-mla.py)

#### 4.1.1 DeepSeek V3.2 SparseMLA Prefill

测试 case 对齐 FlashMLA V3.2 sparse prefill performance fixture；由于本地 Triton、TLE、TileLang kernel 未实现 `attn_sink`，这里省略该特性：
`B=1`、`S=4096`、`H=128`、`HKV=1`、`DQK=576`、`DV=512`、`topk=2048`。

延迟单位为毫秒：

| SKV | Triton | TLE | TLE-Pipe-Pipelined | TLE-FlashMLA-Prefill | TileLang | TileLang-Pipelined | TileLang-Seesaw | FlashMLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 9.896 | 6.927 | 4.832 | 4.273 | 62.409 | 5.432 | 5.160 | **3.850** |
| 32768 | 11.210 | 7.624 | 5.321 | 4.834 | 75.160 | 6.428 | 5.577 | **4.117** |
| 65536 | 11.655 | 8.378 | 5.731 | 5.305 | 84.432 | 6.865 | 5.786 | **4.348** |
| 98304 | 11.835 | 8.658 | 5.972 | 5.599 | 86.561 | 7.139 | 5.873 | **4.447** |
| 131072 | 11.923 | 8.863 | 6.122 | 5.887 | 87.448 | 7.143 | 5.916 | **4.534** |

加速比汇总：

| SKV | TLE-Pipe over Triton | TLE-FlashMLA over Triton | TLE-FlashMLA over TLE-Pipe | TLE-FlashMLA over FlashMLA | TLE-FlashMLA over TileLang-Seesaw |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 2.05x | 2.32x | 1.13x | 0.90x | 1.21x |
| 32768 | 2.11x | 2.32x | 1.10x | 0.85x | 1.15x |
| 65536 | 2.03x | 2.20x | 1.08x | 0.82x | 1.09x |
| 98304 | 1.98x | 2.11x | 1.07x | 0.79x | 1.05x |
| 131072 | 1.95x | 2.03x | 1.04x | 0.77x | 1.00x |

### 4.2 MoeAlignBlockSize

利用 `tle-struct` 中 shared memory 相关扩展，可对标实现 `vllm/sglang` 的 `moe_align_block_size`，实现性能提升。

- 示例代码：[`python/tutorials/tle/02-moe_align_block_size.py`](python/tutorials/tle/02-moe_align_block_size.py)

#### 4.2.1 RTX 5060 Ti

| num_tokens | triton | triton_atomic | **tle_atomic_fused [ours]** | **tle_cluster_fused [ours]** | sglang_cuda | **加速比（sglang_cuda / min(tle_atomic_fused, tle_cluster_fused)）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.0348 | 0.0302 | 0.0323 | **0.0097** | 0.0138 | 1.42x |
| 512 | 0.0369 | 0.0301 | 0.0240 | **0.0117** | 0.0138 | 1.18x |
| 1024 | 0.0369 | 0.0313 | 0.0179 | **0.0117** | 0.0139 | 1.19x |
| 2048 | 0.0368 | 0.0313 | 0.0158 | **0.0131** | 0.0138 | 1.05x |
| 4096 | 0.0369 | 0.0301 | **0.0138** | 0.0143 | 0.0148 | 1.07x |
| 8192 | 0.0369 | 0.0313 | **0.0138** | 0.0164 | 0.0179 | 1.30x |
| 16384 | 0.0369 | 0.0301 | **0.0158** | 0.0205 | 0.0240 | 1.52x |
| 32768 | 0.0389 | 0.0322 | **0.0179** | 0.0301 | 0.0312 | 1.74x |
| 65536 | 0.0430 | 0.0374 | **0.0225** | 0.0486 | 0.0507 | 2.25x |
| 163840 | 0.0609 | 0.0512 | **0.0384** | 0.1036 | 0.1001 | 2.61x |

#### 4.2.2 H800

| num_tokens | triton | triton_atomic | **tle_atomic_fused [ours]** | **tle_cluster_fused [ours]** | sglang_cuda | **加速比（sglang_cuda / min(tle_atomic_fused, tle_cluster_fused)）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.0260 | 0.0408 | 0.0445 | **0.0133** | 0.0160 | 1.20x |
| 512 | 0.0262 | 0.0399 | 0.0315 | **0.0140** | 0.0162 | 1.16x |
| 1024 | 0.0274 | 0.0401 | 0.0239 | **0.0158** | 0.0163 | 1.03x |
| 2048 | 0.0509 | 0.0422 | 0.0226 | **0.0169** | 0.0173 | 1.02x |
| 4096 | 0.0265 | 0.0412 | 0.0200 | **0.0177** | 0.0187 | 1.06x |
| 8192 | 0.0476 | 0.0416 | **0.0192** | 0.0211 | 0.0230 | 1.20x |
| 16384 | 0.0548 | 0.0441 | **0.0219** | 0.0256 | 0.0286 | 1.31x |
| 32768 | 0.0443 | 0.0441 | **0.0221** | 0.0358 | 0.0401 | 1.81x |
| 65536 | 0.0361 | 0.0481 | **0.0273** | 0.0561 | 0.0645 | 2.36x |
| 163840 | 0.0509 | 0.0626 | **0.0451** | 0.1177 | 0.1323 | 2.93x |

#### 4.2.3 H800 真实数据（`build/gems/moe_topk_ids.pt`）

- 运行配置：`num_tokens=163840`、`num_experts=512`、`block_size=16`、`source=real`。

| num_tokens | num_experts | block_size | triton | triton_atomic | **tle_atomic_fused [ours]** | **tle_cluster_fused [ours]** | sglang_cuda | **加速比（sglang_cuda / min(tle_atomic_fused, tle_cluster_fused)）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 163840 | 512 | 16 | 0.0471 | 0.0535 | **0.0387** | 0.0750 | 0.1467 | 3.79x |

#### 4.2.4 RTX 5060 Ti 真实数据（`build/gems/moe_topk_ids.pt`，本机实测）

- 运行配置：`num_tokens=163840`、`num_experts=512`、`block_size=16`、`source=real`。
- 运行命令：
  `conda run -n flagtree python python/tutorials/tle/02-moe_align_block_size.py --skip_correctness --real_data build/gems/moe_topk_ids.pt --num_experts 512 --block_size 16`

| num_tokens | num_experts | block_size | triton | triton_atomic | **tle_atomic_fused [ours]** | **tle_cluster_fused [ours]** | sglang_cuda | **加速比（sglang_cuda / min(tle_atomic_fused, tle_cluster_fused)）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 163840 | 512 | 16 | 0.0507 | 0.0395 | **0.0261** | 0.0532 | 0.1060 | 4.06x |

### 4.3 TopK

利用 `tle-struct` 中 shared memory 相关扩展，可实现 radix-select-based TopK，在大 N、小 K 的 MoE 场景取得性能提升。

- 示例代码：[`python/tutorials/tle/03-topk.py`](python/tutorials/tle/03-topk.py)

#### 4.3.1 RTX 5060 Ti (`tle-topk-radix-vs-torch`)

| M | N | K | Triton-RadixSelect | Torch-TopK | **加速比（Torch / Triton-RadixSelect）** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 8 | **0.008192** | 0.010240 | 1.25x |
| 64 | 1024 | 32 | **0.008192** | 0.020480 | 2.50x |
| 64 | 8192 | 128 | **0.026624** | 0.059392 | 2.23x |
| 128 | 32768 | 256 | **0.124928** | 0.192512 | 1.54x |

#### 4.3.2 H800 (`tle-topk-radix-vs-torch`)

| M | N | K | Triton-RadixSelect | Torch-TopK | **加速比（Torch / Triton-RadixSelect）** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 8 | **0.008384** | 0.017536 | 2.09x |
| 64 | 1024 | 32 | **0.010688** | 0.024304 | 2.27x |
| 64 | 8192 | 128 | **0.029952** | 0.057184 | 1.91x |
| 128 | 32768 | 256 | **0.092256** | 0.117856 | 1.28x |

### 4.4 TopK Selector

TopK Selector 性能使用 `python/tutorials/tle/deepseek_v32/01-topk_selector.py`（`plot_name=tle-radix-topk-selector`）评估。

#### 4.4.1 RTX 5060 Ti（本机实测）

- 运行参数：本机（GeForce RTX 5060 Ti）执行 `--skip_correctness --warmup 10 --rep 80`。

| batch | seq_len | topk | Torch-TopK | Triton-Radix | TileLang | TLE-Radix | **加速比（Torch-TopK / TLE-Radix）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4096 | 128 | 0.038912 | 0.039456 | 0.020480 | **0.015808** | 2.46x |
| 64 | 8192 | 256 | 0.088624 | 0.053248 | 0.028672 | **0.023936** | 3.70x |
| 64 | 32768 | 1024 | 0.158272 | 0.131616 | 0.073728 | **0.062912** | 2.52x |
| 64 | 32768 | 2048 | 0.163264 | 0.133120 | 0.075776 | **0.065536** | 2.49x |

#### 4.4.2 H800（`tle-radix-topk-selector`）

| batch | seq_len | topk | Torch-TopK | Triton-Radix | TileLang | TLE-Radix | **加速比（Torch-TopK / TLE-Radix）** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4096 | 128 | 0.045728 | 0.054256 | **0.017200** | 0.017472 | 2.62x |
| 64 | 8192 | 256 | 0.097344 | 0.072512 | 0.020960 | **0.020928** | 4.65x |
| 64 | 32768 | 1024 | 0.125008 | 0.176768 | 0.043088 | **0.041856** | 2.99x |
| 64 | 32768 | 2048 | 0.125072 | 0.179264 | 0.044256 | **0.041984** | 2.98x |
