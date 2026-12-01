# Tsingmicro Triton 开发与构建说明

构建、测试类命令在**仓库根目录**、**容器内**执行（宿主机没有 NPU/TSM 运行环境）。设备测试需要空闲芯片，`tsm_smi -i <chip>` 查看。wheel 的 glibc 需求由构建机决定，构建结束的 `[abi]` 行会打印。

## 快速开始

```bash
# 下文用 $S 表示脚本目录
S=third_party/tsingmicro/scripts

bash $S/install.sh                                                   # 1. 建 venv + 装 python 依赖（不装 triton）
$S/build_tsingmicro.sh -a install                                    # 2. 装进当前 venv
$S/run_tsingmicro.sh pytest python/test/tle/unit/test_tle_alloc.py   # 3. 跑测试
```

## 依赖

- LLVM：按 `cmake/llvm-hash.txt` 定位；json 与 venv 的查找规则见文末附录
- tx8_deps：用 `build_tx8_deps.sh` 生成（见「调试与工具」），或设 `TX8_DEPS_ROOT`
- FLIR：构建期必需（提供 TritonShared / CommonIR 方言与 pass），版本由 `python/setup_tools/utils/__init__.py` 里的 `commit_id` 钉住，首次构建自动下载到 `third_party/flir`
- Python 3.12：本分支的工程约定（`TSM_PY_MINOR`）
- 运行时：`torch 2.13.0+cpu`、`torch_txda 0.1.0+20261109` 及以上（`txops` 另需安装）
- 构建：`ccache`、`lld`
- 默认离线构建（`TRITON_OFFLINE_BUILD=ON`），需要 nlohmann/json；联网构建传 `TRITON_OFFLINE_BUILD=0`
- 内网代理：需要时设 `PROXY`，`install.sh` 与 `build_tsingmicro.sh` 会自动套用

换 FLIR 版本（验证其它提交时）：

```bash
# 1. 改 python/setup_tools/utils/__init__.py 里 flir 的 commit_id
git -C third_party/flir checkout <sha>     # 2. 切本地 checkout；目录不存在时跳过，构建会自己下载
$S/build_tsingmicro.sh -a install          # 3. 重编，FLIR 静态链进 libtriton.so
```

用自己的 FLIR 工作区：把 `third_party/flir` 软链到自己的 clone（`ln -sfn <自己的路径> third_party/flir`）。守卫只比对 HEAD，未提交的本地改动不影响校验，改完直接重编；若改动已在自己的分支上提交，把 `commit_id` 同步成该 commit。

## 构建

`-a install` 装进当前 venv（非 editable，会先卸掉已安装的 triton）；`-a wheel` 在仓库根目录生成 wheel。`-t debug|release` 选构建类型，默认 release。`<YYYYMMDDHH>`、`<hash>` 是占位符，实际值看开头的 `Build configuration` 行。

```bash
# flagtree 包
$S/build_tsingmicro.sh -a wheel
# → flagtree-0.7.0.post<YYYYMMDDHH>+tsingmicro-cp312-cp312-linux_x86_64.whl

# triton 包（下游按 triton 安装，装之前先 pip uninstall -y triton）
FLAGTREE_WHEEL_NAME=triton $S/build_tsingmicro.sh -a wheel
# → triton-3.7.1.post<YYYYMMDDHH>+git<hash>-cp312-cp312-linux_x86_64.whl
```

两种名字只差 `FLAGTREE_WHEEL_NAME`：flagtree 版把后端名放进版本号的 local 段，triton 版放 git hash（取自当前 checkout 的 HEAD，不依赖 git 命令）。

## 运行与测试

```bash
$S/run_tsingmicro.sh python your_script.py
$S/run_tsingmicro.sh pytest path/to/test.py
```

第一个参数必须是 `pytest` 或 `python`。启动时检查 LLVM 工具链、`python_packages/mlir_core`、Python 版本、tx8_deps、kuiper 和本机 glibc（缺 `readelf` 时跳过 glibc）。torch/torch_txda 不可导入只告警，不中断。

## 安装 wheel（公共目录）

```bash
pip install ./flagtree-0.7.0.post2026112712+tsingmicro-cp312-cp312-linux_x86_64.whl

export LLVM_SYSPATH=/path/to/llvm-23
export TX8_DEPS_ROOT=/path/to/tx8_deps
export PATH=$LLVM_SYSPATH/bin:$PATH                    # 运行时用 clang 编 launcher
export PYTHONPATH=$LLVM_SYSPATH/python_packages/mlir_core
export LD_LIBRARY_PATH=$TX8_DEPS_ROOT/lib:/usr/local/kuiper/lib:/usr/local/kuiper/tsm8-profiler/lib
```

`import triton` 会加载 `torch_txda`；kuiper 路径可用 `KUIPER_ROOT` 覆盖。

解包工具不保留 `bin/` 下可执行文件的执行位，直接解包运行会 `Permission denied`，用 `pip install` 安装。

## LLVM 构建与打包

```bash
LLVM_PROJECT=/path/to/llvm-project $S/build_llvm.sh
```

产物：

```
$LLVM_PROJECT/build/                构建目录
$LLVM_PROJECT/install/              安装目录（可用 LLVM_INSTALL_PREFIX 覆盖）
$LLVM_PROJECT/llvm-<major>.tar.gz   可分发包
```

打包时依次：实体化绝对软链 → 校验 clang/mlir-opt/mlir-translate/FileCheck/LLDConfig/mlir_core 齐全 → 扫最高 glibc 写入 `.tsm_abi` → 生成 tar 并确认包内没有绝对软链。

## 离线依赖

```bash
# 生成离线包（联网机器）
$S/tools/offline_python_deps.sh -p -r $S/requirements_ts.txt -o offline_pkgs

# 离线安装
$S/tools/offline_python_deps.sh -i -r $S/requirements_ts.txt -d offline_pkgs
```

`-r` 相对当前目录解析。

## 调试与工具

| 脚本 | 用途 |
|---|---|
| `build_tx8_deps.sh build_dev [fw_url] [profiler_url] [rt_url]` | 重建 `$WORKSPACE/tx8_deps`（不带 URL 时取内网默认包） |
| `extract_kcore.sh [tile_list]` | 从 KCORE 日志提取指定 tile 最近一次 append；`-s <file>` 顺带存副本，`TXDA_VISIBLE_DEVICES` 选芯片 |

## 附录：环境与路径解析

`$S/lib/env.sh` 统一解析这些路径，查找顺序：

- LLVM：`LLVM_SYSPATH` → 工作区 `llvm-<hash>*` → `~/.tsingmicro/llvm-<hash>`、`~/.triton/tsingmicro/llvm-<hash>` → 上述位置里唯一的 `llvm-*`；多套且无 hash 命中时报错
- tx8_deps：`TX8_DEPS_ROOT` → `$WORKSPACE/tx8_deps` → 家目录同名目录
- json：`~/.triton/json` → `~/.tsingmicro/json` → `$WORKSPACE/json`，目录下要有 `include/` 或 `single_include/`
- venv：只认 `TSM_VENV_DIR` 和 `/opt/venv-3.12`；`install.sh` 的 `$WORKSPACE/venv-3.12` 回退需显式 `PYTHON=` 或 `TSM_VENV_DIR=` 才被后续脚本发现
- ABI：LLVM 包里的 `.tsm_abi` 与本机 glibc 比对；扩展侧扫描 `triton/_C` 下两层 `*.so*`，结果缓存到 `${XDG_CACHE_HOME:-~/.cache}/tsm_abi/`
