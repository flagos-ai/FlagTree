EVAS 脚本使用说明
=================

本目录包含 EVAS 后端从源码构建、环境配置、CI 回归测试到打包发布看护与部署验收的
全套脚本。所有命令均建议在 FlagTree 仓库根目录使用 Bash 执行，并支持通过
``--help`` 查看完整参数说明。

脚本总览
--------

.. list-table::
   :header-rows: 1
   :widths: 24 34 22 20

   * - 脚本
     - 核心用途
     - 依赖环境
     - 典型阶段
   * - ``build_flagtree_evas.sh``
     - 构建 FlagTree EVAS Release wheel、开发 editable 安装或构建前置检查
     - Python 3.10–3.14、cmake、ninja、LLVM/MLIR、FLIR（无需 SDK）
     - 本地开发 / CI 构建 / 发版打包
   * - ``test_evas.sh``
     - 统一运行轻量 standalone、宿主全量（lit + pytest）及真实 SDK ELF 编译回归
     - 按模式分级：``--standalone`` 仅需 Python；``--host``/``--lit`` 需构建产物；``--sdk``/``--all`` 另需真实 SDK
     - PR 门禁 / 每日回归 / 发版前测试
   * - ``verify_release_evas.sh``
     - 发版 wheel 静态审计（RECORD、strip、license、白/黑名单）、隔离安装前端冒烟及可选 SDK 联编验证
     - Python + pip（Stage 1/2 无需 SDK；Stage 3 需真实 SDK）
     - 打包发布前门禁
   * - ``deploy_evas.sh``
     - 将 FlagTree wheel 离线安装到已有 EVAS SDK venv 并完成导入、路由、EvoFC 管线与宿主链接检查
     - 已有 EVAS SDK 目录与 SDK venv（含 torch、torch-lpu、epu 或显式 ``--fc-bin``）
     - 目标环境部署 / 发版验收
   * - ``env_evas.sh``
     - 以 ``source`` 方式激活 EVAS SDK 会话环境，幂等配置 ``PATH``、``LD_LIBRARY_PATH`` 与静态 TLS
     - 已有 EVAS SDK 目录与 SDK venv
     - 交互开发 / 运行时执行 / CI 步骤前置

.. contents:: 目录
   :local:
   :depth: 2

1. ``build_flagtree_evas.sh`` — 构建与打包
-------------------------------------------

用于以 EVAS 后端配置构建 FlagTree（默认 ``FLAGTREE_BACKEND=evas``、
``TRITON_BUILD_PROTON=OFF``）。

执行模式（三选一，默认 ``--wheel``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``--wheel``：以 Release 模式构建 wheel，自动剔除诊断插件、``triton-opt`` 与无关后端，
  对 wheel 内的 ``.so`` 执行 ``strip --strip-debug`` 并重算 ``RECORD`` 后原子发布到
  ``WHEEL_DIR``（默认 ``<FlagTree>/dist``）。原构建目录保留调试符号及 ``bin/triton-opt``。
* ``--editable``：以可编辑模式构建并安装到当前/指定 Python 环境（同样构建轻量
  ``triton-opt`` 与 ``lit`` 测试目标，无需编译 NVIDIA/AMD 后端），适合本地开发与 CI 回归。
* ``--check``：仅检查源码完整性、Python 构建依赖、FLIR 源码与 LLVM/MLIR 配置，
  不执行下载或编译。

常用环境变量
~~~~~~~~~~~~

* ``PYTHON``：Python 3.10–3.14 可执行文件（默认 ``python3``；发版 wheel 需匹配打包
  SDK 的 Python 运行时 ABI）。
* ``MAX_JOBS``：并行编译任务数（默认 ``8``）。
* ``WHEEL_DIR``：wheel 输出目录（相对路径相对 FlagTree 根目录解析，默认 ``dist/``）。
* ``LLVM_SYSPATH``：复用本地兼容 LLVM/MLIR 安装目录。
* ``TRITON_BUILD_DIR``：自定义 CMake 构建目录（CI/发版时建议与开发构建目录隔离）。
* ``TRITON_OFFLINE_BUILD=ON`` / ``USE_FLIR=OFF``：离线构建控制。
* ``TRITON_APPEND_CMAKE_ARGS``：透传额外 CMake 参数。

使用示例
~~~~~~~~

.. code-block:: bash

   # 检查构建前提（不编译）
   PYTHON="$VIRTUAL_ENV/bin/python" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --check

   # 开发环境可编辑构建（启用 triton-opt 与 lit 测试目标）
   PYTHON="$VIRTUAL_ENV/bin/python" MAX_JOBS=8 LLVM_SYSPATH=/path/to/llvm-install \
     bash third_party/evas/scripts/build_flagtree_evas.sh --editable

   # 在独立构建目录打出 Release wheel
   PYTHON="$VIRTUAL_ENV/bin/python" MAX_JOBS=8 LLVM_SYSPATH=/path/to/llvm-install \
     TRITON_BUILD_DIR="$PWD/build-release" WHEEL_DIR="$PWD/dist" \
     bash third_party/evas/scripts/build_flagtree_evas.sh --wheel

2. ``test_evas.sh`` — CI 与本地回归测试
----------------------------------------

面向 CI 门禁与开发者本地验证的一站式测试入口，自动处理 ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``、
``TRITON_KERNEL_DUMP=0``、构建目录与 LLVM 工具路径发现、以及 JUnit XML 报告输出。

测试模式（最多选一种，默认 ``--host``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``--standalone``：无需编译 FlagTree、无需安装 Triton、无需 SDK。以隔离模式
  （``python -I`` + ``PYTEST_DISABLE_PLUGIN_AUTOLOAD=1``）运行 ``test/python/runtime``
  与 ``test/packaging``，适合快速 PR 门禁。
* ``--lit``：仅运行 MLIR ``lit`` 套件（``Dialect`` / ``Conversion`` / ``Transform`` / ``FLIR``）。
* ``--host``：完整无 SDK 宿主回归（先跑 MLIR ``lit``，再跑全量 ``third_party/evas/test``
  pytest；强制屏蔽 ``EVAS_SDK_ROOT``，保证宿主门禁纯净）。
* ``--sdk``：运行全部真实 EVAS SDK ELF 编译用例（自动发现
  ``test/python/compiler/test_sdk_*.py`` 除 ``test_sdk_compat.py`` 外全部文件，以及
  ``test_compiler.py`` 中的 ``incbin`` ELF 用例）。**内置防静默跳过门禁**：默认要求至少
  1 条通过且 0 条 skipped，避免 SDK 配置失效被静默放行。
* ``--all``：依次执行 ``--host`` 与 ``--sdk``。

主要参数
~~~~~~~~

* ``--build-dir DIR``：CMake 构建目录（默认读取 ``TRITON_BUILD_DIR``，否则自动识别
  ``build/cmake.*`` 下唯一目录）。
* ``--llvm-dir DIR``：LLVM/MLIR 安装目录（默认读取 ``LLVM_SYSPATH``，否则自动从
  ``<build-dir>/CMakeCache.txt`` 提取匹配的工具目录）。
* ``--python BIN``：Python 解释器（默认 ``PYTHON`` → ``$VIRTUAL_ENV/bin/python`` → ``python3``）。
* ``--rebuild``：测试前使用 ``ninja``（或 ``cmake --build``）增量重编 ``triton-opt`` 与 ``triton``。
* ``--sdk-root DIR`` / ``--venv DIR`` / ``--fc-bin DIR`` /
  ``--gcc-install-dir DIR``：``--sdk`` 与 ``--all`` 模式下的 SDK 环境配置。
* ``--junit-dir DIR``：将 ``lit.xml`` 及 ``pytest-{standalone,host,sdk}.xml`` 输出到指定目录，
  方便 GitHub Actions / Jenkins 收集测试报告。
* ``--allow-skips``：允许 ``--sdk`` 模式存在 skipped 用例（仅调试过滤场景使用）。
* ``-- <pytest-args...>``：将 ``--`` 之后的参数原样透传给 pytest（如 ``-k matmul -v``）。

使用示例
~~~~~~~~

.. code-block:: bash

   # 轻量 PR 门禁（无构建、无 SDK）
   bash third_party/evas/scripts/test_evas.sh --standalone

   # 增量编译并跑完整宿主 CI 回归（含 JUnit XML）
   bash third_party/evas/scripts/test_evas.sh --host --rebuild --junit-dir .ci-reports

   # 仅跑 MLIR lit
   bash third_party/evas/scripts/test_evas.sh --lit

   # 跑全部真实 EVAS SDK ELF 编译测试
   bash third_party/evas/scripts/test_evas.sh --sdk \
     --sdk-root /path/to/evas-sdk \
     --gcc-install-dir /usr/lib/gcc/x86_64-linux-gnu/8 \
     --junit-dir .ci-reports

   # 宿主全量 + 真实 SDK 联编一站式门禁
   bash third_party/evas/scripts/test_evas.sh --all \
     --sdk-root /path/to/evas-sdk \
     --gcc-install-dir /usr/lib/gcc/x86_64-linux-gnu/8

   # 透传 pytest 过滤条件快速定位单类用例
   bash third_party/evas/scripts/test_evas.sh --host -- -k half_matmul -v

3. ``verify_release_evas.sh`` — 打包发布看护
---------------------------------------------

在上传 PyPI / 发布 wheel 前对构建产物执行三阶段质量门禁，且默认不修改任何已有环境。

输入模式（二选一）
~~~~~~~~~~~~~~~~~~

* ``--wheel FILE``：校验已有本地 ``.whl`` 文件。
* ``--build-wheel``：调用 ``build_flagtree_evas.sh --wheel`` 打出 Release wheel 后立即验证
  （配合 ``--wheel-dir DIR`` 保留产物；未指定时产出到临时目录并在退出时清理）。

三阶段检查内容
~~~~~~~~~~~~~~

1. **Stage 1（必跑，静态审计）**：
   * 校验 wheel 压缩包无重复条目，逐项验证 ``.dist-info/RECORD`` 中所有文件的大小与
     SHA256 哈希。
   * 校验 ``METADATA`` 中 ``Name=flagtree``，若指定 ``--expected-version VER`` 则严格校验版本号。
   * 校验必备内容齐全：``triton/FLAGTREE_BACKEND``（内容为 ``evas``）、``triton/_C/libtriton.so``、
     全部 EVAS backend Python 模块、``triton/language/extra/evas/{__init__,libdevice}.py``、
     ``triton/backends/evas/LICENSE.FLIR``（与源码 ``third_party/flir/LICENSE`` 逐字节一致）
     以及 ``.dist-info`` 顶层 ``LICENSE``。
   * 校验全部打包的 ``.so`` 均为合法 ELF 且已剥离 DWARF 调试段（不含 ``.debug_info`` /
     ``.debug_line`` / ``.debug_abbrev``）。
   * 拒绝残留违禁内容：``triton/instrumentation/`` 诊断插件、``triton/spec/``、
     ``triton/backends/{nvidia,amd}/`` 与 ``triton-opt`` 二进制。
2. **Stage 2（默认运行，可通过 ``--skip-frontend-smoke`` 跳过）**：
   * 在临时隔离 venv 中以 ``--no-index --no-deps`` 安装该 wheel。
   * 切换到仓库外临时目录以 ``python -I`` 导入 ``triton``，确保导入路径位于隔离 venv 内
     （无源码目录泄漏），检查 ``FLAGTREE_BACKEND == "evas"``、``libtriton.evas.is_evas_available()``
     与 ``triton.language.extra.evas.topk``。
   * 通过 ``triton.compile(..., to_ttsharedir=True)`` 编译 ``add.ttir``，断言生成合法
     ``linalg.add`` / ``memref.copy`` 且无残留 ``tt.`` / ``tts.`` / ``tptr.``。
3. **Stage 3（可选，传入 ``--sdk-root`` 时启用）**：
   * **Stage 3a**：在隔离 venv 中使用真实 ``fc-opt`` / ``fc-translate`` / ``evcc`` 将 ``add.ttir``
     端到端编译为真实 RISC-V 设备 ELF，校验 ``DieId()`` 自动双 die 调度适配与 ``\x7fELF`` 输出。
   * **Stage 3b**（可选）：配合 ``--sdk-venv DIR`` 与 ``--deploy-to-sdk-venv``（或只读
     ``--check-sdk-venv``），调用 ``deploy_evas.sh`` 完成目标 SDK 环境安装与宿主链接验收。

使用示例
~~~~~~~~

.. code-block:: bash

   # 离线校验已有 wheel（Stage 1 + Stage 2，无需 SDK）
   bash third_party/evas/scripts/verify_release_evas.sh \
     --wheel dist/flagtree-0.7.0+evas3.6-cp310-cp310-linux_x86_64.whl \
     --expected-version 0.7.0+evas3.6

   # 一键在独立目录打包并完成发版校验（含真实 SDK ELF 冒烟，不修改 --sdk-venv）
   LLVM_SYSPATH=/path/to/llvm-install \
   TRITON_BUILD_DIR="$PWD/build-release" \
   FLAGTREE_WHEEL_VERSION="0.7.0+evas3.6" \
     bash third_party/evas/scripts/verify_release_evas.sh \
       --build-wheel \
       --wheel-dir "$PWD/dist" \
       --expected-version "0.7.0+evas3.6" \
       --sdk-root /path/to/evas-sdk \
       --sdk-venv /path/to/sdk-venv \
       --gcc-install-dir /usr/lib/gcc/x86_64-linux-gnu/8

   # 仅执行跨 ABI 静态审计（不加载 .so）
   bash third_party/evas/scripts/verify_release_evas.sh \
     --wheel dist/flagtree-*.whl --skip-frontend-smoke

4. ``deploy_evas.sh`` — SDK 环境部署与校验
-------------------------------------------

仅将本地 FlagTree wheel 离线安装到**已准备好的** EVAS SDK 虚拟环境（不自动下载或覆盖
SDK 包），并验证运行时导入、目标路由、EvoFC 管线注册与 ``evcc`` 宿主共享库链接。

主要参数
~~~~~~~~

* ``--sdk-root DIR``（必填）：解压后的 EVAS SDK 根目录。
* ``--wheel FILE``：本地 FlagTree EVAS wheel（非 ``--check`` 模式必填）。
* ``--check``：只读校验已有安装，不重新安装 wheel（不可与 ``--wheel`` 同用）。
* ``--venv DIR``：已有 SDK venv（默认 ``$PWD/.flagtree/sdk/venv``）。
* ``--fc-bin DIR``：显式指定 ``fc-opt`` / ``fc-translate`` 目录（设置后不强制要求 ``epu`` 包）。

使用示例
~~~~~~~~

.. code-block:: bash

   # 将 wheel 部署到已准备好的 SDK 环境并验收
   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /path/to/evas-sdk \
     --venv /path/to/sdk-venv \
     --wheel dist/flagtree-*.whl

   # 仅检查现有环境（不安装）
   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root /path/to/evas-sdk \
     --venv /path/to/sdk-venv \
     --check

5. ``env_evas.sh`` — SDK 会话环境激活
--------------------------------------

必须使用 ``source`` 在 Bash 中加载，用于在当前终端或 CI shell 步骤中配置 EVAS SDK
工具链与动态库路径；重复 ``source`` 或切换 SDK 时会自动清理旧路径项，前置检查失败时
不会污染调用者的 ``PATH`` 与 shell 选项。

参数与环境变量
~~~~~~~~~~~~~~

* 位置参数：``SDK_ROOT [VENV_DIR] [FC_BIN_DIR]``。
* 导出变量：``EVAS_SDK_ROOT``、``FLAGTREE_BACKEND=evas``、``TRITON_BUILD_PROTON=OFF``、
  ``PYTHONNOUSERSITE=1``、``PATH``、``LD_LIBRARY_PATH``、``GLIBC_TUNABLES``（自动追加
  ``glibc.rtld.optional_static_tls=262144``，保留已有设置）。
* 透传变量：``EVAS_GCC_INSTALL_DIR``（按用户显式配置原样透传，不做自动探测）。

使用示例
~~~~~~~~

.. code-block:: bash

   source third_party/evas/scripts/env_evas.sh /path/to/evas-sdk /path/to/sdk-venv
   # 使用自定义 EvoFC 工具目录：
   source third_party/evas/scripts/env_evas.sh \
     /path/to/evas-sdk /path/to/sdk-venv /path/to/fc-tools

推荐 CI 与发布看护流程
----------------------

PR 宿主门禁（无 SDK Runner）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   set -euo pipefail
   # 1. 构建前提检查 + 可编辑构建（启用 triton-opt 与 lit）
   bash third_party/evas/scripts/build_flagtree_evas.sh --check
   bash third_party/evas/scripts/build_flagtree_evas.sh --editable
   # 2. 全量 MLIR lit + 宿主 pytest 回归
   bash third_party/evas/scripts/test_evas.sh --host --junit-dir .ci-reports

带 SDK 的每日回归门禁
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   set -euo pipefail
   bash third_party/evas/scripts/test_evas.sh --all \
     --rebuild \
     --sdk-root "$EVAS_SDK_ROOT" \
     --gcc-install-dir "${EVAS_GCC_INSTALL_DIR:-}" \
     --junit-dir .ci-reports

打包发布与部署验收门禁（CD）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   set -euo pipefail
   # 1. 在独立目录打出 Release wheel 并完成静态审计 + 隔离前端冒烟 + 真实 SDK ELF 冒烟
   TRITON_BUILD_DIR="$PWD/build-release" \
     bash third_party/evas/scripts/verify_release_evas.sh \
       --build-wheel \
       --wheel-dir "$PWD/dist" \
       --expected-version "$FLAGTREE_WHEEL_VERSION" \
       --sdk-root "$EVAS_SDK_ROOT" \
       --sdk-venv "$EVAS_SDK_VENV" \
       --gcc-install-dir "${EVAS_GCC_INSTALL_DIR:-}"
   # 2. 在验收环境中执行部署与宿主链接校验
   bash third_party/evas/scripts/deploy_evas.sh \
     --sdk-root "$EVAS_SDK_ROOT" \
     --venv "$EVAS_SDK_VENV" \
     --wheel "$PWD/dist"/flagtree-*.whl
