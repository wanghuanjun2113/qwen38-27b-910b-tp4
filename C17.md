# Qwen3.8-27B · Ascend 910B4 TP4

C17 是面向四张昇腾 910B4 的推理框架。Python 服务负责请求、调度与流式响应，四个 C++ 工作线程各驱动一张卡。框架直接调用 CANN、HCCL、FLA NPU 和 CATLASS。模型使用 ModelSlim 动态 INT8 W8A8 权重和 BF16 KV。

**验证状态**　C17 已通过定向功能回归和公开、私有精度检查。独立 L2 的私有性能项回退，暂缓生产切换。详见[独立判定](release/evidence/independent/L2.md)和[回归报告](release/VALIDATION.md)。

[源码](candidates/17_guarded_state/) · [架构与构建](candidates/17_guarded_state/README.md) · [安装与升级](release/README.md) · [API](release/docs/API.md) · [七档性能](release/evidence/independent/seven-report.md) · [C13 到 C17 的修复](release/docs/CHANGES.md)

## C17 算子包

[下载 .run](operators/qwen38-c17-ops-910b4-aarch64.run) · [SHA256](operators/qwen38-c17-ops-910b4-aarch64.run.sha256) · [算子清单](operators/C17-operators.csv) · [编译脚本](operators/build/compile.sh) · [打包脚本](operators/build/build.py) · [安装说明](operators/README.md) · [实测记录](operators/VALIDATION.md)

包内有 **50 个自定义算子入口**。38 个 Triton Ascend 入口编译成 90 个 `.o` 和一份 `index`，12 个 Ascend C / CATLASS 入口编译成 11 个 `.so`。14 个外部接口由镜像中的 CANN 和 FLA NPU 提供。C17 直接加载内核和共享库，安装器不写系统 OPP 目录。模型权重需另备。已装原 C17 全量包的实例自带相同算子，无须重复安装。

### 1. 准备环境

宿主机使用 Linux ARM64、Docker、昇腾驱动、Bash、Git、Python 3 及 GNU coreutils。本次宿主机打包使用 Python 3.11.6。编译和安装不占 NPU。启动服务另需 4 张空闲 910B4、`npu-smi`、`ss` 和约 40 GB 可用数据盘空间。使用 [release/IMAGE](release/IMAGE) 指定的 vLLM-Ascend 0.35.0rc1 镜像，容器内为 CANN 9.3.0.P253 和 Python 3.12.13。

首次使用需有私有仓库读取权限。下面各节均从仓库根目录执行。**直接使用预编译包时，完成本节后跳到第 4 节。**

```bash
git clone https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4.git
cd qwen38-27b-910b-tp4
docker image inspect "$(cat release/IMAGE)" >/dev/null 2>&1 || docker pull "$(cat release/IMAGE)"
(cd operators && sha256sum -c --quiet SHA256SUMS)
bash operators/qwen38-c17-ops-910b4-aarch64.run --check
bash operators/qwen38-c17-ops-910b4-aarch64.run --list
```

### 2. 从源码编译算子

只在需要重建内核时执行。使用 [CATLASS 固定版本](https://gitcode.com/cann/catlass/tree/4de8fe570a184d55f45787cdd807884458291297)。若已有该版本，直接将 `CATLASS_ROOT` 设为包含 `include/` 的源码根目录。

```bash
export CATLASS_ROOT="$PWD/out/catlass"
git init -q "$CATLASS_ROOT"
git -C "$CATLASS_ROOT" fetch --depth=1 https://gitcode.com/cann/catlass.git 4de8fe570a184d55f45787cdd807884458291297
git -C "$CATLASS_ROOT" checkout --detach FETCH_HEAD
bash operators/build/compile.sh out/c17-ops
(cd out/c17-ops && sha256sum -c --quiet BINARIES.sha256)
```

[compile.sh](operators/build/compile.sh) 只读挂载源码和头文件，先由 [Bisheng 编译脚本](candidates/17_guarded_state/native/catlass/compile.sh) 校验头文件树并生成 `lib/*.so`，再由 [Triton 编译器入口](candidates/17_guarded_state/ops/compile.py) 生成 `obj/*.o` 和 `obj/index`。可用 `BUILD_CPUS` 指定宿主机 CPU 集合。输出目录必须是新路径，重建时请更换路径并同步修改下一节的 `--compiled`。本步骤只编译算子，框架的 `core.so`、`plan.so` 和 `resize.so` 沿用仓库中的 ABI 57 版本。

### 3. 打包为单文件安装器

把第 2 节的编译输出传给 `--compiled`。脚本从编译目录读取全部 11 个库、90 个目标文件和索引。原始 C17 归档提供校验清单、许可与装配元数据。任一产物缺失或摘要不符都会中止，避免将其他版本误标为 C17。

```bash
pkg=qwen38-c17-ops-910b4-aarch64.run
python3 operators/build/build.py --compiled out/c17-ops \
  release/qwen38-910b4-tp4-17_guarded_state.tar.gz "out/$pkg"
(cd out && sha256sum -c "$pkg.sha256" && bash "$pkg" --check)
cmp "operators/$pkg" "out/$pkg"
```

生成 `out/qwen38-c17-ops-910b4-aarch64.run` 及同名 `.sha256` 文件。`cmp` 无输出且退出码为 0 表示和仓库内的原包逐字节一致。只想从发布归档复建时可跳过源码编译，按[归档复建说明](operators/README.md#从发布归档重新打包)省略 `--compiled`。

### 4. 安装并组装 C17

选用一条安装命令。默认使用仓库内的包。使用自己编译的包时，将命令换成下方注释行。将 `C17_DATA` 改为独立、可写的绝对路径，保留该目录供下次启动复用。

```bash
export C17_DATA=/data/q38-c17
bash operators/install.sh
# bash operators/install.sh out/qwen38-c17-ops-910b4-aarch64.run
```

[install.sh](operators/install.sh) 校验整包 SHA256，启动固定镜像并执行 `--with-c17` 和 `--verify`。`$C17_DATA/ops` 保存算子，`$C17_DATA/app` 为可启动的完整 C17，首次启动后 `$C17_DATA/state` 保存模型目录和分片。重复安装仅核对已有内容，文件不一致时停止。只需算子、无需服务时见[容器内独立安装](operators/README.md#在容器内安装)。

原有的 [C17 全量安装及 C13 升级流程](release/README.md) 仍然可用。若选择整包安装，在新目录中执行 `bash release/docker-run.sh check` 和 `bash release/docker-run.sh install` 即可，随后同样按第 5 节启动。

### 5. 启动和调用

使用第 4 节相同的 `C17_DATA`。将 `WEIGHTS_ROOT` 指向宿主机权重的父目录。非交互时可用 `export MODEL_DIR=/home/models/Qwen3.8-27B-W8A8` 指定完整目录。默认使用物理卡 4–7、CPU 0–127，服务监听 `127.0.0.1:19094`。

```bash
export C17_DATA=/data/q38-c17
export WEIGHTS_ROOT=/home/models
bash release/docker-run.sh start
```

首次启动时输入完整权重目录，例如 `/home/models/Qwen3.8-27B-W8A8`。首次准备需离线切片，后续自动复用。在另一个终端检查就绪状态并发送采样请求。

```bash
curl -fsS http://127.0.0.1:19094/health
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"给望远镜取三个名字。"}],"temperature":0.8,"top_k":40,"top_p":0.95,"seed":42,"max_tokens":80,"chat_template_kwargs":{"enable_thinking":false}}'
```

API 模型别名沿用 `qwen3.6`。默认 `temperature=0` 走贪心路径。正温度支持 Top-K、Top-P 和投机解码。单请求输入和输出合计上限为 131072 个 token，最多 32 个活动请求，共享 6849 页。并发能容纳的实际长度受页池限制。

匿名请求默认不共享前缀。可信单租户可以在启动前设置 `C17_SINGLE_TENANT=1`。多租户请使用外置的 `C17_TENANT_KEYS` 凭据文件。两种配置互斥，详见[缓存隔离与运行参数](release/README.md#租户及运行参数)。

## 代码入口

| 模块 | 功能 |
|---|---|
| [engine](candidates/17_guarded_state/engine/) | HTTP 服务、请求校验、调度、前缀缓存、采样参数及原生调用 |
| [native](candidates/17_guarded_state/native/) | TP4 执行器、计算图、注意力状态、投机验证和采样 |
| [ops](candidates/17_guarded_state/ops/) | Triton Ascend 算子及离线编译 |
| [tools](candidates/17_guarded_state/tools/) | 权重切片、构建、组件替换与开发环境启动 |
| [tests](candidates/17_guarded_state/tests/) | 单测、采样参考、逐词对照、缓存命中及分叉检查 |
| [operators](operators/) | C17 算子单文件包、源码编译、打包、独立安装与验证 |
| [release](release/) | C17 安装脚本、冻结运行时包、增量补丁和回归证据 |

`release/install.sh` 安装固定的 C17 包。修改源码后请按[开发构建说明](candidates/17_guarded_state/README.md#在-20002-构建和运行)重新构建。ABI 57 的 Python、core.so 和 plan.so 必须配套使用。代码来源和第三方许可见 [NOTICE](candidates/17_guarded_state/NOTICE.md) 与 [CATLASS 许可](candidates/17_guarded_state/native/catlass/LICENSES/)。

## 验证

服务正常启动后可在隔离测试实例运行 `python3 release/tests/smoke.py`。该脚本会清空前缀缓存，不能用于生产实例或共享租户服务。更多说明见[源码重建实测](operators/VALIDATION.md#从源码重建并启动)。

从仓库根目录执行以下命令可校验源码和安装包。测试流程见[功能回归与复现](release/docs/REGRESSION.md)。克隆后可用浏览器打开 [release/REPORT.html](release/REPORT.html)，离线检索 562 条功能观测。

```bash
(cd candidates/17_guarded_state && sha256sum -c --quiet SHA256SUMS)
(cd release && sha256sum -c --quiet SHA256SUMS)
```

C17 与 C13 的七档 AISBench 公开对照共 184 条回复，文本逐条一致。性能数据按单轮观察记录，完整均值与 P95 见[七档 CSV](release/evidence/independent/seven.csv)。仓库提供源码、预编译库、算子、安装包及回归记录，权重、运行时分片、租户凭据与盲测样本均需独立保管。
