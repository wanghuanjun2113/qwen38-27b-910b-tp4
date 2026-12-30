# Qwen3.8-27B · Ascend 910B4 TP4

C17 是面向四张昇腾 910B4 的推理框架。Python 服务负责请求、调度与流式响应，四个 C++ 工作线程各驱动一张卡。框架直接调用 CANN、HCCL、FLA NPU 和 CATLASS。模型使用 ModelSlim 动态 INT8 W8A8 权重和 BF16 KV。

**验证状态**　C17 已通过定向功能回归和公开、私有精度检查。独立 L2 的私有性能项回退，暂缓生产切换。详见[独立判定](release/evidence/independent/L2.md)和[回归报告](release/VALIDATION.md)。

[源码](candidates/17_guarded_state/) · [架构与构建](candidates/17_guarded_state/README.md) · [安装与升级](release/README.md) · [API](release/docs/API.md) · [七档性能](release/evidence/independent/seven-report.md) · [C13 到 C17 的修复](release/docs/CHANGES.md)

## 快速启动

在 Linux ARM64 服务器上准备 Docker、匹配的昇腾驱动、四张空闲 910B4，以及 Qwen3.8-27B-W8A8 动态 INT8 权重。固定镜像为 vLLM-Ascend 0.35.0rc1，内含 CANN 9.3.0.P253。镜像按[摘要](release/IMAGE)校验。以下命令在仓库根目录执行，按机器实际情况设置数据目录和权重父目录。

```bash
cd release
sha256sum -c SHA256SUMS
export C17_DATA=/data/q38-c17
export WEIGHTS_ROOT=/home/models
bash docker-run.sh check
bash docker-run.sh install
bash docker-run.sh start
```

首次启动时输入完整权重目录，例如 `/home/models/Qwen3.8-27B-W8A8`。首次准备需额外的离线切片时间和约 40 GB 数据盘空间。后续沿用同一个 `C17_DATA` 即可复用路径和分片。默认使用物理卡 4–7、CPU 0–127，监听 `127.0.0.1:19094`。在另一个终端检查就绪状态。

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
| [release](release/) | C17 安装脚本、冻结运行时包、增量补丁和回归证据 |

`release/install.sh` 安装固定的 C17 包。修改源码后请按[开发构建说明](candidates/17_guarded_state/README.md#在-20002-构建和运行)重新构建。ABI 57 的 Python、core.so 和 plan.so 必须配套使用。代码来源和第三方许可见 [NOTICE](candidates/17_guarded_state/NOTICE.md) 与 [CATLASS 许可](candidates/17_guarded_state/native/catlass/LICENSES/)。

## 验证

从仓库根目录执行以下命令可校验源码和安装包。测试流程见[功能回归与复现](release/docs/REGRESSION.md)。克隆后可用浏览器打开 [release/REPORT.html](release/REPORT.html)，离线检索 562 条功能观测。

```bash
(cd candidates/17_guarded_state && sha256sum -c --quiet SHA256SUMS)
(cd release && sha256sum -c --quiet SHA256SUMS)
```

C17 与 C13 的七档 AISBench 公开对照共 184 条回复，文本逐条一致。性能数据按单轮观察记录，完整均值与 P95 见[七档 CSV](release/evidence/independent/seven.csv)。仓库仅包含运行所需的预编译库、算子和代码相关材料，权重、运行时分片、租户凭据与盲测样本均需独立保管。
