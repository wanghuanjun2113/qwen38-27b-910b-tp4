# QwenInfer

面向 **Qwen3.8-27B W8A8 和昇腾 910B4 TP4** 的推理框架。采用动态 INT8 权重和 BF16 KV，提供 OpenAI 风格的 Chat Completions 与文本补全接口。支持投机解码、前缀缓存、Top-K / Top-P / Temperature、图文输入和工具调用。

[安装与配置](docs/installation.md) · [架构](docs/architecture.md) · [API](docs/api.md) · [工具调用](docs/tool_calling.md) · [算子](operators/README.md) · [测试与性能](docs/performance.md) · [更新记录](CHANGELOG.md)

## 快速开始

准备 Linux ARM64 宿主机、4 张可用的 910B4、驱动、Docker 和匹配的 ModelSlim 动态 INT8 权重。使用完整 Git 克隆，默认从已校验的 ABI 57 产物安装，不需要本机安装 CANN 编译器。

```bash
git clone https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4.git
cd qwen38-27b-910b-tp4
./install.sh
./start.sh
```

首次启动输入权重目录的绝对路径，例如 `/home/models/Qwen3.8-27B-W8A8`。成功切片后自动记住。下次执行 `./start.sh` 即可复用。默认物理卡 4–7，端口 19094，KV 页数 6849，单请求输入和输出合计最多 131072 个 token，最多 32 个活动槽。实际并发总长度受页池容量限制。

在另一个终端检查服务并发出首个请求。API 别名沿用 `qwen3.6`。

```bash
curl -fsS http://127.0.0.1:19094/health
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

需要停止当前实例时，在仓库根目录执行 `./stop.sh`。服务只监听回环地址。匿名请求默认不跨请求复用前缀。多租户部署请先阅读[隔离选项](docs/installation.md)。

## 一键生成算子安装包

```bash
./build_ops.sh
bash dist/qweninfer-ops-910b4-aarch64.run --check
bash dist/qweninfer-ops-910b4-aarch64.run --list
```

默认复用固定版本的预编译算子。要从当前源码重新编译后打包，准备 CATLASS 头文件并运行 `CATLASS_ROOT=/data/catlass ./build_ops.sh --from-source`。输出为单文件安装包和 SHA256 校验文件。全量安装已包含算子，无需再次安装。

## 工程导航

| 目录 | 用途 |
|---|---|
| [qweninfer/](qweninfer/) | Python 服务、调度、模型适配、前缀缓存、权重处理与工具解析 |
| [csrc/](csrc/) | C++ 常驻执行器、模型前向计划、采样和图像缩放 |
| [operators/](operators/) | Triton、Ascend C、CATLASS 源码及一键编译与打包 |
| [configs/](configs/) · [docker/](docker/) · [scripts/](scripts/) | 默认参数、固定镜像、安装和运行管理 |
| [examples/](examples/) | 聊天、流式输出、采样、图片与工具调用 |
| [tests/](tests/) · [benchmarks/](benchmarks/) | 单元、集成、精度、算子验证和服务测速 |
| [docs/](docs/) | 使用、架构、开发与验证说明 |

## 验证状态

工程基于 C18，保留 ABI 57。历史 C18 的独立 L2 私有性能项未通过。本次目录调整只做限时工程验证，未重新判定完整性能与精度。代码来源和第三方声明见 [NOTICE](NOTICE.md) 与[算子许可](operators/LICENSES/)。
