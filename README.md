# Qwen3.8-27B · Ascend 910B4 TP4 · C18

C18 在 C17 上实现 OpenAI Chat Completions 工具调用。支持流式和非流式、工具选择、同一轮多个函数、乱序回填、多轮对话、带采样的投机解码以及逐词解码。工具实际运行在调用方。框架使用动态 INT8 W8A8、BF16 KV，原生 ABI 57 与 C17 相同。

**验收状态**　工具专项已通过。正式 L2 的私有性能项未通过，暂缓生产切换。公开性能及公开、私有精度在原定门槛内。详见[验证报告](release-c18/VALIDATION.md)。

[源码](candidates/18_tool_calling/) · [安装与升级](release-c18/README.md) · [工具协议](release-c18/docs/TOOL_CALLING.md) · [API](release-c18/docs/API.md) · [双端 SDK 对照](release-c18/evidence/tool-checks.csv) · [C17 及算子安装说明](C17.md)

## 在固定镜像中运行

服务端为 Linux ARM64、四张 910B4。默认使用 4–7 卡、CPU 0–127 及回环端口 19094。镜像、驱动、数据盘、前缀隔离与权重要求见[安装说明](release-c18/README.md)。安装脚本使用冻结的 C18 内包。开发修改需按[源码构建说明](candidates/18_tool_calling/README.md)重新构建。

```bash
cd release-c18
sha256sum -c SHA256SUMS
export C18_DATA=/data/q38-c18
export WEIGHTS_ROOT=/home/models
bash docker-run.sh check
bash docker-run.sh install
bash docker-run.sh start
```

在另一个有 OpenAI Python SDK 的终端，从仓库根目录运行[演示客户端](candidates/18_tool_calling/tools/tool_chat.py)。工具只读取内置的城市温度示例表。采用租户模式时，需要在客户端设置对应的 `OPENAI_API_KEY`。

```bash
python3 candidates/18_tool_calling/tools/tool_chat.py --stream
python3 candidates/18_tool_calling/tools/tool_chat.py --serial
```

## 实现和测试

- [tool_request.py](candidates/18_tool_calling/engine/tool_request.py) 校验函数、参数 Schema 和历史记录，按 ID 还原同轮回复顺序。
- [tool_parser.py](candidates/18_tool_calling/engine/tool_parser.py) 消费投机验证后提交的序列，将 Qwen 标签转换为结构化调用。每个请求独立管理增量、截断和错误。
- [server.py](candidates/18_tool_calling/engine/server.py) 返回 `message.tool_calls` 或按 `index` 拼接的 `delta.tool_calls`。调用方应等待完整的 `finish_reason=tool_calls` 并核验权限再执行。
- [离线检查](release-c18/tests/run-offline.sh)与 [OpenAI SDK 实机回归](release-c18/tests/live_tools.py)覆盖参数校验、分块、并行、混批、多轮和故障隔离。克隆后可在本地打开[可检索报告](release-c18/REPORT.html)。

## 版本边界

C17 的 `release/`、`candidates/17_guarded_state/` 和 `operators/` 保留原始内容。[C17 文档](C17.md)说明原版启动、算子编译、打包与回退。C18 使用独立的 `release-c18/` 和 `candidates/18_tool_calling/`，全量或增量安装都写入新目录。无需重新安装 C17 算子包。
