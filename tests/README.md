# 测试

从仓库根目录运行。离线用例只需要已支持模型目录中的 `tokenizer.json` 和 `chat_template.jinja`、项目 Python 依赖与支持 C++17 的编译器。可通过 `PYTHON` 和 `CXX` 选择解释器和编译器。不要开启 Python 优化模式，部分设备探针使用断言。

```bash
export MODEL_DIR=/home/models/Qwen3.8-27B-W8A8
bash tests/run_tests.sh
bash tests/run_tests.sh --extended
```

- 默认执行 [单元测试](unit/) 与 [显式排序采样对照](operators/sampling.cpp)，不需要开放 NPU。
- 扩展模式使用临时本机 HTTP 服务和模拟设备返回，增加混批隔离、工具边界、异常注入与调度检查。脚本打印临时结果目录。配置了 ASCEND_HOME_PATH 的固定镜像还会编译并运行原生结果校验。
- [在线测试](integration/) 需要专用实例。工具测试依赖 OpenAI Python SDK。以下命令对应默认投机宽度上限 32、默认端口 19094、无租户密钥。参数 `--width` 仅记录服务配置。另有 `fanout.py` 会清空前缀目录，仅用于可信单租户的独立测试服务。

```bash
python3 tests/integration/live.py 19094 --vision
python3 tests/integration/live_tools.py --width 32
python3 tests/integration/reasoning_live.py --width 32
python3 tests/integration/rounds.py
```

[思考通道回归](integration/reasoning_live.py) 以 OpenAI SDK 核对分离、隐藏、显式禁用、长度截断、混合批次及工具调用。启动逐词服务后改用 `--width 1` 记录配置。扩展离线测试还包含[已验证片段切分与异常标签检查](integration/reasoning_edges.py)及 [Markdown 代码边界](integration/reasoning_markdown.py)。验证脚本仅记录模型思考内容的长度与摘要。

## 独立设备对照

[精度探针](accuracy/) 直接初始化引擎。须先停止同一组卡上的服务，在已映射独占 TP4 卡组的匹配镜像内运行。指定 MODEL_DIR、QWENINFER_HOME 和包含已生成分片的 CACHE_DIR。以下示例在容器源码根目录执行。

```bash
python3 -m tests.accuracy.sequential --tokens 145
python3 -m tests.accuracy.cross --limit 135 --extend 4096
python3 -m tests.accuracy.roundtrip --long
python3 -m tests.accuracy.sampling_live --count 96
```

以上依次覆盖逐词与投机对照、混合批次、长前缀与图像、带采样的投机验证。服务性能开发检查见 [benchmarks](../benchmarks/README.md)。
