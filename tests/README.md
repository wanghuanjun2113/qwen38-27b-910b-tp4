# 测试

从仓库根目录运行。离线用例只需要已支持模型目录中的 `tokenizer.json` 和 `chat_template.jinja`、项目 Python 依赖与支持 C++17 的编译器。可通过 `PYTHON` 和 `CXX` 选择解释器和编译器。不要开启 Python 优化模式，部分设备探针使用断言。

```bash
export MODEL_DIR=/home/models/Qwen3.8-27B-W8A8
bash tests/run_tests.sh
bash tests/run_tests.sh --extended
```

- 默认执行 [单元测试](unit/) 与 [显式排序采样对照](operators/sampling.cpp)，不需要开放 NPU。
- 扩展模式使用临时本机 HTTP 服务和模拟设备返回，增加混批隔离、工具边界、异常注入与调度检查。脚本打印临时结果目录。配置了 ASCEND_HOME_PATH 的固定镜像还会编译并运行原生结果校验。
- 在线脚本使用 `./start.sh` 的默认前缀。自定义前缀时，在运行这些脚本的终端设置 `export API_PREFIX=/team/qwen`。测试旧路径时使用 `export API_PREFIX=''`。离线用例独立启动模拟服务，另行检查[启动选项](unit/test_launchers.py)、[八个路由及租户校验](unit/test_commercial.py)。
- [在线测试](integration/) 需要专用实例。工具测试依赖 OpenAI Python SDK。以下命令对应默认投机宽度上限 32、默认端口 19094、无租户密钥。参数 `--width` 仅记录服务配置。另有 `fanout.py` 会清空前缀目录，仅用于可信单租户的独立测试服务。

```bash
python3 tests/integration/live.py 19094 --vision
python3 tests/integration/live_tools.py --width 32
python3 tests/integration/reasoning_live.py --width 32
python3 tests/integration/rounds.py
```

[思考开关测试](integration/thinking_modes.py)会在本地服务上检查普通聊天、工具及 JSON 模板、错误参数和并发流式/非流式生成。用 `./start.sh` 或 `./start.sh --no-enable-thinking` 启动时执行 `python3 tests/integration/thinking_modes.py --port 19094`。用 `./start.sh --enable-thinking` 启动时给测试命令加 `--expect-thinking`。用例分别检查自然结束和 16 个 token 的思考上限，核对流式与非流式结果，不打印思考原文。

[思考通道回归](integration/reasoning_live.py) 以 OpenAI SDK 核对分离、隐藏、显式禁用、长度截断、混合批次及工具调用。启动逐词服务后改用 `--width 1` 记录配置。扩展离线测试还包含[已验证片段切分与异常标签检查](integration/reasoning_edges.py)及 [Markdown 代码边界](integration/reasoning_markdown.py)。验证脚本仅记录模型思考内容的长度与摘要。

## 生成控制和连接回收

默认测试还包括[全词表惩罚及约束对照](operators/controls.cpp)。单测覆盖真实 tokenizer 位图、草稿回滚、长度边界、慢读阻塞、断连和关闭时的设备访问。依赖见 [requirements.txt](../requirements.txt)。

以下在线脚本针对本机独立实例，需固定端口，运行时不得有其他业务流量。第一行覆盖两种输出方式、JSON、惩罚、思考预算与工具组合。第二行包含非法参数、文本补全和 32 路混合请求。最后一行主动断开 96 个连接，并在 `--slow` 指定的秒数内测试一个不读取响应的 TCP 客户端，建议在隔离测试时设 `WRITE_TIMEOUT=1 MAX_PENDING_CHUNKS=12` 启动实例。

```bash
python3 tests/integration/controls_live.py --width 32
python3 tests/integration/controls_contract.py
python3 tests/integration/client_lifecycle.py --slow 180
```

## 独立设备对照

[精度探针](accuracy/) 直接初始化引擎。须先停止同一组卡上的服务，在已映射独占 TP4 卡组的匹配镜像内运行。指定 MODEL_DIR、QWENINFER_HOME 和包含已生成分片的 CACHE_DIR。以下示例在容器源码根目录执行。

```bash
python3 -m tests.accuracy.sequential --tokens 145
python3 -m tests.accuracy.cross --limit 135 --extend 4096
python3 -m tests.accuracy.roundtrip --long
python3 -m tests.accuracy.sampling_live --count 96
python3 -m tests.accuracy.penalties
```

以上依次覆盖逐词与投机对照、混合批次、长前缀与图像、带采样的投机验证、真实全词表分数与独立排序参考对照。服务性能开发检查见 [benchmarks](../benchmarks/README.md)。

## 三级前缀缓存

[资源探测](unit/test_pool_resources.py)使用模拟的 procfs、cgroup 和挂载点。[缓存池测试](unit/test_kv_pool.py)使用真实调度器和临时文件，检查页与帧的字节内容、容量、跨租户隔离、损坏回退、短读写、取消、重载和失败回收。

[真机测试](integration/kv_pool.py)会重置前缀缓存，限专用空闲实例。第一个终端执行 `./start.sh --prefix-checkpoints 1 --dram-mib 320 --ssd-mib 1024`，第二个终端执行以下命令，端口按实际设置修改。

```bash
python3 tests/integration/kv_pool.py --port 19094
```

检查实际预填充数量、分层命中、作用域、投机分叉和固定种子采样。2K 请求会经过三层，8K 请求会绕过容量不足的 DRAM。容量公式与指标见[缓存池说明](../docs/kv_pool.md)。
