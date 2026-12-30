# Qwen3.8 27B · 910B4 TP4 · C18 工具调用版

自有执行器面向固定的 ModelSlim 动态 INT8 权重。主进程用 Python 处理请求并分配页，四个 C++ 线程各驱动一张 NPU。服务不调用 vLLM 的模型、调度器或推理进程。离线用 PyTorch 生成旋转位置表，用 Triton Ascend 编译向量算子。运行期使用 CANN、HCCL、FLA NPU 和 CATLASS。输入图片需要缩放时按需载入 [ATen CPU 插件](native/resize.cpp)，以复用参考处理器的像素舍入方式。

## C18 · OpenAI Chat Completions 工具调用

[请求规范化](engine/tool_request.py)校验函数、工具选择、Schema 和历史记录。[服务入口](engine/server.py)把工具定义交给 [Qwen 模板](engine/frontend.py)。[Queue.commit](engine/schedule.py) 先检查目标模型验证结果并处理 EOS、长度限制，[工具解析器](engine/tool_parser.py) 只消费这些已确认 token。普通请求仍使用原解码器。C17 的原生 ABI 57、算子、采样、投机接受与状态回放均保持原样。

- `POST /v1/chat/completions` 支持 `tools`、`tool_choice` 的 `none`、`auto`、`required`、命名选择及 `allowed_tools` 子集，支持 `parallel_tool_calls`、多轮消息和 SSE。`/tokenize` 使用相同的规范化、模板和强制前缀。`/v1/completions` 只接受普通补全。
- 工具开启时默认 `enable_thinking=false`，可在 `chat_template_kwargs` 显式打开。默认 `parallel_tool_calls=true`。无工具时沿用模型原模板。按名称指定时只保留目标工具。关闭思考时，强制调用的结构前缀进入真实模型输入、前缀缓存键和提示词用量。
- 非流式调用返回 `message.tool_calls` 和 `finish_reason="tool_calls"`。每项的 `function.arguments` 为 JSON 字符串。流式先返回调用索引、唯一 ID、名称，再按完整参数增量发送 JSON 片段，最后确认完成。只有收到完整成功终态后才能执行工具。客户端负责业务鉴权、参数复核与执行，服务不执行外部动作。
- 多轮回传原助手消息以及每个 `role=tool` 结果。用 `tool_call_id` 关联，允许乱序回填。不存在的、重复的或缺失的 ID 返回 400。第三方工具结果需要由调用方自行评估可信度。
- `strict:true` 通过 JSON Schema 检查最终参数。严格对象须声明全部字段必填，并关闭额外字段。支持本地引用，不解析网络引用。模型生成无效调用时，非流式返回 502，已开启的流明确报错并结束。触及输出上限而结构不完整时，结束原因为 `length`。没有做逐 token 语法掩码，不能承诺模型始终生成符合 Schema 的内容。
- 兼容 `type=custom` 的自由文本输入。自定义文法、旧式 `functions/function_call`、服务端工具执行和 Responses API 不在本接口范围内。工具生成不与 `logprobs` 组合使用。固定镜像包含 `jsonschema 4.26.0`，仅在请求工具时加载。客户端示例使用镜像内的 OpenAI Python SDK。

[本地工具示例](tools/tool_chat.py) 只查询固定演示表，无外部副作用。服务已启动时，从本源码目录的客户端执行以下命令。采用租户模式时请在客户端进程设置 `OPENAI_API_KEY`。

```bash
python3 tools/tool_chat.py
python3 tools/tool_chat.py --stream
python3 tools/tool_chat.py --serial
```

[请求单测](tests/test_tool_request.py)、[切分测试](tests/test_tool_parser.py)和 [HTTP 回归](tests/test_tool_api.py) 在 `MODEL_DIR` 指向相同版本的本地分词器目录时可离线执行。

## 继承自 C17 的服务修复

C17 从 C13 的 6849 页版独立构建，保留原采样算法、KV 分配器、模型、量化、图形状和投机宽度。原生输出增加每行实际回放终点，ABI 从 54 升至 57。必须同时更新 Python、core.so 和 plan.so，不应在 C13 热加载本版计划。安装到新目录，保留旧目录以便回退。

C17 保留 C16 的接口与生成保护。输入和输出标记通过同一条有序传输下发。回传区域在每轮单独初始化，采样回写不复用该区域。只在四线程同步提交期间借用输入，实际回放终点、连续区间和终止位置的核验继续执行。

为处理 C16 实测回退，Model::pipeline 在每个 rank 复用通信流与四个事件。主流等待最后一次有序交换的事件，Worker::step 返回前仍同步主流。线性注意力在同一层的相邻分段间传递未转置的 FP32 结果，检查点与末段仍按原顺序写回。临时数据只在预填充步骤内存活。每个活动槽的投机状态仍只保留一份。不限 K 或大 K 的 Histogram 记录每个分数首次出现的词 ID，只有抽中较晚的同分词时才重新扫描。排序、概率及随机数算法均维持原实现。

### 缓存及租户边界

默认匿名模式不跨请求复用前缀。对外仍只监听回环地址。单租户与多租户模式互斥。

- 受信任的独占实例可使用 `--single-tenant`。只在同一用户标签、盐、图像和兼容的数值路径中共享相同的 token 前缀。请勿把这一模式直接开放给多个租户。
- `--tenant-keys /run/secrets/c18-tenants.json` 从只读 JSON 加载 Bearer 密钥到租户名的映射。每个键使用独立随机密钥。轮换时可将两个键映射到同一租户。重启服务使文件变更生效。生成和分词要求 `Authorization: Bearer <密钥>`。缺少凭据或凭据错误返回 401。禁止全局缓存重置并返回 403。不要将密钥写到命令行参数、请求正文或日志。
- 模型服务不从 user 或 cache_salt 推断租户。它们只能在认证得到的命名空间内进一步划分缓存。多个租户不得共用同一凭据。生产网关仍需处理 TLS、限流、鉴权和管理端口访问。

### 请求和错误契约

[协议校验](engine/protocol.py)先验证路由、字段、类型、模板选项和采样边界，再进入推理队列。/tokenize 同样验证原始 token 数组。只支持单个输入、n=1。未支持的选项包括 logit_bias、stop_token_ids、响应格式和各类惩罚，明确拒绝并返回 400。传入布尔值请使用 JSON true 或 false，不能用字符串代替。

- `--max-inflight 64` 约束请求处理总量，包含分词、活动、等待、热更期间暂存和正在发送的调用，达到限额返回 429。32 仍为活动槽上限。取消时立即摘除尚未入场的等待项。`--queue-timeout 60` 以秒为单位约束入队后等待调度或热更新的时间。非流式超时返回 504，已建立的 SSE 发送错误终态。
- `GET /live` 表示服务进程及驱动任务存活。`GET /health` 表示就绪，驱动异常、热更新、满载或单步超过 `--health-timeout 10` 秒未返回时响应 503。超时是就绪阈值，不会主动中断长预填充。服务恢复推进后重新就绪。可按硬件的合法最长单步时间调整。
- 生成错误返回 HTTP 500，已开启的流尽力发送 error、finish_reason=error 和一次 [DONE]。原生不可恢复的故障通过管道通知 HTTP 进程，保留 2 秒退出窗口。硬终止、主机掉电和网络故障仍可能导致不完整流。客户端须拒绝缺少结束标志或带错误事件的内容。
- 词表解码按 ByteLevel 编码用增量 UTF-8 解码器，结束时刷新残余字节，残缺码点使用替换字符。停止词按最早完成的匹配截断，同位置完成时取最长。usage 统计至终止词完成的 token，含终止词，不含同轮多出的投机 token。

### 采样接口

支持 /v1/chat/completions、/v1/completions、流式和非流式。每条请求独立选择参数。仍只支持 n=1。

| 字段 | 默认 | 语义 |
|---|---|---|
| `temperature` | 0 | 非负有限数。0 使用原贪心路径，正数对分数做温度缩放 |
| `top_k` 或 `topK` | -1 | -1 或 0 表示不截断，正整数 1 到 248077。1 走贪心 |
| `top_p` 或 `topP` | 1 | 大于 0 且不超过 1。保留累计概率首次达到 p 的最短前缀 |
| `seed` | 自动 | 可选有符号 64 位整数。相同输入、分数、参数和种子使用相同抽样位置。省略时为每个采样请求生成新种子 |

同一选项的两种拼写只传一种。非法参数返回 400。先从有效词表取 Top-K，同分按 ID 升序。对入选分数做温度缩放和归一化，再做 Top-P，在剩余集合重新归一化采样。`logprobs` 保留原接口的原始模型分数口径，仅支持单 token 非流式响应，不能直接当作截断后的概率。

```bash
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"给望远镜取三个名字。"}],"temperature":0.8,"top_k":40,"top_p":0.95,"seed":42,"max_tokens":80,"chat_template_kwargs":{"enable_thinking":false}}'
```

### 解码与性能

1. [Sampling.parse](engine/schedule.py) 将选项附到请求。[prepare](engine/native.py) 按本步实际顺序传递参数及已输出长度。计数式 SplitMix64 用请求种子和输出位置产生随机数，拒绝的草稿位置不消耗后续随机数。批次重排和切换缓存不会共享随机数状态。
2. [Model::forward](native/plan.cpp) 保留确定性 MTP 和历史草稿。每个位置从**目标分布**独立抽词。与下一个草稿匹配时继续，首次不符时发出该次抽样并丢弃后续位置。匹配概率正是该草稿的目标概率，失配后的条件分布正是排除草稿的目标分布。全匹配时还有一个目标词。[accept](ops/routes.py) 与单份线性状态回放沿用原路径。
3. [Group::sample](native/core.cpp) 保证四卡消费同一组结果。纯贪心批仍使用原单图，采样批在输出头后分两段回放。只在目标头采样，草稿头维持贪心。激活的采样请求均满足 K≤64 时，[sample_keys](ops/routes.py) 将 BF16 分数和分片内 ID 打包为有序键，每卡仅回传本地最优 64 个。全局 Top-K 必在四份候选之内。每个验证位置四卡合计由 496640 B 缩至 1024 B。
4. 存在不限 K 或大 K 时，[Histogram](native/sampling.hpp) 按 BF16 有序编码计数，对每种分数只求一次指数，按相同规则处理同分和核采样边界。有效词表为 248077，排除填充的 243 行。高温或低接受率时，投机可能比逐词更慢。纯贪心批和混合批的耗时需要分开看。
5. 复测须独占四卡。`--width 1` 关闭投机，`--eager` 关闭图回放。对照时在容器内设置 `C12_FULL_SAMPLING=1` 可强制走全词表回传。以下命令在已准备分片、设置好 src 和 GPUS 且服务停止后在宿主执行。

```bash
bash "$src/tools/device.sh" env PYTHONPATH=/engine python3 -Bu tests/sampling_live.py --count 128
bash "$src/tools/device.sh" env PYTHONPATH=/engine python3 -Bu tests/sampling_live.py --perf --paired --count 128 --batches 4,16 --ks 40,0
```

[主机参考](tests/sampling.cpp)可用 C++17 编译运行。[设备有序键测试](tests/sample_keys.cpp)在镜像内用 `bash native/build.sh tickets ../tests/sample_keys.cpp` 编译后运行 `build/tickets`，要求 /cache/obj 和设备均可见。开发自测与独立验收分开，计时口径与结果见外层验证记录。

## 入口与状态

[原生运行时](native/core.cpp)常驻权重、KV 和通信域。[前向计划](native/plan.cpp)组织算子、流及依赖关系，[调度策略](engine/policy.py)选择批内验证宽度。修改这两类逻辑可以保留设备端状态，分别用下文的替换命令加载。


| 调试位置 | 作用 |
| --- | --- |
| [Service.generate 与 Service.drive](engine/server.py) | 管理 HTTP、分词和 SSE，处理断开、排空与版本切换。每个执行步骤只提交一次。 |
| [Queue.schedule 与 Queue.commit](engine/schedule.py) | 管理 32 个请求槽、128-token 页、输入分块、草稿接受数和终止条件。仅提交验证通过的连续前缀及纠正词。 |
| [Runtime.run 与 Runtime.reload](engine/native.py) | 将请求进度写入固定输入结构。按内容摘要载入本地构建的模块，检查探针后提交或恢复。 |
| [Group::submit 与 Worker::step](native/core.cpp) | 单一协调器唤醒四个常驻线程，按相同顺序执行各 rank 的计算和 HCCL 通信。任一设备致命错误会停止整个进程。 |
| [Weights::load 与 State::setup](native/state.hpp) | 直接 I/O 将离线分片分窗上卡。四个 rank 分别保留权重、注意力页、卷积历史与 FP32 递推状态。 |
| [Model::forward 与 Model::network](native/plan.cpp) | 64 层主干，每四层中前三层为 GDN，第四层为全注意力。内置单层 MTP 生成草稿，按各请求的生成参数选择目标 token。 |
| [Graph::play 与 Attention::launch](native/math.hpp) | 解码按批量、两组的验证宽度与行数捕图。每个 rank 保存最近 92 个形状。回放和参数更新使用不同的流。调用 CANN 动态注意力时，用外部事件等待更新。长上下文自定义算子直接读取设备上的长度与页表。 |
| [prepare_images](engine/vision.py) 与 [Visual::encode](native/vision.hpp) | 校验图片来源、展开视觉 token、构造交错三轴坐标，用第一张逻辑卡执行原权重的 27 层视觉编码器。 |

每张卡的 BF16 KV 包括 16 层目标和 1 层 MTP，每个 token 共 17 × 2 × 256 × 2 = 17408 字节。发布版默认 6849 页共 876672 个物理位置，另有投机验证末尾和对齐开销。每条序列输入和输出合计最多 131072 个位置，最多同时维护 32 个活动槽。按提示词、投机越界裕量和一页增长量申请，接近页边界再扩页。按独占尾部的最大页数保留完成所需的空闲预算，耗尽时其余请求可以等待。32 条同时满 128K 要求每卡至少 68 GiB KV，超过这台机器的单卡 32 GiB HBM。

## 在 20002 构建和运行

如使用预编译归档，先在只放置该归档及同名校验文件的目录执行以下命令。确认解压目标尚不存在，以免覆盖正在使用的工作副本。

```bash
set -e
bundle=qwen38-910b4-tp4-18_tool_calling.tar.gz
sha256sum -c "$bundle.sha256"
test ! -e qwen38_tp4_18_tool_calling
tar -xzf "$bundle"
cd qwen38_tp4_18_tool_calling
sha256sum --quiet -c CHECKSUMS
```

使用同一台 910B4 主机的 Docker 和 vLLM-Ascend 0.35.0rc1 镜像。宿主只需 Bash、Python 3 和 docker 命令。必须保留任务根、candidates、候选三层目录。以下命令从任务根执行。按用户要求仅用物理 4–7 卡，CPU 绑定 0–127。监听回环地址 19094。运行前脚本会检查端口、进程和每张卡的锁。需要本地图片时另行设置 MEDIA_ROOT 的绝对路径，仅该目录只读挂载。内嵌 data URI 无须挂目录。

```bash
src=$PWD/candidates/18_tool_calling
export MODEL_DIR=/home/models/Qwen3.8-27B-W8A8
export GPUS=4,5,6,7
export PORT=19094
bash "$src/tools/start.sh"
# 受信任单租户需要缓存时改用以下入口
# bash "$src/tools/start.sh" python3 -Bu -m engine --port "$PORT" --single-tenant
```

[启动脚本](tools/start.sh)在首次解压、还未切片时校验 CHECKSUMS，直接复用编译产物生成权重分片。后续启动跳过准备。无预编译包时，[离线入口](tools/offline.sh)将专属缓存放在任务根的 `cache/18_tool_calling/`，可用 CACHE_DIR 显式指定准备和服务共用的绝对路径。镜像与切片均存在时直接运行最后一行。替换原始权重时请用新的空缓存。运行时校验模型配置、分词器摘要、分片布局及大小。服务启动时不会完整扫描约 31 GB 文件。随附针对该版本和芯片编译的 `native/catlass/w8.so`、`small.so`、`rendezvous.so`、`project.so`、`swiglu.so`、`chain.so`、`decode.so`、`prompt.so`、`collected.so`、`join.so` 和 `words.so`。如需从源码编译，在同一 ARM64 镜像内设置 CATLASS_ROOT 指向 CATLASS 4de8fe570a 后运行 `bash native/catlass/compile.sh`，脚本核对头文件树摘要。其他二进制可用 [prepare.sh](tools/prepare.sh) 一次生成。

```bash
curl -s http://127.0.0.1:19094/health
curl -s http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"2+2 等于几？只回复数字。"}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 前缀缓存与投机回放

在显式单租户或租户鉴权模式下默认启用前缀缓存。服务用 [PrefixCache](engine/prefix.py) 管理最多 16 个只读前缀，按最近使用次序淘汰。启动参数 `--prefix-checkpoints N` 设定上限，`--no-enable-prefix-caching` 或上限 0 会关闭。检查点落在完整页边界。最后一页有待计算的输入时，单独分开线性注意力的扫描，在原始前向中保存检查点。缓存会为已排队的请求和最近保留的分支寻找共同切点。如果首次分叉时缺少对应的线性状态，就在该次计算中补建检查点，供后续复用。选择最长可用检查点，始终留至少一个输入 token 现场计算。短于一页或没有对应检查点的共同片段会重新计算。全注意力和前馈层沿用请求原有的计算形状。只计算末段时可能存在额外的矩阵补齐与通信开销，注意力、卷积和线性状态只处理实际位置。

复用还要求兼容的数值路径。对当前 910B4 和镜像，长度 256–819 的请求为一组，长度至少 2048 的请求为一组。长度 129–255 和 820–2047 的请求暂时要求提示词总长度也相同。前者短矩阵可能更换实现，后者 HCCL 对超过 8 MiB 的张量按总行数选择不同的 BF16 归约片段。跨组时重新预填充。对于连续的短后缀，[前向实现](native/plan.cpp)保留原来四卡相加的顺序、量化分支和末层归一化。

[Queue.schedule](engine/schedule.py) 在比较完全相等的 token ID 前缀、图片内容与布局时也检查请求字段 `cache_salt`。命名空间取自服务端租户和用户标签。相同租户、用户以及盐才可复用。分块预填充的检查点在有效首词产生前保持私有，失败和取消时丢弃未确认的帧。检查点未保存生成的答案。保留共享 KV 页时计入引用，若 MTP 所用的后继词不同，私有复制最后一页并只重算边界的 MTP 行。其余状态由[每卡运行时](native/state.hpp)恢复。只有四个 rank 同步完成后才发布新检查点。切换组件时清空目录，服务空闲时也可手动清空。

每个活动槽每层只有一份可写的 FP32 主状态，32 槽合计每卡 1152 MiB，另有短卷积 22.5 MiB。每个跨请求只读检查点额外占 38496384 字节。16 个共 587.41 MiB。解码临时数据复用已有工作区，最大批宽组合下占用 642 MiB，包含更新量和卷积候选。下一个步骤可覆盖全部临时数据。

```bash
curl -fsS -X POST "http://127.0.0.1:$PORT/reset_prefix_cache"
curl -fsS "http://127.0.0.1:$PORT/metrics" | grep -E 'prefix|prefill|replayed|bytes_per_rank'
```

多租户模式禁用全局清空。其他模式下忙时清空返回 409，已累计的计数不会归零。回复中的 `usage.prompt_tokens_details.cached_tokens` 为该请求跳过的位置数。逻辑输入与实际计算量分别见 `vllm:prompt_tokens_total` 和 `engine:prefill_tokens_total`。`vllm:prefix_cache_hits_total` 与 `vllm:prefix_cache_queries_total` 均以 token 计。[并发检查](tests/fanout.py)在已启动的开发服务上运行。传入端口号即可检查 32 条不同请求共享前缀时的输出及盐值隔离。该脚本会清空前缀目录。[实卡对照](tests/roundtrip.py)比较重用、分叉与冷算，附加 `--long` 检查超过 64K 和接近 128K 的输入。测试需独占同一组四卡。

若要在已准备分片的工作副本上复核，先停止占用同一组卡的本任务服务，再从下方脚本启动。第二行复算原有路径、首次填充、再次命中、两条分叉以及故意错误的投机提案，逐值对比首词完整分数和后续 token。第三行对比批内换位和跨页生成。最后一行以逐词解码为参照，覆盖 4096 位置附近的变长接受和拒绝。调度与 HTTP 单测在目标镜像中的候选目录运行。

```bash
export CACHE_DIR="$PWD/cache/18_tool_calling"
bash "$src/tools/device.sh" env PYTHONPATH=/engine python3 -B tests/roundtrip.py --long
bash "$src/tools/device.sh" env PYTHONPATH=/engine python3 -B tests/cross.py --extend 4096 --limit 180
bash "$src/tools/device.sh" env PYTHONPATH=/engine python3 -B tests/sequential.py
```

## 执行计划

1. [Model::pipeline](native/plan.cpp) 将长提示词按两段交错处理。[各卡的三条 SDMA 流](native/direct.hpp)把 BF16 贡献写到各行的归属卡，[归约和量化](native/catlass/collected.cpp)在拥有残差的卡上执行。临时通信缓冲复用已有激活区的前 288 MiB。末层为所有位置写入 K 和 V，只有最后一块末尾 1024 个位置还需要经过该层的注意力和前馈网络。每个保留的查询都能访问完整因果历史。更早位置的归一化特征只用于初始化辅助 MTP 的缓存。
2. [Model::gdn](native/plan.cpp) 将预填充中的 β 舍入到 BF16。达到 1024 行时采用 FLA 的 Prepare。64 行对齐时，用 [scan_output](native/catlass/chain.cpp) 同时计算递推状态及对应输出。每个头占一个 Cube 和两颗向量核。非对齐尾段使用 ChunkFwdH 和 ChunkFwdO。[通道维输出处理](ops/blocks.py)将 BNSD 输出写回 token 顺序。
3. [verify_tile](native/catlass/project.cpp) 在向量核的片上缓冲中保留每个头的 64 行，逐位置按 FP32 衰减、键投影、校正和查询投影的顺序算出结果。验证期间全局主状态只读，保存每个位置的衰减、共享键与校正向量。目标头确认接受数后，[replay_accepted](native/catlass/project.cpp) 将接受的更新按原序回放到唯一可写主状态，短卷积只提交对应的三行。宽度 1 的[卷积](ops/blocks.py)复用宽度 2 的求和顺序，只读取有效上下文并且只发布实际行。CPU 递推对照见 [replay.cpp](tests/replay.cpp)，与逐词生成的对照见 [sequential.py](tests/sequential.py)。
4. [预填充](native/catlass/prompt.cpp)在每个立方核上处理 32 个连续时间位置、每个位置 6 个查询头，两组各 96 行共享 K/V 页。每次合入最多四页，每个头和位置的归一化独立计算。[投影](ops/blocks.py)在写入对应 Q 时乘以精确的 1/16，K 和 V 不缩放。起点不对齐或小块仍调用 CANN 分页注意力并在其中应用缩放。
5. [解码](native/catlass/decode.cpp) 以每条请求自身的已提交长度决定分段。不到 4096 个位置用单段，从 4096 开始按逻辑页号模 5 分为五段，以 FP32 合并归一化因子和输出。长历史中，至少 4 路且大组验证宽度超过 16 时，两组查询可以共用片上 K、V 读取，因果掩码和归一化仍按各自位置计算。到达切换位置时，[accept](ops/routes.py) 只推进到边界，余下提案留待下一步重新核验。这个切换点由 [ranges.hpp](native/catlass/ranges.hpp) 定义。[Worker::step](native/core.cpp) 用批内最大长度是否过界做图键的一部分。使用固定分块的 [BF16 输出头](native/catlass/words.cpp) 对主干解码的所有词打分。
6. [草稿分支](native/plan.cpp)在小批量从持有嵌入行的卡直接读词向量，按输出列切分 MTP 输入投影。仅辅助分支在投机时使用缩短的[块表](ops/routes.py)。历史超过 32 个整页时，保留最初两页、最近 30 个整页、当前页及本轮新位置。预填充只为该分支后续会读取的位置计算 MTP 的 K/V，依照原始逻辑位置落页。主干 16 层全注意力始终覆盖完整因果历史。

7. [大矩阵分块](native/catlass/retained.hpp)在长输入中将相邻输出列交给同一核。每个点积先使用仍在 L1 内的输入块，再按环形顺序读完其余块。K 的起点按核错开，INT32 点积保留全部项。[小矩阵](native/catlass/small.cpp)对部分投影按 16 列均分任务，FFN 上投影采用一次性读取的缓存提示。

## 验证与替换

[调度策略](engine/policy.py)让解码在有预填充任务时至少每两个步骤推进一次。默认按 16384 分块，剩余长度不超过 18432 时作为同一块计算。纯采样批常规验证宽度为 4，贪心和混合批为 7，均含种子。最多八条活跃解码请求时，命中本请求最近 10 个 token 后缀的行可以扩展到 32 个位置。9–16 条请求时，若命中数达到当前批量的四分之一向下取整，选取相应数量的行用宽度 16，其余用宽度 5，纯采样批最多为 4。全部命中时直接验证 32 个位置。其他提议由单层 MTP 产生，使用 [65536 个候选 ID](tools/draft_pack.py)，取 ID 区间 [0,40448)、[95712,120288)、[247808,248320)。中间区间覆盖了分词器中的一批常用中文词组，最后区间含控制符和模型补齐位。所有输出均经目标模型原始完整 BF16 输出头逐位置贪心验证。未命中的尾部不提交。

[Model::distributed](native/plan.cpp) 让四个 rank 将各行的 BF16 贡献送到该行所属的 rank。[解码归约](ops/partition.py)以 FP32 计算 (a+b)+(c+d)，在相加残差前将四项总和舍入一次到 BF16。归属 rank 更新残差并执行 RMS 归一化和动态量化，向其余 rank 分发 INT8 和尺度，末层发送 BF16。线性注意力先在片上按接受顺序递推，[门控和量化](native/catlass/join.cpp)直接处理验证位置的输出。两次写入阶段分别由[设备屏障](native/catlass/rendezvous.cpp)确认完成。主干逐位置验证与多位置验证统一使用这一算术路径。机器必须支持四卡双向点对点访问。启动、MTP、末层汇聚等步骤仍使用 HCCL。

默认启动时探测普通、跨页和拒绝路径，并预热 90 个贪心解码形状。常规短历史覆盖 1–32 路，另预热 1–4 路长历史的常规与混合宽度。长历史使用真实的 4096 以上位置，走与在线请求相同的注意力分支。其余形状首次使用时捕获。四线程在新图捕获完毕后再开始回放。输入和回传缓冲使用固定页内存。需要按需捕图时，可以执行 `bash "$src/tools/start.sh" python3 -u -m engine --port "$PORT" --no-prime`。

[投机转移测试](tests/test_lookup.py)和[控制面测试](tests/test_schedule.py)可以在 CPU 运行。按需用同一镜像内的 `python3 -B -m unittest discover -s tests -v` 和 20002 宿主机候选目录中的 `python3 tests/live.py 19094 --vision --batch 4` 检查服务。

从工作副本启动服务，避免改动已冻结的候选。宿主机使用 [replace.py](tools/replace.py) 可替换本地可信策略文件或与当前 core ABI 57 相符的前向共享库。服务接收 SIGHUP 后隔离新请求，排空当前队列。前向库更换时清除捕获图，保留权重、设备缓冲区和通信域，执行真实模型探针，覆盖普通调度、跨页混合验证、错误草稿和批内换序。策略更换只需验证决策范围。探针输出或 ABI 不符时回退。未完成的请求可能使排空持续较久。设备故障或底层代码崩溃仍需重启。从另一终端执行 docker stop 并指定本任务容器即可停止，原启动脚本将释放设备锁。当前 CANN 9.3 上使用外部事件，升级后需要重新验证事件与捕图行为。

```bash
name=s4_$(basename "$(pwd -P)")_native_4
python3 "$src/tools/replace.py" "$name" 19094 policy /path/to/new_policy.py
python3 "$src/tools/replace.py" "$name" 19094 plan /path/to/new_plan.so
```

## 支持范围

服务别名 qwen3.6 沿用用户请求。支持文本、静态图片、贪心温度 0、单次一条生成、流式 SSE、单 token 非流式 top_logprobs。模型格式和注意力几何固定。支持跨请求的整页前缀复用，支持随机采样，不支持视频。目标模型保留原权重、完整 BF16 KV 和完整历史。长预填充直接复用分页缓存，省去每卡 2 GiB 连续 KV 副本。主机峰值和 NPU HBM 分开记录。
