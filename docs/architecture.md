# 架构与开发

```mermaid
flowchart TD
    A[OpenAI 客户端] --> B[HTTP 服务与请求校验]
    B --> C[Qwen 模板、分词与图像预处理]
    C --> D[调度器]
    D <--> E[前缀目录与 KV 页池]
    D --> F[Python 与 C ABI]
    F --> G[四个常驻 rank 线程]
    G --> H[可替换的前向计划]
    H --> I[Ascend C / CATLASS / Triton / ACLNN]
    I --> J[目标模型验证与线性状态回放]
    J --> K[按请求提交有效输出]
    K --> D
    K --> L[增量解码、思考与工具调用解析]
    L --> A
```

1. [Service](../qweninfer/api/server.py) 在事件循环中处理 HTTP。分词与视觉处理交给工作线程。工具网关由 [请求规范化](../qweninfer/api/tool_calling/request.py) 和 [输出解析](../qweninfer/api/tool_calling/parser.py) 组成。
2. [Queue](../qweninfer/engine/scheduler.py) 管理 Request、Step、活动槽、页分配与接受位置。[policy.py](../qweninfer/engine/policy.py) 负责选择预填充或解码步宽。[前缀目录](../qweninfer/cache/prefix_cache.py) 处理作用域、复用、引用计数和撤销。
3. [Runtime](../qweninfer/engine/runtime.py) 以 C ABI 调用 [core.cpp](../csrc/runtime/core.cpp)。四个线程各绑定一张卡，权重、KV 和通信域常驻。[plan.cpp](../csrc/model/plan.cpp) 编排投影、线性注意力、全注意力和 MTP。[sampling.hpp](../csrc/sampling/sampling.hpp) 处理温度、Top-K 和 Top-P。
4. 投机验证后，仅将有效前缀与纠正词提交。解码保留一份活动线性状态并按实际接受边界回放。每个请求独立处理 UTF-8 和停止词。[ReasoningParser](../qweninfer/api/reasoning.py) 与工具解析器共享标签和 Markdown 状态，只在思考块之外识别实际调用。JSON 与 SSE 共享同一份增量结果。
5. [切片脚本](../scripts/prepare_weights.sh) 生成 images、draft、coefficients 和 vision，复制 obj 到同一缓存层级。原生状态加载依赖这些目录的相对关系，obj 必须是实体目录。

## 热替换

开发实例运行时，使用启动日志中显示的容器名。策略更新要求目标是可导入的 Python 文件。执行计划要求 ABI 57。先保留旧组件，确保所有文件来自可信构建。

```bash
python3 scripts/replace.py "$CONTAINER" 19094 policy /path/to/policy.py
python3 scripts/replace.py "$CONTAINER" 19094 plan /path/to/plan.so
```

[替换工具](../scripts/replace.py) 根据容器挂载确认安装目录并发送 SIGHUP。服务排空旧请求并清空前缀，切换执行计划时重建图并运行模型探针。设备致命异常需重新启动。
