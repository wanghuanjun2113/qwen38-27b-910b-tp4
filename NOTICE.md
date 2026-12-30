# 代码来源

独立运行时直接使用 CANN、HCCL、FLA NPU 的 Ascend C 算子 ABI。系统的常驻状态和可替换组件分离参考 [RSInfer 的事务协调器](https://github.com/open-agent-infra/RSInfer/blob/master/engine/core/change/coordinator.py)。运行时不依赖 RSInfer 进程。

`operators/triton/blocks.py` 提取和改编自同一工作区 NetInfer 的 `netinfer/kernels.py`（c4d2385），复用数学公式与 910B4 向量算子。离线编译使用 Triton Ascend，启动器 ABI 与所选镜像匹配。原项目和系统库未作原地修改。

预填充使用的 CATLASS 算子位于 operators/，来自工作区同版本 NetInfer 的 native/w8.cpp、native/gate.hpp。随附的许可证及依赖声明见对应目录。只复用原生算子，不运行原服务。

离线切片和 Triton 算子以同一工作区 20261226_04_q38_rapid_tp4/candidates/01_relay 的 tools/pack.py 和 ops/*.py 起步。旧任务没有成型的服务端。这里单独构建、执行和验证，所有旧目录只读。

当前版本另含 [small.cpp](operators/catlass/small.cpp) 中适用于小批 INT32 累加的 CATLASS 调用。硬件专用共享库在指定镜像中构建。源代码、编译命令与 CATLASS 许可声明均在本目录。其他系统动态库由宿主和镜像提供，不随本目录分发。模型、题库和测试输入均未打包。

04 版本新增 [归约和分发](operators/triton/partition.py) 及 [Ascend C 同步](operators/ascendc/communication/rendezvous.cpp)，采用同一进程内的四卡直接访问，配套库依赖原镜像的 CANN 运行时。独立流注意力更新参考该镜像 vllm_ascend/compilation/updatable_graph.py 和 acl_graph.py 的事件顺序，运行时不加载其 Python 代码。

05 版本的 [project.cpp](operators/ascendc/linear_attention/project.cpp) 使用 CATLASS 矩阵乘与 Ascend C 向量指令实现批内可变验证宽度的 GDN 递推。预填充在现有 FLA NPU 算子接口上拆分为三个阶段。运行时仍使用原始模型的完整目标输出头，草稿模型与历史后缀只用于提议。

06 版本的 [prompt.cpp](operators/ascendc/attention/prompt.cpp)、[decode.cpp](operators/ascendc/attention/decode.cpp)、[chain.cpp](operators/ascendc/linear_attention/chain.cpp) 和 [swiglu.cpp](operators/ascendc/activation/swiglu.cpp) 以 Ascend C 及 CATLASS 头文件构建。使用同一版本的 CANN ABI。MTP 缩短可见历史只影响草稿选择，目标注意力覆盖全部因果历史。

07 版本修改了 [GDN 状态和输出](operators/ascendc/linear_attention/chain.cpp)、[输入分块](operators/catlass/include/retained.hpp)、[单次权重读取](operators/catlass/small.cpp)、[辅助词表](qweninfer/weights/draft_pack.py)与[执行器](csrc/runtime/core.cpp)。沿用同一版本的 CANN、FLA NPU 及 CATLASS 依赖，包中不含权重、分词器或用户输入。

08 版本新增[前缀目录](qweninfer/cache/prefix_cache.py)和[验证后回放](operators/ascendc/linear_attention/project.cpp)。[查询分组](operators/ascendc/attention/prompt.cpp)按共享 K、V 组织 6 个查询头，沿用上述 CATLASS 头文件版本。

09 版本新增 [跨卡数据交换](csrc/runtime/direct.hpp)、[指定位置的归约](operators/ascendc/communication/collected.cpp)、[门控和动态量化](operators/ascendc/activation/join.cpp) 和 [BF16 词表矩阵](operators/catlass/words.cpp)，并将 [GDN 验证](operators/ascendc/linear_attention/project.cpp) 改为按位置递推。仍使用以上 CANN、CATLASS 和 Triton Ascend 编译环境。

生成控制参考 vLLM 的[请求参数](https://github.com/vllm-project/vllm/blob/1c7be15f41b89f00af1dba0e09ff5e55c1f8e628/vllm/entrypoints/openai/chat_completion/protocol.py)和[惩罚语义](https://github.com/vllm-project/vllm/blob/1c7be15f41b89f00af1dba0e09ff5e55c1f8e628/vllm/v1/worker/gpu/sample/penalties.py)。JSON Schema 约束调用镜像中的 [llguidance 1.7.6](https://github.com/microsoft/llguidance)（MIT），代码树不包含其二进制或源码。
