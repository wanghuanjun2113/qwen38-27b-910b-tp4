# C17 修复回归

对照 C13 商用前诊断。只列同一版本实际完成的测试。功能复测分为真实设备请求、模拟设备异常、纯调度检查、原生数值对照以及独立性能与精度评估。一个断言可以对应多个请求，不把这些数字加总为单一通过率。

## 诊断复测

| 测试 | 结果 | 记录 |
|---|---|---|
| 原有单测与新增用例 | 67/67，含 15 项新用例。旧的共享缓存单测显式指定受信任单租户 | [镜像运行结果](../evidence/unit.txt) |
| 原生输出结构 | C++ 调用生产的 Output::check，检查 11 个边界，含未写入、内部空洞、合法 0、越界与回放索引不匹配 | [离线检查方法](../tests/run-offline.sh) |
| 单租户真实 HTTP | 150 条观测。147 条满足旧断言，另外 3 条按隔离要求应从命中 512 改为 0，实测为 0。保留原断言 | [逐项结果](../evidence/trial-single.jsonl) |
| 匿名与多租户 | 匿名 7 次请求全部冷算。两凭据同 user 和盐各自冷算后再命中。缺失及错误凭据返回 401，全局重置返回 403 | [匿名](../evidence/trial-anonymous.jsonl) · [多租户](../evidence/trial-tenant.jsonl) |
| 页池与队列 | 默认 6849 页，8 路长请求占满后额外请求等待并答对。1025 页下，8 条长请求自然结束或撤销其中一条，剩余全部完成，每条 2176 个输出，活动页归零。单请求 131040+32 也通过 | [小页池](../evidence/trial-pressure.jsonl) |
| HTTP 输入、故障注入、流式和生命周期 | ARM64 镜像与本地各执行 364 条检查，判定逐条一致。97 次同时到达的模拟调用中，33 次 429、48 次取消、16 次完成，取消后等待数由 63 减至 15 | [受控记录](../evidence/arm-negative.jsonl) |
| 纯调度检查 | 36 组固定场景共 21282 步，引用、页、槽及结束状态守恒。检查点可见时机改变会影响随机交错调度的步数，C13 对应 21506 步 | [调度记录](../evidence/arm-scheduler.jsonl) |

汇总 [CSV](../evidence/functional.csv) 含 162 条实机观测与 400 条受控和调度观测。原 C13 预期共享的三行为 P.scope.user_only、P.scope.same_salt 和 P.scope.no_salt。三次切换 user 均未复用，输出摘要与冷算一致。`namespace.single` 同时核验了相同 user 和盐可以复用。早期诊断中对照盐重复、额外请求计入峰值的两组错误假设已由独立命名空间和按角色计数的复核覆盖。

## 重要反例

- `A.ghost` 原先 HTTP 500 后仍有 2 个步骤、6 个 token 和 1 次检查点保存。C17 返回 400，三项增量为零，下一条有效请求命中为零。
- `S.earliest` 在两种停止词次序、流式与非流式下，输出上限 5 和 24 均得到文本 `1,`、结束原因 stop、用量 5。单个不完整 UTF-8 码点在结束处刷新。完整 248077 词表用两种特殊词策略分块，与原 tokenizer 整段解码对照。
- `X.hole`、`X.negative`、`X.unwritten`、`X.invalid_hint` 等异常不再被压成成功文本。不合法的已验证结果即使在长度上限之外也按损坏处理，旧诊断曾将这一例作为截断后仍能成功的观察。正常完整跨度依旧可截断。
- `H.hold` 对受控子进程设 0.25 秒的就绪期限。阻塞时就绪 503、存活 200、新请求 503，恢复推进后就绪 200。`H.pipe` 用设备故障通知管道模拟失效，另覆盖抛错、返回缺行、超宽和空输出，均收到 error 和一次 [DONE]。这只验证受控返回和通知，不能替代真实 NPU 物理故障演练。

## C13 与 C17 原生输出

| 检查 | 相同记录 | 比较对象 |
|---|---:|---|
| [冷热、禁用、分叉及图像](../evidence/roundtrip-paired.json) | 149/149 | 各自内部用完整首步分数做等价判断。跨版本核对输入长度、命中长度、首步分数摘要和记录的输出样本 |
| [逐词与强制拒绝](../evidence/sequential-paired.json) | 6/6 | 每条 145 个 token 的序列摘要 |
| [固定与混合换序](../evidence/mixed-paired.json) | 20/20 | 16 条逐行差异统计及 4 条文本片段 |
| [采样](../evidence/sampling-paired.json) | 18/18 | 六组各一次逐词和两次投机的输出 ID 摘要 |

原生脚本使用自身默认页池，HTTP 另覆盖 6849 与 1025 两种配置。以上为功能证据，同配置服务性能与任务精度见[独立验证](../VALIDATION.md)。

## 离线复核

在原始 ARM64 镜像中挂载驱动、发布目录 /release 和只读模型 /weights，执行下方命令。不需要 NPU 设备映射，控制类测试只对本机临时服务做模拟。测试使用临时解包目录，并输出日志目录路径。[实际运行记录](../evidence/offline.txt)保留了无设备容器的驱动日志级别警告。

```bash
cd /release
MODEL_DIR=/weights bash tests/run-offline.sh
```

单独执行受信任单租户烟测时，在服务已启动的宿主机运行 `C17_SINGLE_TENANT=1 python3 tests/smoke.py`。匿名模式去掉该环境变量。烟测会重置缓存，不用于生产实例。

## 全词表采样

[tests/full_vocab.cpp](../tests/full_vocab.cpp) 按实际 4 × 62080 行分片构造 248077 个有效分数，故意将填充位置设为极大有限值。按词 ID 升序与显式稳定排序核对。6 种分数包括正负零、跨卡同分、最后一项为最大值、密集同分及两组随机分数。覆盖 K 为 65、4097 与全词表，4 档温度和 3 档 top_p。216 条逐项一致，见 [ARM64 复测](../evidence/full-vocab-arm.txt) 和[开发机复测](../evidence/full-vocab-local.txt)。

在指定镜像里将外包挂至 /release，安装后可离线执行。不需要 NPU。

```bash
cd /opt/q38-c17/app/candidates/17_guarded_state
bash /release/tests/check-vocab.sh
```

## 预填充分段与换版

[tests/carry_live.py](../tests/carry_live.py) 切换 0、31、21、17、3、8 号活动槽，在 2049 至 18433 的 12 个边界分别执行无缓存、冷算、原提示命中、分叉、分叉无缓存和再次读取原始前缀。检查完整 248320 行 BF16 首步分数，单词结果和预期命中长度。第 5 组后请求载入 ABI 56 的旧计划，要求被拒绝。再加载和回滚 ABI 57，每步复核原始探针。最后要求恢复 6849 个空闲页。

仅在四卡独占的开发环境执行此扩展。复现需要旧 C16 的 plan.so 和已准备分片，对应下述 QA_PREV_PLAN、CACHE_DIR。CACHE_DIR 必须是独立的开发目录，包含 images、vision、obj、coefficients、draft。服务先停机。下面从宿主机运行，先把外包目录填入 RELEASE，C17_DATA 与安装时一致。device.sh 仅用于本机隔离开发，创建临时服务容器并管理卡锁。请在开发副本运行。

```bash
set -e
src="$C17_DATA/app/candidates/17_guarded_state"
export CACHE_DIR GPUS=4,5,6,7 PORT=19094
test -d "$CACHE_DIR/images"
test -f "$QA_PREV_PLAN"
test ! -e "$CACHE_DIR/qa-abi56.so"
test ! -e "$CACHE_DIR/carry_live.py"
cp "$QA_PREV_PLAN" "$CACHE_DIR/qa-abi56.so"
cp "$RELEASE/tests/carry_live.py" "$CACHE_DIR/carry_live.py"
bash "$src/tools/device.sh" env PYTHONPATH=/engine:/engine/tests python3 -Bu /cache/carry_live.py
```

性能回退的开发定位和四进程交叉对照另见 [C16 与 C17 实测](DEVELOPMENT.md)。

C17 实机 [分段与换版日志](../evidence/carry.txt) 共 72 次前向检查，12 档边界全部通过。拒绝 ABI 56 后、加载新计划后及回退后，三个模型探针均与原结果相同。此处的换版检查直接调用原生层，在同一进程和相同权重分片上执行。
