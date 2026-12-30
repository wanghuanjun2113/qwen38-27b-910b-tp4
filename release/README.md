# Qwen3.8-27B · C17 服务可靠性修复包

**仅供隔离验证。正式 L2 未通过。** 公开性能和精度达到本次门槛，私有性能回退，暂缓生产切换。[可检索的回归报告](REPORT.html) · [对照结果](VALIDATION.md) · [七档明细](evidence/independent/seven-report.md) · [功能回归与复现](docs/REGRESSION.md)

基于 C13（PR #7，提交 64a2b2ae94126e4e3db6f8797f5fcabf3911ba5a）。适用 910B4 四卡、ARM64、ModelSlim 动态 INT8 权重和 BF16 KV。默认 6849 页，最多 32 个活动槽，单请求总长上限 131072。原生 ABI 由 54 升至 57，Python、core.so 和 plan.so 需成套安装。

[相对 C13 的代码差异](C13-to-C17.patch) · [修复对照](docs/CHANGES.md) · [接口契约](docs/API.md) · [实现及复测](docs/ENGINE.md) · [开发对照](docs/DEVELOPMENT.md) · [验证报告](VALIDATION.md) · [文件校验](SHA256SUMS)

## 升级注意事项

1. **匿名请求默认不共享前缀**。原先部署在独占、可信环境中且依赖跨请求命中的实例，启动前需显式设置 `C17_SINGLE_TENANT=1`。对外服务请选择租户密钥模式。单租户和密钥模式互斥。
2. 非法类型、冲突输入、不支持的顶层选项会返回 HTTP 400。发送前请检查客户端默认添加的 logit_bias、stop_token_ids、惩罚和结构化输出选项。字符串 `"false"` 应改为 JSON 布尔值 `false`。生成接口仍只接收一个输入。
3. `GET /live` 供进程存活检查，`GET /health` 供流量就绪检查。轮换、过载或超出单步进展阈值时，就绪接口返回 503。不要仅按 HTTP 200 认定流式生成完成。客户端需确认收到正常的结束原因及一次 [DONE]，且没有 error。
4. 投机结果只有连续的已验证前缀可以提交，终点必须与状态回放位置一致。异常负值、空洞和未写结果按失败处理。预填充分片的检查点在首个有效输出前保持私有。
5. 停止词按最早完成的匹配截断，同时完成取最长。用量包含完成停止词的最后一个 token，不含该步之后的候选。UTF-8 在结束时刷新。保留 C13 的 KV 页分配、单份活动状态、投机回放和采样规则。

## 安装

使用 [IMAGE](IMAGE) 所列镜像摘要。镜像标签为 `quay.io/ascend/vllm-ascend:v0.35.0rc1`，固定 Python 3.12.13 和 CANN 9.3.0.P253。准备 4 张可用 910B4、驱动和支持直接 I/O 的本地数据盘，每份分片预留 40 GB。权重与镜像另备。安装到新的持久化目录，保留 C13 作为回退版本。两个版本使用同一组卡和端口时需先停服旧实例。

### 宿主机入口

从本目录执行。需要 Bash、Docker、npu-smi、ss、realpath。默认 4–7 卡、CPU 0–127、回环地址端口 19094。卡占用或任务锁冲突时停止启动。

```bash
sha256sum -c SHA256SUMS
export C17_DATA=/data/q38-c17
export WEIGHTS_ROOT=/home/models
bash docker-run.sh check
bash docker-run.sh install
bash docker-run.sh start
```

首次输入 `/home/models/Qwen3.8-27B-W8A8` 等模型完整路径。成功准备分片后，路径保存在 `$C17_DATA/state/model-dir`。再次启动使用相同环境变量和同一数据盘即可。非交互首次启动可设置 MODEL_DIR。整包不含权重、分片或租户密钥。

### 已有容器入口

将本目录只读挂载至 /release，独立可写目录挂载至 /opt/q38-c17，模型只读挂至 /weights，驱动、网络、四卡和共享内存参考 [docker-run.sh](docker-run.sh)。以下命令在容器内执行。

```bash
cd /release
bash install.sh --check
bash install.sh
MODEL_DIR=/weights bash start-service.sh
```

若采用 [C13 增量](C13-to-C17.patch)，请把原始 C13 的 app 只读挂至 /opt/q38-c13/app，然后在全新的 C17 数据盘上用以下命令代替全量预检和安装。增量使用 Git 树验证，在临时副本上执行，不写入旧版本。已修改的 C13 或额外文件会导致校验失败。两端[安装树 ID](source-trees.tsv)包含实际文件和权限。

```bash
bash install.sh --check --from-c13 /opt/q38-c13/app
bash install.sh --from-c13 /opt/q38-c13/app
```

## 租户及运行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| C17_SINGLE_TENANT | 0 | 受信任的单租户独占实例设为 1。HTTP 请求中的 user、盐及图片仍需相符 |
| C17_TENANT_KEYS | 未设置 | 指向密钥到租户名的 JSON 文件，宿主入口将文件单独挂载为只读。容器内直接启动时请填容器内绝对路径 |
| C17_MAX_INFLIGHT | 64 | 含预处理、排队、活动和发送响应中的调用数。超额返回 429 |
| C17_QUEUE_TIMEOUT | 60 秒 | 等待入场或热更新的超时，未开始 SSE 时返回 504，已建立的流收到错误终态 |
| C17_HEALTH_TIMEOUT | 10 秒 | 单步推理超过该时间未返回，拒绝新请求并报告 503。合法长输入须按设备实测设置 |
| C17_PAGES / PORT / C17_CPUS | 6849 / 19094 / 0-127 | 运行页数、服务端口和宿主机 CPU 亲和性 |

多租户模式使用只读受限文件。映射为 JSON 对象，键是独立高熵 Bearer 密钥，值为受保护租户标识。同一租户的轮换密钥可以映射到相同名称。密钥文件不放在发布目录，启动时加载，变更后重启。请求通过 Authorization 头提供 Bearer 凭据。user 或 cache_salt 不能代替认证，也不会扩大凭据可访问的缓存范围。多租户模式禁止跨租户的全局重置。模型服务只监听本地回环，生产网关还需承担 TLS、访问控制和管理接口隔离。

## 采样示例

默认匿名或可信单租户环境可直接使用。服务别名为 qwen3.6，实际模型为 Qwen3.8。

```bash
curl -fsS http://127.0.0.1:19094/live
curl -fsS http://127.0.0.1:19094/health
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"为书店取三个名字。"}],"temperature":0.8,"top_k":40,"top_p":0.95,"seed":42,"max_tokens":80,"chat_template_kwargs":{"enable_thinking":false}}'
```

专用测试实例可以在宿主机执行 `python3 tests/smoke.py`，单租户模式须同时向脚本传入 C17_SINGLE_TENANT=1。该探针清理缓存，勿用于业务实例或多租户服务。完整回归结果与未覆盖项见 [VALIDATION.md](VALIDATION.md)。若需回退，请停止本实例并使用保留的原 C13 安装目录和数据盘。原版缺少上述租户隔离与异常保护，回退必须同时恢复原有流量隔离措施。
