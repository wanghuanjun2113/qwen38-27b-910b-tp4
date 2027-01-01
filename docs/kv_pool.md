# DRAM 和 SSD KV 缓存池

重复的提示词超出显存检查点数量后，服务仍可从主机 DRAM 或本机 SSD 恢复已提交的前缀。缓存以 TP4 实例为单位，包含四个分片的 BF16 KV、投机解码所需的 KV，以及同一边界的线性注意力状态。活动请求始终使用 HBM，单请求 128K、32 个活动槽和显存页数限制保持不变。

## 启动与限额

用新的 `QWENINFER_HOME` [安装当前版本](installation.md)，确保 Python 与 `core.so` 配套。新增功能只使用 Python 标准库、Linux 文件接口和原有原生运行库。主机需要 ARMv8 CRC32 指令。无需另装缓存客户端、守护进程或存储服务。

默认只开启 DRAM 扩展。SSD 默认关闭，单独设置 `--ssd-dir` 只指定位置。要开启 SSD，显式传入 `--ssd-mib auto` 或正整数 MiB。下列命令任选一条。默认单租户只适用于可信调用方。多租户请另加 `--tenant-keys /secure/tenants.json`。

```bash
# HBM + DRAM，按需增长
./start.sh

# HBM + DRAM + SSD，自动选盘并计算额度
./start.sh --ssd-mib auto

# 整个实例最多用 8 GiB DRAM 和 32 GiB SSD
./start.sh --dram-mib 8192 --ssd-mib 32768 --ssd-dir /mnt/nvme/cache

# 仅启用 SSD 扩展
./start.sh --dram-mib 0 --ssd-mib auto

# 仅用原显存前缀缓存
./start.sh --dram-mib 0 --ssd-mib 0
```

| 参数 | 环境变量 | `auto` 的计算方式 |
|---|---|---|
| `--dram-mib` | `DRAM_MIB` | 默认 `auto`。启动时读取 `/proc/meminfo` 的 `MemAvailable`，如 cgroup 剩余额度更小则取较小值，再乘 70% |
| `--ssd-mib` | `SSD_MIB` | 默认 `0`。启用 `auto` 时用所选文件系统 `f_bavail × f_frsize` 的 80% |
| `--ssd-dir` | `SSD_DIR` | 启用 SSD 且未指定目录时在宿主机按**可用字节**选最大值。手工指定时传入宿主机的绝对路径 |

两项容量都向下取整到 MiB，四卡合计只算一次。启动时不预占配额。自动模式保留采样时剩余的 30% DRAM 或 20% 磁盘空间，每次新存入前复查可用空间，空间不足时跳过该层。预算按进程独立计算，多实例共享主机时请分别设置限额。

[选盘代码](../qweninfer/cache/resources.py)检查挂载信息与块设备旋转标志，支持可写的 ext4、XFS、Btrfs、F2FS。自动模式排除网络盘、内存盘、机械盘和引导分区。检测不到合适的本地盘会跳过 SSD 层。若显式指定正容量且未找到可用盘，启动会报错。可用 `--ssd-dir` 指定支持 `O_DIRECT` 的本地目录。直接运行 Python 模块时，目录和挂载点必须在当前命名空间可见。

## 换出与恢复

1. [调度器](../qweninfer/engine/scheduler.py)先查 HBM，再匹配 DRAM 和 SSD 中更长的前缀。所有层沿用[同一作用域](../qweninfer/cache/prefix_cache.py)，依次核对租户与 `user`、`cache_salt`、媒体身份、计算分组和实际 token 序列。至少保留一个输入 token 重算输出头。
2. 显存目录已满且所有活动请求都在稳定解码时，可以利用空闲 DRAM 提前备份本轮已提交的只读前缀。提前备份不会淘汰其他记录或写盘。新请求、扩页或解码结束会中断尚未完成的备份，半份数据不会发布。正常淘汰只换出完成提交、没有被固定的检查点。优先存入 DRAM，DRAM 中最久未使用的记录可降到 SSD。单条记录超过 DRAM 上限时直接尝试 SSD。SSD 空间不足时淘汰最久未使用的记录。DRAM 和 SSD 在读取成功后都保留原副本并更新最近使用顺序，容量只计算一次。相同前缀再次从显存淘汰时，已有副本可避免重复换出。
3. [缓存池](../qweninfer/cache/pool.py)以检查点为单位保存完整快照。每次传输一份状态或最多 16 页 KV。[原生接口](../csrc/runtime/core.cpp)在恢复 DRAM 时一次提交全部分段。每个 rank 依次复制自己的状态和 KV，其他 CPU 线程并行核对每个分段、每个 rank 的四条 CRC32C 校验值。换入前先为全部页和检查点分配专用位置，所有段通过校验后才加入可命中目录。投机分支下一 token 不同时，仍使用原有私有尾页分叉逻辑。
4. 换出源与可能被改写的页、目标检查点没有重叠时，[服务](../qweninfer/api/server.py)允许预填充和无需扩页的解码步与换出并行。新准入、扩页、覆盖同一地址前须等待复制完成。SSD 预读与上一段主机到设备传输并行，只有一个预读任务。
5. 空间不足、文件读写失败或校验失败时，服务丢弃不完整记录，尝试可用的较短前缀或重新计算。原生设备故障按引擎错误处理。断连、停止与热更新都要等正在使用的页和缓冲区解除占用后再释放。

## 容量与延迟

每个完整逻辑页含 128 个 token。按当前 TP4 布局，17 组 K/V × 2 × 128 × 256 × 2 字节 × 4 卡为 **8.5 MiB/页**。每个快照另含四卡线性状态、卷积状态和尾部数据，按 4 KiB 对齐后为 **153,989,120 字节**。表中按只保留最后一个完整边界计算。

| 输入 token | 可复用 token | 完整页 | 单个快照 |
|---:|---:|---:|---:|
| 2,048 | 1,920 | 15 | 274.36 MiB |
| 8,192 | 8,064 | 63 | 682.36 MiB |
| 65,536 | 65,408 | 511 | 4,490.36 MiB |
| 131,040 | 130,944 | 1,023 | 8,842.36 MiB |

- 长输入或多分支可能保存多个边界，每份快照独立计费。已提交的 DRAM 备份、SSD 后备副本可以和上层记录同时存在。缓存池沿用主机页分配策略，不强制请求同步整理透明大页。
- 启用扩展后，每卡额外分配一个约 36.71 MiB 的工作帧，用于换出期间写入新检查点。`--prefix-checkpoints` 仍表示可复用的 HBM 检查点上限。
- 容量限制针对缓存内容。目录、token 索引和 SSD 传输窗口另占主机内存。SSD 读写按需生成最多两个窗口，当前布局合计不超过 282.86 MiB。每份 SSD 记录保留一个匿名文件描述符。启动时从 `RLIMIT_NOFILE` 软限制中减去已打开的描述符，只将余量的一半给 SSD。创建新文件前复查并加回本池持有的数量再取一半，上限不超过启动值。达到文件数或字节上限时都会淘汰旧记录。大容量部署请检查 `ulimit -n`。
- SSD 命中需要读盘和搬运。短前缀或频繁替换的负载可能比重算慢，尤其在一个池只能放下一条记录时。比较首字延迟时也要观察连续请求和最后一次后台写回时间。

## 指标

```bash
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/metrics | grep -E 'kv_pool_|prefix_cache_hits|prefill_tokens'
```

两层分别以 `engine:kv_pool_dram_` 和 `engine:kv_pool_ssd_` 开头。关闭整个扩展时省略这些指标。

| 后缀 | 含义 |
|---|---|
| `capacity_bytes`、`used_bytes`、`entries` | 额定容量、已登记快照占用、当前条数 |
| `hits_total`、`hit_tokens_total` | 通过完整校验的换入次数、换入 token 数 |
| `stores_total`、`stored_bytes_total`、`loaded_bytes_total` | 成功存入次数、累计存入和读回字节 |
| `evictions_total`、`errors_total` | 容量淘汰数、分配或 I/O 和数据校验错误数 |
| `store_us_total`、`load_us_total` | 累计存入及读回耗时，单位微秒，可能与计算重叠 |

`engine:kv_pool_ssd_file_limit` 为最近一次计算的文件数上限，`engine:kv_pool_ssd_fd_evictions_total` 统计因描述符不足触发的淘汰。`engine:kv_pool_dram_copy_us_total` 记录成功恢复时四卡拷贝的墙钟跨度，从最早进入拷贝的 rank 算到最后完成的 rank，包含分段寻址和同步传输。`engine:kv_pool_dram_load_us_total` 还包括主机参数准备、校验等待和目录维护。对一次成功、无错误的 DRAM 命中取两项增量的差，可以估计拷贝之外的开销。校验与拷贝重叠，差值不等于 CPU 校验总耗时。

`engine:kv_pool_pending_stores` 表示待完成的换出条数，响应结束时可能仍大于零。`engine:kv_pool_io_buffer_bytes` 是当前窗口大小。`engine:kv_pool_overlap_total` 与 `engine:kv_pool_serial_total` 区分并行、串行换出批次，`engine:kv_pool_skips_total` 记录未能存入的换出请求。`engine:kv_pool_dram_writes_avoided_total` 和 `engine:kv_pool_ssd_writes_avoided_total` 分别统计淘汰时复用已有 DRAM 或 SSD 副本的次数。

API 的 `usage.prompt_tokens_details.cached_tokens` 表示当前请求实际跳过的 token 数。分层计数记录换入操作，多个请求可共享一次换入，取消的请求也可能已完成换入，两种统计不必相等。

## 隔离与清理

[宿主脚本](../docker/run.sh)只将新建的私有子目录挂入容器的 `/kv-ssd`。缓存文件匿名、按进程隔离，退出后不跨重启复用。内容未经加密，请将 SSD 视为含敏感模型状态的受信任存储。`--no-single-tenant` 且无租户密钥，或 `--prefix-checkpoints 0` 时关闭所有跨请求复用。

专用单租户实例空闲时可调用[当前前缀下的缓存重置接口](api.md#八个路由)。它等待在途换出，移除三层索引，在工作线程释放映射和文件后返回。累计计数不变。多租户模式禁止全局重置。热更新清空三层缓存，服务重启后重新计算容量。验证步骤见[真机测试](../tests/README.md#三级前缀缓存)。
