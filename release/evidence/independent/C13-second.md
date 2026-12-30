# L2 验收报告 — `c15aa`

- **时间 (UTC)**：2026-12-30T04:22:07+00:00 | **判定**：`BASELINE`
- **环境**：模型 `qwen3.6` | 设备 `910B4 TP4 4,5,6,7` | NUMA/CPU `0-127` | 邻卡 `NPU0=idle;NPU1=idle;NPU2=idle;NPU3=idle;NPU4=python3(29525MB);NPU5=python3(29083MB);NPU6=python3(29083MB);NPU7=python3(29083MB);` | 镜像 `sha256:fe8a930ba58a2ae5ffecbca33a3d8dff99257168fc4280fee01cfea604898bf0 arm64 [quay.io/ascend/vllm-ascend@sha256:5e043eb84ab423dfaec5deb437bd3fa9d254a7278c2f466250f36fab60a3358f]` | Commit `-`
- **启动 KV Cache**：容量 `876,672 tokens` | blocks `6849` (block_size=128) | PrefixCache `ON`

## 性能汇总
| 场景 | 并发 | TTFT mean/p95 (ms) | TPOT mean/p95 (ms) | E2E mean/p95 (ms) | 输出吞吐 (tok/s) | KV使用 mean/max (%) | Prefix命中率 | 投机接收长度 | 抢占 | 截断/错 | 较基线 (TTFT/TPOT) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8k_1k_c4` | 4 | 712.9 / 1541.3 | 4.73 / 7.05 | 5546.8 / 8067.8 | 684.6 | 3.7 / 4.1 | 0.0% | 6.359 | 0 | 0/0 | - |
| `32k_1k_c1` | 1 | 1890.1 / 1892.8 | 3.55 / 5.35 | 5519.3 / 7370.4 | 185.5 | 3.7 / 3.9 | 0.0% | 5.285 | 0 | 0/0 | - |
| `c32` | 32 | 2991.0 / 5682.4 | 32.46 / 49.58 | 7113.7 / 7554.4 | 535.4 | 7.8 / 8.4 | 0.0% | 3.179 | 0 | 0/0 | - |

## 精度汇总
| 基准 | 题数 | 得分 (%) | 较基线 (pp) | McNemar p | pl/pg (flip%) | 截断 | 未闭合Think | 异常 | 均输出tok | 投机接收长度 | 状态 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gsm8k` | 64 | 95.31 | - | - | - | 0 | 0 | 0 | 343.3 | 4.662 | `recorded` |
| `mmlu_pro` | 64 | 76.56 | - | - | - | 3 | 0 | 0 | 834.1 | 3.711 | `recorded` |

## 盲测 PASS（2/2）
- perf pass SANITY_ONLY
- accuracy pass SANITY_ONLY

## 诊断与判定说明
- [诊断] A/A: N/A
