[English](gemm-splitk-headroom.en.md) | [简体中文](gemm-splitk-headroom.md)

# GEMM Split-K：不实施的可行性结论

> **快照说明**：这是 2026-11-26 归档核对时的 P2-L 测量快照，不是当天重新测量。历史数字保持原样；当前状态见 [AGENTS.md](../../AGENTS.md)。

## 先读：Split-K 是什么，为什么停

**Split-K** 把 GEMM 的归约维 K 切成多段并行计算，再合并每段的部分和。它只在输出并行度不足、且省下的等待能覆盖部分和写读与归并成本时才可能有用。

| 术语 | 大白话解释 | 本文中的作用 |
| --- | --- | --- |
| partial | 某一段 K 产生的 fp32 部分和 | Split-K 必须写出、读回并归并它 |
| launch floor | 只启动规定 stage 就要付的时间下限 | small 的两阶段下限已经超过完整现有候选 |
| probe | 故意不完整的诊断核 | 只测下限，`not_a_candidate=true` |
| roofline | 按计算量或字节量与硬件能力得到的模型边界 | paper 已接近计算下界，缺少可支付额外流量的余量 |
| headroom | 相对当前边界还可回收的空间 | 不是必须用完的指标，也不是发布证据 |

```mermaid
flowchart TD
  q["要不要切 K 维？"] --> p["分别检查 small 与 paper<br/>并行度、启动下限和流量"]
  p -->|small| sfloor["两阶段无 fill 下限 7.0390 µs"]
  p -->|paper| pgrid["已有 1024 个输出 threadgroup<br/>且接近计算下界"]
  sfloor --> scost["再加 partial 写读和归并"]
  pgrid --> pcost["Split-2 至少增加 64 MiB 往返"]
  scost --> stop["不实施 Split-K"]
  pcost --> stop
  stop --> note["诊断快照，不新增候选或发布"]
```

P2-L 只回答 Split-K 是否值得实现，不新增 candidate，也不把 probe 当成性能发布。结论依据是实测提交下限、现有 P3 candidate、输出并行度和 scratch 流量。

## small

P3 的现有 candidate 为 **1.8763 µs**，MLX baseline 为 **2.2444 µs**。GEMM ABI 的真实运行时 probe 在不完整 kernel 上测得：

- 单阶段墙钟中位数：2.9669 µs；
- 两阶段、无 fill 墙钟中位数：**7.0390 µs**；
- 两阶段 GPU 中位数：4.7752 µs。

这些 kernel 故意不完整，`not_a_candidate=true`，没有正确性或 candidate 性能含义。两阶段下限已经是现有 candidate 的 **3.75×**，并且超过 MLX baseline；真实的 Split-K partial 计算和归并只会继续增加时间。Split-2 的 fp32 partial 写+读还至少需要 1 MiB 流量，按标定峰值也约 1.991 µs。small 因此不实施 Split-K。

## paper

现有 paper candidate 为 **1160.09 µs**，MLX baseline 为 **1155.36 µs**，实测 fp16 roofline 约 **1163.48 µs**，已经接近计算下界。当前 grid 为 32×32，即 **1024 个输出 threadgroup**，不存在需要通过 Split-K 增加的输出并行度。

每个 split 的 fp32 partial 写+读为 32 MiB；Split-2 合计至少 **64 MiB / 127.42 µs**，约相当于当前 candidate 的 **10.98%**，尚未计入归并输出和额外 stage。它没有可补偿的计算余量，因此 paper 同样不实施 Split-K。

`experiments/gemm_splitk_probe.py` 可以重跑真实 Metal floor。`P2-L/evidence/analysis.json` 由该 floor 和固定 P3 锚点通过 `tests/support/gemm_splitk.py` 计算，不能手改结论。CPU 测试复核公式与拒绝原因，真实 Metal 节点重跑 probe 并只检查拒绝条件，不钉墙钟浮点逐值相等。

本阶段 `implementation_started=false`、`candidate_source_added=false`、`publication_allowed=false`。ScratchSpec 没有 Split-K 专用类型：scratch 只有 `name`/`dtype`/`size_terms`/`init_policy` 四个字段，将来某个任务若确实输出并行度不足、归约成本可被覆盖，也只能用这些字段声明一块 scratch，不新增类型；不因为 conv2d 的 SHARED 成功就强行推广。
