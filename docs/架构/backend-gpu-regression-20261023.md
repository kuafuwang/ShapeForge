[English](backend-gpu-regression-20261023.en.md) | [简体中文](backend-gpu-regression-20261023.md)

# Backend GPU 回归（2026-10-23）

## 这篇讲什么

> 本文是 2026-10-23 的一次性本地回归记录。下面的数字和结论只对应那天的代码、机器状态和本地日志，不随代码更新，也不能当作当前基线。后续复跑应按文末条件重新记录。当前项目状态见 [AGENTS.md](../../AGENTS.md)。

导读先分清三个概念：**smoke** 是每题跑一次编译、正确性和计时的冒烟检查；**GPU timestamp** 是设备时间戳，不等于端到端墙钟；**pp** 是百分点。文中的 P0 是当时“后端 Phase 0 基线”阶段的名称，“正式 P0 发布记录”也只是这次历史回归的口径，不代表当前生产发布许可。

```mermaid
flowchart LR
  d23["2026-10-23<br/>16 题 smoke + 6 次 P0 对比"] --> fail["GPU timestamp 临界超门<br/>不更新基线"]
  fail --> d24["2026-10-24<br/>另取 3 次独立样本"]
  d24 --> pass["当时固定门全部通过<br/>记为历史 P0 发布记录"]
  pass --> now["之后代码或机器变化<br/>必须重新确认，不能沿用旧数字"]
```

范围是用户授权的两项：

1. 每个 task 跑一次编译 + 正确性 + 计时 smoke；
2. `flash_attention` 与 `docs/架构/backend-phase0-baseline.json` 的 P0 基线对比。

没有模型调用；只使用本机 Metal。

两份记录的关系：

| 日期 | 做了什么 | 结论 |
| --- | --- | --- |
| 2026-10-23 | 16 任务 smoke + P0 对比，本地跑 6 次 | smoke 全过；GPU-timestamp 临界超门 0.028 pp，不更新基线 |
| 2026-10-24 | 按用户要求把 P0 作为正式发布门复跑，本地跑 3 次 | 所有门通过，按用户要求作为正式 P0 发布记录 |

## 1. 全任务 smoke

命令模式（`tcenv.cli naive` 子命令已随 v1 退役删除，今天照抄会报 `invalid choice`；本段只记录当天的命令，复跑同类 smoke 用 `uv run python -m tcenv.cli eval-v2 …`）：

```bash
uv run python -m tcenv.cli naive <task> --dtype fp16 --size paper --seed 12345 --reps 5
```

共 16 个 task，全部返回 `STATUS: ok (stage reached: done)`：

```text
sigmoid relu silu swiglu rmsnorm softmax reduction_sum rope
gemv gemm gemm_silu conv2d flash_attention lion bitdelta_gemm
mamba2_chunk_scan
```

原始输出在本地 `logs/gpu-smoke-20261023-204514/`，未提交。

## 2. Phase 0 对比

使用与基线相同的条件：

```text
task    flash_attention
dtype   fp16
size    paper
seed    105886635628786
mode    full
reps    15
source  tests/support/golden/metal/backend_phase0_kernel.metal
```

本地共跑 6 次，取全部 6 次的中位数；原始 JSON 在 `logs/gpu-phase0-20261023-204713/`，未提交。

| 指标 | P0 old | P0 recorded current | 本次 6 次中位 | 相对 old | 相对 recorded current | 2% / 0.03 门 |
|---|---:|---:|---:|---:|---:|---|
| candidate wall µs | 322.4375 | 320.3125 | 321.1730 | -0.392% | +0.269% | pass |
| candidate GPU µs | 299.6367 | 298.3711 | 305.7129 | **+2.028%** | **+2.461%** | **fail by 0.028 pp** |
| MLX µs | 331.4359 | 331.0750 | 337.9208 | +1.957% | +2.069% | pass |
| speedup vs MLX | 1.027907 | 1.033634 | 1.052796 | +0.024889 | +0.019162 | pass |

## 结论

- 16 个 task 的 smoke 全部通过；没有编译、ABI、安全、正确性或计时阶段失败。
- `flash_attention` 的 wall time 和 speedup 在 P0 门内；GPU-timestamp 中位数比 P0 old 高 2.028%，
  超出固定 2% 门 0.028 个百分点，属于临界失败。
- 单次运行有 GPU 时间戳和 MLX 基线的明显漂移（6 次中 GPU 为 298.8–318.7 µs，MLX 为 329.0–343.0 µs）；
  wall time 中最慢一次为 340.4 µs，其余为 319.1–323.3 µs。
- 因此本次**不更新 P0 基线、不把该差异写成确认回归，也不提交任何 kernel catalog 改动**。
  若要做正式发布门，应在机器更安静、GPU 温度稳定时重跑同一 seed/reps，并重新记录一份独立样本。

## 2026-10-24 正式复跑

用户要求把 P0 作为正式发布门复跑。条件与上文相同；当时机器负载为
`2.95 / 4.61 / 6.31`，仍高于理想安静线，但三次结果稳定，且全部通过固定门：

原始 JSON：`logs/gpu-p0-formal-20261024-004120/`（本地，未提交）。

| 指标 | P0 old | 本次 3 次中位 | 相对 old | 2% / 0.03 门 |
|---|---:|---:|---:|---|
| candidate wall µs | 322.4375 | 316.8203 | -1.742% | pass |
| candidate GPU µs | 299.6367 | 294.5703 | -1.691% | pass |
| MLX µs | 331.4359 | 326.5476 | -1.475% | pass |
| speedup vs MLX | 1.027907 | 1.030379 | +0.002472 | pass |

单次结果为：

```text
run 1: wall 314.1091, GPU 295.5962, MLX 322.7169, speedup 1.027404
run 2: wall 316.8203, GPU 294.5703, MLX 326.5476, speedup 1.030703
run 3: wall 317.9062, GPU 294.5299, MLX 327.5640, speedup 1.030379
```

`docs/架构/backend-phase0-baseline.json` 的 `current_runs`、`current_median`、
`delta_percent` 和 `passes` 已更新为这组结果；`old` 保持不变。

注意：这组复跑不是理想安静条件下的样本，但所有门均通过，因此按用户要求作为
正式 P0 发布记录。若之后机器状态或代码改变，应重新跑独立样本，不能拿本记录
替代新的确认。
