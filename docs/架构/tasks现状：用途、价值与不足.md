[English](tasks现状：用途、价值与不足.en.md) | [简体中文](tasks现状：用途、价值与不足.md)

# `tasks/` 现状：有什么用、为什么不够、怎样演进

日期：2026-10-28

> **一句话结论**：`tasks/` 是写核评测的题面，不是生产算子库。
>
> **本文状态（2026-10-28 快照）**：正文描述的是迁移前的 `task.py` / `kernel_triton.py` 布局。现行题面是 `tasks/<op>/opspec.json` + `reference.py`。preserved v1 只在 `tests/support/golden/shared/v1-track/`。下面的分析保留作当时的不足记录，不要当成当前目录结构。第 4 节已按现行 v2 CLI 更新，其余各节仍是当时的事实。

### 先看历史快照与现行差异

| 当时的不足或计划 | 当前事实（以代码为准） |
| --- | --- |
| `task.py` / `kernel_triton.py` 是题面 | 现行生产题面只有 OpSpec v2 目录；v1 文件仅是测试夹具 |
| 还没有独立 OpSpec 与 typed schema | `opspec.json` 已有结构 schema 和语义校验器；`load_task_contract` 是唯一装载入口 |
| shape 与默认 `threads` 藏在 builder | 几何改由候选的 `/* taic-launch */` / `execution_geometry.json` 声明；没有逐题 LoweringProfile 兜底 |
| 还计划 `BuildProfile` / `lower(instance, build_profile)` | 这是历史方案名，不是现行任务目录或新增注册表的要求；当前候选拥有几何 |
| 还计划 shape dispatcher / fallback | exact dispatch 与独立 fallback 机制已实现；缺的是生产 binding、灰度、回滚等部署层，不是机制本身 |
| NPU 只能设计参考 | 清微离线协议与数据模拟已完成；真实 NPU 设备验收 NPU-P0 仍阻断，不能写真机正确性或性能 |

因此 §5–§8 是**当时的不足与迁移方案**，不是当前迁移待办。表中旧名 `OpSpec.json`、`numerics.tolerance_policy` 也不要当成现行文件名或字段名；实际是 `opspec.json`、`numerics.tolerances`。

## 0. 先回答“有没有用”

| 问题 | 答案 |
| --- | --- |
| `tasks/` 是生产算子库吗？ | **不是。** 不能把它当成 PyTorch/MLX 那样的 RMSNorm/GEMM 调用库。 |
| 它是不是玩具？ | 若误当工业产品，确实像玩具；若当**写核 Agent 的题目、标准答案、基线和自检材料**，它是实用工具。 |
| 它对谁有用？ | 写核 Agent、评测器、性能/验证工程师、做搜索与回归实验的人。 |
| 它能直接部署吗？ | 不能。缺少生产 binding、注册、dispatcher、发布证据包、灰度和回滚。 |
| 对 NPU 有用吗？ | 有离线协议与数据模拟的参考价值；真实生产实现只有 Apple Metal。清微 NPU 真机后端/设备未接入，NPU-P0 仍阻断。 |

## 1. 当前这套 `tasks/` 到底是什么

一次写核任务实际需要五类信息：

```mermaid
flowchart LR
  A["题面：算什么"] --> T["Task"]
  B["启动合同：怎样调用"] --> T
  C["标准答案：怎样判对"] --> T
  D["性能基线：跟谁比"] --> T
  E["输入与容差：怎样测"] --> T
  T --> S["taic 搜索：模型写候选"]
  T --> E2["tcenv.evaluate：独立判卷"]
```

| 信息 | 2026-10-28 的承载 | 现行承载 |
| --- | --- | --- |
| 题面 | `kernel_triton.py` | `opspec.json` + `reference.py`；Triton 文本只留在 golden 与 R0（早期构建身份阶段）留存的 draft-files |
| 启动/ABI 合同 | `Contract` | OpSpec v2 合同，由 `load_task_contract` 装载 |
| 标准答案 | `reference` | `reference.py` |
| 自检核 | `naive.metal` / `reference_sources` | 可选 `known_good.metal` |
| 输入生成 | `gen_inputs` + `cases` | `reference.py` 与 opspec cases |
| 容差 | `rtol`、`atol_rel`、`exact` | 决定什么误差可接受 |
| 性能基线 | `baselines` | MLX、torch_mps 等厂商或框架实现，供计时比较 |
| 任务身份 | `task_fingerprint`、contract/triton 哈希 | 绑定任务、缓存、运行记录和确认结论 |

**因此，`tasks/` 是“写核—判卷”所需的输入包，不是最终交付的 kernel 包。**

## 2. RMSNorm 的三个文件分别怎么用

下面三行是 2026-10-28 的 v1 文件。现行 `tasks/rmsnorm/` 没有 `task.py`、`kernel_triton.py` 或 `naive.metal`。

| 文件 | 当时的用法 | 常见误解 |
| --- | --- | --- |
| `tasks/rmsnorm/task.py` | 用 `build(dtype, size)` 装配评测任务：选择 shape、合同、参考、输入、baseline 和容差 | 不是生产 RMSNorm 的 Python API，也不是完整 OpSpec |
| `tasks/rmsnorm/kernel_triton.py` | 给 Agent 看的算子规格与优化起点 | 不是给主 Python 环境直接执行的参考实现 |
| `tasks/rmsnorm/naive.metal` | 用已知正确的 Metal 核检查编译器、ABI、数值和安全门 | 不是性能最优实现，也不应直接当生产发布候选 |

`SHAPES = {"paper": (4096, 4096), "small": (64, 512)}` 是当时任务的两档形状；`threads=(256,1,1)` 是当时 Metal 启动策略。**前者是 shape 实例，后者是后端启动决定，不应该混藏在同一个 builder 中。** 现行形状在 `opspec.json`。

## 3. 现在它具体有什么用

### 3.1 给模型一道边界明确的题

模型不是只拿到“写一个 RMSNorm”这句话，而是能拿到：

- 数学语义与 Triton 规格；
- 输入输出 dtype、shape、参数槽位；
- 固定或允许调整的启动合同；
- 已知约束、示例和反馈。

这减少的是语义与 ABI 猜测，**但不能保证模型真的算对或算快**。

### 3.2 自检评测系统本身

`naive.metal` 是已知正确实现。把它交给同一个 `evaluate()`，可以区分：

- 是评测器/编译器/ABI/安全门本身坏了；
- 还是模型候选写错了。

这是它非常重要、但容易被忽视的价值。

### 3.3 独立判卷

评测器用 `reference`、输入分布、容差、保护带和多次启动检查候选，不只听模型自报“我写好了”。

当前关卡顺序是：

```text
编译 → ABI → 安全 → 数值 → 计时
```

数值通过只表示这次检查通过，不等于形式等价，也不等于更快。

### 3.4 比较不同候选和调度方案

同一道题可以比较：

- 不同模型/委员会生成的候选；
- 不同 tile、线程组、buffer、流水或算法变体；
- 当时可比较候选与 naive、厂商库和编译基线；现行只比较 `baselines.json` 登记的实现（Triton→Metal 编译基线已退役）；
- 搜索最好值与后续独立确认值。

### 3.5 做回归与实验

当时 `Task` 同时被 `taic.orchestrator` 和 `tcenv.evaluate` 使用；现行则由 `TaskBinding` / `TaskContract` 把同一题面交给搜索与 `V2LocalEvaluator`，worker 内再投影成评测 `Task`。`task_fingerprint` 让运行和确认绑定任务身份，减少“拿另一道题的证据冒充本题”的风险；不要再把已删除的外层 `evaluate()` 当成当前入口。

## 4. 现在怎样实际使用

### 4.1 只读查看，不需要设备或模型

```bash
# 看任务清单：只列 v2 标准目录（dtype/size/inputs/min_bytes/flops）。--size 默认 paper；某题没有这个档时退回它的默认档。没有 --legacy。
uv run python -m tcenv.cli tasks --size small

# 查看已有搜索的结论（只读）
uv run python -m taic.cli brief RUN_DIR
```

`tcenv tasks` 只列 v2 标准目录，参数只有 `--size`。`tcenv show <task>` 经 `bind_task` 打印现行题面、ABI 和参考。`naive` 与 `eval` 已不在 `tcenv` 命令行上。评测入口是 `tcenv eval-v2`；题面本身直接读 `tasks/<op>/opspec.json`。

### 4.2 用已知正确核做自检（需要明确 GPU 授权）

```bash
uv run python -m tcenv.cli eval-v2 kda tasks/kda/known_good.metal --quick
```

`known_good.metal` 在 v2 里只被 `load_task_contract` 读入并计入 `known_good_sha256`，没有专门的
自检子命令；要跑它，就把它当候选交给同一条 `eval-v2` 路径（只有部分题带这个文件）。
这条路不调用 LLM，没有模型费用，但会真实编译和执行 Metal kernel。

### 4.3 评测自己的 kernel（需要明确 GPU 授权）

```bash
uv run python -m tcenv.cli eval-v2 rmsnorm /path/to/kernel.metal --quick
```

`eval-v2` 的参数是 `<task> <kernel.metal|envelope>` 加 `--quick` / `--timed`（另有 `--dtype` / `--size`，以及 `--seed` / `--reps` / `--json`）。`--dtype` 默认 `fp16`（只接受 `fp16` / `bf16`）；`--size` 未给时，题里声明了 `paper` 档就用 `paper`，否则用它的默认档（`discovery.default_instance.size`；文档没写 `discovery` 时取第一个声明的档）。`--quick` 只做编译、ABI、安全和数值；`--timed` 加计时。两个开关都不给时走 `full`，同样在正确性后跑计时；现行 v2 的 `full` 不再附带 tight 着色器校验，本地与远程生产适配器都拒绝 `mode=validate`；评测 envelope 必须显式加 `--track`：`msl-bundle` 的包用 `--track msl-bundle`，TileLang 的包用 `--track tilelang-pipeline`（选它已验收的最高版本）；默认的 `msl-single` 按单文件 MSL 交付，不会按文件内容自动切换。

### 4.4 让模型搜索（需要另行明确模型费用与 GPU 授权）

使用 `taic run` / `taic resume`。它们不是“运行 tasks 目录”，而是启动完整的：

```text
新会话生成候选 → 外层独立评测 → 反馈 → 搜索 → 确认复测
```

**以上命令都只是使用示例，本文没有执行。**

## 5. 2026-10-28 看到的不足（历史）

### 5.1 当时是 MSL 专用题夹具，不是中立语义合同

| 问题 | 具体表现 | 后果 |
| --- | --- | --- |
| 语义与启动策略混在一起 | RMSNorm 的数学语义、shape 与 `threads=256` 都写在 `build()` | 无法中立复用到 NPU；启动策略也不易单独审查 |
| 没有独立 OpSpec schema | `Contract`、`Task`、`Task.meta` 分别承载不同事实 | 新增字段容易形成双真相，AI 也不知道该信哪份 |
| 容差/参考/baseline 与任务装配耦合 | 这些信息只有 Python 实现和调用约定 | 难以独立版本化、检索、校验与迁移 |
| `meta` 是 dict | `ieee_*`、`domain_case`、`source` 等没有 typed schema | AI 无法可靠枚举、拒绝未知键或做字段级诊断 |
| `spec_text` 固定为 Triton 模板 | 每条 IR/DSL 路线没有独立题面和技能绑定 | 多 IR/DSL 时容易把一种模板硬套给所有后端 |

### 5.2 当前题目不是隐藏的生产 oracle

`tasks/` 中的 reference、naive source、shape 和 baseline 都是可读工程材料，主要为了开发与评测，**不是完整的防作弊隐藏测试集**。

可信验收还需要：

- fresh/hidden shape 和输入分布；
- 输出毒化、输入不变性与多次启动；
- generated/fallback/unknown 执行路径分账；
- 计时后 fresh-input 复验与绑定源码/target 的确认；
- 候选不可修改 golden、容差、计时与评分材料。

因此不能因为某个候选通过 `tasks/` 的公开用例，就宣称它对所有输入正确或可以发布。

### 5.3 没有生产交付层

| 当前已有 | 工业仍缺 |
| --- | --- |
| 候选 `best.metal` | 可部署包、binding、安装与版本注册 |
| `result.json` / `confirm_report.json` | 签名 release manifest、证据包和发布 owner |
| `execution.json` 的 site/epoch allowlist（运行证据） | 生产环境的部署绑定、发布 owner 与运营许可 |
| exact dispatch / fallback 机制与搜索确认结果 | 生产 binding、服务化 dispatcher、灰度与回滚 |
| 反馈与经验文本 | 有来源、实测、版本、适用域、退役条件的知识生命周期 |

### 5.4 只有 Metal 真实实现

`tasks/` 的当前题面、naive 源码、baseline、启动几何和计时逻辑主要围绕 Metal/MSL。NPU 侧即使复用部分语义，也还缺：

- 独立 backend 与 target profile；
- CANN/SDK/驱动、构建与安装路径；
- host tiling、UB/L1/L0、同步与 launch 证据；
- 真实数值、路径、性能与站点验收。

**不能用 Metal 的任务证据宣称 NPU 已支持或已提速。**

## 6. 当时从 Task 到目标结构的映射（历史方案）

这张表保留当时的规划语言；它已经指导过 v2 迁移，不是让现行目录再迁移一次。

| 当时 `tasks/` 字段/文件 | 当时设想的归属 |
| --- | --- |
| `formula`、Triton 语义、dtype/layout/acc、容差政策、用例域 | **OpSpec.json**：唯一语义事实源 |
| `SHAPES` | OpSpec `sizes`，并增加 `usage = golden / benchmark`，避免 tail 自动进入性能域 |
| `grid` / `threads` / math / launch 形式 | **BuildProfile**：后端与启动配置 |
| `contract` | 由 `lower(instance, build_profile)` 派生的 DTO，不再手写 |
| `kernel_triton.py` | 每个生成 track 独立的 `spec_text` / skills |
| `reference`、`gen_inputs` | 独立、只读的验证 artifact，不变成 OpSpec 字符串 |
| `naive.metal` / `reference_sources` | 按 backend 绑定的已知正确参考 artifact |
| `baselines` | 带版本、target 与测量协议的 baseline registry |
| `rtol` / `atol_rel` / `exact` | OpSpec `numerics.tolerance_policy` |
| `flops` / `min_bytes` | 唯一推导器或唯一显式字段，禁止两处分别手写 |
| 候选源码 | candidate artifact + `candidate_sha256` |
| `result.json` / `confirm_report.json` | BuildEvidence + release manifest + dispatcher 输入 |

## 7. 当时推荐的演进方式（不要当成新待办）

下图是 2026-10-28 的迁移顺序。OpSpec v2、候选几何和统一构建/确认门已经落地；它用于解释当时怎样降低迁移风险，不要求恢复 `lower` 或逐题 BuildProfile。

```mermaid
flowchart LR
  A["保留当前 tasks<br/>作为真实对照"] --> B["RMSNorm 写 OpSpec.json"]
  B --> C["instantiate + lower<br/>逐字节生成旧 Contract"]
  C --> D{"与现有 describe/header/spec_params<br/>逐字节一致？"}
  D -->|是| E["再迁移其他 task"]
  D -->|否| X["停止并修语义/映射<br/>不要扩大重构"]
  E --> F["唯一构建与确认门"]
  F --> G["生产 binding / dispatcher / fallback"]
```

### 不建议的做法

- 一次性把全部 task 改成另一套格式，却没有逐字节回归；
- 把 `threads`、CANN、soc/core/UB 全塞进 OpSpec，重新制造后端耦合；
- 只用“通过当前 tasks”证明生产正确与性能；
- 为了多 IR/DSL 复制多份语义合同；
- 把 `best.metal` 直接当生产 release。

### 建议的顺序

1. 先把 RMSNorm 的当前事实写成 OpSpec；
2. 用 `instantiate + lower` 逐字节复现当前 Contract 与 `spec_params`；
3. 证明无行为变化后，再迁移其他 task；
4. 接入统一构建与确认门；
5. 最后才讨论生产 dispatcher 和真实 NPU。

## 8. 最终判断

| 角度 | 判断 |
| --- | --- |
| 作为写核 Agent 的题夹具 | **有用且已经实用**：题面、合同、参考、输入、基线、判卷和确认链都存在 |
| 作为验证器自检工具 | **很有用**：`known_good.metal`（只有部分题带；2026-10-28 时这一步叫 `naive`）能区分 harness 问题与候选问题 |
| 作为 AI 友好的长期语义格式 | **不足**：需要 OpSpec.json、typed schema、明确权威和字段级诊断 |
| 作为生产算子系统 | **明显不足**：缺 binding、注册、dispatcher、发布证据、灰度与回滚 |
| 作为 NPU 实现 | **尚未成立**：当前真实实现是 Metal，NPU 仍需独立后端与真机验收 |

**所以最准确的定位是：保留 `tasks/` 作为真实评测与回归材料，同时用 OpSpec/BuildProfile 把它们升级成可复用、可校验、可发布的工业合同，而不是把当前 tasks 全删掉或继续当生产库使用。**

这句是当时的结论。放到当前，应读成：OpSpec v2 迁移与候选几何已经完成，shape 分派/fallback 机制已经存在；仍不能把 `tasks/` 当生产算子库，也仍缺生产部署、灰度、回滚与真实 NPU 验收。

相关设计：[`构建与评测身份.md`](构建与评测身份.md)。
