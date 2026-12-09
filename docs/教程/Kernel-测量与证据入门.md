[English](Kernel-测量与证据入门.en.md) | [简体中文](Kernel-测量与证据入门.md)

# Kernel 测量与证据入门

这篇写给第一次读 ShapeForge 成绩单的人。它回答一个常见问题：一个数字到底是“这次自测看见的”“搜索当前采用的”，还是“可以对外说的确认结论”。

先记住一句：**测量、搜索选择、确认和发布是四件事。** 前一关的数字不能自动升级成后一关的证据。

### 读报告的词汇

这里读到的对象通常是 schema-4 EvalReport（常保存为 `report.json`），或由它派生的搜索/确认文档。它记录一次评测，不是发布证书。

| 术语 | 白话意思 |
| --- | --- |
| `status` / `stage` | 本模式的判决和最后到达的关卡。先看这两项，再看速度字段 |
| SHA | 精确候选字节的内容身份。它说明测的是哪份，不说明结果能否发布 |
| `reps` | 协议里重复的计时轮数，不是独立机器数或 fresh 输入批数 |
| `cv` | 变异系数（coefficient of variation），表示多次计时的离散程度；再小也不能修复错误输出 |
| `cache_hit` | 复用了以前记录的结果，不是一次 fresh execution |
| 安静计时（quiet timing） | 噪声与环境检查足以支持当前判定的测量窗口，不只是中位数看起来很小 |
| 消融（ablation） | 只改或删除一个机制，其余保持不动，再在同一窗口比较 |
| roofline | 用声明工作量和设备实测上限建立的模型，不证明候选已经最优 |
| 分片（shard） | 独立判定的一片形状组合。平均值不能遮住它的局部退步 |
| `publication_allowed` | 对外发布边界。为 `false` 时，搜索或确认数字仍不能写成已发布 |

## 四种数字分别能说什么

| 数字 | 从哪里来 | 可以怎么用 | 不能怎么说 |
| --- | --- | --- | --- |
| quick 结果 | 一次经过编译、ABI、安全和正确性，并在 benchmark 前停止的评测 | 判断这版是否先值得继续 | 不能当性能 |
| timed 自测 | 本场窗口里的正确性与计时 | 决定下一版怎么改 | 不能说已经发布 |
| ab 比较 | 两个或多个候选在同一 GPU 窗口交错计时 | 做消融或选下一版 | 不能当发布证据 |
| fresh confirmation | 搜索种子复核后再换 fresh 种子复测 | 进入确认结论的必要证据 | 仍不表示无条件生产授权 |

搜索期的 `best_speedup` 是从多次嘈杂测量里挑出来的最好观察，天然偏乐观。它可以帮助下一轮写核，不能当作对外加速比。

## 一份报告按什么顺序读

不要先找最大的加速比。按这个顺序读：

1. **身份**：候选 SHA、任务、dtype、size、target、backend、协议是否一致。
2. **正确性**：所有 case、最终 `read_write` 状态和 workspace 是否通过。
3. **计时边界**：reps、cv、是否缓存命中、是否 timing uncertain。
4. **基线**：和哪一个登记 baseline 比；强弱基线不能混写。
5. **覆盖**：这是 small、paper、某个 variant，还是整个声明域。
6. **结论等级**：搜索观察、同窗口对照、fresh confirmation，还是没有可发布结论。

```mermaid
flowchart TD
  A["一次测量"] --> B{"候选与报告身份一致?"}
  B -->|否| C["不能引用"]
  B -->|是| D{"同一窗口或可直接比较?"}
  D -->|否| E["只作下一次实验线索"]
  D -->|是| F{"计时安静、非缓存、覆盖足够?"}
  F -->|否| G["标不确定或 unknown"]
  F -->|是| H{"fresh confirmation 绑定同一候选?"}
  H -->|否| I["只作搜索/消融观察"]
  H -->|是| J["进入确认结论候选；仍看发布谓词"]
```

## 正确性先于计时

正确性不是“输出差不多”。本仓库按任务的 `tolerances + scaled_error` 判断，还检查最终 `read_write` 状态和声明的 workspace 清理规则。下面这些都不能靠性能数字抵消：

- 少写一个输出或 final state；
- 越界写保护带；
- 修改只读输入；
- 用旧 scratch 冒充本轮新结果；
- 候选没覆盖时把 fallback 的结果和时间算成 variant 的；
- 只在搜索种子上通过。

所以读性能时先确认正确性是 `ok`，再读时间。

## 同窗口为什么重要

同一个 kernel 在两次独立运行里可能差几个百分点；机器上其它程序、缓存状态和输入数据都会改变时间。因此比较两个版本时：

1. 用两个 SHA 明确不同的完整候选；
2. 在同一进程、同一 GPU 窗口里交替发射；
3. 读中位数和逐轮配对比，而不是两个独立中位数相除；
4. 加一份同字节 control（术语：拿同一候选再启动一次），估计这段窗口能分辨的最小差异；
5. 如果 A/B 差异小于这段窗口的分辨能力，就标“不够判”，不硬说 A 更快。

`tcenv ab` 的“只读”**只指不改候选字节、自测账本和晋级状态**：它仍会在真实 Metal GPU 上发射工作。它不写 self-check ledger、不扣 timed 配额，也不产生 `promotable` 结果，但仍需 GPU 授权。

## roofline 不是“离峰值还有几倍”的口号

roofline 先用任务的 `work_accounting`，看**声明的参考算法**给这件事记多少 FLOP 和字节。这些是模型假设，不是横跨一切可能实现的、与算法无关的数学最小值。

- 计算密集时，看接近实测矩阵或 FMA 峰值多少；
- 访存密集时，看接近实测带宽多少；
- 只有模型下界，没有真实最优；`roofline.bound_kind=reference_algorithm` 不是硬件承诺。

一个候选达到峰值的 80% 不一定好：它可能算错、覆盖很窄、fallback 占了大头，或基线太弱。反过来，离峰值较远也不一定坏：当前形状可能太小，启动和同步开销已经主导。

## 搜索、确认、发布不要混

### 此刻最多能说什么

按证据已经到达的最远位置写结论，不按数字大小写：

| 阶段 | 此刻最多能说什么 | 仍不能说什么 / 下一步 |
| --- | --- | --- |
| 构建证据 | `build` / `BuildProvenance` 固定了候选字节、产物和工具链身份 | **构建证据不是评测证据**；还须实际执行，才能谈正确性或速度 |
| `quick` 自测 | 本模式要求的编译、ABI、安全和差分通过；没有计时 | 没有性能数字，只能决定是否值得继续 |
| `timed` 自测 | 这一 SHA 在本窗口里的正确性与计时观察 | 只指导下一版；不等于 search best、fresh confirmation 或发布 |
| 搜索期 search best | 外层 `full` 复评且过晋升门后，`best_speedup` 可用于选种子 | 有选择偏差，不是确认或发布值；搜索/探索不可发布时保持 `publication_allowed=false` |
| `confirm_subject` 第一段 | 当前优胜者已按搜索种子 7、`reps=3` 重新构建、执行并通过复核 | 只准进入 fresh 段；第一段不是完整确认 |
| `confirm_subject` fresh 段 | 按不同于 7 的 fresh 种子、`reps=15` 复测；两报告、expected、身份和安静计时都通过后，sidecar 才为 `status=confirmed`，确认值只取 fresh 报告 | **fresh confirmation 不自动等于发布**；不能用 `best_speedup` 递补 |
| 唯一发布谓词 | `conclusion_of_run → conclusion_verdict`（v2 为 `_v2_conclusion_verdict`）全部通过后，才可形成从 fresh 报告重算的发布加速比 | sidecar、源码/Track、重算或结果数值对账任一失败都不发布；这里不声明任何现有 run 已发布 |
| 停止 / 不可发布 | 只能陈述停止、失败、unknown 或不可发布及其原因 | 无基线、无优胜者、评测不可用、确认最终拒绝或谓词失败时发布值为空，对外保持 `publication_allowed=false`；不得回退 `best_speedup` |
| Shape portfolio 另行判定 | 每个 shard 独立满足 `latency_ratio <= 1.10`，再按各自范围描述 `specialized_hit_speedup` 与含真实 fallback 的 `effective_end_to_end_speedup` | fallback 不给 variant 记功，聚合值不能掩盖局部退步；`PerformanceReport.publishable` 不是对外发布许可 |

当前 v2 的确认只针对优胜候选：先按搜索种子 `reps=3` 复核，再按 fresh 种子 `reps=15` 复测。旧的 `confirm_batches`、`confirm_top` 是遗留字段，不要按 v1 的挑战者池理解。生命周期的流程图见 [架构/评测.md](../架构/评测.md)；图中的可发布分支不表示当前已有可发布结果。

## 这六种说法要改

| 错误说法 | 为什么错 | 正确写法 |
| --- | --- | --- |
| 搜索看到 1.57×，所以确认 1.57× | 搜索最好值有选择偏差 | 写搜索最好值；确认值另列 |
| `ab` 里 A 快，所以发布 A | `ab` 是只读消融 | 写同窗口中位数、控制和不适用边界 |
| 这颗 kernel 很快 | 没有身份、形状、基线和计时窗口 | 写任务、dtype、size、SHA、baseline、中位数和 cv |
| 缓存报告等于重测 | 缓存命中不是新执行 | 写 `cache_hit`，需要 fresh 时重跑 |
| 模拟 NPU 和真机一样 | 模拟不能证明真实设备正确性或性能 | 写 `simulated=true` |
| 几何平均 `latency_ratio` 是 1.05，全域达标 | 平均值可以遮住某个超过冻结 1.10 上限的 shard | 每个 shard 独立满足 `latency_ratio <= 1.10`，再描述汇总 |

## 读一个结论前先问十个问题

1. 候选源码 SHA 是否写清？
2. 任务、dtype、size、target、backend 是否写清？
3. 比较的是哪个登记 baseline？
4. correctness 是否覆盖任务声明的 case？
5. 最终 `read_write` 状态是否也正确？
6. 时间来自 wall、GPU timestamp，还是融合命令缓冲？
7. reps、cv、是否缓存命中是否写清？
8. 这是搜索期、ab、还是 fresh confirmation？
9. fallback 或 domain 外实例有没有混进 variant 成绩？
10. 当前是否允许 publication？

有一个回答不了，就把结论降级，不要补故事。

## 一条可复核证据的最小格式

```text
Claim: <只写一句话命题>
Candidate: <任务/dtype/size/track/SHA>
Baseline/control: <比较对象与 SHA>
Measurement: <命令、reps、窗口、cache_hit、timing_uncertain>
Result: <中位数、cv、逐轮比或身份状态>
Counterexample: <失败 case、误差或 unknown>
Boundary: <不能外推到什么 shape、target、task、backend>
```

少一项就标 unknown。`unknown` 不是失败；伪造一个完整证据链才是失败。

## 继续读

- 还没写过第一颗候选：[Kernel 生成新手第一课](Kernel-生成新手第一课.md)。
- 第一次参与仓库协作：[Agent 新手第一课](Agent-新手第一课.md)。
- 搜索选择、确认与发布的完整规则：[架构/搜索.md](../架构/搜索.md)。
- 正确性、计时边界和报告字段：[架构/评测.md](../架构/评测.md)。
- 结果、索引与发布原因码：[架构/数据层.md](../架构/数据层.md)。
