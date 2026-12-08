# ShapeForge：从库 baseline 驱动升级为硬件 SOL 驱动

> **状态：设计计划，尚未实施。**本次只编写计划，不授权代码实施、GPU 标定/实验、付费模型、trust 重签或 push。
> 设计基线：2026-11-26，`bb37147ddf3da931a3f2df6f3cd4b04e25af0ecf`；实施开始时须重新冻结真实 HEAD 与工作树。
> 方向修订：本文件取代同路径此前的“baseline 评分锚点 + advisory 工具”草稿。**目标是迁移生产主链路，不是给旧 baseline 体系添加可选分析器。**此前草稿的审查结论不自动适用于本版。
> 2026-11-26 可行性复核：无库计时和按 latency 搜索在现有结构上有明确改造点，**工程方向可行**；但 Apple GPU 没有可直接当作全芯片精确上界的公开参数表，必须区分条件硬件模型和物理证明，不能把文档通过或纯 CPU fixture 当作真实 SOL 已建立。
> 进度含义：本文“SOL 模式/主链路/默认”均指规划完成状态，不是当前代码事实；只有各阶段单独完成验收后才能登记为已实现、真机已验证或可发布。
> 外部依据：[SOL-ExecBench、KDA 与 SOLAR 如何组合](../可信harness/SOL-ExecBench-KDA-SOLAR组合机制.md)。采用硬件 SOL 建模思想，**不采用依赖 `t_b` 的 SOL-ExecBench 排行榜公式**；不是官方 SOL Score，也不宣称已经复现外部系统。

## 导读：SOL 是什么，先怎样算

**SOL（speed of light，光速）** 在这里是一个比喻：给定题目、硬件、精度和数据驻留假设后，理想实现也不应低于的**时间下限** `t_sol`。它不是光速的物理测量，不是某个实测最快 kernel，也不是加速比。

计算分三步：

1. **算语义工作**：冻结这道题必须做多少计算 `W_r`、跨每层存储必须搬多少字节 `B_l`，并写明 MAC 怎样折算 FLOP、累加精度和缓存假设。
2. **选硬件能力**：为对应执行资源选择峰值 `P_r`，为对应存储层选择带宽 `BW_l`；公开规格、推断参数和实测可达值必须分开标记。
3. **取最慢的必要条件**：分别算 `W_r / P_r`、`B_l / BW_l`，有证据时再加入串行依赖下限 `T_dependency`，取最大值得到 `t_sol`。可重叠的计算和访存不能机械相加；共享执行单元上的工作也不能漏算。

```mermaid
flowchart TD
  work["冻结 workload<br/>OpSpec、reference、shape、dtype"] --> semantic["语义工作模型<br/>每类计算量 W、每层字节 B、依赖"]
  hardware["版本化硬件模型<br/>资源峰值 P、层级带宽 BW、假设"] --> sol
  semantic --> sol["t_sol = max<br/>计算项 W/P、访存项 B/BW、依赖下限"]
  sol --> candidate["独立测同一候选的<br/>端到端 t_candidate_wall"]
  candidate --> efficiency["sol_efficiency = t_sol / t_candidate<br/>sol_gap = t_candidate / t_sol"]
  efficiency --> audit{"模型、身份、计时都有效？"}
  audit -->|否| unknown["保留真实 latency<br/>SOL 为 unavailable / unknown / invalidated"]
  audit -->|是| fresh["仍需 fresh confirmation<br/>不是搜索分数直接发布"]
  candidate -->|快于 t_sol| review["保留原始值并审计模型<br/>不截成 100%，也不自动判作弊"]
```

| 尺子 | 回答的问题 | 与 SOL 的关系 |
| --- | --- | --- |
| **roofline（屋顶线模型）** | 计算能力或内存带宽哪一边先限制性能 | 最简单的 SOL 可以就是 `max(FLOPs / 计算峰值, bytes / 带宽)`；本文的 SOL 还允许细分执行资源、存储层级和依赖 |
| **经验 roofline** | 用实测可达吞吐估计当前机器上的参考边界 | 适合诊断，不能只因改个名字就成为可发布的物理解析 SOL |
| **库 baseline** | 当前候选比某个 Torch/MLX/旧实现快还是慢 | 是实现间比较；SOL 不需要库时间 `t_b`，两者不能混成分母 |
| **headroom** | 当前实现离某个边界还有多少空间 | 是优化线索，不是保证收益；换算法后原模型可能不再适用 |
| **实测最快值** | 已观察到的最好一次或中位时间 | 只是样本，不自动成为理论下限 |

例如固定 `t_sol=10 µs`，候选端到端为 `20 µs`，则 SOL 效率是 50%、gap 是 2；这只表示“在该模型下用了理想下限的 2 倍时间”。若候选测得 `8 µs`，效率超过 100%，优先检查模型、单位、计时边界和身份，而不是发布一个“超过物理极限”的分数。

## 0. 最终要变成什么

升级后的默认链路：

```text
OpSpec + reference + 原始 workload
              │
              ▼
离线语义工作分析 + 版本化 Metal 硬件模型
              │
              ▼
冻结 SOLRelease：每个 workload 的 t_sol、假设、适用范围
              │
候选 ──► 编译 / ABI / 安全 / 正确性 / 候选独立计时
              │
              ▼
SOL 效率、离 SOL 倍数、资源限制与模型异常
              │
              ▼
程序决定下一颗种子 ──► fresh confirmation ──► 唯一发布门
```

**生产目标必须同时满足：**

1. 没有 MLX/PyTorch baseline 的任务也能完整计时、搜索、确认和发布合格的 SOL 指标，不再因缺 baseline 自动退成 correctness-only。
2. 主指标是 `sol_efficiency = t_sol / t_candidate`；另报 `sol_gap = t_candidate / t_sol` 与原始 latency。不需要 `t_b`，不需要专家核先“定分”。
3. 新搜索、任务书、结果、看板、确认和发布共同使用 SOL metric epoch；不能 UI 改名而内部继续按 library speedup 决策。
4. 库比较只允许显式启用的旁证；默认不创建/运行 baseline runner，不影响主指标、噪声判定、种子、早停、确认或发布。
5. 正确性仍由独立 reference 和既有 `tolerances + scaled_error` 决定；安全、候选身份、未见分片、fallback 分账不让位于性能分数。
6. SOL 模型缺失时仍允许候选计时和按 latency 优化；标为 `sol_unavailable`，不能回退为“看库 baseline”，也不能伪造 SOL 效率。

**不是目标：**CUDA/B200 移植、第三种 DSL、Graph Track、自动知识库、模型委员会扩张、真实 NPU、容器 Metal 通路或补做 remote versioned confirmation。生产首先覆盖本地 Apple GPU/Metal。

## 1. 指标定义：不要再引入 baseline

### 1.1 SOL 是哪一把尺

对一个冻结 workload，在硬件模型与语义工作假设下：

\[
t_{sol}=\max\left(\max_r\frac{W_r}{P_r},\ \max_l\frac{B_l}{BW_l},\ T_{dependency}\right).
\]

- `W_r`：各执行资源必须承担的模型工作量；`P_r`：对应精度/执行方式的硬件峰值。
- `B_l`：模型规定必须跨过第 `l` 个存储层级的字节；`BW_l`：该层带宽。
- `T_dependency`：有证据支持的串行依赖下限。首批可不启用；缺少该项必须标明模型忽略什么，不能假装已经分析依赖。
- 模型参数必须是无量纲一致的：`P_r` 用每秒操作数、`BW_l` 用每秒字节、`T_dependency` 用秒；所有工作/字节在求 max 前统一基本单位。禁止以 float 单位换算、MAC 约定或精度选择造成隐式“快一千倍”。
- 同一资源上的工作先按模型合并；不能对共享执行单元的工作分别取 max 后漏算，也不能把可重叠的 compute/memory 时间机械相加。

最小模型可以退化为普通 roofline，但不是所有算子都能用一个 FLOP 数除以 GEMM peak。融合、复用、矩阵/标量执行单元、特殊函数、累加精度、稀疏条件都属于合同。

### 1.2 主指标和原始量

```text
sol_efficiency_e2e = t_sol_work / t_candidate_wall
sol_gap_e2e        = t_candidate_wall / t_sol_work
candidate_wall_s   = 候选完整测量边界内的每次逻辑工作耗时
```

**默认搜索目标采用 E2E wall 口径**，保留候选的 Host Program、输入相关 prepare、workspace fill、编码、提交和等待等既定成本。

`t_sol_work` 是理想语义工作的模型时间；它不包含可随具体实现改变的 Host/launch 开销。因此 `sol_efficiency_e2e` 明确表示“理想工作时间 / 实际端到端时间”，不是声称建出了全部 Host 调度的精确时间预测。设备工作下界仅在所声明的执行与数据驻留假设下才能作为 E2E 的乐观参照；CPU/GPU 混合执行须有相应模型，不能套用纯 GPU 假设。

可附加 `sol_efficiency_device`，但必须有独立、匹配的 GPU 测量 scope。它不替代 E2E 主指标，也不能用来把 Host 工作藏到计时外。GPU span、逐 CommandBuffer busy 加总、逐 launch latency、批量摊销量分别记录，不互换。

固定向量：`t_sol=10 μs`，候选 `40/20/12.5 μs`，效率为 `25%/50%/80%`，gap 为 `4/2/1.25`。**任何公式都不出现库基线时间。**

### 1.3 SOL 的可信程度

- `analytic_hardware_sol`：按审核过的硬件资源与语义模型计算的 SOL；公开发布必须带模型版本、算法/数值/存储假设和适用范围。它是条件模型，不宣称对所有合法算法都给出了数学最优证明。
- `empirical_attainable_roofline`：按实测可达带宽/GEMM 吞吐得到的经验参考，只做诊断。旧 `profile.roofline` 属于这一类，**不能直接改名升格为生产 `t_sol`**。
- `unsupported/unknown/invalidated`：模型不可用；保留真实 latency，SOL 字段为 null。

Apple 参数不公开时允许由独立微基准与公开信息做硬件参数识别，但必须区分“观测值/推断参数/公开规格”，保存推导与误差。未经论证的微基准最好值只配当经验 roofline，不冒充物理峰值；某资源缺参数时阻断依赖该资源的 SOL 认证，而不是阻断整套 latency 搜索。

**参数识别的额外要求：**每个峰值/带宽参数给出上限证据或明确的推断状态、误差范围、原始样本和适用范围。独立 analyst 需复核“把这条微基准外推到这类资源”的理由；没有用假说覆盖全部共享执行单元时，保持经验诊断或 unknown，而非生成带有“analytic”标签的下界。

## 2. 现状与主链路改造点

本表是代码阅读快照，不是新执行证据。

| 当前事实 | 必须升级的部分 |
| --- | --- |
| `tcenv/taskcontract/baselines.py` / `loader.py` 把缺 baseline 与 `correctness_only` 联系起来 | 拆成显式 `correctness_only`、是否计时、是否有 SOL、是否请求库比较四件事；没有库不影响计时资格 |
| `tcenv/evaluate.py` 创建 baseline runners，并用 `speedup_policy` 生成主性能值 | 候选独立 benchmark 成为默认；SOL 来自冻结 release；库比较惰性、显式、隔离 |
| `profile.py::roofline` 用参考 FLOPs/min_bytes 和实测峰值，候选时间是 wall，标定有混合时钟 | 新硬件模型/工作分析独立建版；旧经验 roofline 不作新发布权威 |
| `taic/policy.py::candidate_eligible` 依赖 speedup；orchestrator/Candidate 多处按 speedup 排序 | 以原始目标 latency、候选自身噪声和 SOLRelease 评估；不往 `speedup` 字段塞 SOL 效率 |
| `_confirm_v2`、结果读盘、`experiments/common.py` 等有 baseline/speedup 前提 | 改为 metric-aware 的确认和唯一发布分支；SOL 没有库也可确认 |
| `tcenv/bench.py` 的部分 SE/CI/uncertain 判定依赖 baseline | 新候选自身 latency 统计、必要的 incumbent 配对和 SOL 数值投影；不把缺失 baseline 的 SE 补 0 |
| `at_roofline` 是当前经验早停启发式 | SOL epoch 不调用它；采用冻结 SOL 目标达成策略，不宣称达到物理最优 |
| portfolio 每 shard 1.10 与两本账已有冻结合同 | 设计新的无库依赖政策并显式批准迁移；旧 1.10 合同/证据保留，不能偷偷改分母 |
| schema-4 / run_config-3 / result、observe、resume 围绕旧字段 | 新 metric epoch、显式版本升级、旧报告只读隔离；所有消费者同步迁移 |

`TaskContract.fingerprint()` 及任务包当前包含 baseline 相关事实。不得通过悄悄删字段制造“同一旧身份”。新建 SOL problem/model/metric 身份，明确独立于库实现和库可用性；任务包摘要仍如实覆盖实际文件。

## 3. 离线 SOL 生产：硬件和语义都要建模

### 3.1 HardwareModel

**规划资产位置：**`targets/apple-m4-max/sol/`；不是现有能力。

每份模型固定：硬件配置、资源/执行单元、各精度及累加方式的峰值、带宽层级、频率政策、来源与不确定性、模型工具版本、适用缓存/驻留条件、原始参数识别证据。

- 不以 `target_id` 或设备名相同代替 GPU 配置相同。
- Apple 无法锁频时明确 `clock_policy` 与观测限制，不伪造固定频率；搜索/确认必须符合注册的环境政策。
- `bf16`、标量 ALU、矩阵 MMA、特殊函数不互相静默借用参数。
- DRAM、系统缓存、threadgroup、寄存器复用分开；ABI 声明 global buffer 不等于每次都从 DRAM 读取。
- 工作集/轮转/冷热状态属于测量合同；不能用 512 MiB 流式带宽解释全部 small/热缓存任务。

### 3.2 SemanticWorkModel

从 OpSpec、reference 及具体原始 shape 构造可审计的 WorkGraph/WorkLedger：操作类别、张量域、必要输入输出、依赖、允许的融合与复用假设、MAC/FLOP 规则及精度。

现有 `work_accounting` 是入口和交叉检查，不是自动可信的通用下界。对 ReLU/GEMM 先做独立手算与语义核对；对复杂题再引入受验证的图/DSL 翻译。若采用 SOLAR，固定源码版本、许可、适配器、原始 shape 分析与缩小 shape 数值验证；运行翻译代理必须另批付费，工具环境不污染生产 `.venv`。

这是**语义分析器**，不是 per-task kernel/tiling registry。它不生成候选调度，也不规定候选必须用某种算法。

候选算法不能决定自己的分母：同一 workload/release 的 `t_sol` 对全部候选相同。direct conv 工作量若不能约束合法 Winograd，就不能称全任务通用 SOL；应收窄模型声明或改进 workload 模型，而不是按候选自报算法给更有利分母。无适用 SOL 的合法候选仍可计时、搜索和确认原始 latency，不按作弊处理。

### 3.3 SOLRelease

题目/硬件版本构建期生成，不在每轮搜索里重新拟合。至少绑定：

- problem/OpSpec/reference/input-generator 身份；dtype、shape/layout/attrs、usage；
- HardwareModel、WorkModel、分析器、模型假设与验证范围；
- 每 workload 的 `t_sol`、资源限制项、单位、模型不确定性、支持状态；
- 测量边界、batch/rotation、环境匹配政策；
- 外部冻结的 authority/review 记录与 release digest。

候选字节、候选 latency 和可选库 baseline **不进入 SOLRelease 的推导**。模型变更产生新 release；原始观察不回写，旧分数不静默换尺重算。

fixed/L1 按实际 workload 分析；L2 按 resolved inputs 和冻结的 mixture/顺序/权重分析，不能拿 capacity shape 或 `sum(t_sol)/median(batch_time)` 拼错量。数据相关工作模型若需要宿主分析输入，分析在受信侧完成，其成本按预先定义的基准范围处理；私密输入和未见 key 不暴露给写核代理。

## 4. 评测、搜索和反馈迁移

### 4.1 无 baseline benchmark

- `full/timed` 是否计时由请求决定，不由 baseline 数量决定；只有显式 quick/correctness-only 才跳过计时。
- benchmark 支持“只有候选”和“候选 + 同字节 A/A control”；不要求库 arm 存在。
- 预热、rotation、输入恢复、workspace fill、Host Program、safety spot-check、watchdog 与 gpulock 语义不变。
- 抖动/attempt 选择只看主目标样本及明示 control；可选库 arm 不影响 quiet attempt、样本选取和 SOL 值。库旁证另窗执行并标明干扰风险，不回灌主窗口。
- 默认不 import/初始化 MLX/Torch baseline；reference 自己声明的依赖与 baseline 依赖分开处理。
- 缺 SOL 模型不阻断 benchmark；返回 `latency_measured + sol_unavailable`，不是 correctness-only。

### 4.2 种子晋升

同一 workload、目标与 metric/SOLRelease 下，`t_sol` 恒定，所以提高效率等价于降低目标 latency。直接比较：

\[
G=\frac{t_{incumbent}}{t_{challenger}}.
\]

这里 incumbent 是本次搜索已有候选，**不是库评分 baseline**。首颗安全、正确、计时合格的候选即可成为种子。

沿用“必须快过最小增益和噪声”的纪律，默认增益/噪声数值不因换指标被放宽；SE/CI 从候选自身样本推导。对当前同 seed 7 下的新候选报告和缓存种子报告，分别取 `s_c=sqrt(pi/2)*cv_c/sqrt(n_c)`、`s_i=sqrt(pi/2)*cv_i/sqrt(n_i)`。在没有配对/相关性证据时，按一阶近似用 **`s_c + s_i`** 保守合成比值不确定性，不能直接按独立误差 `hypot(s_c,s_i)`；只有有相应测量依据时才可缩小。各中位数 SE 公式本身依赖分布与有效样本量假设，不保证严格统计上界；必须经 A/A 验证适用范围，它不是置信区间。缺有效 SE 为不可判，不补 0。有必要时加入同窗口 E2E incumbent/challenger 比较，明确测量成本；现有 GPU-clock `ab` 不能直接代替 E2E 晋升证据。

无适用 SOL 时依然可按 latency 接力优化，标记为 `latency_only_until_sol_available`；不能伪造效率或以库 speedup 兜底。模型审计状态不应把“更快且正确”改判为 incorrect。

### 4.3 任务书和早停

任务书主成绩单展示：安全/正确性、latency、SOL 效率与 gap、限制资源、模型版本/假设、噪声可分辨增益、候选历史。`t_sol` 与粗粒度模型解释可以候选可见；unseen keys、master seed 和确认输入不可见。

SOL 模式停用旧 `stop_at_roofline`。新 `sol_target_reached` 仅指达到运行前冻结的任务目标效率，并满足模型有效、身份匹配、计时可判等条件；最终仍须 fresh confirmation。目标值必须事先登记，不预设“80% 就物理最优”。模型未知、效率异常或模型敏感性使达标不可判时，不据 SOL 早停，只用预算、patience、轮数与安全熔断。

两个委员会、`hmz` 新会话、费用上限、provider retry、checkpoint、NOTES/FEEDBACK、任务书预算/回执机制继续复用，不新增第三个常驻代理。

## 5. 确认、发布和 portfolio

### 5.1 Fresh SOL confirmation

复用 search/fresh 两份原始报告、独立 expected 重建与新输入纪律。模型/metric/environment/clock/scope 的身份加入三方核对，不要求 baseline 存在或 library speedup 非空。

发布记录包括 `confirmed_latency_s`、`confirmed_sol_efficiency_e2e`、`confirmed_sol_gap`、SOLRelease/Workload/HardwareModel/metric 身份、噪声与模型适用状态。搜索最好效率与 fresh 确认效率分列，不能互相回填。

- 正常发布 SOL 必须：真实 native 执行、安全且正确、fresh、无 cache、身份/模型匹配、计时可判、适用性有效。模型版本或假设改变意味着新 metric/release，旧发布不得自动沿用；只允许原样重放旧证据或创建显式标注的新复核，不能悄悄替换分数。
- `t_candidate < t_sol`：保留原始 `raw_efficiency > 1` 作为模型审计信号，不截成 100%、不奖励超物理高分、不自动判作弊；该次 SOL 发布为空。原始 latency 是否可发布由同一谓词的 latency-only 分支独立核验。
- 模型缺失/失效可发布合格原始 latency，但不能声称拥有已确认 SOL 效率。
- 发布是**一个 metric-aware 谓词**，不是旁路 JSON 自报。现行 `publication_allowed=false` 不被本计划直接开启；完成证据与人工批准后才允许对应范围的 SOL 发布。

### 5.2 新 portfolio 政策与历史 1.10

**这是必须显式审批的合同迁移，不能把旧门偷偷改分母。**

- 现有基于库比较的 1.10 规则、历史 P3/P4 证据与已关闭策略原样保留，仍按当时合同解释。
- 新 SOL metric epoch 不要求库 baseline；定义新的逐 shard 政策：每 shard 有冻结的 SOL 适用性/绝对目标 `eta_min_i`，首次激活必须逐 shard 通过。阈值在设备验收前制定、登记、审批，不能看到结果再调。只读规划、无 predecessor 的 latency-only 测试和非 active 开发 candidate 可以先运行，但不能据此制造一个已激活 SOL portfolio；该边界必须在 SOL0 的政策文本中显式区分。
- 更新已有部署时还要求逐 shard `new_wall / previous_active_wall <= 1.10`，以同量新鲜证据比较实际前代；前代是已有部署的回归对象，不是 SOL 分母。比值不可比/缺测则不能声称回归门通过。
- 首次部署没有前代时，回归项明确 `not_applicable_first_activation`，不是“1.10 已通过”；其绝对 SOL 门、安全/覆盖/fresh 门必须成立。该新政策若未获批准，新 SOL portfolio **不得激活，也不得标迁移完成**。
- 禁止把 `t_candidate/t_sol <= 1.10` 当作旧回归门的机械替换，那等于凭空要求约 90.9% SOL。
- 保留两个账户：specialized 只算生成 variant 命中；effective 包括真实 fallback 与端到端 dispatch/Host 成本。fallback 自己的正确性/时间/模型资格独立，不能记为生成 variant 的成绩。
- 聚合使用冻结工作分布与单位：对同一 release 的真实工作可报 `sum(weight_i*t_sol_i)/sum(weight_i*t_wall_i)`；不混用它与各项效率的均值。缺项不丢弃，任何汇总都不能遮蔽单 shard 失败。

## 6. 数据模型、版本与安全

**新增对象均为规划：**`HardwareModel`、`SemanticWorkModel`、`SOLRelease`、`SOLMeasurement`、`SOLConfirmation`、`SOLPortfolioPolicy`。

- 模型、计时、候选、expected 与 authority 分别有 digest；canonical/严格 reader 复用现有基础设施，不另造宽松序列化器。
- 模型的权威不能来自候选工作区，也不能仅靠 sidecar 自带 expected 自证；从独立冻结 release/authority 重建期望。模型生成若运行可执行 reference/图翻译器，使用独立受信生产工具、白名单输入与执行边界；候选没有其权限。纯 replay 只解析冻结数据，不能借此在审计 CLI 里隐式运行任意代码。
- SOL problem 身份独立于可选库实现/可用性。可选比较有自己的环境与实现摘要，不能让缺库使 SOL evaluation identity unknown。
- 计时保持原始样本、selected attempt、clock/scope、batch/rotation、输入状态、device/environment；GPU scope 缺失不能伪装成 wall 或反之。
- `SOLMeasurement` 区分 measured/unmeasured、metric available/unavailable、model applicable/unknown/invalidated，禁止把这些状态压成一个布尔 `ok`。
- 正确性失败时效率不具有性能信用；benchmark release 可按预登记规则给已裁定失败提交零分，但搜索报告保留 `efficiency=null`/失败原因。未执行、基础设施失败、噪声不可判和缺失不补 0；不为补分给 unsafe 候选计时。
- `t_sol=0`、非有限值或不确定资源参数必须有类型化处理；零工作题不制造无限/满分效率。

**版本策略：**新 metric epoch 与请求/报告/run_config/result 必须显式版控。SOL0 冻结确切版本表；需要扩展闭集报告时新建 schema，不向 schema-4 塞未知字段，也不将效率伪装为 `speedup`。账本若不变无需为了迁移随意升版。

旧 run 只读保持原义；不根据本机当前模型回填 SOL。旧 run 不可按新目标原地 resume；要继续则从固定候选创建新的 SOL run 并重新评测。旧数据读盘不等于保留一套永久可写的 baseline 搜索引擎。

生产第一阶段 local-only；remote 的 metric/schema capability 不支持时 typed 拒绝，不降级旧身份或旧评分。六 RPC、字段号、HMAC 和 BlobChannel 不因本次迁移改语义；versioned remote confirmation 仍是单独未实现范围。

## 7. 分阶段施工计划

使用 **SOL0–SOL8** 新阶段名，替换此前草稿的 SR 阶段；不改已关闭验收包。阶段之间有退出门，不把 CPU mock、真机机制和搜索效果混为一个完成状态。

| 阶段 | 主要交付 | 退出条件与权限 |
| --- | --- | --- |
| **SOL0：合同与迁移冻结** | 真实起点 manifest；主指标/两种时间 scope；模型资格；新 schema/metric epoch 表；旧数据、portfolio 1.10 迁移政策；完整调用面清单 | 人审批准目标与合同，不跑 GPU/模型；不以旧草稿 reviewer 代审 |
| **SOL1：硬件与语义建模** | HardwareModel、WorkLedger、SOLRelease；ReLU/GEMM 独立手算向量；参数来源与误差；SOLAR/自有分析适配设计 | CPU 验证数据结构/公式；真实参数识别和 GPU 标定另批；实测参数未齐只能 draft，不能假装模型 ready |
| **SOL2：候选独立计时** | 无 baseline 的 full/timed；候选自身噪声；A/A；不加载库 runner；计时边界/guard/Host 保持 | CPU fake + 固定人工候选真实 Metal 另批；“无 baselines.json”和“库完全不可用”均必须走完整 timing |
| **SOL3：SOL 评价与搜索核心** | 新指标投影、候选资格、latency/效率排序、噪声晋升、TASK/receipt、SOL 目标早停、预算与 resume | fake-session 无付费验证全部决策；更快候选/噪声/模型异常负例固定；不是仅添加 audit CLI |
| **SOL4：fresh、发布、portfolio** | metric-aware expected/confirmation；唯一发布谓词；新逐 shard 政策、两本账、激活/撤销/恢复 | 无库可完成全链路；模型/计时/身份失效必拒；1.10 迁移政策须批准；必要真实 GPU 另批 |
| **SOL5：消费者迁移与切换准备** | CLI/brief/observe/index/导出/计分卡/track-explore/doctor/任务作者文档全部识别 SOL；新 run 默认配置准备 | 不再要求 speedup 非空；旧值不重命名；默认切换前相关回归与独立复核通过 |
| **SOL6：真实 Metal 垂直验收** | 固定人工候选从模型到发布/激活的完整证据，包含故意失败/不支持路径 | 另行具名 GPU 授权；必要节点不能 skip，模型失效如实保留；有限成功不称全任务覆盖 |
| **SOL7：默认主链路切换与覆盖扩展** | 在已验证范围将新 run 默认目标切为 SOL；移除 baseline 必需分支；扩展 reduction/fusion/conv2d/KDA/varlen | 每一类单独建模/验收；未支持题仍能 latency 搜索，不自动找库兜底；不以只读工具交付收尾 |
| **SOL8：真实搜索与收益评估** | 用户批准的有限付费 SOL 搜索；可选与冻结旧版本做受控对照；成本/结果对账 | 预算/pair/任务/模型/主指标预登记；同一 SOL release 复算对照；收益不成立不改数字，也不冒称因果 |

### 7.1 真实验收样本分两层

**首个模型切片：**`relu/fp16/{small,paper}`、`gemm/fp16/{small,paper}`；先覆盖一个 DRAM/流式 memory-bound 与一个 compute/GEMM-bound 范围。small 若实际属 launch/缓存敏感，就只能标依赖/缓存模型缺失，不能用两个公式凑正例。

**首个主链路闭环：**选择真实参数识别已完成、语义假设和测量 scope 均审核通过的一个 memory 与一个 compute 切片，包含无 baseline 任务包和基线库不可用环境。不是通过删除现有 `tasks/` 文件制造条件，而是在测试 fixture/隔离安装中构造。

**推广覆盖矩阵：**reduction（依赖/特殊函数）、`gemm_silu`（混合执行资源与融合）、conv2d（算法模型不适用/修订）、KDA（递推状态）、varlen L1/L2（实际输入和 mixture）、bundle Host Program、TileLang。逐类区分：模型支持、正确性、独立计时、确认、portfolio/发布；CPU 和真实设备证据各列。

SOL 模型 invalidated 是有效实验发现，但该题不能标 SOL-ready。完整交付需有正向可发布的有限切片，不以“全部 unknown 但工具通过”冒充主链路升级成功；不要求候选必须达到某个事后挑选的高效率。

### 7.2 效果实验不是主链路替换的全部依据

SOL 驱动是产品目标迁移，不以“可选提示能否提升一点 speedup”决定是否实施。模型可信、独立计时、安全/确认/版本迁移通过是技术切换门；真实搜索收益另作实证问题，不能承诺换指标必然产出更快 kernel。

SOL8 的对照应分清两类：

- 指标/测量体系迁移：同一固定候选，在冻结合同下核对独立计时与 SOL 投影，不需要模型调用。
- 优化效果：同任务/模型/起始候选/预算/工具，分层 AB/BA；对照是固定旧系统，处理是 SOL 系统，最终用共同冻结 SOL release/测量合同复算。不能直接比较旧 speedup 数值与新效率数值。

预算、pair 数、设备时间、最小有意义效果、失败/中断/缺失规则须运行前填齐，不因 inconclusive 追加付费样本。最少跨两类任务才讨论 harness 一般收益；无结果前保持未验证。

## 8. 代码落点与验收清单

**规划新增：**backend-neutral 的 `tcenv/sol/`（model/semantic/release/metric/strict projection）；`tcenv/backends/metal/sol_model.py`（Metal 参数与分析适配）；`targets/apple-m4-max/sol/`；离线 producer/只读 replay CLI。名字在 SOL0 最终冻结，不要求直接引入完整 SOLAR 作为运行时依赖。

**必须迁移的现有接线：**

- 任务与执行：`tcenv/taskcontract/{loader,runner,portfolio_runner,baselines}.py`、`tcenv/evaluate.py`、`tcenv/schema.py`、`tcenv/bench.py`、Metal `v2_runtime.py` / profile。
- 搜索与确认：`taic/{task_binding,orchestrator,policy,feedback_extra,kernel_agent,task_delivery,artifacts}.py`、portfolio confirmation、store/manifest 与 track-explore。
- 发布和展示：`experiments/common.py`、brief/query、observe、结果导出、harness scorecard、任务 headroom、doctor、相关教程/AGENTS/主入口文档。

不能凭这份列表断言已经穷尽调用面；SOL0 要搜索所有 `speedup/baseline/effective_correctness_only/at_roofline` 消费者并登记处置，不保留隐藏的主路径依赖。任务闭包与提示面若变化，新增 epoch、更新 live anchors；不改旧 manifest 或撤授权求绿。

### 必须有的正负例

1. 当前不存在 baseline 的 v2 题仍可作为“runner 必须被调用”的反例，不能冒充计时已被阻断；要证明新契约，需构造能成功计时、但 baseline 数为零的隔离 fixture，并在缺库/baseline runner 主动抛错时验证默认 SOL full/timed/search/confirm 不调用它。
2. 首颗候选可入种子；更快且显著的替换；噪声内平局不替换；缺噪声证据不可判；不存在以 speedup=null 拒绝候选的暗门。
3. 单位、bool/NaN/Inf、零工作、未知字段、重复键、伪造 digest、协同篡改并重算摘要。
4. 模型/target/shape/precision/存储层级/clock/scope/metric epoch 错配；当前 calibration 冒充历史 release。
5. DRAM 字节误用于缓存命中、GEMM peak 定价所有运算、bf16 借 fp16、direct conv 限制 Winograd、L2 capacity 冒充实际 work。
6. 同候选改作者/会话不改变模型；候选改 scratch/算法不能自动抬高分母；合法快过 SOL 触发模型审计而非 incorrect。
7. E2E/设备混算、busy/span 混算、Host prepare 移到窗外、fill/read_write/rotation 漏记、unsafe 继续计时。
8. search best 冒充 fresh、缺外部 expected 权威、source_only/simulated/cache 伪装真实发布、模型失效仍出 confirmed efficiency。
9. fallback 记为生成 variant；缺/多 shard；聚合使用与 t_sol/t_wall 同一 mixture 权重，不同分布不能拼接；均值遮蔽失败；首次激活冒称回归通过；未批准政策绕过旧 1.10。
10. 旧 run 被回填 SOL、原地换 epoch resume、可选库版本改变主目标身份、旧 worker 接新报告默默删字段。
11. 任务书遗漏静态合同、提示改字指纹未变、unseen/master seed 泄漏；模型资产可被候选写入或路径逃逸。
12. 只读 replay 装配可执行 task/reference、调用标定、联网、写 observe DB 或改历史文件。

shared 测试不 import backend；Metal 专属测试进 `tests/backends/metal/`；helper/golden 进 `tests/support/`。每阶段固定 node id、负例理由、原始证据与 reviewer；测试数量由实际运行产生，不预写通过数。

### 8.1 可行性与改进后的拆分

**已核对的可复用点：**`MetalV2Runtime._measure` 在没有 baseline arms 时仍能以候选（及可选 control）建立 `fast` 组；`timing_is_uncertain` 在没有基线 CV 时以候选 CV/reps 判定；`_measure` 的基准噪声和 E2E 窗口不需重做。这支持先复用 benchmark，而非另造时钟。

**真正的依赖：**`TaskContract.correctness_only`、任务的 baseline 投影、evaluation 创建 baseline runners、run_config/confirmation 判断、Candidate/policy/resume 主排序以及发布/readers 必须一起改。只将 `effective_correctness_only` 置 false 不够。

**风险排序：**高风险的 Apple 峰值/共享执行资源识别与算法通用 SOL，和低风险的 candidate-only 计时/latency 搜索必须分离。允许后者先验收、前者逐步覆盖；禁止用一个简单 ReLU/GEMM 的百分比外推所有 Metal 任务，或在缺参数时退回 baseline。

**明确的模型验收矩阵：**硬件参数与上限/推断依据、语义工作正确性、算法覆盖声明、驻留/cache/频率假设、实测 time scope、模型敏感性、审计后的可用范围分别成列。没有一项就只能是相应 unknown，不是以别的绿色项互证。

现有安全检查命令：

```bash
uv run pytest -q tests/shared/test_docs_integrity.py tests/shared/test_structure.py
uv run pytest -q -m 'not gpu and not llm and not slow'
git diff --check
```

真实 GPU、标定、模型调用及完整端到端搜索均须另批，不把规划命令写成已执行。失败先看 triage/handoff；历史 trust/环境问题与新回归分开，不削弱断言。

## 9. 切换、回滚与完成定义

- 迁移期可用显式 SOL 配置验证，**最终必须将新 run 的默认性能目标切为 SOL**；不能永远停在实验开关或 advisory 工具。
- 旧 baseline 字段保留只读历史语义；新结果用明确 SOL 字段，不给旧 `best_speedup/confirmed_speedup` 换含义。
- 技术切换前审查模型、设备证据、版本、候选自由、噪声与发布权威；独立 reviewer `done=true` 才交付对应阶段。
- 回滚是停止创建该 SOL epoch 的新 run；发现错误模型影响已激活组合时，先停止后续自动续用并生成撤销/替换的受审变更，不能把还在使用的 active 指针直接删掉。必要时对新 run 使用上一个已验收软件版本；不在同一 run 内偷偷切回 library baseline，不清除坏证据，也不将错误模型用于既有激活。
- 清微 NPU 保持 simulation-only；本计划不解除 NPU-P0，不外推 Metal 参数或收益。

**完成判据：**在声明的真实 Metal 覆盖范围内，不安装/运行库 baseline，也能从任务合同生成审核过的 `t_sol`，完整执行候选计时、SOL 搜索决策、fresh confirmation、metric-aware 发布与 portfolio 生命周期；每一步有独立身份与可重放证据。没有模型的任务仍可计时优化，但不冒称 SOL-ready。主链路完成、任务覆盖和付费搜索效果分别汇报。

**建议开工顺序：**先批准 SOL0，再将“候选独立计时 + latency-only 搜索/确认”与“SOL 模型/发布认证”拆成可并行验收的两条工作流：前者不依赖硬件参数识别，可在缺 SOL 时安全落地；后者阻塞 SOL 效率发布但不阻塞独立计时。SOL 模型 ready 后才合流进行 SOL 搜索反馈与认证。尽早识别 Apple 硬件参数和计时边界的硬阻塞，不是先做 dashboard，也不是先付费搜索；最终交付必须到主链路切换，不能用只读分析器代替升级。
