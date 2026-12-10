# ShapeForge：候选独立计时与硬件 SOL 主链路升级计划

> **状态：重写后的设计稿，尚未实施，也未获 SOL0 开工批准。**
>
> 本文取代此前草稿及 2026-12-09 未完成的 RLAR 中间稿。那次 RLAR 没有 reviewer 签署，不能作为设计或验收证据。
>
> 现状核对基线：`9d635026cc606c3b1444643a194c2feff188c2bc`。实施 SOL0 时仍须重新冻结真实 HEAD、工作树和任务包闭包；本文引用的行号只用于说明设计依据。
>
> 本文不授权生产代码修改、GPU/NPU 实验、硬件标定、付费模型搜索、trust 重签、发布或 push。各阶段需要真实设备或付费实验时，仍须单独具名授权。

## 0. 先做什么，后做什么

这次升级拆成两条可以独立验收的交付线：

- **A 线：候选独立计时与 latency-only 搜索。** 不依赖任何 SOL 模型，也不要求 Torch-MPS、MLX 或其他库 baseline 存在。先解决“没有 baseline 就只能 correctness-only”的主链路限制。
- **B 线：条件化硬件 SOL。** 只对语义工作、硬件参数、测量 scope 和适用范围都经过审核的 workload 提供 `t_sol`。模型不可用时保留真实 latency，不伪造效率，也不退回库 baseline 充当主目标。

最终状态不是“所有题都必须有一个看似精确的 SOL 数字”，而是：

1. 所有支持计时的任务都能不运行库 baseline 地完成候选评测、latency 搜索和 fresh confirmation。
2. 有 active `SOLRelease` 的任务可以额外确认和发布 SOL 指标；没有模型的任务继续使用 latency-only。
3. 库比较只是显式启用的旁证，不影响候选资格、主排序、噪声判定、fresh confirmation 或发布身份。
4. 安全、正确性、Host Tiling 计时边界、fallback 分账、候选自由和既有证据权威不让位于新指标。
5. 当前 `publication_allowed=false` 保持不变；技术字段齐全不等于获得对外发布许可。

**审查完成、阶段完成和批准开工是三件事。** 一份审查可以完整地得出“仍需修订”或“不建议实施”；不得为了 RLAR 或 reviewer 收敛而把未解决 blocker 改写成通过。

## 1. 问题定义与非目标

### 1.1 当前要解决的问题

当前主链路把“候选是否可计时、能否成为种子、如何确认和发布”多处绑定到库 baseline 与 `speedup`。这造成：

- 没有 baseline 时，即使候选本身可以计时，也不能完整参与搜索和确认；
- 候选合格但缺 `speedup` 时，部分路径把它映射成 `1.0`，而不是表达“该指标不存在”；
- 旧 roofline/calibration 可能在不属于主目标的情况下触发库导入或重标定；
- 新指标如果只加到报告或 UI，而 policy、resume、verdict、confirmation 和读盘发布仍使用旧口径，会形成两套互相矛盾的主链路。

### 1.2 非目标

本计划不包括：

- 用 ReLU/GEMM 微基准外推所有 Metal 任务的物理解析上界；
- 给每个任务强行指定一种算法、tiling、host plan 或 per-task lowering registry；
- 让候选根据自己的算法或实测结果选择更有利的 `t_sol`；
- 把经验 roofline、库最优时间或搜索最好值改名为 SOL；
- 改写旧 run、旧 schema-4 报告或已关闭验收包的历史含义；
- 修改六-RPC、字段号、HMAC、BlobChannel 或清微 NPU 的既有合同；
- 真实清微设备、第三种 DSL、新模型委员会、容器 Metal 通路或远程 versioned confirmation；
- 在没有独立 fresh evidence 的情况下，用 SOL 效率替代现有发布纪律。

## 2. 当前实现事实与可复用边界

下表左边是当前代码事实，右边是规划处置。规划列不表示已经实现。

| 当前代码事实 | 规划处置 |
| --- | --- |
| 缺 baseline 会推出 `correctness_only`；`load_task_contract` 会加载 baseline（`tcenv/taskcontract/loader.py:234-239,371-390`） | 把正确性、是否计时、metric mode 和可选库比较拆开；默认路径不执行 baseline runner 模块 |
| 评测会准备 baseline，并计算旧 roofline/calibration（`tcenv/evaluate.py:575-584,659-676`） | latency/SOL 主路径只构造候选测量；旧库诊断只能显式另窗运行 |
| 候选参与计时搜索需要 `speedup`，缺值还可能被合成 `1.0`（`taic/policy.py:12-40`） | 用候选 latency 与噪声证据判断资格和替换；禁止虚构 speedup 或噪声 |
| 无 baseline 时会跳过 v2 确认（`taic/orchestrator.py:4307-4314`） | fresh confirmation 绑定 metric identity，不要求 baseline 存在 |
| `tcenv/verdict.py:11-52`、`tcenv/sweep.py`、`taic/resume.py:743-797` 仍围绕 speedup 做反馈、排名或回放 | 全部迁入同一 objective/policy；不能只改 orchestrator 而留下 resume/verdict 暗门 |
| Metal `_measure` 在没有 baseline arms 时已经能形成候选 `fast` 组（`tcenv/backends/metal/v2_runtime.py:2302-2313`）；空 baseline 时噪声判断可使用候选 CV/reps（`tcenv/bench.py:435-477`） | 复用现有计时、输入恢复、安全检查和安静样本选择，不另造时钟；真实 candidate-only 爬频和冷热可比性另做 Metal 验收 |
| 当前 report/request schema 都是 4，protocol 为 3（`tcenv/schema.py:13-17`）；result/state 为 1、run_config 为 3（`taic/artifacts.py:14-17`） | 新语义走显式新版本；旧文档只读，不向旧闭集字段塞新含义 |

两个边界必须特别保留：

- **无库 baseline 不等于无 Torch。** `reference.py` 仍可使用 CPU Torch 生成输入和数值 oracle；要移除的是 baseline runner 及其可选 MLX/Torch-MPS 依赖，不是破坏 reference。
- **现有无 baseline 分支只是可复用机制。** CPU 测试通过不能证明真实 Metal 上 candidate-only 的爬频、缓存和 quiet attempt 已与交错库比较等价。

## 3. 指标与状态语义

### 3.1 两种不可静默切换的 metric mode

每个新 run 在创建时冻结：

| mode | 主目标 | 必需资产 | 可以发布的性能量 |
| --- | --- | --- | --- |
| `latency_only` | 降低候选端到端 latency | 候选测量合同，不需要 SOLRelease | 经 fresh 确认的原始 latency |
| `sol` | 在同一 SOLRelease 下降低 latency，并报告离 SOL 的距离 | 候选测量合同 + active、适用的 SOLRelease | fresh latency、SOL efficiency 和 SOL gap |

`metric_mode` 进入 run 与 evaluation identity。**同一个 run 不能在模型缺失、噪声过大或模型失效后自动改写成另一种 mode。** SOL run 始终保留原始 latency 和失败原因；若还要按 latency-only 发布，必须创建具有相应身份的新 run 并重新确认。

### 3.2 时间与 SOL 公式

主时间 scope 是现有端到端边界：

- 保留 Host Program、输入相关 prepare、workspace fill、编码、提交和等待等既定成本；
- 输入无关且可复用的准备仍须绑定候选、target、实例和缓存身份；
- GPU timestamp、device span、逐 launch busy 和 E2E wall 分别记录，不互换。

对一个冻结 workload 和 active release：

```text
sol_efficiency_e2e = t_sol / t_candidate_e2e
sol_gap_e2e        = t_candidate_e2e / t_sol
```

其中 `t_sol` 必须有限且大于零。它是**在声明的语义工作、硬件能力、数据驻留和算法适用范围下成立的条件化时间下界**，不是实测最快 kernel，也不是库 baseline。

没有有效 `t_sol` 时，SOL 字段一律为 `null`。只有存在冻结的有限 `t_sol` 时，才可以保留一个明确标为诊断的比值；不能凭空保留所谓 `raw_efficiency`。

### 3.3 最小状态模型

不另造一个把所有问题压成 `confirmed/uncertain/unavailable` 的大状态机。保留四个正交维度：

| 维度 | 值与职责 |
| --- | --- |
| 既有候选结果 | 编译、ABI、安全、正确性继续由现有 EvalReport 表达；unsafe/incorrect 永不获得性能信用 |
| 测量状态 | `not_measured`、`measured`、`uncertain`、`failed`；基础设施失败和噪声不可判不补零 |
| 模型适用性 | `not_requested`、`applicable`、`unsupported`、`unknown`、`invalidated`；只对 `sol` mode 有意义 |
| Release 生命周期 | 受信 release 文档中的 `draft`、`active`、`revoked`；只有 active 可以支持新 SOL 发布 |

**发布结果不是候选或 sidecar 自报的状态。** 它是由唯一谓词从原始报告、外部 expected、active release 和人工发布授权重算出来的派生结果，并带明确拒绝原因。

## 4. 单向身份图与版本迁移

### 4.1 身份对象

所有新对象使用严格 JSON、闭集字段和现有 canonical digest 基础设施。最小身份图如下：

```mermaid
flowchart TD
    P[ProblemDigest] --> R[SOLReleaseDigest]
    H[HardwareModel] --> R
    W[SemanticWorkModel] --> R
    M[MeasurementContract] --> R
    P --> E[EvaluationDigest]
    M --> E
    X[MetricEpoch + MetricMode] --> E
    T[TargetRuntime + HardwareEnvironment] --> E
    R --> E
    C[Candidate + Geometry + Artifact] --> F[FreshConfirmation]
    E --> F
    S[Search Report + Fresh Report + Expected] --> F
    F --> D[PublicationDecision]
```

依赖方向必须保持单向：**SOLRelease 不包含 EvaluationDigest，EvaluationDigest 可以引用 SOLReleaseDigest。** 若需要反向索引，放在不参与双方摘要计算的独立索引中。latency-only 的 release 引用为 `null`，但其余身份字段仍完整保留。

| 对象 | 至少绑定 | 明确不包含 |
| --- | --- | --- |
| `ProblemDigest` | OpSpec、semantic instance、reference/input-generator 合同、正确性与 tolerances、shape/dtype/attrs/usage | 候选字节、库 baseline、候选实测时间 |
| `MeasurementContractDigest` | E2E/device scope、clock policy、warm-up、batch/rotation、Host/prepare 边界、quiet/attempt 政策 | 某次测量得到的 latency |
| `HardwareEnvironmentDigest` | 实际设备与 GPU 配置、backend/runtime/environment 版本及要求的匹配字段 | 仅以 `target_id` 或设备名代替实际配置 |
| `SOLReleaseDigest` | Problem、HardwareModel、SemanticWorkModel、适用算法/驻留假设、`t_sol`、不确定性与 authority | EvaluationDigest、候选、搜索结果 |
| `EvaluationDigest` | Problem、mode、metric epoch、measurement contract、hardware environment、target runtime；SOL 模式再加 release | 库 baseline 必须存在的条件 |
| `Candidate/Artifact` | 沿用候选源、冻结几何和 artifact identity | 不因改作者或会话改变 |

两种 mode 都必须绑定硬件环境与测量合同。latency-only 没有 release，不意味着可以降低环境证据要求。

`deployment_pack_digest` 继续证明实际执行包闭包。首版迁移采取保守边界：baseline 文件变化不改变 ProblemDigest 或 SOLRelease，但若它改变了实际 deployment pack，仍可要求重新构建/确认；不得声称这种变化永远无成本，也不得让它改变 `t_sol` 或主排序。

多实例 `DispatchManifest` 绑定的是完整 subject confirmation/variant/portfolio 集合及各自摘要，**不把整个 manifest 塞给一个含义不清的单数 EvaluationDigest**。

### 4.2 计划中的版本表

以下是 SOL0 要冻结并落实到测试的目标版本，不是当前代码已经支持的版本：

| 对象 | 当前 | 新主链路目标 | 旧文档处理 |
| --- | --- | --- | --- |
| metric epoch | 无独立字段 | `shapeforge.metric-e1`，并显式携带 mode | 旧 run 不回填 |
| EvalReport | schema 4 | schema 5，增加严格 metric/measurement/release 投影 | schema 4 按原义只读 |
| Worker request | schema 4 | schema 5；若请求不需要新字段则保持 4，但必须在 SOL0 用调用面证明 | 旧 worker 对新 metric 请求 typed refuse |
| Timing protocol | 3 | 测量窗口不变就保持 3；实际改变窗口/轮转/attempt 才升版 | 不用 metric epoch 偷换 timing protocol |
| run_config | 3 | 4，冻结 mode/objective/release 政策 | 旧配置不可原地按新目标 resume |
| result/state | 1 | 2（闭集确需新增字段时） | 不重用旧 speedup 字段表示 SOL |
| portfolio/confirmation/manifest | 现有 v1 系列 | 新 v2 系列，在 portfolio 阶段单独验收 | 旧 active pointer 和证据只读、按原合同撤销 |

如果 SOL0 发现上述版本分配与真实调用面冲突，应先修订计划和版本表，再写代码。新 reader 可以只读解释旧版本；旧 reader 遇到新版本必须拒绝，不能删字段后继续运行。

首版生产仍为 local-only。远程端不识别新 metric/schema 时明确拒绝；不修改六-RPC 来“顺便适配”。

## 5. 主链路设计

### 5.1 装配与候选独立计时

1. **拆分 baseline 装配。** 从 `baselines.json` 和包字节读取可选元数据，不等于导入或执行 `baselines.py`。只有显式库比较才创建 baseline runners。
2. **计时由请求决定。** `full/timed` 不因 baseline 数为零退成 correctness-only；只有显式 quick/correctness-only 请求跳过计时。
3. **复用现有测量窗口。** 候选单独或候选 + 同字节 A/A control 均可形成测量组。预热、rotation、输入恢复、workspace、安全抽查、watchdog 和 gpulock 不变。
4. **旧诊断隔离。** 旧 roofline/calibration 不得在主路径自动导入 MLX 或重标定；显式诊断失败不抹掉已经获得的候选 latency。
5. **原始样本优先。** 保留每次 attempt、clock/scope、batch/rotation、输入状态和选择理由；可选库 arm 不参与主目标的 quiet attempt 选择。

### 5.2 Latency 搜索与 resume

同一 workload、mode、measurement contract 和 SOLRelease 下，降低 latency 就是主目标。首颗安全、正确且测量合格的候选即可成为种子，挑战者与 incumbent 的比较量为：

```text
gain = incumbent_latency / challenger_latency
```

这里的 incumbent 是搜索内已有候选，不是库 baseline。

- 保留既有最小增益、噪声和可分辨性纪律；具体 SE/CI 合成公式由 SOL0 根据当前 policy 与 A/A 证据冻结，不能在没有依据时临时换成更宽松的公式。
- 缺有效噪声证据是 `uncertain`，不补 `0.0`，也不把缺 speedup 合成 `1.0`。
- `tcenv/verdict.py` 的候选反馈、live policy 和 resume replay 必须调用同一个纯函数决策器；同一报告在 live 与 resume 中得出同一结论。
- search best 只用于继续搜索，永远不是 fresh confirmation 或发布值。
- 新 run 只能按相同 metric epoch、mode 和 identity resume。旧 run 不原地迁移；可从固定候选创建新 run。

### 5.3 Fresh confirmation

复用现有两阶段纪律：搜索种子报告与 fresh 种子报告分开，fresh 输入/seed 按 ValidationPlan 派生，expected 从外部权威重建。

Fresh confirmation 至少重新核对：

- candidate source、geometry、artifact、native execution 和 deployment pack；
- ProblemDigest、EvaluationDigest、metric mode、measurement contract、hardware environment；
- SOL 模式下的 active release、workload 和适用范围；
- 安全、正确性、fresh、非缓存、真实执行、计时安静及 clock/scope；
- 候选和参与判断的 arm 的原始样本，而非 sidecar 自报 speedup/efficiency。

`confirmed measurement` 与 `publication allowed` 分开：前者说明 fresh 测量成立，后者还要通过下节唯一谓词及人工授权。

### 5.4 唯一发布谓词

只设一个公共实现，供 live confirmation、读盘 `conclusion_of_run`、导出和 activation 调用。伪代码如下：

```text
decide_publication(search_report, fresh_report, expected, authority):
    if not common_fresh_gate(...):
        return not_publishable(reason)

    if mode == latency_only:
        require finite positive confirmed_latency
        return latency_result(confirmed_latency, sol_fields=null)

    if mode == sol:
        require authority active release, applicable model,
                finite positive t_sol, matching identities and scope
        classify_candidate_against_lower_bound(...)
        if SOL publication is blocked:
            return not_publishable(reason, raw_latency_preserved=true)
        return sol_result(confirmed_latency, efficiency, gap, release_digest)
```

公共门至少包括：真实 native、安全且正确、独立 expected、fresh、非 cache、候选/几何/artifact/environment/clock/scope identity match、安静计时和 authority 允许发布。报告中可以缓存判定结果，但读盘必须能重算，不能信任自报 `confirmed=true`。

**候选快于 `t_sol` 的处理：**

- 原始 latency、原始样本和计算出的比值都保留，不截断成 100%，也不自动判候选作弊。
- 噪声内无法区分时，标记 `sol_bound_uncertain`，不发布 SOL。
- 经 fresh、单位、identity、clock/scope 和正确性复核后仍显著突破下界时，标记 `sol_bound_violation`，冻结该 release 的新 SOL 发布并发起模型审计；它不是正常 `confirmed` 的条件。
- 是否撤销 release 由独立审计决定。撤销通过新 release/epoch 和受审撤销记录完成，不改写旧报告。

正常范围内的候选不需要“显著慢于”或“显著快于”下界才能确认；只需满足完整公共门和 SOL 附加门。

## 6. SOLRelease：模型怎样才配进入主链路

### 6.1 SemanticWorkModel

从 OpSpec、reference 和实际 workload 构造可审计 WorkLedger：必要运算、数据移动、依赖、精度、MAC/FLOP 约定、可复用与缓存假设。

- 候选不能决定自己的分母；同一 release 对同一 workload 的所有候选给出同一个 `t_sol`。
- direct conv 的模型若只覆盖 direct 工作量，就不能自动约束合法 Winograd；应收窄适用范围或完善模型。
- L2/varlen 按 resolved inputs 与冻结 mixture 分析，不能用 capacity 代替实际工作。
- 数据相关分析在受信侧完成；未见 key、master seed 和私密输入不能泄漏给写核代理。
- 语义分析器不是 PatternResolver、LoweringRuleRegistry 或 per-task tiling registry，不生成候选调度。

### 6.2 HardwareModel 与证据等级

每个参数必须标记来源：

| 来源 | 可以支持什么 |
| --- | --- |
| 公开规格、可审计的保守能力上界推导 | 可参与 analytic SOL，但仍需证明资源/精度/共享执行单元适用 |
| 推断参数或微基准点估计 | draft 模型或敏感性分析，不能自动升格为解析上界 |
| 实测可达带宽/吞吐 | `empirical_attainable_roofline`，只作诊断，不发布为 analytic SOL |

必须显式处理：共享执行资源、不同 dtype/累加精度、特殊函数、cache/工作集、DRAM 与实际驻留、无法锁频、Host/launch 和 E2E/device scope。512 MiB 流式带宽不能直接解释 small 热缓存任务。

### 6.3 Release 生命周期

`draft → active → revoked` 的转换都由受信 authority 和人审记录驱动：

- draft 可用于离线公式测试，不支持生产 SOL 发布或早停；
- active 必须绑定独立手算向量、参数来源、适用范围、测量合同和审查记录；
- revoked 停止新 run 复用，并触发受影响 active portfolio 的受审撤销/替换；
- 旧 release、旧报告和旧分数只读保留，不能回填新模型后冒充当时证据。

首批只尝试 `relu/fp16` 的一个 memory 切片和 `gemm/fp16` 的一个 compute 切片。若 small 实际受 launch/cache 支配，就如实标模型缺口，不为了凑正例修改公式。首批失败不阻塞 A 线，也不证明其他任务不可用。

## 7. Portfolio、fallback 与激活

Portfolio 迁移放在 latency-only 和单实例 SOL 确认之后，不作为第一天的前置条件。

1. 旧 1.10 政策、P3/P4 证据和已关闭 manifest 按原合同解释，不机械换成 `t_candidate/t_sol <= 1.10`。
2. 新 epoch 的逐 shard 激活门必须事先登记：安全、覆盖、正确性、fresh、适用的 active release，以及预先批准的绝对 SOL 目标 `eta_min_i`。没有批准该政策，就不能激活新 SOL portfolio。
3. 更新已有部署时，另要求同 measurement contract 下逐 shard `new_wall / previous_active_wall <= 1.10`。前代只用于回归比较，不是 SOL 分母。
4. 首次激活的 predecessor 回归为 `not_applicable_first_activation`，不能写成“回归门已通过”。
5. specialized 账户只含生成 variant；effective 账户包含真实 fallback、dispatch 和 Host 成本。fallback 的正确性与时间不能记成 variant 成绩。
6. 聚合仅在所有必需 shard 都有有效值时计算：

```text
aggregate_efficiency = sum(weight_i * t_sol_i) / sum(weight_i * t_wall_i)
```

权重和工作分布事先冻结。缺项不能丢弃，聚合不能遮蔽任一 shard 失败。

模型失效影响已激活组合时，复用现有 manifest/active pointer 的 generation、撤销和防回滚机制：停止新自动续用，写受审撤销/替换记录，旧 pointer 因 digest/generation/active 状态失配而失败关闭。不得直接删除 pointer 或复活旧 generation。

## 8. 消费者迁移清单

下表是首版最小调用面，不声称已经穷尽。SOL0 必须继续搜索 `speedup`、`baseline`、`effective_correctness_only`、`at_roofline`、`confirmed_speedup` 和 `candidate_eligible`，把新增发现加入同一表。

| 调用面 | 必须完成的处置 | 阶段 |
| --- | --- | --- |
| `tcenv/taskcontract/{loader,runner,baselines}.py` | 正确性/计时/metric mode 解耦；baseline 元数据与 runner 执行分离 | SOL1 |
| `tcenv/evaluate.py`、Metal `v2_runtime.py` / `profile.py` | candidate-only full/timed；旧 calibration/roofline 退出默认主路径 | SOL1 |
| `taic/policy.py`、`tcenv/verdict.py`、`tcenv/sweep.py` | 统一 latency objective、噪声与反馈；禁止伪造 speedup/SE | SOL2 |
| `taic/orchestrator.py`、`taic/resume.py`、`taic/artifacts.py` | 首颗种子、替换、确认、run_config 和同 identity resume；旧 run 拒绝原地迁移 | SOL2 |
| `taic/task_binding.py`、prompts/TASK/receipts | 任务书表达 latency/SOL，候选看不到 unseen/master key | SOL2/SOL4 |
| `taic/portfolio_confirmation.py`、Metal `portfolio_confirmation.py` | metric-aware expected 和 fresh identity；区分测量确认与发布 | SOL2/SOL4 |
| `experiments/common.py`、`taic/track_explore.py` | 读盘与 track 结论调用同一发布谓词，不要求 speedup 非空 | SOL4 |
| `tcenv/portfolio_performance/`、`taic/portfolio_{manifest,store}.py` | 新 portfolio 政策、两本账、代次撤销和恢复 | SOL5 |
| brief/query/observe/export/scorecard/doctor/教程 | 识别新字段和 unavailable，不把旧 speedup 换名；不伪造有模型状态 | SOL4/SOL6 |
| remote evaluator/worker | 不识别新协议时 typed refuse；不改变六-RPC | 各对应阶段 |

任何新增“只读分析 CLI”都不能代替上述主链路迁移。

## 9. 分阶段实施与退出门

阶段状态分开记录：`not_started`、`code_complete`、`metal_verified`、`done`。CPU 验收和真实 Metal 验收不能互相冒充。

| 阶段 | 主要交付 | 退出门 |
| --- | --- | --- |
| **SOL0：合同冻结** | 真实起点 manifest；最终版本表；完整消费者清单；唯一谓词输入/输出；旧 run、remote 和 portfolio 迁移政策；正负例矩阵 | 纯 CPU/文档人审。只表示可以开始实施，不表示任何阶段已经实现 |
| **SOL1：候选独立计时** | baseline 惰性装配；无 baseline full/timed；候选 A/A；原始样本与 scope；旧诊断隔离 | 三类 fixture：无 baseline 文件、baseline 模块主动抛错、库不可用；真实 Metal 节点另批 |
| **SOL2：Latency-only 主链路** | 首颗种子、替换、噪声、任务书、fresh confirmation、resume、CLI/读盘 latency 结果 | fake-session 全决策负例；无付费模型；不宣称已有 SOL 或真实搜索收益 |
| **SOL3：离线 SOL 资产** | HardwareModel、WorkLedger、draft SOLRelease、手算向量、适用范围与敏感性报告 | CPU 公式和身份测试；active release 必须有足够参数证据与人审，否则保持 draft |
| **SOL4：SOL 搜索与发布** | SOL 投影、早停、唯一发布谓词、release 撤销、读盘/track/observability 消费者 | 正常、噪声内越界、显著越界、模型失效和 stale release 全有负例；不默认切换全任务 |
| **SOL5：Portfolio v2** | 新逐 shard 政策、两本账、激活/撤销/恢复、旧 1.10 只读迁移边界 | 政策单独批准；首次激活、fallback、缺 shard 和前代不可比负例通过 |
| **SOL6：真实 Metal 垂直验收** | 固定人工候选在一个 memory 与一个 compute 切片走完对应全链路，包括无库环境和故意失败路径 | 另行 GPU 授权；必要节点不得 skip。只在验收范围开放 allowlist 默认 SOL |
| **SOL7：可选效果评估** | 用户批准的有限付费搜索或冻结旧系统对照 | 预算/pair/任务/指标预登记；没有收益也如实记录，不影响前面技术证据 |

实施顺序为 **SOL0 → SOL1 → SOL2**；SOL3 可在 SOL0 后离线并行，但不得阻塞 A 线。SOL4 依赖 SOL2 和可审查的 SOL3 资产，SOL5/6 依次推进。SOL7 不是证明代码正确性的替代品。

默认切换采取 allowlist：通过 SOL6 的任务可默认 `sol`；其他任务默认 `latency_only`，而不是自动寻找库 baseline。

## 10. 必须通过的测试与攻击样例

### 10.1 独立计时与搜索

1. 无 baseline、baseline runner 抛错、库不可用时，候选仍能 full/timed/search/confirm，且默认路径没有执行 baseline 模块。
2. 首颗合格候选可入种子；显著更快才替换；噪声内不替换；缺 SE/CI 不可判，不补零或合成 1.0。
3. live、verdict、sweep 和 resume 对同一报告给出同一决策。
4. Host prepare、fill、read_write、rotation、GPU/wall scope 不漏记、不混算；unsafe 候选不进入计时。

### 10.2 身份与版本

5. 身份图无环；Release 不含 EvaluationDigest；候选/作者/会话变化不会改写 release。
6. 可选 baseline 改变不改变 ProblemDigest、t_sol 或主排序；deployment pack 若变化，其重新确认行为符合冻结政策。
7. 两种 mode 都绑定 hardware environment 和 measurement contract；run 中切换 mode、release 或 clock/scope 必须被拒绝。
8. 旧 report/run/config 只读；旧 run 原地按新 epoch resume、旧 worker 静默删新字段、远程降级均被拒绝。
9. 协同篡改字段并重算摘要仍因外部 expected/authority 不匹配而失败。

### 10.3 SOL 与发布

10. `t_sol` 的 bool、零、负数、NaN/Inf、单位错误、零工作和共享资源漏算均类型化处理。
11. 正常候选可确认；噪声内越界不可发布；显著越界不确认 SOL而进入模型审计；模型失效不得仍发布 efficiency。
12. search best、cache、非 fresh、缺 expected、错误 release、错误 scope、非 native、unsafe/incorrect 均不能发布。
13. SOL run 不自动改写为 latency-only；无有效 `t_sol` 时效率字段为 null。
14. fallback 不进入 specialized 成绩；缺 shard、聚合遮蔽局部失败、首次激活冒充 predecessor 回归通过均被拒绝。
15. 只读 replay 不执行候选/reference/baseline 任意代码，不联网、不触发标定、不写观察数据库或历史证据。

Shared 测试不得 import backend；Metal 专属测试放 `tests/backends/metal/`。每阶段记录真实执行的 node、负例理由、原始证据与 reviewer，不预写通过数，不删除或放宽既有断言求绿。

## 11. 回滚、开放问题与完成定义

### 11.1 回滚

- 停止创建新 metric epoch 的 run，不删除旧 run 或旧证据。
- 模型问题只撤销相应 release/epoch；不能把仍在使用的 active pointer 直接删掉。
- 回滚到旧软件版本只影响新 run；旧 run 继续按旧代码和旧合同只读解释。
- 不在同一 run 内偷偷切回库 baseline，也不把错误模型用于后续激活。
- 任务包闭包或提示面变化时新增 epoch、更新 live anchors；不改旧 manifest 求绿。

### 11.2 只能由真实设备或后续实验回答的问题

- candidate-only 与 A/A 在真实 Metal 上的爬频、冷热 cache、rotation 和 quiet attempt 可比性；
- Apple 各执行资源和精度是否有足够依据形成保守 analytic 上界；
- small 任务中 launch/Host 开销对 E2E SOL 解释的影响；
- reduction、fusion、conv2d、KDA、varlen、Host Program 和 TileLang 的模型适用范围；
- latency-only 或 SOL 反馈是否提高真实搜索收益与成本效率。

这些问题不阻塞 SOL0 的合同审查，也不能用 CPU fixture 提前宣布答案。

### 11.3 完成定义

**A 线完成：** 在声明的 Metal 覆盖范围内，没有可用库 baseline 也能完成候选计时、latency 搜索、fresh confirmation、读盘结果和同 identity resume；没有 speedup 暗门，安全和计时边界不回归。

**B 线完成：** 在明确 allowlist 内，active SOLRelease 能参与搜索、fresh confirmation、唯一发布谓词和 portfolio 生命周期；模型失效、超下界、撤销与回滚均失败关闭。未建模任务继续 latency-only，不冒称 SOL-ready。

**效果结论：** 只有另行批准的 SOL7 才能支持搜索收益或成本收益主张；技术迁移完成不自动意味着产出更快 kernel。

## 12. 本次重写后的开工建议

本稿已经明确：

- latency-only 与 SOL 的解耦顺序；
- 单向 release/evaluation 身份图；
- 测量状态、模型适用性和派生发布结果的边界；
- 正常确认、噪声内越界和显著模型反证的不同处理；
- 初始版本表、消费者迁移表、阶段退出门和真实设备开放问题。

**建议将当前版本提交给人工作 SOL0 设计审查；这不等于 SOL0 已获批。** SOL0 获批后的第一项工作只是冻结真实起点、核对并补齐调用面和版本合同，不是直接切换主指标、运行 GPU 标定或发起付费搜索。
