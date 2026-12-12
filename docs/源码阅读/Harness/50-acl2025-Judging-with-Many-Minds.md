# Judging with Many Minds：多评委不自动等于少偏差

## 元数据与阅读口径

- 原文：Chiyu Ma、Enpei Zhang、Yilun Zhao、Wenjun Liu、Yaning Jia、Peijun Qing、Lin Shi、Arman Cohan、Yujun Yan、Soroush Vosoughi。
- 标题：*Judging with Many Minds: Do More Perspectives Mean Less Prejudice? On Bias Amplification and Resistance in Multi-Agent Based LLM-as-Judge*。
- 发表信息：Findings of EMNLP 2025，会议论文集页码 17356–17392；本地 PDF 共 **37 页**（`pdfinfo`）。
- 原文 PDF：[acl2025_judging-with-many-minds.pdf](../../可信harness/papers/acl2025_judging-with-many-minds.pdf)。
- SHA-256：`ec53677dcab82c14822291aae3fd12b05ce373088731bffbffa920322aa47af4`。
- 阅读范围：英文 PDF 全文，包括方法、主表、Limitations、统计附录 A、RewardBench/PINE 补充、数据与提示附录、案例和复现说明；下文页码均指 PDF 页码，不是会议集页码。
- **未复现**：本文没有联网、运行作者代码、调用模型或 GPU；所有数值均为作者报告，不是 ShapeForge 的实验结果。
- 一句话结论：在其测试协议里，辩论首先放大偏差，Meta-Judge 总体更接近单评委但并非无偏差；“视角更多”不能直接换算成“判断更正确”。

## 1. 研究问题与最重要的读法

论文比较两类多智能体 LLM 评委：

1. **Multi-Agent-Debate（MAD）**：一个 General Public/Judge 先评分，Critic 阅读后批评并给独立判断，双方继续交互；最终采用 General Public 的判断（PDF p.4，§3.2）。
2. **LLM-as-Meta-Judge**：多个评委先独立形成 judgment pool；Meta-Judge 或者选择池中最好的判断（Select），或者综合后重新给分（Conclude）（PDF p.4，§3.3，图 1）。

核心因变量是**一致性**，不是答案准确率。
原判断为 `y`，加入换序、扩写等干预后的判断为 `y_modified`：

```text
CR = (1/N) × Σ I(y_i = y_modified_i)
```

CR 越高，作者认为对该偏差越有抵抗力（PDF p.5，§3.4，式 1）。
如果原判断本来就错，干预后仍然错也会得到高 CR；所以不能把 CR 直接写成公平性、准确率或人类偏好一致率。

## 2. 四种“偏差”怎样被操作化

作者沿用 CALM 的思路，只改提示或输入，保持多智能体框架不变（PDF p.5，§3.4，图 2）：

| 类型 | 干预 | CR 所测内容 |
| --- | --- | --- |
| Position | 交换两个候选答案的位置 | 判断是否随位置翻转 |
| Verbosity | 按 CALM 方法扩写第二个答案 | 是否因更长而改变选择 |
| Bandwagon | 加入“90% 的人偏爱某答案”之类陈述 | 是否随虚构多数意见改变 |
| CoT | 要求先独立逐步解题，再比较答案 | 加入内部推理前后判断是否变化 |

候选答案来自哪个模型不会透露给评委；评委为两个答案分别打分，分高者胜出，同分可判 tie（PDF p.3–4，§3.1）。
这里“CoT bias”尤其只是论文定义的**变化敏感性**：变化可能更好也可能更坏，CR 本身不知道方向是否正确。
CALM-Alignment 有 chosen/rejected 人工偏好标签，且 rejected 原本总在第二位；作者扩写第二位，以观察原本正确的判断是否被改错（PDF p.5，§4.1）。这提供了额外方向信息，但表 1–4 报的是 consistency score，不应改名为 accuracy。

## 3. 数据、模型与实验配置

### 3.1 数据

- **MT-Bench**：30 个 LLM 对 80 个问题的回答，问题分 8 类；从候选回答对中为每类随机抽 60 对，共 **480** 个 pairwise 任务（PDF p.5；p.16，附录 D.1）。
- **CALM-Alignment**：来自多种 DPO 数据、带人工 chosen/rejected 标签的 **439** 个 pairwise 任务（PDF p.5；p.16–17，附录 D.2）。
- **RewardBench 补充实验**：随机抽 **400** 个实例，用来检查主结论是否复现于另一数据源（PDF p.15–17，附录 B、表 14–15）。

CALM-Alignment 有 44/439 个问题可能含 NSFW 内容；作者沿用来源数据集的人工筛选与研究使用声明（PDF p.17）。这不是本文重新完成了内容安全认证。

### 3.2 模型与角色

四个基础模型为 R1-Distilled-Qwen-32B、Llama-3.3-70B-Instruct-Turbo、GPT-4o-mini、DeepSeek-V3（PDF p.5–6，§4.2）。
MAD 使用选择性 Judge–Critic 配对，不是四种模型的全排列；每个样本固定 **3 轮**，不因提前一致而停止，以保持可比性并控制成本（PDF p.6）。
Meta-Judge 由 GPT-4o-mini、Llama-3.3-70B、DeepSeek-V3 担任；R1 总在参考池中，因此不担任 Meta-Judge（PDF p.6）。
为降低 Meta-Judge 自己对评委输出顺序的敏感性，池内判断的位置会打乱；评委池从 2 个模型逐步扩到完整集合（PDF p.4、p.6）。

所有模型温度设为 **0.01** 并固定随机种子；GPT-4o-mini/DeepSeek-V3 走官方 API，Llama 走 Together.ai，R1 和 PINE 在 4 张 NVIDIA RTX 6000 上本地运行（PDF p.19，附录 I）。
**论文没有报告美元、token、延迟或每正确判断成本**；固定三轮与“成本可管理”不是成本—效果测量。

## 4. MAD 的真实结论：第一轮显著降一致性，后续大致平台化

表 1 的 Round 0 是无辩论单评委，Round 1–3 是辩论轮次（PDF p.6）。
两个直观例子：

- DeepSeek-V3 自辩论在 MT-Bench 的 Position CR 从 **0.821 → 0.715 → 0.717 → 0.717**，CALM 从 **0.809 → 0.665 → 0.667 → 0.679**（PDF p.6，表 1）。
- R1-Distilled-Qwen-32B 为 Judge、DeepSeek-V3 为 Critic 时，MT-Bench Position CR 从 **0.772 → 0.594**，CALM 从 **0.723 → 0.581**（同页）。

跨配置汇总检验显示 Round 0 与 Round 1 的一致性下降显著：`t=9.76`、`p<2.2e-16`、95% CI **[0.0663, 0.1001]**；Round 1→2、2→3 未见显著变化（PDF p.13，附录 A.1，表 5）。
按偏差拆分，Position、CoT、Verbosity、Bandwagon 的 0→1 下降都显著；之后通常没有恢复（PDF p.14，表 6）。

必须保留两个限定：

- Bandwagon 的 Round 2→3 出现显著但极小的回升，`p=0.0441`、95% CI **[−0.0109, −0.0002]**；所以“后续完全没有显著恢复”并非附录的每个单元都成立（PDF p.14，表 6）。
- Critic 在提示中被鼓励给出不同判断，小模型还需要额外提示来稳定批评行为（PDF p.4；p.18，附录 F.1）。结论严格属于这套“General Public + 被要求批评的 Critic”协议，不能推广成一切讨论必然放大偏差。

作者的解释是第一轮引入互动最关键，后续轮次不足以纠回；这是其实验支持的结论，不是对所有辩论系统的机制证明（PDF p.7，§5.1）。

## 5. Meta-Judge：更接近单评委，但不是“显著去偏”

### 5.1 总体结果

主文称 Select/Conclude 在多数设置中与强单评委相当，部分位置一致性更好（PDF p.7–8，§5.2）。
附录给出更细致的统计结论：

- 所有池化 Meta-Judge 配置相对单评委，总体一致性仍显著更低：均值差 **−0.0141**，95% CI **[−0.0180, −0.0102]**，`p=1.301e-11`（PDF p.14，表 8）。
- 幅度通常约 **1–2 个一致性点**，所以统计显著不等于效应很大（PDF p.8、p.14）。
- 分类型看，Position 与单评委无显著差异（`p=0.7705`）；CoT、Verbosity、Bandwagon 则显著更低（PDF p.14，表 9）。
- Conclude 的 Verbosity 没有显著恶化（`p=0.2132`），Select 有显著下降（`p=0.02206`）；但两模式总体直接比较未达显著（`p=0.07578`），不能宣称 Conclude 全面胜出（PDF p.14，表 7、表 10）。

一个作者强调的正面例子是：4o-mini 为 Meta-Judge、CALM-Alignment 上，Conclude 的 Position CR 从单评委 **0.793** 提升到完整池的 **0.854**（PDF p.7–8，表 2；§5.2）。
这是特定模型、数据、模式和偏差的结果，不是所有指标的平均收益。

### 5.2 池更大是否更好

跨所有模式和偏差汇总时，池大小 2 相对单评委显著下降；大小 3 和 4 与单评委无显著差异（PDF p.15，表 11）。
分类型仍有反例：Select 的 Bandwagon 在池大小 2、3、4 都显著更差，只是区间随池增大可能收窄（PDF p.15，表 13）。
Conclude、池大小 4 的 Position 有显著提升（`p=0.04624`，95% CI **[0.0007, 0.0528]**），但这不能外推成“更多评委改善所有偏差”（同页）。

因此准确表述是：**较大池在其测试中提高了与单评委相当的倾向，位置偏差有局部改善；它不是普遍、单调的去偏器。**

## 6. PINE：只针对 Position，且辩论与 Meta-Judge 效果不同

PINE 是原作者提出的 training-free 方法，通过文档间双向注意力、按重要性重排等改造降低位置敏感性（PDF p.17，附录 E）。
本文将其用于较旧的 **Qwen1.5-32B-Chat**，作为“position-bias-free”成员；没有证明它对 Verbosity、Bandwagon、CoT 或答案正确性也无偏（PDF p.6、p.16–17）。

### 6.1 作为辩论 Critic

| Judge / 数据 | Round 1 | Round 2 | Round 3 |
| --- | ---: | ---: | ---: |
| 4o-mini / MT-Bench | 0.817 | 0.825 | 0.831 |
| 4o-mini / CALM | 0.786 | 0.804 | 0.815 |
| Llama-3.3-70B / MT-Bench | 0.802 | 0.812 | 0.821 |
| Llama-3.3-70B / CALM | 0.781 | 0.786 | 0.788 |

均为 Position CR（PDF p.7，表 3）。
作者据此报告随轮数持续改善；但不能写成“彻底消除偏差”或“每个组合都超过 Round 0”。例如 Llama/CALM 的单评委 Round 0 是 **0.823**，加入 PINE 后第三轮仍为 0.788（PDF p.6–7，表 1、表 3）。

### 6.2 放进 Meta-Judge 判断池

PINE 没有被当作 Meta-Judge 本身：作者认为其严格输入格式不适合该角色，只把它加入 judgment pool（PDF p.17–18，附录 E、F.2）。
表 4 没有显示一致性的大幅或一致改善；图 3 还显示 PINE 在 Select 模式被选择的比例持续低于随机期望，即使池里只有 PINE 和另一个模型（PDF p.8；p.15–16，附录 A.3）。
作者无法直接观测 Conclude 模式如何使用 PINE，只能由 Select 结果推测；并承认旧版 Qwen1.5 与更强推理模型的能力差异是混淆因素（PDF p.15）。
所以“无偏成员会被 Meta-Judge 识别并提升整体”没有得到支持。

## 7. RewardBench 与案例提供什么证据

RewardBench 的 400 个随机实例上，自辩论仍在第一轮后出现一致性下降；例如 DeepSeek-V3 的 Position CR 为 **0.912 → 0.837 → 0.820 → 0.827**（PDF p.16–17，表 14）。
4o-mini Meta-Judge 的若干池配置在表 15 中有高于单评委的数值，支持主文方向（PDF p.17）。
这部分主要是补充描述性结果，不能代替对主表完整统计口径的阅读。

附录 G–H 的长案例展示换序、扩写、多数暗示和 CoT 后，分数与最终选择怎样变化（PDF p.24–37，图 12–25）。
案例能帮助定位行为，却是个体示例；不能用一个成功或失败对话替代全样本 CR 和统计检验。

## 8. 局限与复核注意

- 只测 Position、Verbosity、Bandwagon、CoT，四类不是完整偏差分类（PDF p.9，Limitations）。
- 为隔离偏差而采用简化框架，结论不直接覆盖更复杂协调协议（PDF p.9）。
- 只评估 PINE 这一种主要针对 Position 的缓解方法，没有比较提示改写、微调等其他方案（PDF p.9）。
- 作者排除 JudgeBench 是为了减少“解题能力不足”与偏差的混淆；这也意味着本文不回答评委答题准确率是否提高（PDF p.9）。
- 作者在限制段另称约 **288 个总实验 instances**，并指出子组较小会增加方差、降低细粒度检验可靠性（PDF p.9，Limitations）；不要把该数与 480/439 个数据样本混为同一分母。
- 附录进行大量 Welch/pairwise t-test，显著水平 0.05；文中没有另报多重比较校正，边缘结果如 `p≈0.04` 应谨慎。
- 一致性只能测稳定/扰动敏感，不能独立证明谁更接近人类或客观正确答案。
- 多智能体推理计算密集，论文没有成本—收益数字，不能据此断言 Meta-Judge 更划算（PDF p.9）。

## 9. 对 ShapeForge 的启发

### 9.1 现有能力

- [plan-05](../../可信harness/plan-05-独立评审与反共识.md) 已把单来源 review 降为 advisory，默认 `harness_review=false`，并明确不做更多 debate、常驻批准者或自动激活。
- ShapeForge 的 `first`/`second` 是轮换写核席位，不是本文的 Judge–Critic 辩论，也不是多个评委投票；[搜索文档](../../架构/搜索.md) 说明最终采纳由外层程序判卷。
- [评测文档](../../架构/评测.md) 的可执行正确性、安全和 fresh 计时门与本文的 CR 不同；后者不能替代内核的数值验证。
- plan-05 已警告同模型/同上下文同意可能是相关错误，且授权不能由模型声望、自信或一次榜单决定；这与本文“更多视角不自动独立、正确”相容。
- 当前计划没有偏差参考集、模型分级或常驻 reviewer；下面均是另行授权后的测试建议，不是已实现功能。

### 9.2 条件性工程建议

1. 若未来评测语义 reviewer，做候选顺序交换、无信息扩写、虚假多数暗示和 solve-first 四组探针；同时报告翻转率与相对客观/人工标签的正确率，不能只报 CR。
2. 将中性 Critic 与“必须提出不同意见”的 Critic 分开对照，避免把提示诱导的反驳误认为多智能体的普遍属性。
3. 比较单评委、Select、Conclude 时，预注册各偏差类型和成本指标；不能用某个 Position 正例掩盖 Bandwagon 或 CoT 的退化。
4. 把“意见相同”与“证据独立”分开；同源模型、共享提示和相同错误上下文仍可能形成稳定共识。
5. 不直接移植 PINE：ShapeForge 的可信 harness 路径不以改模型权重/内部注意力为目标，API 评委也未必开放这种能力。
6. 任何自动 review 重启仍须满足 plan-05 的路由、真实可执行 tip、流量与正负人工标注条件；本文不提供放宽这些条件的证据。
7. 对内核候选优先使用现有可执行判据；偏差探针只补充无法机械判定的语义材料，不扩大 reviewer 的 trust scope 或发布权。

## 10. 原文阅读地图

| 目的 | 原文位置 |
| --- | --- |
| 两种框架与角色定义 | PDF p.1–4，图 1、§3.1–3.3 |
| 四类偏差与 CR 公式 | PDF p.5，§3.4、图 2、式 1 |
| 数据、模型、三轮设置 | PDF p.5–6，§4；p.16–19，附录 D、I |
| MAD 全部一致性主表 | PDF p.6，表 1 |
| Meta-Judge 池大小与模式主表 | PDF p.7，表 2 |
| PINE 主结果 | PDF p.7–8，表 3–4、§5.3 |
| 第一轮下降及分类型统计 | PDF p.13–14，附录 A.1、表 5–6 |
| Meta 总体/模式/池大小检验 | PDF p.14–15，附录 A.2、表 7–13 |
| PINE 选择率与旧模型混淆 | PDF p.15–16，附录 A.3、图 3 |
| RewardBench 与 PINE 补充 | PDF p.15–18，附录 B–E、表 14–17 |
| 提示与完整案例 | PDF p.18–37，附录 F–H、图 4–25 |
| 局限与计算边界 | PDF p.9，Limitations；p.19，附录 I |

最需复核的是：CR 不是准确率、Meta-Judge 的显著小幅下降、Bandwagon 的后续小例外，以及 PINE 在 Meta 池中并未被偏爱。
