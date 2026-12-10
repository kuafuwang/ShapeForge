# 49｜ForgeKernel：不公开源码的参考实现、架构里程碑与测量认证的自我演化

## 0. 元数据与证据边界

| 项目 | 内容 |
| --- | --- |
| 英文题名 | *ForgeKernel: Self-Evolving Kernels Catching and Surpassing Experts and Agents* |
| 作者 | Anonymous authors；ICLR 2027 双盲审稿稿 |
| 版本 | 题名页未给 arXiv 编号；PDF `CreationDate` 为 2026-09-26。文件名中的 `59558` 不在本文擅自解释为其他出版标识 |
| 篇幅 | **18 个 PDF 页面**；正文 pp. 1–9，复现/AI 声明 pp. 9–10，参考文献 pp. 10–13，附录 A–I 在 pp. 13–18 |
| 原文 | [59558_ForgeKernel_Self_Evolvin.pdf](../../可信harness/papers/59558_ForgeKernel_Self_Evolvin.pdf) |
| SHA-256 | `4f0251783647cb4be97ba57e921f4e6bef2bcae02f82fab6bd8271cc83bd0872` |

本文对本地英文 PDF 执行了 `pdfinfo`、SHA-256 和 `pdftotext -layout`，通读正文、声明、参考文献和全部附录；另直接渲染核对图 3–8，尤其文本层不完整的 p. 18 图 8。所有数字和结论以英文 PDF 为准，页码均为 PDF 页码。
**未复现**：未联网、未调用模型、未运行 GPU/NPU、未访问 CANN-Bench hosted service，也未重算图中聚合。所有性能、成本和知识库计数均为作者报告，不是 ShapeForge 结果。
本次未获得或审阅 ForgeKernel 的 driver、milestone validator、权限 policy、知识库和 kernel 源码；以下机制是论文所述合同，不是源码审计结论。

**命名边界**：本文对象是 **ForgeKernel**，不是名称相近的 **Kernel Forge**；本地原文没有把二者标识为同一系统，本文不建立这种关联。
图 4 中的 “CAKE” 指 Ye 等人的 [Compiler–Agent Co-Design CAKE](36-2608.12629-CAKE-Compiler-Agent-CoDesign.md)，其 sealed recurrent-KDA kernel 是一个比较对象；不是 [CANNBot-CAKE](48-2610.31034-CANNBot-CAKE.md)。

阅读时先把 **sealed reference** 理解为“代理只能运行、测量，不能阅读其源码的参考实现”，把 **milestone** 理解为“带正确性、性能和机制证据的阶段验收点”。全文沿“观察参考 → 决定架构 → 逐里程碑实现 → 提炼知识 → 提升参考”展开；架构层与战术调参层的区别是后文所有循环的基础。

## 1. 问题：通用 Agent 的平台期为什么可能由自己造成

作者先测不加专用机制的 `/goal` baseline：Claude Fable 5.1 使用未修改 Claude Code CLI 的默认 `/goal` mode，每核最多 24 小时，固定给 operator signature、input shape 和一张 H100（PDF pp. 2–3，§2）。
它不能读 reference source 或从 web 复制代码，但可以运行、计时、profile 和调查 reference，拥有后文 ForgeKernel arch agent 可用的同类信息；因此作者试图比较机制，而非信息量。

这项 baseline 有独立口径：每 tensor error 不超过 expert reference 自身误差的两倍，并人工审计 accuracy-for-speed trade；10 个任务覆盖 attention、GDN 和 DSA chain（PDF p. 3，§2；p. 16，Table 5）。

- 7/10 胜过 reference，几何均值 **+17%**；包括 FlashAttention-4 的 GQA forward/backward、三个 cuDNN-frontend DSA backward 组成、radix top-k 和 FlashInfer GDN prefill。
- 三个未胜项是 DSA FP8 indexer forward（−6.0%）、DSA sparse forward（−22.2%）、GDN prefill backward（−25.1%）。
- 作者把每项终点称为 agent 自己已不能继续改善的 fixed point，而不是 reference 或硬件的理论极限。

论文由此识别两个缺口：架构在最初几次尝试后固定，余下时间只做 local tuning；无状态 session 结束后，测得的硬件知识被丢弃（PDF pp. 1–3，Figure 1、§1–§2）。
“已收敛”是受模型、预算和停止行为限制的观察，不证明另一个 loop 或更长运行不能继续。

## 2. 核心表示：架构决定与战术知识分层

### 2.1 两种决策层

**Architectural decisions** 决定全局结构：tiling hierarchy、pipeline depth/buffer placement、warp roles、shared/register tensor layouts、recompute-versus-store boundary。
**Tactical knowledge** 在既定结构上执行：warp-group MMA issue、TMA descriptor、mbarrier coordination、per-role register budget（PDF p. 3，§3.1；p. 13，Appendix A）。
作者假设第一层限定第二层难以突破的 ceiling，但又要求这个假设可被测量推翻：如果瓶颈需要 topology change，就把它视为 M0 defect 并重开，而不是继续调 stage/swizzle/wait depth。
这与“一开始就永久固定架构”的普通 curriculum 不同。

### 2.2 Sealed reference 与硬件可观察行为

一个 campaign 输入 `(operator, shape, sealed reference R, target gain τ)`，输出 kernel `K` 及其 milestone curriculum `M0→Mk`。
`g(K,R)=tR/tK`，正确性通过后，同-job gain 达到 `τ` 才成功；self-evolution 时令 `R(n+1)=K(n)`（PDF p. 4，§3.1）。

Reference 可以是 expert library、另一个生成系统的 kernel 或 ForgeKernel 自己的输出；关键是 GPU job 能解封并测量它，而不是谁写了它。
Deterministic driver 在 prompt 外执行 no-code boundary，reference 只作为 payload 交给 GPU job；workspace isolation、milestone validation 和 knowledge-base lint 也独立执行该规则（PDF pp. 4、14，§3.1、Appendix C）。

Arch agent 从 NVIDIA Nsight Compute（NCU）性能分析器得到 launch structure、occupancy、pipeline utilization 和 stall decomposition，推断 kernel count、warp roles、pipeline depth 和受限资源；serial latency-bound kernel 另做 timeline probe，仪器不能回答的部分保留为 open question（PDF p. 4，§3.2）。
Appendix A 给出对应签名：per-warp registers/occupancy、TMA/L2 byte flow、barrier stalls、launch/grid/block structure；这些是推断依据，不是无歧义地恢复原始源码。

## 3. 里程碑、决策 DAG 与嵌套循环

### 3.1 M0 不是普通的第一轮调参

每条 milestone 用自然语言写 action、purpose、trigger、cost、dependence；没有 profiler trigger 的决定被视作 unsupported claim。
自然语言是跨 CUDA、Triton、TileLang、ThunderKittens 和二进制参考的公共载体，coding agent 最终以 CuTe DSL 实现（PDF p. 4，§3.2）。

**M0** 同时固定 algorithm contract（decomposition、dataflow、intermediate ABI、precision）和 hardware architecture（tile、warp role、register budget、SMEM layout、MMA atoms），并核对 reference signature 的 resource topology。
**M1…Mk** 再处理 stage count、swizzle、wait depth 等 levers。M0 作为一个 architectural unit 验收，但没有绝对性能阈值；相对 reference 的比值承担该阶段的跨 job 比较（PDF pp. 4、14，§3.2、Appendix C）。

每条 gate 包含 correctness lines、带 provenance 的 performance lines、以及 profiler-anchored mechanism-verification line，用来区分“机制确实生效”和“时间碰巧变快”。
未解决项不能留白，必须机器检查为（PDF p. 4；p. 13，Appendix B）：

- **DEFERRED**：reference 达到该 metric、当前 levers 不改变它，并指定继承测试的下游 lever；
- **INFEASIBLE**：逐 metric 论证且有排除目标的证据；
- **N/A**：仅用于结构上不适用。

Validator 检查 sections、五元组、无环 derivation、provenance、mechanism lines 和 closed-vocabulary label obligations。每个数字标 `[MEASURED, job N]` 或 `[ESTIMATE]` 并带推导；estimate 不能伪装成 measurement（PDF pp. 13–14，Appendices B–C）。

### 3.2 内环实现，外环重开架构

Coding agent 一次实现一条 decision row；单个 GPU job 完成 independent-FP32-reference correctness、paired timing 和 profiling。正确性失败回退，M0 整体评价（PDF p. 4，§3.3）。
Arch agent 在三次迭代无 new best、decision graph 耗尽或 gate impasse 时重新进入，给 lever 定价，并用 verdict probes 分离单项与耦合效果。

Additive patch 在原位置继续；foundation patch 从最早依赖 decision 重跑。Decision DAG 支持局部重执行，atomic-group annotation 则把“任何严格子集都退步”的决定放在同一 commit（PDF pp. 4、13，§3.3、Appendix C）。
Candidate 只有 same-job gain 超过 **1%–5% noise floor** 才接受；无法由测量归属收益的 patch 被回退并记为 no-go。

这里要区分三种阈值：campaign 的 `τ`、单次接受的 noise floor、以及 self-evolution 每阶段常用的 **+5% target**。达到目标即可停止，即使还有余量；所以图 3 首先回答能否匹配 sealed reference，不是每次搜索的绝对最远点（PDF pp. 4–5，§3.1、§4.1）。

### 3.3 Architecture reference 不等于 library baseline

Appendix C 专门分开两者：architecture reference 决定 stop threshold 和 mechanism anchors，缺它 campaign 被拒绝；library baseline 是最佳现成调用，只提供比较点，不决定终止（PDF p. 13）。
这防止 loop 事后挑一个容易打败的分母。论文提到早期 FlashAttention backward 曾犯这种 anchoring error，因此该区分是机制修复，不只是术语整理。

## 4. 知识锻造与 reference promotion

### 4.1 什么可以进入知识库

每条 recipe 记录 mechanism、trigger symptom、最小可运行示例和 gotchas，并按 GPU architecture 组织；per-operator milestone 只存决定与测量目标，知识库是三类中介 artifact 中唯一含代码者，harness/prompts 不放 operator-specific information（PDF pp. 4–5，§3.1、§3.4）。

Agent-readable provenance 只引用 documentation、public API symbols 和 probe verdicts；reference-specific names 留在 human-only archive，由 deterministic lint 分隔。
因此一条 attention-backward 中形成的 recipe 可供只共享 GPU 的 GEMM campaign 使用，而不是携带参考实现身份或源代码。

**Admission 必须经目标架构 GPU probe。**Campaign 达标不证明其中每个解释都正确；probe certification 用于分离真正机制与碰巧同现的配置。
返回路径由 arch agent 在 decision row 中点名 recipe，ledger 记录新发明及最终合入交付的 foreign recipes；no-go table 另按 symptom 和 retry precondition 保存死路（PDF p. 5，§3.4）。

### 4.2 把最佳已知核变成下一代参考

每个被提升的 kernel 都重新封成下一代 architecture reference；source 不跨代，知识库跨代。
新 campaign 重读 NCU signature、重锚 target/mechanism lines，并以 +5% phase target 继续；当代际确认增益低于同-job noise floor 或预算耗尽时停止（PDF p. 5，§3.5）。

Promotion 抬高了性能参照线，知识库降低再次达到该参照线的成本，两条反馈边不重复。
但“平台期”只表示这个 loop 没再找到超过噪声的收益，**不是 roofline 或全局硬件极限证明**；作者在 §6 明确承认这一点（PDF p. 9）。

## 5. 测量、正确性与复现口径

Hopper 使用 H100 80GB SXM、132 SMs，Blackwell 使用 B200、148 SMs；arch agent 是 Claude Fable 5.1，coding agent 是 Claude Opus 5，均为 stock Claude Code，后者写 CuTe DSL（PDF p. 5，§4.1）。

- 所有 candidate 在计时时先过 operator-specific correctness judge；reference 与 candidate 在同一 GPU job 测量。
- Reproducibility Statement 称最终 claim 取最多 3 次 same-job readings 的 median，reference 固定在 job image 并重测（PDF pp. 9–10）。
- Correctness 使用独立 FP32 reference，而不是被追上的 expert kernel；fence 拒绝调用或转发到该 expert kernel（PDF pp. 4、9，§3.3、Reproducibility Statement）。
- Appendix D 按数值类别使用 DeepGEMM aggregate criterion、attention gradient relative-max-abs、GDN/KDA scaled tolerance + cosine bound；GDN 另有 correlated-key 和 long-memory inputs 抓 state-decay shortcut（PDF p. 14）。
- Timing 使用 CUDA events 覆盖一批 back-to-back launches；host dispatch 占主导时使用 CUDA-graph replay 或 CUPTI kernel span。目标为 `sm90a`/`sm100`（PDF p. 14，Appendix G）。

这套 heterogeneous judge 与 `/goal` baseline 的“误差不超过 expert 的两倍”不是同一门，也都不能直接替换 ShapeForge 的 `tolerances + scaled_error`。
同一 job 配对降低机器漂移，但固定 shape 的重复计时仍不是 unseen-shape 泛化或 fresh-input confirmation。

Ascend 是另一条测量路径：910C 上由 CANN-Bench 1.1.2 hosted harness 用 msprof kernel details 给 kernel-only device time，并把 compilation、accuracy 和 benchmark-defined performance bound 折入 score。
这些数字只能在 hosted service 复现；商业模型权重不受作者控制，重跑会采样不同 trajectory，作者主张应复现 measurement 而非 trajectory（PDF pp. 9–10、14，Reproducibility Statement、Appendix G）。

## 6. 作者结果：必须按参考类型拆开

### 6.1 对专家库与其他系统的已发布核

图 3–4 都对每个 `(operator, shape, GPU)` cell 选 **best campaign**，增益是停止后的 confirmed speedup；shape 全列于 Table 3（PDF pp. 6、15）。

| 对照集合 | 作者结果 | 口径 |
| --- | --- | --- |
| 22 个 expert-library cells | **18/22** 达到或超过；另 2 个在 1% 内；几何均值 **+1.6%**，最佳 **+7.6%** | H100/B200，对 pinned sealed expert reference |
| 7 个 generation-system kernels | **7/7** 达到或超过；几何均值 **+39.4%**，最佳 **+170.6%** | 对其他系统已发布 kernel artifact，不是重跑其完整搜索系统 |
| 合计叙述 | 27 operators、29 shapes 中 **25/29 cells** 达到或超过参考 | 原文 §1 把 18 个 expert cells 与 7 个 system cells 合并写成 “25 of the 29 cells”，实际对应的是 22 个 expert cells + 7 个 system cells，而非 29 个 expert cells（PDF p. 2，§1） |
| Discussion 的合并口径 | 对 expert libraries 与其他系统 kernels 合计几何均值 **+10%** | 不是图 3 的 expert-only +1.6%（PDF p. 9，§6） |

专家库四个负项是 FlashInfer GDN prefill −0.2%、cuDNN conv2d forward −0.5%、DeepSeek-V4.1 sparse-MLA prefill −1.3%、fused attention RoPE/cast −3.7%。
后两者在投稿前 15 天发布，无论文或第二实现；它们支持“新二进制也可作参考”，但 −1.3%/−3.7% 不是打平或超越（PDF p. 6，§4.2）。

图 4 的七项包括 K-Search 的 +24.5%/+170.6%/+146.1%/+8.7%，Kernel Design Agents 的 +7.0%/+5.8%，以及 CAKE recurrent-KDA 的 +0.4%。
最后一个是接近 parity，不应写成大幅领先；+170.6% 也不能代表七个 cell 的典型值（PDF p. 6，Figure 4）。

### 6.2 Ascend：public best 与 benchmark baseline 是两个分母

只把 NCU 换成 msprof 后，作者在 Ascend 910C 的全部 8 个 CANN-Bench level-4 operators 上运行同一 loop。
相对 2026-09-24 leaderboard 上逐算子 public-best envelope，最终核的速度几何均值领先 **+33.1%**；public best 从未输入 loop（PDF pp. 6–7，§4.2；p. 17，Figure 6）。

图 6 右轴另报双方相对同一 **benchmark baseline** 的 speedup，ForgeKernel 几何均值为 **1.13×**；它不是 +33.1% 的另一种写法。
GRU/LSTM 分别为 0.53×/0.54×，因该 benchmark 没有这两个参考实现，baseline 从 hardware bound 派生；所有 public submissions 也低于它（PDF pp. 16–17，Appendix G、Figure 6）。

Score 是 `0.2 compilation + 0.3 accuracy + 0.5 hardware-attainable performance`；相对 public best 的平均 score 只高 3.87 points，因为一半分数是编译/正确性地板，性能部分又会在接近 hardware bound 时饱和（PDF pp. 14、16–17，Appendix G、Figure 6）。
“+33.1% speedup”“1.13× baseline”“+3.87 score points”必须分别引用。

## 7. 自我演化、消融、知识账与成本

### 7.1 Reference promotion 的实际增益

Table 1 每代都以启动时最佳已知核为 reference，并设 +5% target；括号为被提升核相对原 expert library 的既有增益，Cumul. 为乘法复合后四舍五入（PDF p. 7，Table 1）。

| 任务与被提升参考 | 新一代 gain | 相对原 expert 的累计 gain |
| --- | ---: | ---: |
| GDN prefill：`/goal` kernel，原已 +82.6% | +9.5% | +100% |
| GQA attention forward：`/goal` kernel，原已 +22.8% | +5.0% | +29% |
| DSA sparse forward：ForgeKernel gen-0，原已 +2.0% | +7.2% | +9% |
| GDN prefill backward：ForgeKernel gen-0，原已 +1.1% | +2.0% | +3% |
| GQA attention forward：自身 gen-0，原已 +0.3% | **+9.9%** | +10% |
| 同一任务再提升自身 gen-1，原已 +10.3% | +4.2% | +15% |

因此摘要的“up to +9.9%”是单次 promotion 最大值，不是所有代际平均，也不是累计 +15% 的同义词。

DSA sparse-forward 案例展示了机制：gen-0 是 grid 8192、每 SM 一个 CTA 的 non-persistent kernel，局部 lever 在 +4.5% 全部 priced null；去掉 output store 的 ablation 单独值 6.0%，暴露 CTA 边界无 MMA overlap。
重开 M0 后改为 grid=#SMs 的 persistent loop，让第 n 项 write-out 与第 n+1 项 Q/KV load 重叠，得到相对前代 +7.2%，并在第二节点确认（PDF pp. 16–17，Appendix I、Figure 7）。

### 7.2 两个 reference ablation 回答不同问题

Figure 5 在三个算子上比较 no reference、sealed binary、source readable；前两臂 capped at three meta steps（PDF p. 8，§4.4）。

- No-reference 只给 PyTorch implementation 和一个 reference device-time number，三项都未达到目标：attention backward −29.8%、GDN prefill −14.2%、DSA sparse forward −22.1%。
- Sealed binary 分别为 +2.7%、−0.2%、+2.0%，几何均值 +1.5%；正文另概括为 “within 1% of the library”，这里保留该措辞，同时以三个柱值为准。
- Source readable 几何均值 +2.5%，只比 sealed 略高；source-readable attention 在 11 iterations 后触及 meta-step cap，所以三臂并非完全相同的无界预算。

这支持“硬件行为承载主要参考信息”，但只覆盖三个较难回忆公开设计的算子；不能推广为所有任务都无需源码。

Table 2 又固定 DSA FP8 indexer forward，比较强弱两个真实 reference（PDF p. 8）：

| Reference | Reference ms | ForgeKernel ms，三次确认 job 中位数 | 对各自 reference 的 same-job gain |
| --- | ---: | ---: | ---: |
| DeepGEMM 2.6.1，强 | 1.861 | **1.808** | +2.9% |
| cuDNN-frontend 1.28，弱 | 2.408 | **2.138** | +12.7% |

弱 reference 慢 29%，战胜它的幅度更大，但所得核仍比强 reference 引导的结果慢约 18%。
所以“超过 baseline 很多”不等于最终 artifact 更好，强参考本身携带不可由弱参考 headroom 替代的架构信息。

### 7.3 知识使用账不是完整的因果消融

Ledger 有 **71 entries、9 categories、79 runs** 和 **553 个 `(entry,run)` landed pairs**；三个连续时期每 run 实际合入交付的 foreign entries 为 4.9、4.1、9.4，并非单调上升（PDF p. 8，§4.3）。
Attention backward 与 DSA sparse forward 分别贡献 17/14 entries，接近一半；conv3d forward 和 DSA score recompute 没发明新条目，却复用了外源 foreign entries 并取得图 3 的最大两类收益。

图 8 以 79 个 campaign 列和 9 类知识展示“发明”和“复用”：lower-left triangle 数发明，upper-right 数交付中实际采纳的复用，紫弧跨 operator，红弧表示后续 campaign 回流（PDF p. 18，Figure 8）。
这些记录证明知识被指定并用于交付，但没有 no-knowledge-base 对照；campaign 的时间顺序、参考和任务难度仍可能混杂，不能把全部后期收益独立归因于知识库。

### 7.4 成本不是免费续跑

Appendix H 的 Table 4 逐 campaign 报 arch-agent re-entry、GPU hours、active hours 和 wall hours；active 是 agent hours + GPU hours，wall 还含共享集群排队（PDF p. 16）。
例如 GQA attention forward 为 0.9 GPU h / 9.9 active h / 10.5 wall h；recurrent KDA prefill 为 34.0 / 97.8 / 134.5 小时。
这些数字没有转换成 ShapeForge 美元成本，也不证明同等预算下优于把资源用于更多 generic-agent 运行。

## 8. 局限与不可外推处

1. **必须有参考。**三项 no-reference 消融都停下；系统更接近“吸收并超越已有实现”，不是从零发现首个实现的证明（PDF p. 9，§6）。
2. **平台期不是硬件证明。**Noise-floor stop 只说明本轮找不到更多，不是 roofline attainment 或全局最优。
3. **覆盖有限。**四类 operator、两代 NVIDIA 和一种 Ascend；不同 sparsity/memory hierarchy 未测，单 operator+shape 结果也不是 shape portfolio。
4. **Best campaign per cell 有选择效应。**同-job median 控制计时噪声，却不自动消除多 campaign 选择、固定 target 早停或模型轨迹随机性。
5. **知识库缺直接关闭消融。**71/553 是使用与来源账，不是知识库对成功率的独立因果估计。
6. **Reference/source ablation 很小。**只三题，cap 和轨迹并不完全一致；source-readable 的小优势不能普遍化。
7. **评测路径异质。**NVIDIA 自有 same-job 协议与 Ascend hosted scoring 不同；所谓“只换 profiler”不意味着计时、oracle 和发布边界完全相同。
8. **实现未核。**本次不能验证 no-code driver、validator、lint 或 fence 的实际抗绕过能力；论文所述权限合同不替代源码和攻击测试。

## 9. 对 ShapeForge 的启发

### 9.1 已有能力，不要误写成 ForgeKernel 已新增

- [v2 协议参考](../../架构/v2协议参考.md) 已分开独立 `reference.py`、registered performance baseline 和可选 `known_good` 自检；这与 ForgeKernel 分开 architecture reference/library baseline 的精神相容，但 ShapeForge 当前没有 sealed-binary architecture reference 输入合同。
- 候选已拥有算法、tiling、Host Tiling 和 ExecutionGeometry；[Shape Portfolio 计划](../../架构/shape-portfolio实施计划.md) 还规定 harness 不替候选造计划。M0/M1 若迁移，只能是候选侧计划，不得变成中央逐题架构注册表。
- [评测](../../架构/评测.md) 已有独立差分、安全、三次启动、`read_write` 终值和固定 `tolerances + scaled_error`；不能换成 `/goal` 的“相对 expert 误差两倍”，也不能把异质 judge 混成统一正确性。
- 现行 speedup 使用候选与 registered baseline 的**交错墙钟中位数**，并检查 CV、安静窗口和设备/库同一把钟；ForgeKernel 的 CUDA event、CUDA graph、CUPTI span 或 msprof 数值不可直接并排。
- [搜索](../../架构/搜索.md) 已有 seed replacement 的噪声门、搜索种子 `reps=3` 复核、fresh `reps=15` 和唯一发布谓词；它比单纯 best-campaign 选择多一层证据，但不是自动 architecture re-entry。
- [代理反馈](../../代理反馈.md) 已区分 model claim/script、fenced host tool、host process 和人工确认，永久经验须 P2 人审；这可承接 probe-certified recipe 的信任边界，却不是已经建成的跨算子代码知识库。
- [构建与评测身份](../../架构/构建与评测身份.md) 要求 candidate、reference/baseline、environment 和 artifact 身份一致；reference promotion 绝不能改写旧 baseline 或旧 epoch 来制造增益。

### 9.2 建议，均未实施、未验证

1. **把架构重开作为候选侧研究提案。**可让候选保存 decision DAG、trigger、mechanism predicate 和 no-go，连续平台期时提出重开 M0；harness 只验合同与证据，不指定 persistent、tile 或 warp role。
2. **将“机制确实生效”与“速度同现”分开。**新增 probe 应同时记录预期 profiler signature、负对照和 fresh 复测；自评 probe 不算 host proof，速度提高也不能自动认证自然语言解释。
3. **若探索 reference promotion，新建 generation/epoch。**每代冻结被提升 candidate 的 SHA、正确性和测量身份，再以它作内部优化参照；registered baseline 不变，最终仍逐 shard fresh confirmation，不能用累计百分比绕过局部回退门。
4. **强弱 reference 要同时报绝对时间和共同 baseline。**否则 +12.7% 会掩盖 2.138 ms 仍慢于 1.808 ms；ShapeForge 的跨 run 比较也应核对共同 evaluation identity。
5. **知识条目保留负结果与重试前提。**可扩展现有 feedback proposal 以记录 trigger、最小 probe、target scope、gotcha 和 no-go；含代码的 recipe 还需独立安全审查，不能直接跨 run 执行。
6. **对知识库做真正对照。**未来若获授权，应比较同任务、同模型、同预算下 KB on/off 或冻结快照，保留时间顺序与完整成本；79 runs 的 landed count 本身不够。
7. **不把 noise-floor plateau 写成硬件 ceiling。**ShapeForge 可将其作为“本 loop 暂无超噪声收益”的停止标签，同时保留 roofline 假设、预算和未探索架构的开放状态。
8. **所有结果保留 best-campaign 选择标记。**若多次 campaign 后取最好，应公开 campaign 数、失败和总成本；对外发布仍回到现有唯一谓词，geomean 不得掩盖单 shard 失败。

## 10. 原文阅读地图

| 阅读目的 | PDF 位置 |
| --- | --- |
| 问题、两条反馈边与 25/29 总述 | pp. 1–2，§1、Figure 1 |
| `/goal` 基线、七胜三负与 fixed point | pp. 2–3，§2；p. 16，Table 5 |
| 架构/战术分层、sealed reference 与 M0 | pp. 3–4，§3.1–§3.2；p. 13，Appendix A |
| 嵌套循环、noise gate 与知识锻造 | pp. 4–5，§3.3–§3.5、Figure 2 |
| 实验模型、GPU 和不同分母警告 | p. 5，§4.1 |
| 专家库、七系统核与 Ascend 主结果 | pp. 6–7，§4.2、Figures 3–4 |
| Promotion 数字、知识账和 reference 消融 | pp. 7–8，§4.3–§4.4、Tables 1–2、Figure 5 |
| 作者限制与复现声明 | pp. 9–10，§6、Reproducibility Statement |
| Gate verdict、DAG、judge、版本和 shape | pp. 13–15，Appendices A–F、Table 3 |
| Timing、hosted Ascend、成本与 `/goal` 明细 | pp. 14–16，Appendices G–H、Tables 4–5 |
| Ascend 图、DSA 架构重开案例 | pp. 16–17，Appendix I、Figures 6–7 |
| 79-campaign 知识来源图 | p. 18，Figure 8 |

**复核要点**：引用“超过专家”时读图 3 的四个负项和 best-campaign 注记；引用“超过 Agent”时区分已发布 kernel artifact 与完整系统；引用 Ascend 时同时保留 +33.1% public-best、1.13× benchmark-baseline 和 hosted-service 三个标签。
