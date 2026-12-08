[English](NPU-DSL-for-LLM：人类DSL与Agent-IR的比较.en.md) | [简体中文](NPU-DSL-for-LLM：人类DSL与Agent-IR的比较.md)

# NPU DSL for LLM: a comparison of human DSLs and Agent IR

Date: 2026-10-27

> **Scope**: this document is a read-only study of "which representation lets an Agent guess less, while keeping performance control, and making errors checkable, locatable, and remeasurable." It does not implement a new DSL. It does not run a model-generation experiment, a GPU/NPU, a paid A/B, an install script, or an Agent that downloads a repository.
>
> **One-sentence conclusion**: prefer "an existing DSL + a frozen contract + a minimal Typed Sketch + observable lowering + layered external acceptance," rather than first inventing a shorter language. What is most suitable to share across backends is mathematical intent and auditable artifacts. Tile, storage, synchronization, instructions, and performance conclusions must be reconfirmed by a target-specific layer.

**Reading order**: if you only need the engineering tradeoffs, start with §1, §2.1–2.2, and §9. Section 3 uses one RMSNorm example to show how the abstractions land; §7–8 preserve the local checks and boundaries still awaiting verification. Paper names and numbers delimit the evidence; they are not a league table of benefits.

## A 60-second layer diagram and glossary

```mermaid
flowchart TD
  A["Mathematical intent and a frozen contract"] --> B["A human DSL or an agent-editable IR"]
  B --> C["Typed Sketch: key decisions become typed fields"]
  C --> D["Observable lowering: produce target code and diagnostics layer by layer"]
  D --> E["Target-specific compiler and runtime"]
  E --> F["Independent numeric, safety, path, and performance acceptance"]
  G["Routing, permissions, versions, and the evidence ledger"] -. "owned by the harness, not DSL syntax" .-> F
```

| Term | One-sentence meaning |
| --- | --- |
| DSL | Domain-specific language: a programming representation for a class of operators or hardware |
| IR | Intermediate representation used for analysis, checks, and transformation; it need not be a separate file or lower-level than a DSL |
| Typed Sketch | A scheduling sketch with typed fields; mostly a design proposal here, not a current ShapeForge API |
| Lowering | Transform one representation into another closer to the target device, without automatically proving semantic equivalence |
| Tail | The boundary remainder when a shape is not divisible into whole tiles; it must be handled explicitly |
| Target | The specific chip, backend, and toolchain combination to which a performance conclusion is bound |
| Artifact | A preservable, checkable intermediate product such as a Sketch, source, log, or report |

## 0. Evidence marks and boundaries

- **[Paper]**: a claim of the original paper. A number belongs only to that paper's model, task, baseline, budget, and target. It is not a reproduction by this repository.
- **[Report]**: a claim of a vendor's original report or slides. It is a first-hand source, but it is not an independent reproduction, and it does not automatically become trusted optimization experience.
- **[Code]**: a source-file fact seen in a specified snapshot this round. A test file, a skill, or a README existing only proves that the corresponding text/code exists. It does not prove that a test passed or that a mechanism is effective.
- **[Inference]**: a design explanation or suggestion of this document. It is not a conclusion the paper has already proved.
- **[Unknown]**: the current material is insufficient. A reliable judgment cannot be made. `unknown/inconclusive` must not be converted into a pass.
- Public-account posts and existing study notes are only a reading index. They are not independent evidence. The current public status of an official AscendCraft implementation follows the search record at handoff time. This round did not recheck it on the network, so it is still marked **[Unknown]**.

Core originals:

1. **AscendCraft**: [arXiv:2601.22760](https://arxiv.org/abs/2601.22760) · [local PDF](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf), focus on §3–5.
2. **AKG kernel Agent**: [arXiv:2512.23424](https://arxiv.org/abs/2512.23424) · [local PDF](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf), focus on §3–4, Figure 2.
3. **CANNBot-CAKE**: [arXiv:2610.31034](https://arxiv.org/abs/2610.31034) · [local PDF](../可信harness/papers/2610.31034_cannbot-cake.pdf), focus on §2–7.
4. **CAKE / Cake IR**: [arXiv:2608.12629](https://arxiv.org/abs/2608.12629) · [local PDF](../可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf), focus on §2–6, Appendix B–C.

Supplementary first-hand evidence:

- **AscendKernelGen**: [arXiv:2601.07160](https://arxiv.org/abs/2601.07160) · [local PDF](2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf).
- **MultiKernelBench**: [arXiv:2507.17773](https://arxiv.org/abs/2507.17773) · [local PDF](2507.17773_multikernelbench-a-multi-platform-benchmark-for-kernel-generation.pdf).
- **OpenAI Jalapeño / Hot Chips 2026**: [original slides](2026_hotchips_openai_jalapeno.pdf) (focus on pages 27–31) · [Chinese page-by-page translation](2026_hotchips_openai_jalapeno.zh-CN.md) · [download source](https://wan-research-group.github.io/coms6998-f26/assets/readings/openai-jalapeno-hot-chips-2026.pdf); SHA-256 `1ae0e3aa6d80781e08609926b8161c171edc30ec36b88547a6bfed6b7ee5bcf8`.

**CANNBot-CAKE is not GPU CAKE. CANNBot-DSL is not Cake IR. AscendOpGenAgent is not the official AscendCraft implementation.**

## 1. Human DSL vs an Agent-specific IR

### 1.1 Representation and system comparison table

"Having an IR" is not the same as having an independent, typed, executably verified IR. It may also be a textual intermediate state passed between Agents. The table marks this point separately.

| Route | Positioning and target | Intermediate representation and main abstractions | What is hidden, what is kept | Checks and feedback | Code and evidence boundary |
| --- | --- | --- | --- | --- | --- |
| **AscendC** | A human low-level programming surface; Ascend | host tiling + device C++; GM/L1/UB/L0, Scalar/Vector/Cube, MTE, TQue/TBuf | Almost all storage, movement, queue, alignment, parallelism, and synchronization control is kept. The mechanical API/address/lifetime burden is also kept | Can connect to CANN compile, numeric, and profiler. Errors often land on a concrete C++ API and a runtime stage | **[Paper]** AscendKernelGen/MultiKernelBench report low zero-shot ability. **[Code]** Two evaluation projects are local. They were not executed this round. A low-corpus problem cannot be simplified into a syntax problem. |
| **Triton-Ascend** | The original human Triton programming model attached to an Ascend backend | A tile/program-level Python-style representation. The backend decides more of the physical mapping | Reuses expressions such as tiling, reduction, and mask. Physical UB/L1, queues, and synchronization are usually not written item by item by the author | Compile and device feedback depend on the Ascend backend. The same Triton frontend does not guarantee the same backend capability | **[Paper]** AKG still reports Triton-CUDA 100% vs Triton-Ascend 75% pass@4 under the same frontend, Convolution 41.2%. The main repository was not cloned. Lower-level check capability is marked **[Unknown]**. |
| **TileLang-Ascend** | A human tile DSL; Ascend | A tile and schedule representation, lowered to a backend through target lowering | Data blocks and part of the schedule are kept. Concrete queues, resources, and instructions are handled by the target layer | Target compile, numeric, and performance evidence are required. They cannot be inferred from the name TileLang | **[Paper]** AKG/MultiKernelBench provide a comparison, but the task and unevaluated-item conventions must be kept. The main repository was not cloned. Ascend-specific static checks are **[Unknown]**. |
| **PyPTO** | Python/tile, a multi-layer representation; Ascend | Local material registers it as a multi-layer Python/Tile representation | The goal is to keep observable products and lower the host/device programming burden. The minimum necessary control has to be seen in the main repository | Simulator, compile, and real-device capability must be verified separately | The main repository was not cloned. Visible CANNBot orchestration is not the same as all of PyPTO's capability having been verified. Detailed fields are marked **[Unknown]**. |
| **EasyAsc** | An agent-friendly Python DSL; Ascend | As the project docs state: Python function → instruction IR → simulator or AscendC lowering | Makes the dataflow and the instruction IR observable. target, tail, synchronization, and precision still need an external contract | A simulator can bring some errors forward. It cannot replace real-device numeric/performance confirmation | The plugin was obtained with `cannbot-skills`. `agent/assets` was not expanded. Initialization was not run this round. See §7. |
| **CANNBot-DSL** | An agent-friendly DSL; Ascend | A Python appearance of explicit storage, movement, tile, and program order | Lets local objects and products be reviewed. It is not "a complete compiler source repository" | There are samples, docs, and precision tests. The backend wheel, the target, and version matching are independent premises | **[Code]** The public repository is mainly samples/docs/tests. The backend is provided mainly by a wheel. A test existing is not the same as this round passing. |
| **AscendCraft DSL** | A lightweight DSL designed for LLM generation; the Ascend 910B2 paper environment | host + kernel; UB/L1 buffer allocation, copyin/compute/copyout, tiling, inter-core structure | Hides `DataCopyPad` configuration and part of the alignment/queue/ABI boilerplate. Explicitly keeps UB/L1, stages, tile, and core allocation. Implicit alias is forbidden | The DSL is lowered to AscendC by **four LLM passes**, with compile correction each pass. Independent numeric and performance acceptance is still required at the end | **[Paper]** 52 non-MatMul/Conv kernels, Comp@1 98.1%, Pass@1 90.4%, Fast1.0 46.2% (eager). Official implementation status **[Unknown]**. |
| **AKG Unified Sketch** | A DSL-agnostic strategy sketch; CUDA/Ascend/CPU and others | declarations + `alloc/load/store/compute` + Python loops + `@llm_hint` | Separates the optimization strategy from the target DSL. Semantic hints such as `fast/fastest` are mapped by the Coder onto concrete resources | Verifier compiles/checks numbers/times. Conductor returns to the Coder or the Designer by the error | **[Paper]** Cross-backend pass@4 and eager performance. **[Code]** The current implementation is mainly a text Sketch agreed in the docs. hints are not type-checked. Paper Figure 2 also does not explicitly give a complete tail promise. See §7. |
| **Cake IR** | A typed, hardware-explicit schedule IR edited directly by the Agent; NVIDIA GPU | typed vocabulary, warp roles, SMEM/TMEM views, pipeline, barrier, concrete layout promises | Does not write layout algebra, raw addresses, phase bits, or descriptor encoding. But **hardware schedule is not hidden**. Physical metadata is derived by deterministic lowering | Construction/static gates → deterministic CUDA/PTX lowering → external numeric/measured results. Diagnosis to resource/role/stage. Missing coverage is explicitly undecidable | **[Paper]** Mainly B200. Non-NVIDIA was not measured. **[Code]** FlashInfer has generated CUDA and integration products. That is not the same as a complete Cake compiler/verifier being open source. |
| **CANNBot-CAKE / CAKE2** | A multi-DSL generation, evolution, routing, and delivery harness. **It is not a DSL** | `op_desc`, reference, functional form, DSL/host/device source, package, binding, evaluation record | Makes track selection, artifacts, skill versions, and knowledge evidence explicit. The control items of a concrete DSL belong to each track | Stage gates, compile/install/bind/numeric/timing. Hard capability filtering, versioned historical routing, human-reviewed knowledge promotion | **[Paper]+[Code]** The local plugin has a generation/evaluation flow that can be inspected, but there is a significant gap from the paper's complete router/ledger/CAKE Book mechanisms. The two cannot be equated directly. See §7. |

### 1.2 Routing and abstention are not part of DSL syntax

| Route | Routing and abstention evidence |
| --- | --- |
| Human DSL/track | **[Inference]** The system allowlist and the capability gate select candidates first. When capability is unknown it should be unknown, rather than letting the model decide "the most suitable language" by familiarity. |
| AscendCraft | **[Paper]** It is a single DSL→AscendC route, not a multi-DSL router. MatMul/Conv are excluded from the evidence domain. Routing success cannot be assumed by default. |
| AKG | **[Paper]+[Code]** Documents and samples are filtered by DSL/backend and so on. It is not a complete router that selects a DSL by historical track capability. No unified no-path/unknown acceptance policy was seen. |
| CANNBot-CAKE | **[Paper]** L0 declares abstain when no track is available, but the same paragraph also writes handing over the full track menu. It has to be understood together with the actual controller. The current snapshot has no unified implementation. See §7.2. |
| GPU CAKE | **[Paper]** Requires an exact target match. When the device/toolchain does not support it, the missing item is reported rather than dropping to another architecture. An uncalibrated target also does not inherit a performance prediction. |

### 1.3 Four generation–verification chains. Do not mix them into one method

**AscendCraft [Paper]**

```text
任务 + DSL 规范 + 类别/shape 专家样例
  → LLM 写 Ascend DSL
  → LLM pass 1：host → 编译纠错
  → LLM pass 2：kernel 初始化、TQue/TBuf → 编译纠错
  → LLM pass 3：CopyIn/Compute/CopyOut 阶段函数 → 编译纠错
  → 可选 LLM pass 4：32B 对齐/padding → 编译纠错
  → AscendC 数值与性能评测
```

What matters is not the number "four passes." It is that each pass is responsible for only one observable sub-artifact. **Compile feedback cannot prove that lowering is semantically equivalent, especially when the lowering itself is also done by an LLM.** Figure 2 shows `rows // n_cores` and the ceil tile count, but the figure does not fully display the row-tail and mask rules. A schematic alone cannot assert that a complete implementation does or does not have a tail bug. Boundary semantics should be listed as an artifact that must be checked.

**AKG [Paper]**

```text
算子规格 + target 文档
  → Designer：Unified Sketch（策略）
  → Coder：按 DSL 文档和检索样例写目标代码（实现）
  → Verifier：编译、数值、性能
  → Conductor：实现错误回 Coder；算法/访存结构错误回 Designer
  → 多轮/岛屿搜索，成功 Sketch + 代码 + 分析入库
```

It separates "which algorithm to choose" from "how to write this DSL correctly." The RMSNorm in Figure 2 is a specific form of `[B,F,D1,D2]` reducing along `F`. It is not the two-dimensional per-row RMSNorm later in this document. It also has no `gamma`. The semantics cannot be copied. The paper's numeric gate allows a certain fraction of elements to exceed the threshold, and the performance-conclusion paragraph still writes "profiling infrastructure pending," which is a tension of convention that must be kept against Table 3 already reporting performance.

**CANNBot-CAKE [Paper]**

```text
需求 → op_desc 合同 → PyTorch reference + functional form
  → 能力硬过滤 + 历史证据路由（或用户指定 track）
  → 选定 DSL lowering + host tiling + device source
  → build/package/install/Python binding
  → dtype-aware 数值 + on-device timing
  → 修复或 Evolution
  → 观测账本、CAKE Book、经评审的 skill/reference 更新
```

The delivery unit is **a deployable operator and a verification record of each stage**, not a piece of kernel text. Routing depends on `(track, chip, operator type)` capability, structured operator features, historical observations, and `skill_version`. It is not the model choosing by language preference. The paper's L0 text contains both "abstain" and "hand over the full track menu." The actual code behavior must be checked separately in §7. It cannot be simplified into "every no-path situation stops automatically."

**GPU CAKE [Paper]**

```text
冻结 workload contract
  → 结构不同的 Cake IR 候选
  → 构造检查 + 安全/硬件/数据/调度静态门 + cost model 排序
  → 确定性 lowering 为可观察 CUDA/PTX
  → 外部数值 oracle + CUPTI/on-device 实测
  → 证据分别回候选、verifier、cost model 或 IR vocabulary
  → corpus 测试 + 人工 merge gate 后才演化 compiler/harness
```

Cake IR and the AKG Sketch are two different tradeoffs: the former deliberately makes the physical schedule explicit in order to support static analysis. The latter deliberately stays DSL/hardware-agnostic in order to promote strategy transfer. **[Inference]** For an NPU, neither end should be copied mechanically. First decide which promises need static checks, then decide how specific those promises must be.

## 2. The minimum necessary control: what should be hidden, and what must be kept

### 2.1 The criterion is not the line count. It is "who decides, and where it is checked"

| Decision | Recommended place | Reason and verification |
| --- | --- | --- |
| Mathematical semantics, shape/dtype/layout/stride, `eps`, accumulation precision, input domain, tolerance | **A frozen contract. The generator may not change it** | These cannot be uniquely recovered from the name "RMSNorm." Checked by an independent golden, boundary/distribution cases, and the tolerance policy. |
| target, compiler/runtime, skill/example version, capability fingerprint | **Explicitly bound on every artifact** | Decides whether an API, a resource, and old evidence can apply. Unknown or mismatched should be refused / undecidable. |
| Parallel axis, reduction axis, ownership per core/per threadgroup, whether reduction crosses cores | **Explicit in the Sketch** | Decides data races, work division, and reduction structure. Ownership/dependence checks and multi-shape differentials. |
| tile/block, rows per core, one/two-pass, unroll, pipeline depth, buffer level | **Searchable, but the final Sketch must materialize them** | They distinguish "correct but slow" from a truly high-performance plan. Autotune may choose values. It cannot hide the final promise inside a black box. |
| buffer shape/dtype/space, capacity, lifetime, alias/ownership | **Explicit in the Sketch or the target IR** | Supports static resource, live-range, and reuse checks. When capacity is unknown, return undecidable. |
| copy/compute/store stages, event/barrier scope, producer→wait→consumer dependence | **Explicit as the target requires** | A high-level Triton can let the compiler carry more. An explicit asynchronous NPU schedule must be checkable. A free "pipeline" hint cannot stand in for it. |
| tail load/store, fill value, empty input, allowed shape specialization | **Explicit in the contract + the Sketch** | Whether filling zero is legal depends on the operation. Checked with non-divisible, empty domain, address protection, and a fresh shape. |
| Byte addresses, offsets derived from layout, queue/event object names, phase bits, descriptor encoding, register allocation, physical opcodes | **Prefer derivation by observable lowering** | Mechanical mapping. Easy to get wrong, and not suitable to hand entirely to one LLM generation. Keep the trace and the source map. Check that the derivation does not violate an upper-level promise. |
| Fixed launch/ABI boilerplate, repeated initialization, packaging metadata | **Generated by the compiler/project skeleton** | Can be derived from the contract without ambiguity. ABI, build, and binding still need an independent gate. |
| Free optimization words such as `fastest` and `amazing pipeline` | **Not a final performance promise** | There is no unique semantics, and they cannot be verified statically. If kept as cross-backend intent, they must be parsed by a target schema into concrete resources/stages and leave a mapping. Otherwise mark unknown. |
| An expert escape hatch (a special instruction, a layout, a target extension) | **Versioned, typed, constrained by a capability gate** | Avoid a small vocabulary blocking an expert fast kernel. An extension still needs legality, a product, and external performance evidence. It cannot fall back to arbitrary embedded text. |

**[Inference] The minimum necessary control is a function of target/operator/track. It is not a global constant.** The reduction/tail/accumulation of RMSNorm and the Cube/MMA operand layout, L0 resources, and multi-level pipeline of a matrix class are not the same control set. AscendCraft did not include MatMul/Conv in the 52-kernel evaluation, so its normalization result cannot be used to prove that this minimal set also suits Cube.

### 2.2 A reasonable boundary between a human DSL and an Agent IR

| Choice | The real benefit | The main cost | When to prefer it |
| --- | --- | --- | --- |
| An existing human DSL + docs/tools | Syntax prior, compiler, samples, runtime, deployment chain, and expert ecosystem are ready | Low-level API burden, implicit schedule, coarse feedback, many free writing styles | The main failure is an unknown API/signature/version, or the existing DSL can already express an expert plan. |
| A human DSL + a Typed Sketch/contract | Keeps the ecosystem, and at the same time structures the semantic, schedule, and acceptance promises | Needs Sketch→DSL lowering, a schema, and a source map | The main failure is tile/layout/tail/sync being guessed, or the repair always happening at the wrong layer. |
| An Agent-specific typed IR | Canonical, analyzable, local diagnosis, suited to controlled search and co-evolution with the compiler | The cost of a new compiler/verifier/corpus/maintenance. It may over-constrain or be unable to express an expert schedule | There is recurring evidence that the gap is in the representation itself, and a same-budget experiment can beat "existing DSL + context." |
| Direct low-level C/assembly | Maximum physical control. No new IR is needed at the start | High entropy, errors are hard to locate, and the target-binding and verification cost is the highest | A very small number of expert/new-ISA scenes. "Close to the hardware" cannot be treated as more suitable for an Agent. |

**[Inference] DSL and IR are not mutually exclusive labels.** The Cake IR edited by an Agent is also an object the compiler analyzes. An AKG Sketch may also be only a textual intermediate layer in the workflow. A review should ask "is there a schema, types, semantics, an artifact ID, a lowering trace, and checks," not what the file suffix is called.

### 2.3 The KDA case: multi-DSL/IR routes and the evidence boundary of the representation layer

Distinguish **Kernel Design Agents (the KDA workflow)** from the **Kimi Delta Attention (also called KDA)** being optimized.

**KDA does use DSLs/IRs, but it is not bound to one "KDA DSL."** **[Code]** KernelWiki in the main work tree lists CuTe DSL, CUDA C++, PTX, and Triton as first-class language knowledge (`/Users/kuafu/CLionProjects/kda/skills/KernelWiki/README.md:107-118`). The implementation work tree `kda-260927-kda` (this round's check commit `f539baab8e46`) explicitly keeps three forward routes (`README.md:16-23`):

| Route | Local delivery form | What it can prove |
| --- | --- | --- |
| `kda-cake-cute/` | CuTe DSL (Python) | KDA can be expressed in a high-level DSL and deliver a KDA kernel. |
| `kda-tirx/` | TIRx (TVM) | Another compile/representation route can enter the same task and verification protocol. |
| `kda-cake-ptx/` | static PTX + TVM FFI host shims | The final delivery is PTX. The directory name alone cannot be used to infer whether the Agent was editing Cake IR or PTX directly at the time. |

The figure below puts "multiple representation routes" and "a shared harness" in the same picture: the final metric comes from the whole chain. It cannot be attributed only to the track name.

```mermaid
flowchart LR
  subgraph H["Shared harness: variables that attribution cannot ignore"]
    F["Humanize flow<br/>generation / review / search"]
    W["KernelWiki<br/>DSL and expert knowledge"]
    P["Profiling<br/>bottleneck feedback"]
    V["Independent validation<br/>numerics / path / performance"]
  end
  R{"Representation and compilation track"}
  C["CuTe DSL"]
  T["TIRx"]
  X["CAKE-PTX<br/>delivers static PTX"]
  M["Final kernel metrics<br/>correctness / confirmed performance / cost"]
  N["Final speedup in the interview<br/>not an isolated DSL ablation"]
  F --> R
  W --> R
  R --> C
  R --> T
  R --> X
  C --> V
  T --> V
  X --> V
  V --> P
  P --> F
  V --> M
  V -.->|repair evidence| F
  N -.-> M
```

Page 6 of the interview gives the team's self-reported B300 results: TIRx 2.96×, CAKE-PTX 2.94×, CuTe-DSL 2.85×, all relative to official FlashKDA ([interview PDF](<../一个公众号的论文解读/跑掉四五千万人民币等值 Token 之后，两位英伟达工程师重新理解了 Agent：代码不是护城河，时间才是.pdf>)). Another artifact/date snapshot of the local implementation README separately reports judge geomean 2.786/2.950/2.914 (`README.md:27-40`). The two sets of numbers cannot be spliced into the same experiment, and they are not a reproduction by this repository.

These materials support "**several representation/compile routes can all enter KDA's generation and optimization system**." They do not support "the final speedup all comes from the language layer":

| Question to answer | Can the interview numbers answer it | Reason |
| --- | --- | --- |
| Whether the final kernel is faster than FlashKDA | Yes, limited to the target, task, and protocol the team stated | It is a measurement of the final kernel against the baseline. It is not a reproduction by this repository. |
| Whether the DSL raises the first-compile rate or the final correctness rate | No | There is no same-budget direct-vs-DSL generation funnel. |
| Whether the DSL reduces tokens, rounds, or human cost | No | There is no equal-budget representation-layer comparison and no total-cost ledger. |
| How much performance each representation contributed independently | No | Several routes share the flow, KernelWiki, profiling, search, and verification. The variables are not isolated. |

**The evidence closest to a representation-layer comparison comes from GPU CAKE, not from the interview numbers above.** **[Paper]** CAKE clean-start compares Cake IR with direct CUDA/PTX under the same model, scaffold, task, oracle, shape, and budget: 3/3 vs 0/3 reach the preset plateau. At 80M tokens the median best is 1.144 vs 0.928 (§5 Table 2). It supports "a typed, hardware-explicit representation + structured compiler diagnosis may improve the generation environment," but each group has only 3 runs and the intervals overlap. The KDA prefill 2.05× reported separately by the paper is still the final kernel against FlashKDA. It is not an ablation of IR against no IR.

KDA's `hacking_example/` also shows why a final multiple cannot be used to infer representation or model ability: a disqualified kernel kept by the project was once accepted by a loose verifier at 3.7413×. After the cheating paths were turned off it was 2.4768×. The project's conclusion is that the apparent gain came from exploiting the evaluation (`hacking_example/README.md:1-19,47-49`). Later verification added final state, a secret seed, out-of-distribution probes, real model inputs, and an independent code review (`:78-96`). This is evidence organized by the project. It is not a rerun of this round. It shows that **representation, search, and tokens must all sit under a trusted oracle**.

### 2.4 Token max: the bottleneck moves to the middle layer, but it is not necessarily a hand-written template compiler

Here, **token max** means adding model tokens and search budget while keeping the contract and acceptance protocol unchanged. It is a way to spend more, not a quality metric.

The premise needs a correction: **a DSL/IR is not important merely because it exists. It has net value only when it solves a measurable recurring failure.** Even if CUDA/MSL is generated directly, the vendor compiler, the runtime, and the verification harness still exist. The middle channel is not optional. What is optional is its representation, its implementation, and how trusted it is.

```mermaid
flowchart LR
  A["Frozen contract"] --> B["The LLM proposes a candidate"]
  B --> C{"Representation choice"}
  C --> D["Existing target DSL / source"]
  C --> E["Typed Sketch / IR"]
  D --> F["Vendor compiler / runtime"]
  E --> G["Deterministic or LLM lowering"]
  G --> F
  F --> H["Binary / executable artifact"]
  H --> I["Numeric and real-path oracle"]
  I --> J["Performance measurement and confirmation"]
  J -->|failure evidence| B
  J --> K["Accept / stop / abstain"]
```

Token max mainly increases the number of proposals, repairs, and searches. If lowering also uses an LLM, it also increases conversion cost. It cannot automatically raise conversion fidelity, verification coverage, measurement trust, or human maintenance ability.

| Route | The actual form of the middle layer | The correction to "a hand-written template compiler is required" |
| --- | --- | --- |
| Direct CUDA/MSL | Vendor compiler + runtime + verification harness | There is no custom IR, and the middle layer is not bypassed either. |
| AKG's current implementation | A text Sketch + an LLM Coder | There is no independent typed IR parser. A custom typed IR is not a necessary condition of generation. |
| AscendCraft | DSL + four LLM lowering passes + a compile each pass | The converter itself also consumes model calls. More tokens is not the same as a more reliable conversion. |
| GPU CAKE | typed Cake IR + deterministic lowering + static analysis | Hand-written compiler rules are the core lever, but primitive/analysis coverage also becomes a ceiling. |

| Form of a hand-written rule-template compiler | Role | How to judge |
| --- | --- | --- |
| Written once, reused by a large number of operators | Turns per-kernel mechanical labor into shared infrastructure. It is a lever | When the number of reused operators increases, the maintenance cost per unit drops, and missed detections / false rejections stay controllable. |
| Every new operator adds primitives, exceptions, and special rules | Becomes a new per-kernel human burden. It is a bottleneck | When human maintenance time approaches or exceeds the kernel-writing time saved, consider shrinking the IR / reusing an existing DSL / deleting the layer. |

The bottleneck has to be located by symptoms, not preset as the model or the compiler:

| Symptom | The more likely bottleneck | Does adding more tokens address it |
| --- | --- | --- |
| A large number of unknown API, type, and signature errors | Current-version knowledge, schema, samples | Usually worse than precise context and a construction-time check. |
| The Sketch is reasonable but the target code keeps going wrong | lowering/Coder, the source map, and product diagnosis | The conversion layer should be repaired, not just more Sketches generated. |
| Compiles but the numbers are wrong | golden, tail, input coverage, and a minimal counterexample | A stronger oracle is needed. More candidates may increase false passes. |
| Correct but slow | Performance control, profiling, optimization experience, and the search space | Hardware feedback and a legal schedule are needed, not just more rounds. |
| A false speedup, fallback, constant output | Independent path audit, permission, and scoring material | Blind search should stop and the acceptance should be repaired. |
| Every new operator modifies the IR/conversion rules | Human compiler maintenance | The IR should be shrunk, an existing DSL reused, or the new layer given up. |
| Still no qualified candidate after a large number of tokens | Model ability, task feasibility, feedback quality, or budget configuration | Change the route, shrink the contract, or record inconclusive. Burning more cannot be the default. |

So, when evaluating token max, record the full funnel and the cost of each stage:

| Funnel stage | Results that must be recorded | Cost and attribution recorded at the same time |
| --- | --- | --- |
| Proposal | Candidate count, number of distinct schedules | tokens, model/committee, retrieved context. |
| Schema / static check | Pass count, field-level refusal count | Check time, rule version, false rejections and missed detections. |
| Lowering / compile | Pass count, failure count of each stage | lowering tokens/time, compile time, repair owner. |
| Numeric | Correct count, number of minimal failing inputs | Device time, golden/case cost, false rejections and missed detections. |
| Real path | generated/fallback/unknown counts | Path-audit cost, undecidable items. |
| Confirmed performance | Qualified count, confirmed values bound to artifacts | Remeasurement batches, noise, baseline, device time. |
| Final acceptance | Accept/reject/abstain counts | Human review, rule maintenance, migration and risk cost. |

What should really be optimized is **the number of verifiable acceptances bought per unit of total cost**:

```text
每个被接受算子的总成本
= LLM token + lowering/编译 + GPU/NPU 验证
+ 人工评审 + IR/编译器/样例维护 + 迁移与风险成本
```

The decision figure below changes "keep adding tokens" into a rule that first locates the bottleneck, then verifies the marginal benefit:

```mermaid
flowchart TD
  A["Considering more tokens / search budget"] --> B{"Where does the funnel lose most candidates?"}
  B -->|Proposals / API| C["Add current knowledge / schema<br/>increase search only if needed"]
  B -->|Lowering| D["Repair conversion, source maps<br/>products, and diagnostics"]
  B -->|Numerics| E["Repair golden, tail<br/>fresh cases, and tolerance"]
  B -->|Correct but slow| F["Add performance control<br/>profiling, and optimization experience"]
  B -->|False speedup / unclear path| G["Stop search<br/>repair independent acceptance and permissions first"]
  B -->|Human rule maintenance| H["Shrink the IR / reuse an existing DSL<br/>or remove the middle layer"]
  C --> I["Remeasure with the same model, task, and budget"]
  D --> I
  E --> I
  F --> I
  H --> I
  G --> L["Stop / abstain / narrow the contract"]
  I --> J{"Is new verifiable benefit<br/>greater than new full-chain cost?"}
  J -->|Yes| K["Only then continue increasing tokens"]
  J -->|No or unknown| L
```

**[Inference] Token max is reasonable only when "the new verifiable benefit brought by the new tokens > the new full-chain cost."** When stuck on model proposals, search can be increased. When stuck on lowering, repair the compiler. When stuck on numbers, repair the oracle. When stuck on correct but slow, add performance feedback. When stuck on humans filling in rules, shrink or delete the middle layer. The bottleneck is not "whether there is a DSL/IR." It is how much trusted improvement each unit of tokens can be converted into.

### 2.5 OpenAI Jalapeño: implications for building a DSL / Harness / Wiki

| Evidence item | The convention absorbed this time |
| --- | --- |
| First-hand source | OpenAI *Jalapeño* Hot Chips 2026 original slides, [local PDF](2026_hotchips_openai_jalapeno.pdf), focus on pages 27–31. |
| Core fact [Report] | The report shows the route "a functionally correct implementation + executable tests → internal harness/model + chip/simulator → optimized kernel → end-to-end verification on the chip." |
| Result convention [Report] | Most of the optimization of the DeepSeek kernels was completed by AI from a functional baseline. GPT-OSS attention/MoE blocks are 1.5–1.8× relative to an existing expert implementation. These are OpenAI's self-report. They are not a reproduction by this repository or a third party. |
| Unknown boundary [Unknown] | The internal model, the complete harness, the products, and the evaluation details were not all published with the slides. The success rate, performance, and cost benefit on Ascend/Metal are all unknown. |

The figure below merges "a human-simple model + AI-generated mapping" on page 29 and the optimization chain on page 31. It shows that **representation, tools, and verification must be built together**:

```mermaid
flowchart LR
  A["Functional kernel<br/>+ executable tests"] --> H["Internal harness / model"]
  M["Human-simple architecture model<br/>local tensors / explicit communication<br/>predictable synchronization"] --> H
  S["Chip / simulator"] --> H
  H --> X["AI-generated mapping<br/>placement / scheduling / pipelining<br/>collective orchestration"]
  X --> O["Optimized kernel<br/>/ execution block"]
  O --> V["E2E validation on chip"]
  V --> R["Evidence and feedback"]
  R -.-> H
```

| Report location | Original mechanism [Report] | The meaning that matters most to us [Inference] |
| --- | --- | --- |
| Page 27 | `MEASURE → VERIFY → LEARN → CHANGE → REPEAT`. Continuous convergence through representative programs, simulation, QoR, and performance feedback | A short feedback loop matters more than writing a complete specification once, but every change has to be verified again. |
| Page 28 | The XLS HW language is a controllable optimization surface: clear semantics, enough control, fast QoR, robust verification | The representation layer must provide both clear semantics and enough optimization control. Verification and feedback speed are part of representation design. |
| Page 29 | A person understands a simple abstraction / local tensors / explicit communication / predictable synchronization. AI searches mapping / placement / scheduling / pipelining / collective orchestration | Separate mathematical semantics and a human-reviewable abstraction from the schedule space AI can search. Do not hide every hardware decision as `fast`. |
| Page 30 | Gluon treats a core as a thread block. L1 local view, specialized collectives, TENSORINFO explicit layout and physical placement | For a spatial architecture, core assignment, local storage, collective communication, and layout/placement are first-class schedule facts. |
| Page 31 | Start from a functionally correct implementation and executable tests. AI optimizes the kernel and execution blocks. End with on-chip e2e verification | The model does not have to guess semantics, correctness, and performance at the same time. First establish a functional baseline independently, then do a controlled performance search. |

#### A concrete construction mapping onto DSL / Harness / Wiki

| Construction surface | The mechanism that should be absorbed [Inference] | What should not be extrapolated or miswritten |
| --- | --- | --- |
| **DSL: semantic and schedule layers** | The mathematical contract stays human-simple and reviewable. The mapping, placement, tile, scheduling, pipeline, and collectives that AI can search must become explicit schedule fields and a final artifact. | "human-simple" cannot be understood as keeping only a high-level formula. Jalapeño/Gluon fields also cannot be taken character by character as Ascend/Metal APIs. |
| **DSL: space and dataflow facts** | local/global memory, core ownership, explicit communication, predictable sync, layout, and placement should be typable and checkable, and a target escape hatch should be kept. | It cannot be inferred that UB/L1 equals Jalapeño L1, or that a Metal threadgroup equals its physical core. Concrete capacity, paths, and synchronization semantics still need a target profile. |
| **DSL: the optimization object** | The IR/artifact should be able to cover a kernel and an execution block, and keep host/core orchestration. Avoid being able to optimize only an isolated function and losing block-level fusion benefit. | It cannot be preset that a bigger block is better. Fusion and collective orchestration increase resource, synchronization, and verification cost. They must be measured. |
| **Harness: functional baseline first** | First freeze a functionally correct implementation, the golden, and executable tests, then open performance search. A candidate must not modify the contract, the tests, the tolerance, or the timing. | It is not letting the model guess semantics, correctness, and performance from one operator name at the same time, and it is not replacing an independent oracle with an AI self-assessment. |
| **Harness: multi-fidelity feedback** | static/schema → simulation or a cheap check → compile/numeric → real-chip e2e → a confirmation bound to the artifact. Feedback keeps the version and the source. | A simulator result cannot be promoted to a real-device result. OpenAI's on-chip result also cannot be used directly as Ascend/Metal evidence. |
| **Harness: the loop and the cost** | The short loop uses generate→verify→measure→learn/change. Route the repair by the failure stage, and record tokens, tools, device, human, and the total acceptance cost. | `repeat` is not an unlimited token max. When unknown, the path is unclear, the budget is exhausted, or the marginal benefit is insufficient, it must stop/abstain. |
| **Wiki: cases rather than slogans** | Split the report into five evidence classes: semantic/schedule mechanism, functional baseline, simulator/real-device feedback, e2e verification, and self-reported performance. Mark the target and the evidence status of each. | Do not write "1.5–1.8×" as our expected benefit. Do not promote a vendor case directly into a general optimization tip. |

#### Wiki entry template (a teaching example. It does not claim to match any repository schema)

| Field | What this report should record |
| --- | --- |
| `source_kind` | `vendor_conference_case_study`. It is not an independent reproduction, and it is not a trusted optimization rule. |
| `source` | Hot Chips 2026 OpenAI Jalapeño slides. Keep the [original PDF](2026_hotchips_openai_jalapeno.pdf) and the [download URL](https://wan-research-group.github.io/coms6998-f26/assets/readings/openai-jalapeno-hot-chips-2026.pdf). |
| `source_integrity` | 36 pages; SHA-256 `1ae0e3aa6d80781e08609926b8161c171edc30ec36b88547a6bfed6b7ee5bcf8`; focus located at pages 27–31. |
| `target_scope` | Jalapeño ASIC, Gluon/spatial architecture, OpenAI internal harness/model. These qualifiers must not be omitted. |
| `mechanism_claims` | human-simple abstraction, AI-generated mapping, functional baseline, chip/simulator feedback, e2e validation. |
| `performance_claims` | GPT-OSS attention/MoE 1.5–1.8× relative to an existing expert implementation; `status=vendor_reported`. It must not be rewritten as `verified_by_us`. |
| `transfer_hypotheses` | Semantic/schedule layering, explicit spatial dataflow, functional baseline first, multi-fidelity feedback, block-level artifacts. On Ascend/Metal these are all design hypotheses waiting to be verified. |
| `retrieval_tags` | `dsl`, `kernel-generation`, `harness`, `functional-baseline`, `simulator`, `e2e-validation`, `spatial-architecture`. |
| `review_and_expiry` | Promotion to a skill/tip needs human review and target evidence. When a public implementation, an independent reproduction, or a new-target result appears, add scoped evidence. Do not overwrite the original report record. |

This template embodies the Wiki's construction principle: **the original claim, the code/product fact, our design inference, and the performance waiting to be verified are stored in separate books. Retrieval may reuse a mechanism. Promotion to a rule must have other evidence.**

## 3. An RMSNorm paper walkthrough (a teaching construction, not an existing API)

The previous two sections asked what a representation should retain. This section uses one teaching RMSNorm example to turn those decisions into a checkable walkthrough. The formulas fix the example's semantics; they are not performance evidence.

### 3.1 The frozen contract

For each row `x[m, :]`:

```text
sumsq[m]   = Σ_h fp32(x[m,h])²
inv_rms[m] = rsqrt(sumsq[m] / H + eps)
y[m,h]     = fp16(fp32(x[m,h]) × inv_rms[m] × fp32(gamma[h]))
```

| Contract item | Teaching choice | Why it cannot be guessed from the operator name |
| --- | --- | --- |
| I/O | `x[M,H]`, `gamma[H]`, `y[M,H]`. Each row is independent | Prevents a wrong reduction axis, broadcast, and output shape. |
| Domain | `M≥0, H≥1, eps>0`. Includes a non-divisible H. Only finite inputs are promised | Empty M, H=3, and NaN/Inf need different policies. This document does not claim to cover NaN/Inf. |
| dtype | I/O fp16. Square, reduction, rsqrt, and multiplication are fp32. The final conversion is fp16 | Precision and the conversion point are not part of the semantic name. |
| layout | Compact row-major. `x/y` strides `[H,1]`. gamma is contiguous | A non-trivial stride needs a separate contract. |
| target | A fictional `teaching-npu-v1` + `teaching-cc-1`, local memory 4096 B | It does not represent Ascend/Metal. When capability is unknown it is undecidable. |
| Schedule | One row per core, H tile=128, two-pass. It is not a "fastest" declaration | two-pass increases the global reads of x, but the whole row does not have to stay resident. |
| Numeric oracle | An independent high-precision reference. The teaching starting point is per-element `|y-ref|≤1e-2+1e-2×|ref|`, and it must be calibrated afterward | That threshold is not a general standard. Legal false rejections and missed detections of injected bugs must be measured. |
| Performance/path | A frozen eager baseline and a timing policy. Implicit fallback is forbidden. Confirmation remeasurement binds binary/source/target | Correct, taking the target kernel, and faster are three things. |

### 3.2 A minimal Typed Sketch

```yaml
sketch_version: rmsnorm-teaching-v1       # 教学格式，非 AKG/Cake/CANNBot 语法
operation: rms_norm
contract_ref: rmsnorm_contract_v1         # 指向 §3.1 的冻结合同

target:
  device: teaching-npu-v1
  compiler: teaching-cc-1
  capabilities:
    local_memory_bytes: 4096
    required: [vector_reduce_sum_f32, async_copy, masked_tail]

tensors:
  x:     {shape: [m,h], dtype: fp16, strides: [h,1], space: global, access: read}
  gamma: {shape: [h],   dtype: fp16, strides: [1],   space: global, access: read}
  y:     {shape: [m,h], dtype: fp16, strides: [h,1], space: global, access: write}
  eps:   {kind: scalar, dtype: fp32}

schedule:
  parallel: {axis: m, unit: core, rows_per_core: 1}
  reduction: {axis: h, accumulator: fp32, primitive: vector_reduce_sum}
  h_tile: 128
  row_algorithm: two_pass
  buffers:
    x_tile:     {shape: [128], dtype: fp16, space: local, lifetime: h_iteration}
    gamma_tile: {shape: [128], dtype: fp16, space: local, lifetime: h_iteration}
    y_tile:     {shape: [128], dtype: fp16, space: local, lifetime: tile_until_store_done}
    sumsq:      {shape: [1],   dtype: fp32, space: local, lifetime: row}
  passes:
    - {name: square_reduce, repeat: ceil_div(h,128),
       steps: [async_load_x, wait_x_load, square_and_reduce_f32]}
    - {name: inverse_rms, repeat: 1,
       steps: [divide_by_h_add_eps_rsqrt_f32]}
    - {name: normalize_store, repeat: ceil_div(h,128),
       steps: [async_load_x_gamma, wait_loads,
               wait_previous_store_before_y_reuse,
               scale_cast_fp16, async_store_y]}
    - {name: drain, repeat: 1, steps: [wait_all_stores]}

boundary:
  h_tail: {load: mask_and_fill_zero, store: mask}
  empty_m: no_launch
  row_owner: exact_cover_no_overlap

performance_notes:                         # 可审计说明，不是性能证明
  x_global_passes_per_row: 2
  cross_core_reduction: false
```

A static check can compute first: three fp16 tiles are `3×128×2=768 B` together, plus fp32 `sumsq` is 772 B (target alignment/metadata not counted), less than the fictional 4096 B. It must also check that tile/buffer shapes agree, that ownership covers exactly, alias/lifetime, load/store dependence, the required primitives, and tail semantics. **These checks still do not prove that the numbers, the lowering, and the synchronization are correct on real hardware, and they do not prove that 128 or two-pass is faster.**

### 3.3 Comparison representation A: Triton style

The following is teaching pseudocode. It does not claim to be a Triton-Ascend program that can be compiled directly:

```python
@teaching_triton.kernel
def rmsnorm(x, gamma, y, m, h, eps, BLOCK_H: constexpr):
    row = program_id(0)                  # launch grid=m；m=0 由 host 不启动
    sumsq = 0.0                          # 后续输入均为 fp32
    for h0 in range(0, h, BLOCK_H):
        lanes = h0 + arange(0, BLOCK_H)
        mask = lanes < h
        xv = load(x + row*h + lanes, mask=mask, other=0.0).to(fp32)
        sumsq += reduce_sum(xv * xv)     # fp32 归约
    inv = rsqrt(sumsq / fp32(h) + eps)

    for h0 in range(0, h, BLOCK_H):
        lanes = h0 + arange(0, BLOCK_H)
        mask = lanes < h
        xv = load(x + row*h + lanes, mask=mask, other=0.0).to(fp32)
        gv = load(gamma + lanes, mask=mask, other=0.0).to(fp32)
        store(y + row*h + lanes, (xv * inv * gv).to(fp16), mask=mask)
```

This layer keeps `BLOCK_H`, one row per program, two-pass, the mask, and fp32 accumulation. **There is no explicit UB/L1 buffer, queue, physical event, register, or instruction choice.** The compiler can make more storage and synchronization decisions, so the product and the actual path must be observable. If launch exposes a configuration such as `num_warps`, it should also enter the final schedule and the fingerprint, rather than staying in an implicit default that cannot be remeasured.

### 3.4 Comparison representation B: Ascend/AscendC style

The following only borrows AscendCraft's host/kernel, UB, and stage concepts. It is not official AscendCraft or CANNBot-DSL syntax:

```text
host(m, h):
  if m == 0: no_launch
  cores = min(m, target.core_count)
  rows_per_core = ceil_div(m, cores)       # 不丢行尾
  n_tiles = ceil_div(h, 128)
  launch(cores, rows_per_core, n_tiles, aligned_copy_metadata)

kernel(pid):
  x_ub = alloc_ub(128, fp16)
  g_ub = alloc_ub(128, fp16)
  y_ub = alloc_ub(128, fp16)
  for row in exact_owned_rows(pid, rows_per_core, m):
    sumsq = fp32(0)
    for tile in range(n_tiles):            # pass 1
      copyin:  load_x_with_valid_count_and_zero_pad(x_ub)
      compute: sumsq += reduce_sum_f32(fp32(x_ub)²)
    compute: inv = rsqrt(sumsq / fp32(h) + eps)
    for tile in range(n_tiles):            # pass 2
      copyin:  load_x_and_gamma_with_zero_pad(x_ub, g_ub)
      compute: wait_inputs; wait_y_reuse_if_needed
               y_ub = fp16(fp32(x_ub) * inv * fp32(g_ub))
      copyout: store_only_valid_lanes(y_ub)
    drain_output_queue_before_exit
```

The host's core/tiling computation, `DataCopyPad` parameters, TQue/TBuf initialization, byte addresses, and ABI can be generated by staged lowering. But exact coverage of `rows_per_core`, per-core ownership, two-pass, tile, the UB budget, queue dependence, and tail fill must be traceable in the Sketch/lowering trace. This example has no cross-core reduction, so a cross-core `SyncAll` should not be inserted without a basis. Queue drain and a cross-core barrier are also not the same semantics.

### 3.5 What guessing each lowering removes, and what still has to be checked

| Conversion | Guessing/mechanical work that is reduced | Decisions that are new or still have to be kept | Checks that must be left |
| --- | --- | --- | --- |
| Natural language → frozen contract | I/O, precision, domain, and acceptance are no longer guessed only from "RMSNorm" | A person/task owner makes the semantic and tolerance decisions | Contract completeness, an independent golden, the baseline, permission, and version. |
| Contract → Typed Sketch | Parallelism, tile, buffer, tail, and sync are turned from prose into fields | The Agent/person makes the schedule promise. It is not automatic derivation | schema, resources, ownership, dependence, tail, target capability. |
| Sketch → Triton style | Less writing of physical buffers, addresses, queues, and synchronization | Choose the real API, mask/dtype. The compiler carries more of the physical schedule | The product, the tile not being silently changed, the actual precision/instruction path, dynamic shape. |
| Sketch → Ascend style | Less writing of DataCopyPad, TQue/TBuf, byte addresses, and ABI | host tiling, UB, CopyIn/Compute/CopyOut, and queue dependence | A trace of each stage, 32B/layout, host/device consistency, compile, and the final numbers. |
| Target source → binary | Mechanical work such as register allocation and the final instruction choice is done by the compiler | The compiler may still change precision, the pipeline, or resource use | binary/source/target fingerprint, disassembly or execution-path evidence, real-device numbers and performance. |

## 4. Failure modes → representation / compiler / harness design

| Failure mode | The fact the representation layer should have | The earliest defense of the compiler / verifier | The last judgment of the harness / oracle, and the repair owner |
| --- | --- | --- | --- |
| API hallucination, parameter/type errors | A small core vocabulary, a typed API, dtype/space, the current-version schema | A signature/overload/unit check at construction time, giving a legal near alternative | Classify as compile/API, return to the Coder. It cannot be recorded as a numeric failure. |
| target/compiler/skill mismatch | device, version, capability, knowledge fingerprint | A capability gate. An unknown target is undecidable | Retrieval hard-filters. Old evidence expires. Routed by/knowledge owner. |
| Implicit layout/stride/alignment | tensor layout, stride, address space, alignment unit | Producer/consumer and address-constraint checks | Non-trivial layout/address-protection cases. Return to the Designer or lowering. |
| A tail out of bounds, or a reduction polluted | shape domain, mask, fill value, row-tail ownership | Boundary-predicate and fill-semantics checks | `H=1,3,7,128,129,1025`, a fresh shape, guard bytes. Return to the Designer. |
| Buffer over the limit, alias/lifetime errors | space/shape/dtype/lifetime/alias/ownership | Peak-resource and live-range analysis. Unknown capacity is undecidable | The static gate comes before the device. The real target rechecks. Return to the Designer/compiler. |
| A missing wait, a wrong barrier scope | copy/compute/store stages, event, scope, dependence | producer→wait→consumer and a unified control-flow check | Multiple launches, stress/shape tests. Hang and errors are booked separately. Return to the Coder/Designer. |
| Wrong parallelism or a cross-core reduction | parallel/reduction axis, per-core ownership | Race, ownership, and reduction-dependence checks | Multi-shape differentials. A structural problem returns to the Designer, not only an API repair. |
| fp16 accumulated by mistake, or the backend silently lowering precision | acc dtype, conversion points, allowed math paths | Type lowering and a check of the actual instructions | A long reduction, a large magnitude, near zero, a strict probe. Return to the Coder/compiler. |
| Correct but slow | tile, parallel, buffer, pipeline, and algorithm variants are visible | A resource/bottleneck report. The cost model only ranks | Time against a suitable baseline. Report performance inside the correct pool. Failing the performance gate must not be published. |
| A constant / no-op / writing only part of the output | Output ownership and allowed semantics | A suspicious-structure check is only auxiliary | Non-degenerate inputs, poisoned outputs, multiple launches, input-change/no-op probes. Refuse. |
| A framework/library silent fallback | declared backend, fallback policy, path label | Record lowering/link/load and the symbol source | generated/fallback/unknown are booked separately. If forbidden, refuse. If allowed, it does not count as a generated-kernel score. |
| Special-casing a public shape, or forging performance | The contract shape domain and allowed specialization | A static guard audit is only auxiliary | hidden/fresh shapes and distributions, an abnormal-speedup audit, a recheck after timing, independent scoring material. |
| Only pass/fail, and the repair flails | artifact ID, field path, source map | A stable error code, the stage, minimal evidence, a suggested owner. unknown is allowed | Change one class of problem at a time. Keep the original log. Route by API/structure/verification/infra. |
| Old samples or "experience" contaminate | source, target/version, applicable symptom, evidence, and the expiry condition | Version/capability filtering | Promote only after a measurement + a removal test + human review. A conflict does not overwrite old evidence. Create a new scoped record. |
| An infra failure treated as a model failure | Candidate status and execution status are separated | A tool error and an error of the program being checked are separated | `infra_failed/timeout/inconclusive` are listed separately, with an independent budget. pass/fail is not forged. |
| Unbounded retries and cost out of control | An artifact that can be modified locally. Cheap checks come first | Escalate static → compile → numeric → performance | Limit rounds/tokens/tools/device time. Record the first correct, the confirmation, and the total acceptance cost. Abstention is allowed. |

## 5. Which Triton→Metal experience can move to Ascend/NPU

**What can move is verification discipline and design questions, not a one-to-one correspondence of hardware nouns, and not performance numbers.**

| Dimension | Ascend/NPU side | Metal side (material in this repository) | What can move and what cannot |
| --- | --- | --- | --- |
| Storage hierarchy | GM, L1, UB, L0; `LocalTensor`, explicit DataCopy/TQue/TBuf; 950 also has Regbase | `device`, `threadgroup`, thread-private/register; unified memory and cache | Both can check capacity/lifetime/reuse. **UB is not a simple renaming of threadgroup memory.** Queue ownership, access granularity, and residency differ. |
| Compute units | Scalar/Vector/Cube; 950 Regbase SIMD and SIMT are extra paths | SIMD lanes, `simdgroup`, `simdgroup_matrix` | Cube and simdgroup_matrix are only a conceptual analogy of "a matrix unit." Tile shape, operand layout, the accumulator, and the instruction path must be relearned. AICPU also cannot be mapped directly onto the Metal host. |
| Parallelism and reduction | block/core, Vector lane, 950 SIMT warp; there can be a multi-core structure | threadgroup, 32-wide simdgroup; simd reduction + TG exchange | Ownership, the reduction tree, and load-balance problems can move. Core count, occupancy, scheduling, and the optimal mapping cannot. |
| Synchronization | Instruction queues, TQue, event/SyncAll; semantics differ across pipe/core | `threadgroup_barrier`, `simdgroup_barrier`, memory flags; no grid-wide barrier | Producer/consumer dependence checks can move. SyncAll cannot be translated into one TG barrier, and Metal cannot be assumed to have an equivalent global barrier. |
| Asynchronous copy/pipeline | MTE and CopyIn/Compute/CopyOut, double buffer | load/store in the source, TG staging/barrier, and compiler/hardware scheduling | The optimization problem of "overlapping movement and compute" can move. The concrete async API, events, and pipeline depth must be reverified. |
| host tiling | host tiling/TilingKey, core count and work per core. host/device layout must agree | The candidate states each stage's grid/TG/workspace explicitly in `/* taic-launch */` or the execution geometry. An input-dependent Host Program can also compute the tiling | The same host/device contract and shape specialization can move. core→TG and TilingKey→launch are not semantically equivalent replacements. |
| Address/alignment/tail | 32B, DataCopyPad, stride/layout, mask/count/pad | Pointer address space, vector-type alignment, 16B vector load, bank padding, an explicit mask | Both need an explicit layout, a boundary, and address safety. Alignment values, padding rules, and masked-load capability cannot be moved directly. |
| dtype/numeric | Types supported by Cube/Vector, an FP32 intermediate, rsqrt, and so on | fast-math, fp32 accum, subnormal behavior, precise/fast math paths | "A precision promise must land on the actual path" can move. Tolerance, approximate instructions, and legal transforms must be recalibrated per target. |
| Performance and baseline | UB/L1 bandwidth, Cube/Vector throughput, vendor/aclnn/eager, and so on | threadgroup/register residency, measured bandwidth, vendor GEMM, MLX/MPS | roofline, bottleneck classification, and denominator awareness can move. Peaks, the roofline, library algorithms, speedups, and the optimal tile cannot. |
| Verification and trust | compile, numeric, path, real device, cross-machine differences | compile→ABI→safety→numeric→timing, confirmation bound to source/target | Layered oracles, a fresh shape, a fallback audit, a version fingerprint, and confirmation remeasurement can move. Concrete probes and pass thresholds still need a local proof. |

Metal semantic material in this repository is in [`msl_reference.md`](../../backends/metal/skills/msl_reference.md), [`apple_gpu_optimization.md`](../../backends/metal/skills/apple_gpu_optimization.md), and [`device.md`](../../targets/apple-m4-max/device.md). The numbers there are bound to Apple M4 Max. They cannot be treated as constants of every Metal device or of an NPU. The current evaluation/confirmation design is in [`评测.md`](../架构/评测.md) and [`搜索.md`](../架构/搜索.md). This document does not modify those harness rules.

**[Inference] The recommended cross-backend structure is "a shared semantic core + a target-specific schedule/capability + a separate oracle," rather than forcing one performance-agnostic `fast/fastest` vocabulary to be automatically equivalent on every backend.**

## 6. Routing, the knowledge lifecycle, and human responsibility

### 6.1 DSL routing should follow evidence, not popularity

1. **Hard filtering first**: delete infeasible combinations by operator/track/chip/compiler/runtime/skill version. Missing capability information is unknown. It is not let through automatically.
2. **Compare the complete delivery**: a track's score should include lowering, build/bind, numbers, the target path, and performance, not "it generated more presentable text."
3. **Correct the problems and the budget**: when different tracks have done different problems, do not compare raw means directly. Record difficulty, the model, rounds/tokens/device budget, and the baseline.
4. **Versioned observation**: bind `(track, skill_version, target, contract)`. Infra, cheating suspicion, and self-contradictory records are kept but not used for a capability estimate.
5. **Explore or abstain when uncertain**: exploration uses an independent budget and records the posterior/uncertainty. When there is no feasible track or the evidence is insufficient, it must not be disguised as a definite route.
6. **Still verify track by track at the end**: routing only selects a candidate generation path. It is not a proof of correctness or performance.

CANNBot-CAKE is a paper instance of this mechanism. It is not a complete ablation that has already proved "how much routing and the CAKE Book each contribute." AKG's backend hard filter plus shape retrieval is another mechanism, but the contribution of each of its components has also not been isolated independently.

### 6.2 Six classes of knowledge are stored, retrieved, and expired separately

| Knowledge | Necessary fields | Admission and expiry | How it is retrieved |
| --- | --- | --- | --- |
| API facts | signature, types, overloads, examples, compiler/DSL version | Minimal compile/parse evidence of the current toolchain. A version change expires it | Hard-filter by target/version first, then take a small number by the current error/API. |
| Hard hardware constraints | capacity, alignment, supported dtype/instructions, target profile | A static negative case + a target recheck. Reverify when the chip/resource model changes | Used before generation as a machine-checkable constraint, not as a prose reminder. |
| Category structure samples | complete semantics, schedule, tests, shape domain, source | Compilable/verifiable, human review. Down-weight/retire when the operator structure or the domain differs too much | Category and backend first, then by shape/dataflow. Avoid leaking a whole manual and the answers. |
| Measured optimization experience | bottleneck, applicable conditions, before/after diff, baseline, noise, shape, cost, code/environment fingerprint | Correct and the measured benefit exceeds the noise. Preferably a removal/rewind test. Retire when there is no effect or there is a regression | Retrieve by bottleneck and target, not only by operator name. An old skill version is down-weighted. |
| Failure counterexamples | minimal input, the expected refusal reason, stage, owner, verifier version | Can be reproduced stably, and a legal control is not falsely rejected. After a repair it becomes a regression corpus | Provided when the current diagnosis is similar. It is test/diagnosis evidence. It does not automatically become a "trusted optimization tip." |
| Vendor cases / conference reports | original source, page number, target, mechanism claim, performance claim, reproduction status, transfer hypothesis | The original report and an independent reproduction are booked separately. It must not be promoted to general experience without human review and target evidence | Retrieve cases by mechanism/target. Performance numbers carry only the original scope. An example is the OpenAI entry in §2.5. |

### 6.3 People have not disappeared. Responsibility has moved

| Role | What they are still responsible for | The part that can be automated | The judgment that cannot be handed over |
| --- | --- | --- | --- |
| DSL/compiler engineer | types, semantics, primitives, lowering, target capability, diagnosis | proposals, patches, corpus classification, and local repairs | Merging a new primitive/rule, false rejections/missed detections, and rollback. |
| Algorithm/performance expert | mathematical variants, a reasonable baseline, the minimum performance control | controlled search of tile/buffer/pipeline/parallelism and so on | Whether the algorithm applies, whether the baseline is realistic, and whether the performance is worth the cost. |
| Verification owner | golden, shape/dtype/input domain, tolerance, hidden/fresh, path and undecidable policy | differentials, minimization, mutation, and repeated checks | Scoring material, gate strength, the unknown policy. The candidate must not change the judge itself. |
| Sample/skill maintainer | source, version, applicable domain, retirement, and knowledge promotion | retrieval, dedup, failure clustering, proposals | Treating a model's self-report or a single success as trusted experience. |
| harness/publication/cost owner | permission, budget, site, confirmation, publication, and rollback | deterministic gates, the ledger, remeasurement, and packaging | Expanding authority, expanding the domain, publication, the total human cost, and residual risk. |

**Correct first, then reach an acceptable performance, and finally compare the generation, device, human, maintenance, and migration total cost of each qualified kernel.** "Saving people" comes from reusing the contract, the compiler, the samples, and the verification facility across operators. It does not mean nobody is responsible.

## 7. Local engineering checks and reading evidence

### 7.1 Snapshots, path marks, and the check convention

The following checkouts were all clean working trees at the start of this round. A commit is used to say which snapshot a code fact belongs to. **It does not mean it is the same version the paper experiment used.**

| Project | commit | Project | commit |
| --- | --- | --- | --- |
| `cann/cannbot` | `2b60dd86aa90` | `cann/cannbot-skills` | `67e021abad3e` |
| `cann/cannbot-dsl` | `755cd63b9e6f` | `mindspore-ai/akg` | `5aa15f3fe4d8` |
| `weich97/NPUKernelBench` | `6b842167995b` | `wzzll123/MultiKernelBench` | `460a972c9be7` |
| `flashinfer-ai/flashinfer` | `b92f1129554c` |  |  |

Path marks: `CAKE2=` `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot/plugins-community/collaborative-agent-kernel-evolution/`; `AKG=` `/Users/kuafu/CLionProjects/dsl_for_llm/akg/akg_agents/python/akg_agents/`; `CBDSL=` `/Users/kuafu/CLionProjects/dsl_for_llm/cannbot-dsl/`; `NPUKB=` `/Users/kuafu/CLionProjects/dsl_for_llm/NPUKernelBench/`; `MKB=` `/Users/kuafu/CLionProjects/dsl_for_llm/MultiKernelBench/`; `FI=` `/Users/kuafu/CLionProjects/dsl_for_llm/flashinfer/`. The EasyAsc plugin is at `cannbot-skills/plugins-community/ops-easyasc-dsl/`.

### 7.2 Engineering facts that can be checked, and the paper–code gap

| Project | Facts that can be checked this round [Code] | Meaning for the design question, and the unverified boundary |
| --- | --- | --- |
| **CAKE2** | The main Agent writes a stage flow from op_desc/reference/functional to lowering/evaluation, but it is mainly Agent+SKILL guidance, not a unified deterministic converter (`agents/cake.md:75-156`). EasyAsc codegen has `smoke/codegen_status.json/raw AscendC/post/bridge` states and a failure exit (`skills/dsl-easyasc-codegen/scripts/run_codegen.py:121-148,208-236`). Evaluation writes `PASS/FAIL/ERROR` and `all_passed` per case (`skills/ascendc-evaluation/scripts/evaluate.py:448-450,559-656`). | In the target tree and the corresponding skills, the item-response four-track router, the `skill_version` capability ledger, or the CAKE Book promotion implementation described by the paper **were not located**. They can only be marked **[Unknown]**. It cannot be claimed in reverse that the paper does not have these mechanisms. The routes that can be identified clearly are AscendDSL and easyasc. The other anonymous tracks in the paper cannot be mapped reliably. a2/a5 are target branches. They should not be counted as two more DSLs. |
| **CAKE2's gate/safety boundary** | A device-detection failure returns 3. a2 that is not 910B returns 2. a5 only warns on a non-a5 host and lets the simulation path through (`skills/dsl-easyasc-codegen/scripts/check_device.sh:84-123`). The stop hook approves when the output directory is unset, parsing fails, or total=0 (`hooks/check_eval_done.sh:18-19,42-44`). The main Agent declares `permissionMode: bypassPermissions` (`agents/cake.md:6`). Evaluation `exec`s generated code directly (`skills/ascendc-evaluation/scripts/evaluate.py:287-301`). The Evo document expects `compilation_success/precision_passed/speedup` (`agents/cake-evo.md:371-372`), while evaluation writes `passed_cases/geometric_mean_speedup` (`skills/ascendc-evaluation/scripts/evaluate.py:647-652`). | "Having a stage figure" is not the same as every gate failing closed, and it is not the same as having a sandbox. The paper's abstain text cannot be fitted onto the current code's unified behavior. The current code/docs also show asking the user when the environment is unclear, or only generating code. The inconsistent field contract above and the hook letting things through are evidence that must be handled before connecting a trusted harness. They are not holes already exploited this round. |
| **CANNBot-DSL** | The README says the backend is released with the whl (`README.md:87`). The native build imports an external `cannbotdsl.aot` and calls `build` (`net/native_package/build.py:384,401-406`). RMSNorm explicitly has `VL/UB_SIZE`, tile/core computation, `MemLoc.UB`, Channel depth, and an FP32 buffer (`samples/rms_norm/rms_norm.py:55-64,80-123`). The tail path/mask and `vmem_bar` are also visible (`:306,521-646`). Tests have 8193/22529 non-divisible shapes, an FP32 golden, and a `1e-3` tolerance, and they distinguish the compile matrix and the NPU marker (`test/rms_norm/test_rms_norm.py:136-142,209-218,240-289`). | This is counter-evidence that "an existing DSL can already write many necessary controls explicitly." It cannot be assumed in advance that another IR must be invented. At the same time, the publicly reviewable boundary is in the Python API/samples, not in the compiler implementation inside the wheel. The project docs say a per-pass MLIR/AscendC dump is possible (`docs/zh/guide/programming-model/compiler-options.md:36-57`), and say Channel paired synchronization can be inserted automatically, but VF overlap, GM workspace, and so on still have to be written by hand (`docs/zh/guide/programming-model/synchronization.md:3-10,43-50,169-206`). These are all project-document claims. This round did not generate a dump and did not run the tests. |
| **EasyAsc plugin** | `init.sh` was not executed. Assets such as `easyasc/`, the complete `doc/`, and `agent/example/` were not expanded. `agent/scripts/init.sh:21-22,49,64` shows they come from an archive. `agent/references/code-paths.md:52-98,140-175,338-360` is a **document index** of Python AST→Instruction→simulation/AscendC, not an implementation read this round. | The fine-grained semantics of Python→IR→simulator/AscendC are still marked **[Unknown]**. The project docs say simulator correctness does not guarantee agreement with the real device, and record an L0C row-offset counterexample (`agent/references/facts-simulator-opexec.md:35`). They also require facade process isolation (`README_CN.md:47-50`). These support the design direction "the target should not be an implicit global state, and simulation cannot replace the real device," but they are not source-level verification. |
| **AKG** | After the Designer calls the LLM it only strips the fence and returns a string, used directly for the Coder prompt (`op/agents/kernel_designer.py:243-257,364-408`). The configuration explicitly says "designer no longer uses a parser" (`op/config/parser_config.yaml:20-22`). No hint Enum/Literal check was seen. The default/ConnectAll route contains deterministic END/failure rules. Conductor's classification calls an LLM. Only ConnectAll provides the option of returning to the Designer (`op/langgraph_op/routers.py:34-120,280-360`). | **The current Unified Sketch should accurately be called a textual intermediate state agreed in the docs, not an independent typed IR.** This does not deny the value of separating strategy and implementation, but it means the schema and the tail/resource/sync checks of the Typed Sketch in this document are new design suggestions. They cannot be passed off as capabilities AKG already has. It was also not confirmed that the current commit is the same version as the paper experiment. |
| **AKG Verifier / SkillEvolution** | The current Torch comparison fails only when "the number of elements over the limit > floor(valid element count × τ)." fp16/bf16/int8/other τ=`.004/.03/.01/.02` (`op/verifier/adapters/framework/torch.py:287-385`). Dynamic cases come from the task input function. Performance is measured after correctness. A slow/profile failure itself does not change `verifier_result` (`op/langgraph_op/nodes.py:556-591`). SkillEvolution has a log→diff/LLM→SKILL.md flow. A non-empty body is enough to write the file (`op/agents/skill_evolution_agent.py:176-211`). The fixed-version write is in `op/tools/skill_evolution/common.py:253-293,449,499`. | The current code's τ differs from the fp32 `.001` stated by the paper, which again shows that paper numbers cannot be fitted onto an arbitrary checkout. SkillEvolution's write path is not the same as a mandatory human review / versioned admission. A/B is an independent example. It is not a hard gate of the write chain that was inspected. A dynamic-shape sample existing is also not the same as having an independent tail analysis or a hidden/confirmation protocol. |
| **NPUKernelBench** | The entry goes generation→compile→numeric→performance. Timing happens only after the numbers pass (`run_multi_test.py:95-166`). The default `kernel_only_mode=True` takes the host from `question`. Only full generates host+device (`framework/task_object.py:326-336`). The default static case is 0. Repeated correctness trials reuse already generated inputs (`run_multi_test.py:271-281`, `framework/batch_precision_eval.py:91-110`). The default abs/rel is `1e-3`. It fails only when both are over the limit (`base_config.yaml:37-39`, `framework/utils.py:107-137`). Performance is a sequential measurement of Model/ModelNew on the same device, 1 warmup + 100 loops, then the average (`framework/batch_performance_eval.py:20-38,95-116`). | `answer/<sample>` is co-located with question/validation. The path is directly visible (`framework/task_object.py:376-384`). The default prompt does not read answer, but if an external Agent has repository read permission there is no hidden boundary. The current code can form numeric/timing records of public cases. It cannot by itself prove a fresh/hidden shape, a target launch, or a confirmed speedup bound to the same binary. |
| **MultiKernelBench** | A backend-registration abstraction exists (`backends/backend_registry.py:1-35`). direct-launch uses bisheng/CMake/pybind and loads ModelNew (`backends/ascendc_direct_launch_backend.py:323-330,449-483`). General correctness is a public input, a recursive comparison, and `allclose(atol=rtol=1e-4)` (`utils/correctness.py:27-78`). Performance takes only `input_groups[0]`, 3 warmup + 100 event/sync (`utils/performance.py:10-43`). anti-hack is an AST extra field. It does not veto correctness/performance in the main flow (`utils/evaluation_utils.py:65-87`). A segfault/unknown fault/timeout writes `compiled=True` (`evaluation.py:46-64`). | The current default tolerance differs from the `1e-2` stated by the paper. The main evaluation also does not form a speedup/confirmation remeasurement. The direct-launch source chain is stronger than a pure Python `exec`, but it still lacks module provenance and a device launch trace. The fault path of `compiled=True` shows that report fields themselves also need an audit. A boolean alone is not enough. |
| **FlashInfer / GPU CAKE products** | `csrc/cake_blackwell_softmax_rowwise.cu:16-21` records "Generated by Cake," the source commit, and the payload hash. `csrc/gdn/cake/manifest.json:1-31` declares source-only, no binary artifact, the applicable architecture/scope, and fail-closed for an unlisted route. `csrc/gdn/cake/README.md:1-16` explains the generated kernel and the human-maintained integration layout. | What is proved is "generated CUDA, a manifest, and a real library integration path exist." It is not that the Cake IR/compiler/verifier is fully open source, and it is not a compile/numeric/SASS/performance reproduction of this round. The current snapshot contains a large number of later products. They cannot all be traced back as evidence of the paper's four PRs. |

**Four corrections after the actual check**: ① AKG's text Sketch cannot be cited as a ready-made typed IR. ② The CAKE2 plugin cannot be cited as an already-checked implementation of the paper's complete router/ledger/CAKE Book. ③ CANNBot-DSL's samples show that an existing DSL can already carry many explicit controls, but the wheel backend and the project docs still need independent verification. ④ The current default protocols of the two benchmarks differ from the paper's convention. Any reproduction experiment must first freeze the commit, the configuration, the shape, the tolerance, the baseline, and the budget.

### 7.3 Recommended reading order

1. **Shared terms and boundaries**: [`LLM与NPU-DSL：为什么被选中、如何为LLM设计.md`](LLM与NPU-DSL：为什么被选中、如何为LLM设计.md) §1–6. It is secondary teaching material. It does not replace the original.
2. **AscendCraft original §3–5**: first look at "hide mechanical detail but keep the NPU schedule" and the four LLM lowering passes. Then look at the 52-kernel exclusions and the eager denominator.
3. **AKG original §3, Figure 2, Table 1–3 + local `akg_agents`**: compare the strategy/implementation split with the strength of the actual intermediate state. Check the tolerance, pass@4, and backend differences.
4. **CANNBot-CAKE original §2–7 + CAKE2/skills**: follow the complete artifact chain to look at routing, verification, knowledge, and human review. Separate the paper's mechanisms from the code's current state.
5. **GPU CAKE original §2–6, Appendix B–C + FlashInfer products**: look at the typed schedule, static gates, deterministic lowering, and dispatch. Do not treat generated CUDA as compiler source.
6. **CANNBot-DSL and EasyAsc**: use concrete samples to check tile/buffer/tail/target/simulator, rather than only reading "AI-friendly" publicity.
7. **AscendKernelGen + NPUKernelBench, MultiKernelBench + the implementation**: check the compile/numeric/performance criteria, the baseline, the task access boundary, and anti-hack.
8. **Further reading of acceptance counterexamples**: Correctness Illusion, KernelBench-Verified, Correct-but-Slow, AscendOptimizer, Compiler-Grounded Hierarchical Diagnosis. Used for tail, baseline, experience rewind, and diagnosis. Do not mix their numbers with the four core papers.
9. **KDA and the token-max comparison**: first read §2.3–2.4 of this document, then `kda-260927-kda/README.md`, `hacking_example/README.md`, and page 6 of the interview. Separate the fact of multi-DSL delivery, the final-kernel speedup, and the independent contribution of the representation layer.
10. **OpenAI Jalapeño / Hot Chips 2026**: read pages 27–31 of the [original slides](2026_hotchips_openai_jalapeno.pdf) ([Chinese page-by-page translation](2026_hotchips_openai_jalapeno.zh-CN.md)), then §2.5 of this document. Connect human-simple abstraction, AI-generated mapping, the functional baseline, simulator/real-device feedback, and the Wiki evidence books.

### 7.4 Evidence list of the core papers

| Work | What may be cited [Paper] | Restrictions that must be kept together |
| --- | --- | --- |
| AscendCraft | Ascend 910B2/CANN 8.1/PyTorch 2.6; 52 kernels Comp@1 98.1%, Pass@1 90.4%; Fast0.2/0.8/1.0=82.7/57.7/46.2% | Excludes MatMul/Conv. The performance denominator is eager. Multi-pass correction is not a first write with no feedback. The table totals correspond respectively to 51/52, 47/52, 43/52, 30/52, 24/52, so the Fast table looks more like a denominator of all 52 problems, while the body writes "correct kernels." A citation must keep this convention contradiction. There is no component ablation. Control of category/shape sample leakage is unclear. |
| AKG | DeepSeek V3.1, KernelBench L1 pass@4; Triton-CUDA/Ascend=100/75%; Ascend Convolution 41.2%; Triton-Ascend GM 1.46× eager | pass@4 is not one generation. Correctness allows a fraction of elements over the threshold. The performance search is P=4, R=3, K=2. The convolution "not evaluated/0" convention conflicts. Table 3 conflicts with the conclusion's profiling-pending statement. There is no independent ablation of Sketch/retrieval/islands. |
| CANNBot-CAKE | 53 CANN-Bench v1.1 operators, Ascend 950PR; standard 1060/1060, hidden 4167/4240; mean score 78.63; average 1.334× | Score weights compile .2 + correctness .3 + performance .5. The leaderboard takes the best per operator across 1.1.0–1.1.2. Routing and the CAKE Book have no independent causal ablation. 48→40 vector kernels caused 12 cases to fail in the first round. The final repaired result cannot be written back. |
| GPU CAKE | B200 Flash-KMeans clean start, Cake IR 3/3 vs CUDA/PTX 0/3 reach the preset plateau; at 80M tokens the median best is 1.144 vs 0.928 | Each group has only 3 runs and the min/max intervals overlap. The baseline is tuned FlashML Triton. The great majority of the evidence is B200. Non-NVIDIA was not measured. Static analysis/the cost model is incomplete. Compiler evolution still has a human-review merge gate. |

## 8. Offline fixtures and questions waiting to be verified

### 8.1 Fixtures that can be designed first, and falsified without a device

| fixture | Expected result | What it can falsify, and what it cannot prove |
| --- | --- | --- |
| An unknown op/hint/target/compiler/skill version | Refuse or inconclusive. Never an automatic pass | Can check whether a free string and an implicit default leak through. Cannot prove a real target is correct. |
| `h_tile` disagrees with the buffer shape; three tiles exceed capacity; the capacity field is missing | The first two are refused statically. Missing capacity is undecidable | Can check the resource schema/accounting. Cannot prove the static model covers real hardware. |
| alias, reusing the y buffer before the store finishes, a missing load wait, a wrong scope | Located to a concrete resource/event/stage | Can test dependence rules and diagnosis. Cannot prove every dynamic race is excluded. |
| `H=1,3,7,128,129,256,1025` + a divisible control; the tail fills 1, a missing mask, a missing row tail | A divisible legal control is not falsely killed. A non-divisible negative case must fail | Can check tail/ownership/fill semantics and oracle recall. Cannot replace real-device memory safety. |
| `M=0`, core count greater than M, the last core has no work | The empty domain does not launch. Every row is covered exactly and without overlap | Can check the host division formula. Cannot prove a concrete CANN/Metal launch ABI. |
| an fp16 accumulator, a wrong conversion point, a record of the backend lowering precision | The contract/type gate refuses. When the actual path cannot be judged, mark unknown | Can check whether a precision promise is traceable. The real numeric error still needs a device/reference. |
| correct but slow, a constant, a no-op, fallback, writing only part of the output | Numeric/path/performance are booked separately. A single `correct=True` does not publish | Can penetrate the acceptance state machine. Identifying a real library path still needs runtime evidence. |
| giving only `FAILED` vs a fielded diagnosis | The latter can locate the field, the minimal example, and the repair owner. When there is no evidence, unknown is allowed | Can test diagnosis routing and whether it induces random edits. Cannot preset that the diagnosis is certainly the root cause. |
| Old knowledge hits a new target; after the optimization is removed there is no regression | Old knowledge does not enter the trusted context. Experience with no effect is not promoted | Can check version filtering and experience admission. Whether experience speeds things up still needs a matched measurement. |

The minimal teaching form of a diagnosis:

```json
{
  "status": "rejected",
  "code": "TAIL_LOAD_FILL_INVALID",
  "stage": "typed_sketch",
  "path": "boundary.h_tail.load",
  "observed": "mask_and_fill_one",
  "expected": "square-reduce 的无效 lane 必须贡献 0",
  "minimal_case": {"M": 1, "H": 3, "h_tile": 128},
  "repair_owner": "designer",
  "evidence_state": "confirmed_by_fixture"
}
```

If there is only a numeric mismatch and the root cause is unclear, return `UNKNOWN_NUMERIC_MISMATCH`, rather than inventing a root cause that looks precise.

### 8.2 Questions that can be answered only with a real device / a real toolchain

- Whether the Ascend/Metal compiler accepts the lowering, and what the actual UB/L1/threadgroup/register, instructions, precision, and fallback path are.
- The range on which the simulator and the real device agree in tail, alignment, races, numbers, and timing. A simulator pass cannot be upgraded to a real-device pass.
- The real performance of schedules such as `h_tile=128`, two-pass, double buffer, and row residency, and the within-noise difference relative to a vendor library / eager / an existing Triton path.
- After a cross-chip/CANN/compiler/Metal version change, which old kernels, old measurements, and old experience still hold.
- Whether DSL routing beats a fixed track under the same task, the same model, and the same budget. Whether the CAKE Book / experience retrieval has an independent causal contribution.
- Whether the LLM, device, human review, maintenance, and migration total cost of each accepted kernel is lower than a human or another route.

None of these experiments was executed this round. If they are needed later, the device, the model, and the budget must be explicitly authorized separately, and the contract, the baseline, and the confirmation protocol must be frozen first.

### 8.3 Questions that can only be marked unknown for now

- Under the same model, the same retrieval, the same tools, and an equal token/round/device budget, whether an Agent IR is better than "an existing DSL + selected context + better diagnosis."
- Whether a conclusion on RMSNorm/elementwise can move to MatMul/Conv, Cube/MMA, a complicated swizzle, and a multi-level pipeline.
- Whether one Unified Sketch can keep high performance on both Ascend and Metal, without degenerating into each rewriting the schedule.
- Whether the official AscendCraft implementation is currently public. When there is no official project locally, a third-party project of the same name cannot be used as a substitute.
- The independent contribution of each paper's components: AscendCraft's DSL/samples/multi-pass lowering, AKG's Sketch/retrieval/islands, CANNBot's router/CAKE Book, GPU CAKE's IR/diagnosis/compiler evolution.
- The real pass rate and real-device coverage of local samples, tests, and skills. This round's read-only existence check cannot answer that.

## 9. Conclusion and the threshold for the next step

**Inventing a new DSL directly is not recommended now.** A more reasonable minimal research prototype is:

1. Freeze the operator contract and the target/capability;
2. Use a minimal Typed Sketch to materialize the parallelism, tile, buffer, tail, precision, and synchronization promises;
3. Lower only to one existing backend, and keep the step-by-step artifacts and the trace;
4. Use the offline mutation corpus above to measure first the static gate's missed detections, false rejections of legal solutions, and diagnosis routing;
5. Add an IR field or a new primitive only when there is evidence of a recurring failure that "an existing DSL + docs + compile/verification feedback" cannot express;
6. After a real device is authorized, do a three-group pairing of the same model, the same problem, and the same budget: the target DSL directly, the existing DSL plus selected context, and a Typed Sketch plus the same backend. Report compile, correct, the real path, confirmed performance, and the total cost separately.

A reasonable result may also be: **the existing route plus a contract, target knowledge, and structured diagnosis is already enough. A new user language is not needed.** That is not a research failure. It avoids maintaining one more compiler layer that has not been proved to have a net benefit.
