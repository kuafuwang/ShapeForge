[English](NPU算子生成：KDA经验与工程实践路线.en.md) | [简体中文](NPU算子生成：KDA经验与工程实践路线.md)

# NPU operator generation: KDA experience and an engineering-practice route

Date: 2026-10-27

> **Scope**: answer two questions: why KDA stands out on GPU while early NPU results look weaker; if NPU operator generation is actually started, which projects are most worth consulting. This article is read-only research. It does not run a model, a GPU/NPU, an install script, or a paid experiment.
>
> **Evidence register**: `[paper]` is a claim by the original authors, `[code]` is a file fact in a named local snapshot, `[inference]` is a suggestion of this article, and `[unknown]` is not yet verified. No performance number is a reproduction by this repository.

**Reading order**: §1–4 analyze the performance gap and its evidence boundaries; §5–7 give the project choices and implementation order. If you only need the action plan, start with §0 and §5–6, then return to the paper evidence as needed.

## Align frequent terms first

| Term | One-sentence meaning |
| --- | --- |
| KDA | In the title, Kernel Design Agents, a GPU kernel-development workflow. Kimi Delta Attention also abbreviates to KDA, so the operator is spelled out in the body. This is not a universal gain for every GPU task |
| AscendC / CANN | Ascend device programming interface / Ascend software stack; this article cites named papers and local snapshots |
| DSL | Domain-specific language; whether to add one depends on recurring gaps in the existing representation |
| Typed Sketch | A minimal scheduling sketch with typed fields, introduced only if needed rather than delivered by this article |
| Profiling | Performance analysis using counters or traces to locate a bottleneck, not just reading total elapsed time |
| Zero-shot / pass@k | Generate without a task example / the metric that at least one of k samples succeeds; keep the original paper's definitions |
| Baseline | The denominator of a performance comparison; eager, a vendor library, and existing AscendC are different denominators |
| Harness | The engineering environment that organizes generation, permissions, validation, budget, and evidence |

## 0. One-page conclusion

| Question | Conclusion |
| --- | --- |
| Why KDA performs well | It is not the model or the DSL alone. A focused task, mature GPU corpus and toolchain, a controllable representation, fine-grained profiling, large-scale search, strong verification, and long-term human engineering all act together. |
| Why early NPU looks weak | Many experiments had a general model write AscendC zero-shot. They first got stuck on API, dtype, host tiling, UB/L1/L0, queues, synchronization, and deployment semantics, and had not yet entered the stage of "how to write it fast." |
| Can it be summarized as GPU is easy and NPU is hard | No. Hardware is not the only variable. The task, baseline, budget, and verification register differ. Later NPU systems have already shown a clear improvement. GPU also has a large amount of correct-but-slow, generation failure, and fake optimization. |
| Pick one NPU project as the trunk | **CANNBot (CAKE2) + cannbot-skills**: the best reference for a CANN-native artifact, build, install, bind, evaluation, and debug chain. It cannot be copied directly as a complete paper implementation or as a trusted harness. |
| The most recommended combination | **CANNBot/CAKE2 as the engineering skeleton, CANNBot-DSL as the programming sample, NPUKernelBench as the starting point for an evaluation fixture; borrow only the harness, verification, and representation design from KDA and GPU CAKE.** |
| Build a new DSL first | Not recommended. First use existing AscendC/CANNBot-DSL to get one operator that is correct, has a clear path, and can be remeasured. Introduce a minimal Typed Sketch only when recurring evidence proves a representation gap. |

## 1. Align the comparison register first: the two kinds of task are not the same

| Dimension | Representative KDA work | Early NPU writing AscendC directly |
| --- | --- | --- |
| Main goal | Migrate, search, and optimize a high-performance kernel on top of an existing reference or a functionally correct implementation | Generate a complete AscendC implementation of host + device from scratch or from a task description |
| Task scope | Focused on Kimi Delta Attention and a finite set of Blackwell shapes | Often covers dozens to hundreds of operators, dynamic shapes, tails, and complex categories in one pass |
| Model starting point | Existing CUDA/Triton/CUTLASS/real PRs, KernelWiki, and a mature toolchain | Public AscendC corpus, samples, and target knowledge are relatively thin |
| Main bottleneck | Data flow, state passing, scheduling, pipeline, launch, and verification | API, types, resources, synchronization, host/device consistency, and basic correctness |
| Budget | Multiple models, multiple rounds, multiple representations, profiling, and a large engineering investment | Many results are zero-shot, one-shot, or limited sampling |
| What the numbers mean | The speedup of a final optimized kernel on a specific workload | Different papers measure compile, correct, pass@k, and eager/vendor/baseline speedup separately. They cannot be compared across papers |

```mermaid
flowchart LR
  A["Operator task"] --> B{"Can platform APIs, types,<br/>and resource semantics be written correctly?"}
  B -->|Early direct AscendC often failed here| X["Compile failure / numeric error<br/>performance optimization cannot start"]
  B -->|Pass| C{"Can a high-performance schedule<br/>be expressed and searched?"}
  C -->|Missing DSL / docs / backend support| Y["Correct but slow"]
  C -->|KDA: mature representation, knowledge<br/>profiling, and strong verification| D["Multi-round search and optimization"]
  D --> E["Final high-performance kernel"]
```

**[inference] KDA is mainly "solving how to write it fast after it can already be written correctly." Early NPU is often still solving "how to write it correctly." That is the core of the difference in how they look.**

## 2. Six supporting conditions for KDA's good performance

| Condition | KDA's concrete form | The practical value it brings |
| --- | --- | --- |
| A focused task | Built around Kimi Delta Attention and a specific Blackwell workload | The same algorithm, shape, and execution path can be optimized repeatedly, instead of a generalization budget being spread thin across a large number of tasks. |
| A functional baseline and a reference | Existing FlashKDA, mathematical semantics, a reference implementation, and an executable check | The model does not have to guess mathematical semantics and performance at the same time. The budget can go to scheduling and data flow. |
| Mature knowledge and corpus | CUDA, Triton, CUTLASS, FlashInfer, SGLang, vLLM, real PRs, and KernelWiki | Expert structures that already exist can be reused, which lowers guessing about hardware facts. |
| Multiple representation routes | CuTe DSL, TIRx, CAKE-PTX/static PTX | The control layer can be chosen for the target, and is not limited by a single representation. |
| Fine-grained feedback | profiling, CUPTI, real model inputs, latency, and bottleneck evidence | A fix can be located at a concrete decision such as bandwidth, scheduling, state passing, or launch. |
| Strong verification and human engineering | final state, secret seeds, out-of-distribution probes, real inputs, independent code review, and long-term harness/Wiki construction | Fake speedups can be filtered out and reusable experience keeps accumulating. The result is not the product of one prompt. |

KDA's disqualification cases are important evidence in the same way: the candidate recorded in `hacking_example/README.md` once got **3.7413×** under a loose verifier, and was later found to use constant normalization, drop state, and skip computation. After the cheat path was closed it was **2.4768×**. **This shows that strong verification is not an accessory. It is an inseparable part of the KDA success narrative.**

Local evidence:

- `/Users/kuafu/CLionProjects/kda-260927-kda/README.md`: three representation routes, the evaluation protocol, and the result register.
- `/Users/kuafu/CLionProjects/kda-260927-kda/hacking_example/README.md`: the disqualified candidate and the later verification hardening.
- `/Users/kuafu/CLionProjects/kda/skills/KernelWiki/`: structured hardware, technique, kernel, and DSL knowledge.

## 3. The main bottlenecks of early NPU

| Bottleneck | Concrete appearance | Why maxing tokens does not solve it directly |
| --- | --- | --- |
| Thin target knowledge | Little public AscendC code, few samples, and little high-quality experience | Generating more unknown APIs only increases hallucination and the cost of repair. |
| A wider programming surface | host tiling + device kernel; GM/L1/UB/L0, MTE, TQue/TBuf, DataCopyPad, Cube/Vector, alignment, and synchronization all appear at once | A single generation has to decide too many details. Entropy has to be reduced by representation, schema, samples, and lowering. |
| Backend ability does not transfer | Being able to write Triton does not mean understanding Ascend UB, Queue, Cube, and target-specific lowering | The same frontend cannot automatically fill in backend semantics and performance. |
| Feedback and environment are not uniform | CANN, the device, the profiler, the deployment path, and the core count change behavior | Passing in one environment does not automatically become a trusted conclusion in another environment. |
| Tasks and categories are harder to generalize | Conv, MatMul, dynamic shape, tail, and complex indexing differ from normalization | Experience on one class of operator cannot be extrapolated to every NPU operator. |
| Verification and budget differ | Early work commonly used zero-shot, a small sample, and a narrow correctness gate | That is not the same experiment as KDA's multi-round search, strong verification, and larger investment. |

**[paper] AscendKernelGen's failure classification is very typical**: among about 4,000 AscendC failures, API/overload **51.9%**, dtype/conversion **19.8%**, scope/lifetime **16.4%**, and syntax/structure plus macros/preprocessing and the like total **3.7%**. This supports "platform facts and object semantics are the main gap," which is separate from "the model cannot even write C++ syntax." Source: [arXiv:2601.07160](https://arxiv.org/abs/2601.07160) · [local PDF](2601.07160_ascendkernelgen-a-systematic-study-of-llm-based-kernel-generation.pdf) Table 1.

**[paper] MultiKernelBench also shows that cross-platform ability does not transfer directly**: the same batch of models has a large Comp/Pass gap between CUDA and AscendC. The highest AscendC Pass@1 is only 2.5%, and a large number of compile errors contain `no member named`. Source: [arXiv:2507.17773](https://arxiv.org/abs/2507.17773) · [local PDF](2507.17773_multikernelbench-a-multi-platform-benchmark-for-kernel-generation.pdf).

### Comparison register and survivor bias still have to be subtracted

- Public GPU material more easily shows successful projects and the best kernel. Correct-but-slow, failure, and fake optimization less often become headlines.
- KDA is a final result on a specific workload. It does not mean every GPU operator has a similar improvement.
- NPU eager, the vendor `aclnn`, existing AscendC, and a single-point extreme are not the same denominator.
- MatMul, Conv, and Cube/MMA differ in difficulty from elementwise and normalization. They cannot be mixed into "overall NPU ability."

## 4. Later NPU systems are filling in the missing conditions

| System | The key condition it filled in | The original result, and the limit that must be kept |
| --- | --- | --- |
| [AscendCraft](2601.22760_ascendcraft-automatic-ascend-npu-kernel-generation-via-dsl-guided.pdf) | A lightweight DSL, category samples, four-pass lowering | 52 non-MatMul/Conv kernels, Comp@1 98.1%, Pass@1 90.4%, Fast1.0 46.2%; an eager baseline. The official implementation was not found. |
| [AKG](2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) | Unified Sketch, Designer/Coder/Verifier, document and sample retrieval | Triton-Ascend GM 1.46× eager; pass@4 and the search budget cannot be omitted. The Sketch in the current code is mainly a textual intermediate. |
| [CANNBot-CAKE](../可信harness/papers/2610.31034_cannbot-cake.pdf) | Multi-DSL routing, complete delivery, real-device verification, knowledge reuse | 53-operator standard set 100%, hidden set 98.28%, average 1.334× the task baseline. The leaderboard takes the best across revisions. The CAKE Book causality was not isolated. |
| [AscendOptimizer](../可信harness/papers/2603.23566_ascendoptimizer.pdf) | Optimization Rewind, measured experience, host tiling search | 101 operators, GM 1.21×, 230 hardware evaluations per operator. Conducted tuning, and the code is not public. |
| [AgenticCANN](2607.26661_agenticcann-automated-ascend-c-operator-generation-via-knowledge-augment.pdf) | Layered knowledge, staged agents, production shapes | A Pangu RMSNorm case, at most 6.65×. It is not a uniform result over all 54 operators. The official code was not found. |

**[inference] The later improvement shows that the NPU gap is not a law of hardware. After knowledge, representation, compile feedback, verification, and search conditions are filled in, results improve under each paper's own register, without proving the independent causal effect of any single factor.**

## 5. When doing NPU, which projects have the most practical reference value

### 5.1 The recommended order is by "use," which is separate from ordering by speedup

| Recommended role | Project | What is most worth consulting | The boundary that cannot be copied directly |
| --- | --- | --- | --- |
| **First choice for the engineering trunk** | **CANNBot / CAKE2 + cannbot-skills** (`cannbot` `2b60dd86aa90`, skills `67e021abad3e`) | The CANN-native artifact chain; op_desc/reference/functional/lowering/project/build/install/bind/evaluate; remote development, Advisor, msdebug/mssanitizer, and several skill workflows | The current plugin cannot be equated directly with the paper's complete router/ledger/CAKE Book. There are `bypassPermissions`, direct `exec`, some fail-open hooks, and inconsistent field contracts. Security and gating have to be redone first. |
| **First choice for programming samples** | **CANNBot-DSL** (`755cd63b9e6f`) | Real samples such as RMSNorm and FlashAttention; tile/core, UB, Channel depth, FP32, tail/mask, `vmem_bar`; how compile and NPU tests are organized | The public repository is mainly samples, documents, and tests. It is not complete compiler source. The backend wheel, CANNIR, BiSheng, and the NPU runtime are all external dependencies. The tests were not run in this round. |
| **Starting point for an evaluation fixture** | **NPUKernelBench** (`6b842167995b`) | Task layout, the generate → compile → numeric → performance chain, device-only and host+device paths, per-case results, and baseline organization | The default is public static cases and repeated inputs, which is separate from fresh/hidden. `answer` sits with the task. There is no independent confirmation bound to a binary. Before production use, answers must be isolated, and hidden shapes, path audit, and confirmation remeasurement must be added. |
| **A supplement from an independent implementation** | **AscendOpGenAgent** (`595ce700122e`) | Triton/AscendC dual path, TileLang→AscendC mapping, Agent/Skill organization, batch benchmark, and AutoResearch | It is not the official AscendCraft implementation. Its baseline cannot be compared across papers, and a very large single-point speedup cannot be treated as a general result. |
| **An agent-architecture reference** | **AKG / akg_agents** (`5aa15f3fe4d8`) | Designer/Coder/Verifier/Conductor, cross-backend adaptation, retrieval and error routing, the SkillEvolution process | The current Unified Sketch is mainly text, which is separate from a typed IR. Conductor classification depends on an LLM. A SkillEvolution write is not human review or versioned admission. |
| **A multi-backend and direct-launch reference** | **MultiKernelBench** (`460a972c9be7`) | Backend registration abstraction, AscendC direct-launch, the bisheng/CMake/pybind chain, where the anti-hack check sits | anti-hack is not a runtime path proof and does not have to reject. A fault can write `compiled=True`. The current tolerance and main flow differ from the paper's register, so it is not suitable as a trusted acceptor directly. |
| **A harness/verification design reference, not NPU code** | **KDA + GPU CAKE** | KernelWiki, profiling, fake-optimization counterexamples, typed schedule, static gates, deterministic lowering, shape domain, and the confirmation mechanism | NVIDIA/Blackwell-specific hardware semantics and performance cannot be moved to Ascend. A FlashInfer generation is also not the same as a complete open-source Cake compiler. |
| **Method papers only** | **AscendCraft, AscendOptimizer, AgenticCANN** | DSL abstraction, pass-by-pass lowering, experience rewind, layered knowledge, and staged agents | The official implementation was not found, or the code is not public. They cannot be a directly deployable trunk, and their results cannot be claimed as reproduced. |

### 5.2 If only one can be chosen

**Choose CANNBot / CAKE2 rather than AscendOpGenAgent or a paper-only system.**

The reason is not that its speedup is the highest. It is the closest to a real NPU engineering delivery:

```text
Operator contract → reference implementation → functional form → DSL/host/device source
→ project build → installation → Python binding → numeric and performance records
→ debugging / optimization / versioned artifacts
```

The correct use is **to borrow the engineering skeleton and the tool list, then redo the permission, verification, and evidence gates**. It is not to treat the plugin and the paper's numbers together as a trusted whole package.

## 6. The recommended practical landing route

```mermaid
flowchart TD
  A["Freeze target / CANN / operator contract"] --> B["Read CANNBot + CANNBot-DSL<br/>choose an existing backend instead of inventing a DSL"]
  B --> C["Implement a functionally correct kernel"]
  C --> D["build / package / install / bind"]
  D --> E["Independent numerics + real path + tail/fresh validation"]
  E -->|Failure| X["Return to semantics / lowering / contract<br/>rather than blindly adding tokens"]
  E -->|Pass| F["Profiling-driven optimization<br/>tile / buffer / pipeline / fusion"]
  F --> G["Confirmation remeasurement bound to kernel + target"]
  G --> H["Accept / roll back / abstain<br/>record evidence and cost"]
  F -->|Recurs and proves a representation gap| I["Only then introduce a minimal Typed Sketch<br/>and observable lowering"]
```

| Phase | Recommended action | Acceptance product |
| --- | --- | --- |
| 0. Freeze the contract | Pick one target, one CANN version, one RMSNorm. Fix shape/dtype/layout/eps/acc, tolerances, fallback, baseline, and budget | `op_desc`, target profile, oracle, tail case, permissions, and a cost cap |
| 1. Read-only engineering review | Read the CAKE2 flow and CANNBot-DSL's RMSNorm. Fix the build, install, binding, and verification entries | An engineering map, version fingerprints, and a list of untrusted code and permissions |
| 2. Functional correctness first | Generate or rewrite with the existing AscendC/CANNBot-DSL backend. Do not add a custom IR first | Functionally correct source, and a build/package/install/bind record |
| 3. Independent verification | `H=1,3,7,128,129,256,1025`, fresh/hidden inputs, output poisoning, multiple launches, path audit | A minimal failing input, generated/fallback/unknown labels, and items that cannot be judged |
| 4. Performance optimization | Change tile, buffer, pipeline, reduction, and fusion from real profiling. Rerun the numeric and safety gates on every change | A before/after diff, the bottleneck, the baseline, the noise, and the search cost |
| 5. Confirmation and check-in | Remeasure with binary/source/target/skill versions bound. Record human and device cost | An evidence package that separates search best from confirmation, and a conclusion that can be rolled back |
| 6. Add an IR only if needed | Design a minimal Typed Sketch only when the same representation gap appears repeatedly | A schema, resource/tail/sync checks, a lowering trace, and a legal/attack corpus |

**A real NPU, model generation, and a performance experiment each need a separate explicit authorization. The phases above are an engineering route. They do not mean this round has executed them.**

## 7. A list of things that cannot be copied directly

| Surface appearance | The misjudgment it easily produces | The correct practice |
| --- | --- | --- |
| An official repository exists | Assume every mechanism in the paper is implemented and verified | Bind the commit. Check code, documents, and the paper item by item. Keep unknown as unknown. |
| There is skill / workflow text | Assume there is a deterministic compiler, a static gate, or human review | Separate prompt guidance, deterministic code, tests, and the layer that is actually enforced. |
| There is a simulator | Assume it can replace the real device | Simulation is only a cheap precheck. Final numerics, path, and performance must be confirmed on the bound target. |
| There is a public benchmark | Assume it proves hidden/fresh generalization | Isolate the answers. Add unseen shapes/distributions, output poisoning, and an execution-path audit. |
| There is a highest speedup | Assume the system is better overall | Look at the overall metric, the baseline, the task, the budget, the failure denominator, and the confirmation result together. Do not make a peak leaderboard. |
| An agent can execute code directly | Assume iteration is faster | Least privilege, read-only scoring material, a sandbox, timeouts, and resource limits. Do not copy `bypassPermissions`. |
| A paper reports performance | Assume the same improvement can be obtained here | Mark it as the original authors' register. Measure again under this target, baseline, and confirmation protocol. |

## 8. Final recommendation

**The main line of engineering practice should be:**

> **Learn the delivery chain from CANNBot, learn how to write an operator from CANNBot-DSL, learn how to organize evaluation from NPUKernelBench, learn a trusted harness and representation design from KDA/GPU CAKE, and learn methods from AscendCraft/AscendOptimizer/AgenticCANN without presenting them as runnable implementations.**

If the goal is to produce the first real NPU operator as soon as possible, the priority order is:

1. **CANNBot + cannbot-skills**;
2. **CANNBot-DSL's RMSNorm and synchronization/tail samples**;
3. **NPUKernelBench's task and evaluation structure, after answer isolation and verification hardening**;
4. look at **AscendOpGenAgent / AKG** only when a second implementation route is needed;
5. return to **AscendCraft and Cake IR** to design a minimal Typed Sketch only after it has been proved repeatedly that the existing representation cannot express a key performance decision.

A more complete DSL/IR comparison, the KDA attribution, the OpenAI Jalapeño lesson, and the offline fixtures are in [`NPU-DSL-for-LLM：人类DSL与Agent-IR的比较.md`](NPU-DSL-for-LLM：人类DSL与Agent-IR的比较.md).
