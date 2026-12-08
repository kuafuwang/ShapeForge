[English](ForgeKernel-调研.en.md) | [简体中文](ForgeKernel-调研.md)

# ForgeKernel survey: architecture first, measurement certification, and decision memory

Status: a read-only survey memo of 2026-10-29. **It does not change the authorization, priority, or configuration of plan-01 through plan-09**, and it is not a reproduction of the paper.
This note did not run a model, a GPU, an NPU, or `taic`, and it did not modify code. Everything “the article says” is written separately from “this repository already has.”

## What to read here, and what the abbreviations mean

Read the paper authors' claims, source-level verifiability, and this repository's current state as three separate columns. The useful ideas are reopenable architecture decisions and measurement-backed experience, not copying dual Agents or automatic promotion.

| Abbreviation or term | One-sentence meaning |
| --- | --- |
| ForgeKernel | The anonymous double-blind submission surveyed here. Do not confuse it with the same-named inference megakernel, operating-system kernel, or Kernel Forge |
| Campaign | One complete optimization process for an operator, shape, and reference. The English term avoids confusing it with one ordinary round |
| Architecture Agent / coding Agent | The former analyzes the reference and maintains milestones; the latter implements the kernel. This division is not independent review |
| Probe-certified | An experience item is admitted only after a probe measurement on the target hardware. This is still the system's own certification, not third-party proof |
| NCU / msprof | NVIDIA / Ascend performance-analysis tools. Metal has no directly equivalent counter interface to copy |
| Scope / provenance | The applicable range / origin and measurement history of an experience item. Both determine whether reuse is safe |
| Roofline | A reference model that estimates a performance boundary from compute and bandwidth, not measured proof of physical optimality |

> Snapshot note: the paper and source survey is dated 2026-10-29; the project-side confirmation description was updated against code on 2026-11-26. Paper performance, costs, and “no official code found” remain snapshots of that time, not results of this repository.

```mermaid
flowchart TB
  A["Sealed reference kernel"] --> B["NCU, msprof, or timeline probes"]
  B --> C["Architecture Agent<br/>build or reopen milestone curriculum"]
  C --> D["Coding Agent<br/>implement architecture decisions milestone by milestone"]
  D --> E["Independent correctness, paired timing, and mechanism gates"]
  E --> F{"What happened?"}
  F -->|"Implementation failure"| D
  F -->|"Architecture plateau"| C
  F -->|"Accepted"| G["Seal as the next generation's reference"]
  G --> A
  E --> H["Probe-certified recipes and no-go records"]
  H --> I["Knowledge base with scope and provenance"]
  I --> C
```

## 0. One-sentence conclusion

What is worth borrowing from ForgeKernel is not “add another smarter resident Agent.” It is three things:

1. **Record architecture decisions separately from code tuning**, so a search does not lock onto one top-level design very early;
2. **Judge a gain with paired measurement and mechanism evidence inside the same task**, and do not treat a model's self-report or a single fastest value as the conclusion;
3. **Experience must pass measurement certification, carry scope/provenance, and be reusable in an auditable way**, instead of free text going straight into the next prompt.

This repository's measurement and confirmation chain already covers most of point 2. Points 1 and 3 have only a partial foundation, and the current data volume is small.
This material therefore **does not require implementing a dual Agent, a knowledge base, or automatic promotion now**.

## 1. Sources and what can be checked

| Item | Current status |
| --- | --- |
| Public-account article | [打平 CAKE、领先 KDA！ForgeKernel打破 Agent 优化天花板，覆盖 H100、B200 与昇腾 910C.pdf](../一个公众号的论文解读/打平%20CAKE、领先%20KDA！ForgeKernel打破%20Agent%20优化天花板，覆盖%20H100、B200%20与昇腾%20910C.pdf), 22 pages, 2026-10-28 |
| Paper | Placed manually by the user: [59558_ForgeKernel_Self_Evolvin.pdf](papers/59558_ForgeKernel_Self_Evolvin.pdf), 18 pages, ICLR 2027 double-blind submission (Anonymous authors, Paper under double-blind review). The PDF was created on 2026-09-26. The OpenReview page `https://openreview.net/forum?id=EtV3f5BPD4` is still blocked by a browser challenge, but the local PDF is readable. |
| Official code | The paper body, the references, and the PDF links contain no ForgeKernel code/artifact address of its own. A GitHub search also found no official implementation corresponding to 面壁智能/ModelBest. The same-named `DaTouJun/ForgeKernel` is an LLM-inference megakernel, and `SergeiMe-dotcom/ForgeKernel` is an operating-system kernel. Neither is the system in this note. The `forgekernel` PyPI package is a CAD geometry library |
| Official organization | The `OpenBMB` organization lists `ForgeTrain` and `ForgeStencil`. This ForgeKernel was not found. A search of the `ModelBest` organization returned nothing |
| Conclusion | There is now **the paper text** to check against, but it is still **an anonymous double-blind submission plus no official code/reproduction artifact**. The numbers in the text can only be the authors' claims. They cannot be verified results of this repository, and they cannot be new effect evidence |

The public-account article itself has one internal tension: it says ForgeKernel “does not set a fixed process,” but what it then describes is an explicit fixed process of “architecture Agent + coding Agent + nested dual loop + three kinds of gates.” The latter (the describable structure) should be taken as the fact. “No fixed process” should not be taken as a mechanism fact.

## 2. Structured summary of what the article claims

| Mechanism | The article's claim | The doubt to keep |
| --- | --- | --- |
| Architecture/coding split | The architecture Agent reverse-engineers the top-level design of the reference kernel. The coding Agent implements milestone by milestone. The architecture Agent does not edit code directly | Two Agents are not an independent review. The article gives no statistical evidence of their independence |
| Black-box reference | By default it reverse-engineers tiling, pipeline, and warp division through NCU/timeline probes, and marks points it cannot judge. Reference source does not cross the boundary. A reference implementation may have readable source (CUDA/Triton/TileLang/ThunderKittens), or it may be a sealed binary | It depends on NCU/msprof. This is not “every reference has no source.” The public-account wording “from the binary alone” is too strong. Metal has no counter of the same class, so it cannot be copied directly |
| Milestone curriculum | Architecture decisions first (M0), then parameter tuning (M1…Mk). Each step has three gates: correctness, sourced performance, and mechanism verification | “Mechanism verification” has to be specific to a usable probe. The article does not give a complete counterexample set for each kind of mechanism |
| Outer-loop replan | Reopen architecture analysis after 3 consecutive times with no new best, after the curriculum finishes and the target is still missed, or at a gate deadlock | The trigger threshold is an engineering choice. It is not an optimum proved by the paper |
| Knowledge recipe | Each item contains a mechanism, a trigger symptom, a minimal example, and a pitfall. Classified by GPU architecture. It cites only public material/probes and contains no names private to the reference kernel. 79 runs accumulated 71 items, 9 classes, and 553 (item, run) pairs | This is the authors' own ledger. There is no public recipe library or independent reproduction. 553 cannot be treated as a causal effect |
| Measurement certification | Before any recipe enters the library it runs a probe on the target architecture. The log records “how many were invented/reused/landed this round” | Certification is still executed by the system itself. There is no third-party audit |
| Self-evolution | Seal the current best kernel as the next generation's reference, with a target gain of 5%. Source does not cross generations. Knowledge does | A “plateau” is an estimate. Continuous promotion amplifies selection bias and cost |
| Main numbers | 27 operators, 29 shapes. 18 of 22 expert-library units match or beat (another 2 are within 1%), geometric mean +1.6%, highest +7.6%. All 7 generated system kernels match or beat, geometric mean +39.4%, highest +170.6%. Eight level-4 operators on Ascend, geometric mean +33.1% | The body also has the definition “25 of 29 cells match or beat,” which is not the same denominator as “22 expert-library units.” Each group takes the “best optimization campaign.” Different hardware/baselines/cost units. CAKE is only 0.4% faster. This cannot be one unified effect size |
| Cost | A simple DSA score recompute, 3.1 active hours. Recurrent KDA forward, 97.8 active hours and 34 GPU hours. 2D convolution forward, 19 architecture interventions | The article itself admits that CAKE reports tokens and ForgeKernel reports GPU/Agent time. They cannot be converted directly |
| Limits | A strong reference kernel is required. A plateau is only an estimate. Coverage is only four classes of operators, two NVIDIA generations, and one Ascend | Compared with the title “general self-evolution,” the coverage is clearly narrower |

These numbers can be used to ask questions and design experiments. They cannot be written as measurements of this repository. In particular, “taking the best campaign in each group” means the **selection effect** was not reported separately.

### 2.1 Check against the original (2026-10-29)

The abstract, body, and appendix of the local PDF give these key definitions:

- The experiment platforms are H100 80 GB (SXM, 132 SM), B200 (148 SM), and Ascend 910C. The coding Agent writes **CuTe DSL**, not Triton→MSL.
- The public-account claim “reverse-engineer from the binary alone” is too strong. The paper's reference implementation can be CUDA/Triton/TileLang/ThunderKittens, or binary only. The real rule is **reference source does not cross the boundary**, not that every reference has no source.
- The architecture Agent is Claude Fable 5.1. The coding Agent is Claude Opus 5. Both are stock Claude Code agents. This repository has neither execution surface, so the result cannot be moved directly onto Metal.
- The correctness gate is an independent FP32 judge per operator, and it rejects any candidate that calls or forwards to the reference kernel. The final performance claim takes the median of at most 3 same-task readings.
- Reference ablation: with no reference, all three operators stall. With only a sealed binary, the geometric mean is about +1.5%. With readable source, about +2.5%. That says “the reference's behavior” matters more than “the reference's source.”
- Reference strength propagates: the same DSA fp8 indexer differs by 18% between the kernel obtained against the strong reference DeepGEMM 2.6.1 and the weak reference cuDNN-frontend 1.28. A speedup against a weak reference cannot be taken as closeness to a strong implementation.
- Cost: DSA score recompute 3.1 active hours, recurrent KDA prefill 97.8 active hours / 34 GPU hours, 2D convolution forward 19 architecture interventions. Wall time also includes shared-cluster queueing.
- The reproducibility statement explicitly says two classes of result cannot be reproduced from the paper alone: Ascend scores can be reproduced only on the CANN-Bench hosted service. A campaign samples a frontier model, so a rerun gets a different trajectory. What should be reproduced is the measurement, not the trajectory.

These are the paper's original text. They are not a reproduction in this repository. In particular, “best campaign” and “at most 3 same-task readings” still leave a selection effect in cross-system comparison.

## 3. Item-by-item comparison with this repository

| ForgeKernel point | This repository today (read-only check) | Judgment |
| --- | --- | --- |
| Paired timing inside the same task | `tcenv/bench.py` already measures the candidate and baseline interleaved A/B and reports the median, CV, and per-trial samples. Final confirmation uses one `confirm_subject` (search seed `reps=3`, then fresh seed `reps=15`); `confirm_batches=3` is not the current mechanism | **Already present. Do not add it** |
| Noise gate and confirmation | `required_gain` in `taic/policy.py` uses both `min_improvement` and `noise_z`. Defaults are `min_improvement=1.005` and `noise_z=2.0`. Search best and the confirmation winner are separate | **Already present, and more explicit than the article's 1%–5% definition** |
| Roofline stop | `search.stop_at_roofline=True`. Stop when the seed enters the roofline noise gate and no baseline is faster | **Already present**. It is a heuristic, not a proof of physical optimality |
| Profiler evidence | `profile_best` chases the winner at the end. `profile_poor` chases Instruments when the seed is slower than the baseline. `hw_feedback` is static hardware features and is off by default. These three serve only the retired v1 path. A v2 search raises `RunStartError` at startup in `taic/orchestrator.py` (`a v2 search does not support hw_feedback or Instruments profiling yet`) | **Partly present**. Metal has no NCU counters, so a “mechanism counter gate” cannot be copied |
| Structured decision record | `taic/plan_ledger.py` can already classify attempts as `validated_win / validated_tie / falsified / untested_impl_fail`, and it states that “a compile failure does not count as a direction being falsified” | **There is a module**. `format_ledger_for_planner` is written into TASK only when `task_ledger` is on and the run is not seedless. That switch is off by default. The brief still carries `history[-5:]`. A ledger that is off by default cannot be treated as resident architecture memory |
| Reopen architecture at a plateau | `patience` only stops. `diversity_archive` exists at the configuration/observation layer. This search did not find a branch that actually schedules “switch to a kernel with different features” | **Cannot be treated as an existing capability**. If it is to be tried, do an offline experiment first. Do not add a second resident Agent directly |
| Experience staging | `stage_guidance` writes the session's `experience.md` only after `filter_experience_for_prompt`: keep only `Confidence: verified`. `reported` / `stale` / `retired` and a bare `[harness …]` bullet do not enter the prompt. The source file is not changed | **Filtering is connected**. A full knowledge base, measurement certificates, and cross-target migration are still not existing capabilities. The bare bullet labeled b413 (the internal ID of a developer-tool request) remains in the source file. After filtering it does not enter the prompt |
| Knowledge recipe/provenance | Experience items already have an observation, a source, an on-machine measurement, a boundary, and a counterexample, but there is no unified measurement certificate, scope, expiry, or reuse audit | **The direction matches. The scale is not enough**. There are currently 12 proposals and 0 `trusted_record`. Do not build a knowledge base first |
| Dual-Agent independent review | Today is one new session per round, with first/second committees. There is no resident architecture Agent, and the “architecture Agent” is not treated as an independent reviewer | **Do not adopt “dual Agent means independent review.”** That would mix an architecture suggestion and a review into one role |
| Black-box reference, source isolation | The current task specification is `tasks/<op>/opspec.json` and `reference.py`. It does not treat Triton source as the only specification. The coding Agent needs this semantic specification. The specification cannot be hidden | **Does not apply**. A black-box binary is an IP/reverse-engineering scene, not the current lowering scene |
| Cross-hardware (NCU→msprof) | The production target is Apple Metal. Qingwei NPU has only offline simulation. It is not a real-device execution surface | **Do not abstract it now**. Cross-backend belongs to the DSL/execution-runtime topic. It is not this harness's change for this batch |
| Cost comparability | `result.json` has rounds, spend, and GPU time. The article mixes tokens with GPU/Agent hours | **Reminder**: plan-08's receipt only proves “delivered.” Cost or event counts cannot be treated as an effect |

## 4. Concrete implications for the harness

### 4.1 Do what already exists. Do not build it again

ForgeKernel's “paired timing, noise gate, confirmation, roofline” already have corresponding implementations in this repository. **Do not add another set of A/B timing code because of this article.** First check that the existing `tcenv/bench.py`, `taic/policy.py`, and confirmation path are used correctly. The article is at most side evidence for the existing direction. It is not a new requirement.

### 4.2 The most useful addition is a “decision record,” not a “second Agent”

This repository already has the classification logic of `plan_ledger.py`, but a kernel-writing session currently sees the latest few `history` items. It does not see a structured “which directions have a verified win, which are only implementation failures, and which are untested.” Missing that text might make the next session repeat a trial, and it might treat a compile failure as a direction failure. Both statements still need verification. They are not an observed search result.

A lowest-cost experiment to consider (**offline only, needs another batch**; unauthorized. The assertions match [plan-10](plan-10-决策账本与平台期重规划.md). It checks only text and classification):

- Use the existing `PlanNode` to generate a short ledger, and only check whether it appears in the “history” section of a fake TASK. The control group (the side without the change) has only the current `history[-5:]`;
- On the same batch of fake sessions/preset reports, assert only classification and prompt text: `falsified` says do not repeat, `untested_impl_fail` says it may be retried. Do not call a model. This rejects “compare whether the next session still repeats a direction that has been falsified”: rendering a fake TASK cannot measure that behavior;
- Do not add a model role, do not change scoring, do not touch a GPU, and do not treat the ledger as a source of fact.

This shares only one principle with ForgeKernel's “milestone curriculum”: **let the next round see what the previous round actually established**. It does not need to copy the NCU reverse-engineering or the self-evolution.

### 4.3 Experience filtering should borrow “measurement certification,” not “self-evolution”

ForgeKernel's recipe structure (mechanism, symptom, minimal example, pitfall) is more auditable than the current free text, but its admission is still completed by the system itself. The more useful mapping for this repository is:

- `reported`/stale/retired do not enter staging/TASK;
- each experience item keeps its source, scope, verification status, boundary, and expiry;
- a developer tool request such as b413 does not enter kernel-writing experience;
- do not automatically turn one success into a general recipe, and do not do cross-target migration.

This is exactly the direction plan-07 has already narrowed. **Do not build a full knowledge base now.** The item count and the trust records are not enough.

### 4.4 Mechanism evidence can be collected, but it cannot impersonate NCU

The paper stresses “do not only look at getting faster; also look at whether the mechanism really landed.” The substitute evidence available in this repository is limited:

- launch/grid/threads, static threadgroup memory, and simdgroup slots declared in the source;
- spill/code size/GPU idle from `tcenv profile`;
- dispatch counts or no-op/fallback probes (these belong to plan-01's attack corpus, not a routine gain gate).

This evidence can be written into a candidate record or NOTES as a **non-blocking** explanation. Do not claim “the mechanism is verified” without Metal counters. Do not let mechanism evidence replace fresh-input or the confirmation gate.

### 4.5 Record cost and selection effect separately

The paper admits that CAKE's token cost and ForgeKernel's GPU/Agent time cannot be converted directly, but the body still uses the “best campaign” for cross-system comparison. The reminder for this repository is:

- When reporting search best, also keep rounds, session count, GPU seconds, and model spend;
- When reporting the confirmation winner, do not treat the search-phase best-of-N as the confirmed value;
- plan-08's delivery receipt only answers “was it delivered,” not “was there an effect”;
- Do not replace a causal effect with “active event count” or “reuse count.”
- Reference strength propagates: the paper's same DSA fp8 indexer differs by 18% between the kernels obtained with a strong reference and a weak reference. The denominator of our speedup must be the current strongest vendor baseline and the roofline. Beating a weak baseline cannot be taken as closeness to a strong implementation.

## 5. Explicit “do not adopt”

| Do not adopt | Reason |
| --- | --- |
| Add a resident architecture Agent / a third committee | The budget and trust boundary of one session per round are already complex enough. The paper gives no independent-review evidence. Dual Agents are not independence |
| An automatic knowledge base, automatic recipe promotion | Currently 12 proposals and 0 `trusted_record`. The sample is too small. Automatic promotion would turn a model's self-description into a fact |
| Reverse-engineering a reference-kernel binary / an NCU/msprof gate | The target platform is Metal. There is no counter of the same class. This repository's task specification is `tasks/<op>/opspec.json` plus `reference.py`. Hiding the semantic specification inside a binary would drop the mathematical definition the candidate needs |
| Put “promote the best as the reference” self-evolution straight into production | It would amplify best-of-N selection bias and cost. We already have a confirmation gate. Prove it can be used correctly first |
| Treat the paper's +39.4% / +170.6% as an effect size | The paper text exists, but official code/reproduction artifacts were not found. Each group takes the best campaign. Hardware/baseline/cost units differ |
| Write dual Agents into plan-05 as the basis for “independent review” | The architecture Agent and the coding Agent are a division of labor, not an adversarial independent review. plan-05's fresh/human-review boundary cannot be relaxed because of this |

## 6. Material that can be downloaded or checked

| Material | Location | Status |
| --- | --- | --- |
| ForgeKernel public-account PDF | `docs/一个公众号的论文解读/打平 CAKE、领先 KDA！ForgeKernel打破 Agent 优化天花板，覆盖 H100、B200 与昇腾 910C.pdf` | Present locally. A second-hand article |
| ForgeKernel paper | [papers/59558_ForgeKernel_Self_Evolvin.pdf](papers/59558_ForgeKernel_Self_Evolvin.pdf) | Present locally, 18 pages, ICLR 2027 double-blind submission. SHA-256 `4f0251783647cb4be97ba57e921f4e6bef2bcae02f82fab6bd8271cc83bd0872`. Official code not found |
| ForgeKernel Chinese translation | [papers/59558_ForgeKernel_Self_Evolvin.zh-CN.md](papers/59558_ForgeKernel_Self_Evolvin.zh-CN.md) · [papers/59558_ForgeKernel_Self_Evolvin.zh.pdf](papers/59558_ForgeKernel_Self_Evolvin.zh.pdf) | An AI-assisted full translation, not an official author translation. Numbers follow the English PDF |
| ForgeKernel official code | — | Not found. Same-named repositories are not this system |
| K-Search paper | `docs/paper/2602.19128_k-search-llm-kernel-generation-via-co-evolving-intrinsic-world-model.pdf` | Downloaded, 15 pages. SHA-256 `bb7c52042664173039bf8c453f105c19ae3a1ce6116d7307bfaed2e806926cef` |
| K-Search code | `/Users/kuafu/CLionProjects/dsl_for_llm/K-Search` | Source snapshot. Upstream commit `53c8fab9a5e8fab2c86610d24fbec5067f90e115`, Apache-2.0, see `SOURCE.md` in that directory |
| CAKE | `docs/可信harness/papers/2608.12629_cake-compiler-agent-codesign.pdf` | Present. One of the article's direct comparisons |
| KDA | `/Users/kuafu/CLionProjects/kda` (and worktrees) | Present. One of the article's direct comparisons |
| Kernel Forge | `docs/paper/2607.24762_kernel-forge-an-agent-harness-for-llm-based-generation.pdf` | Present. **A different system**. Do not mix the name with ForgeKernel |

K-Search is supplementary material because it has a public paper and code, and it also separates “high-level planning” from “low-level implementation.” It is not ForgeKernel's official implementation. Its results cannot stand in for ForgeKernel's unpublished code/results. Its `WorldModelSelectionPolicy` chooses the next action with a difficulty gate and a deterministic utility function. `refine` updates only when `passed` and a performance field is present. These are practices **that can be checked in code**, but adoption is still only discussed after an offline reproduction in this repository.

## 7. Suggested next steps (by the existing priority)

1. **Do not change plan-01/02**: ForgeKernel's paired timing, noise gate, and confirmation are already covered by this repository. The current work is still plan-01's recheck and plan-02's two pair bugs.
2. **plan-07 continues to do only staging filters and human deduplication**: keep `reported`/stale/retired and b413-class developer requests out of kernel-writing experience. A recipe schema is only a later review field. Do not build a library now.
3. **plan-08 continues to do only the delivery receipt and offline S0**: tokens, GPU hours, active hours, and wall hours are only later notes on definitions. This batch does not write these units into the minimum receipt, and it does not write delivery or reuse counts as an effect.
4. **Decision ledger / plateau**: the current-batch scope of plan-02/07/08 cannot hold it. On 2026-10-29 a separate [plan-10](plan-10-决策账本与平台期重规划.md) was written. Its status is a research candidate, unauthorized to implement. Until a separate approval, do not connect it to TASK, do not run a GPU, and do not add a resident Agent.
5. **Do not do**: an automatic knowledge base, automatic recipe promotion, an NCU/msprof gate, a cross-platform abstraction, or treating the article's numbers as this repository's results.

## 8. Where it lands on the plans

On 2026-10-29 only literature side notes were added, and the unauthorized plan-10 was created. The current-batch authorization and priority of plan-01 through plan-09 did not change.

| plan | Did this batch change | Note |
| --- | --- | --- |
| plan-01 | No | Paired timing/mechanism evidence does not replace fresh-input. This note is only side evidence |
| plan-02 | No | Still only fix pair identity and `pair_count`. Do not add an experiment |
| plan-03 | No | Do not loosen trust/scope because of the article. Dual Agents are not an authorization basis |
| plan-05 | Side note only | Dual Agents are a division of labor, not an independent review. Do not build a reference set or restart automatic activation because of this |
| plan-06 | No | A black-box reference is an IP/reverse-engineering problem, not this repository's injection surface |
| plan-07 | Side note only | Measurement certification/recipe schema are only later fields. The current work is still filtering and deduplication |
| plan-08 | Side note only | Tokens, GPU hours, active hours, and wall hours cannot be converted directly. A receipt does not prove an effect |
| plan-09 | Already done earlier | The K-Search paper and code are registered in the “related comparisons” area of `docs/paper/README.md`. They are not counted in the original 56 papers |
| plan-10 | New research candidate | Unauthorized to implement. It does not occupy the 8 work packages of README section 3 |

This note remains a survey record. It does not change the priorities above.
