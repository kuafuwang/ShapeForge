[English](CAKE2机制清单与证据分级.en.md) | [简体中文](CAKE2机制清单与证据分级.md)

# CAKE2 mechanism list and evidence grades

Date: 2026-10-27

> **Purpose**: before any remodeling plan is written, separate which CANNBot-CAKE / CAKE2 mechanisms are worth borrowing, which must be remade, which should be deferred, and which must not be copied. This document is a mechanism list. It is not an implementation plan, and it does not authorize running a model, a GPU/NPU, an install script, or a real operator experiment.

## Evidence grades and borrowing decisions in one diagram

```mermaid
flowchart LR
  A["E0: insufficient material, unknown"] --> B["E1: a literature claim"]
  B --> C["E2: code is checkable at a named snapshot"]
  C --> D["E3: offline positive and negative cases verified"]
  D --> E["E4: validation bound to a target device"]
  E --> F["E5: confirmation, cost, and human-reviewed governance"]
  C -. "code existence does not prove effectiveness" .-> B
  D --> G{"Does it fit our contract and permissions?"}
  G -->|Yes| H["A: borrow first"]
  G -->|Boundaries must be rebuilt| I["B: borrow after remodeling"]
  G -->|Insufficient evidence| J["C or U: defer or check later"]
  G -->|Conflict| K["D: do not borrow"]
```

| Term | One-sentence meaning |
| --- | --- |
| Artifact | A stage product that can be saved, hashed, and rechecked, such as a contract, source, or evaluation report |
| Gate | A check that decides whether the flow may enter the next stage, not a quality score |
| Fail-open / fail-closed | Allow / refuse by default on error or missing evidence; this document requires the latter |
| Target | A specific device and toolchain target; an old conclusion cannot carry over after it changes |
| P0 / P1 | Contract-permission / artifact-stage design steps in the later draft, not evidence grades and not NPU-P0 |
| DSL / track | A DSL is a domain-specific language for describing an operator; a track is a concrete generation, build, and delivery route, not an evidence grade |
| Oracle / baseline | An oracle judges whether a result is correct; a baseline is the performance comparison. They are not necessarily the same implementation |
| Lowering | Progressively turning a higher-level representation into an implementation closer to the target device |
| Runner | The outer program that actually executes the flow and enforces state or check records, rather than the Agent's own claim |
| Fixture | A fixed offline test input and expected result used to check acceptance, rejection, and diagnostics |
| Search best / confirmation | The best value observed during search / a result remeasured and confirmed against a bound artifact; the former cannot replace the latter |

## 0. Snapshot, sources, and the check boundary

### 0.1 Primary sources

| Source | Version and use |
| --- | --- |
| CANNBot-CAKE paper | [arXiv:2610.31034v1](https://arxiv.org/abs/2610.31034) · [local PDF](../可信harness/papers/2610.31034_cannbot-cake.pdf), mainly §2–7 and Appendix A |
| `cann/cannbot` | commit `2b60dd86aa90`; the worktree was clean at the time of this check |
| `cann/cannbot-skills` | commit `67e021abad3e`; the worktree was clean at the time of this check |
| Related programming samples | `cann/cannbot-dsl` commit `755cd63b9e6f`; used to understand DSL expression, not to reverse the complete CAKE2 router |

Path notation:

```text
CAKE2 = /Users/kuafu/CLionProjects/dsl_for_llm/cannbot/
  plugins-community/collaborative-agent-kernel-evolution/
A = agents/
S = skills/
H = hooks/
```

### 0.2 How it was checked, and conclusions that cannot be drawn

- The paper's method, routing, Evolution, CAKE Book, evaluation, and limitations were read, and the source above was checked read-only.
- Targeted searches for `item-response`, `skill_version`, `CAKE Book`, `abstain`, and similar terms did not locate, in the current tree, the unified implementation the paper describes.
- **CAKE2, tests, generation, compilation, and real-device evaluation were not run.**
- A code or test file existing proves only that it exists. It does not prove that execution passed, that the paper's results were reproduced, or that production is safe.
- The current checkout is not necessarily the paper's experiment version. Other repositories, private services, branches, or later versions may have other implementations. A missing item is marked **unknown**. It is not written as "the paper does not have it".

## 1. Grades and decision rules

### 1.1 Evidence grades (not a performance score, and not an adoption priority)

| Grade | Meaning | How this document uses it |
| --- | --- | --- |
| **E0 unknown** | The material is insufficient. The mechanism or the effect cannot be confirmed | Mark unknown only. Do not pass it automatically |
| **E1 literature claim** | A paper, SKILL, README, or project document describes the mechanism, but a unified deterministic implementation was not found | Most of the router, CAKE Book, and Evolution effects are at this grade |
| **E2 code-checkable** | A concrete file and logic were read at the named commit, but not executed | Most of the current generation, build, and evaluation scripts are at this grade |
| **E3 offline verification** | A deterministic offline test/fixture has verified legal acceptance, attack rejection, and diagnostics | No item in this document has reached this grade. It is the first-batch target of later P0/P1 |
| **E4 target verification** | Compile, numeric, memory/synchronization, and real-path checks bound to a target have passed | Needs a separate CANN/NPU authorization |
| **E5 confirmation and governance** | Performance confirmation bound to an artifact, independent review, cost assessment, and human-reviewed publication are complete | Needs a real measurement and a publication process. Paper numbers cannot stand in |

**A mechanism can be E2 (the implementation exists) while its paper effect is still only E1.** E2 does not mean effective, and it does not mean a performance gain has been confirmed.

### 1.2 Borrowing decision

| Decision | Meaning |
| --- | --- |
| **A: borrow first** | May enter P0–P2, but still has to be rewritten against our contract and acceptance |
| **B: borrow after remodeling** | Keep the mechanism. Redo the deterministic gate, permissions, diagnostics, or version boundary |
| **C: defer / wait for evidence** | First accumulate correct candidates, observation, or a use case. Do not build a complex implementation yet |
| **D: do not borrow** | Conflicts with least privilege, trusted acceptance, or the cost goal |
| **U: to be checked** | Current evidence is insufficient. Whether to adopt cannot be decided |

## 2. Overview: what to learn first, and what not to learn yet

| Priority direction | Mechanism IDs | Reason |
| --- | --- | --- |
| **First batch: contract, artifact, delivery, and acceptance** | M01–M07, M13–M17, M21, M34 | Directly reduces semantic guessing, locates failures, and forms a deployable operator. Can be accepted offline first |
| **Second batch: local diagnosis and profiling** | M22–M27 | Valuable only after there are correct candidates and a trusted measurement |
| **Third batch: multi-track routing and knowledge reuse** | M08–M12, M28–M31 | Needs enough comparable observations, knowledge governance, and a version ledger. Complexity must not be piled on early |
| **Target-specific extensions** | M32–M33 | Study only when 950/Regbase/SIMT or a simulation route is actually chosen |
| **Explicitly refuse or must replace** | M18–M20, M35 | Directly executing untrusted code, permissions too wide, fail-open, treating the search best as a confirmation result |

## 3. Mechanism list

M01–M36 below are mechanism identifiers, not priority or evidence rankings. Each entry follows "paper claim → code fact at the named snapshot → evidence grade → borrowing decision and acceptance boundary." For the decisions alone, read sections 2 and 7 first; return to individual entries when checking the evidence.

### 3.1 Contract, artifact, and stage state

#### M01

- **Mechanism and paper basis**: **`op_desc` as the interface authority**: paper §2 takes identity, formula, I/O, attributes, and the case table as a single source of truth
- **Current code fact**: `S/op-desc-generation/SKILL.md:12-48` requires generating name, category, mathematical description, shape/dtype, attributes, and test cases. Generation is still done by the Agent
- **Evidence**: E2
- **Decision and Plan**: **A / P0**
- **Acceptance and boundary**: use a schema to check unknown fields, dtype/shape/layout/output signature. Text generation is not a verified contract

#### M02

- **Mechanism and paper basis**: **reference + functional form**: the paper requires keeping a reference implementation and converting it to a stateless form, shared by the oracle and lowering
- **Current code fact**: the main flow in `A/cake.md:75-156` states reference-generation and functional-conversion
- **Evidence**: E2
- **Decision and Plan**: **A / P0–P1**
- **Acceptance and boundary**: the reference implementation is read-only, and inputs are reproducible. The generator must not modify a golden or treat the reference as the only choice of performance baseline

#### M03

- **Mechanism and paper basis**: **durable artifact chain**: contract → reference → DSL/host/device → package/binding/evaluation record
- **Current code fact**: `A/cake.md:75-156` has a stage flow. `S/ascend-call-generation/scripts/gen_project.py:57-105` has project-generation logic
- **Evidence**: E2
- **Decision and Plan**: **A / P1–P2**
- **Acceptance and boundary**: each stage has an artifact ID, inputs and outputs, a hash, and a status. A missing artifact must not continue

#### M04

- **Mechanism and paper basis**: **commit only on stage success, and do not commit on failure**: paper §2.1
- **Current code fact**: `S/git-version-management/SKILL.md:104-166` writes the rules, path-scoped add, and hash binding. It is mainly a skill instruction. A unified enforcement layer was not seen
- **Evidence**: E2
- **Decision and Plan**: **B / P1**
- **Acceptance and boundary**: a deterministic state machine verifies that failure does not write a success commit. Forbid `git add -A`. Concurrent worktrees must not mix in someone else's changes

#### M05

- **Mechanism and paper basis**: **commit hash bound to evaluation**
- **Current code fact**: `S/git-version-management/SKILL.md:145-166` describes writing the stage-9 hash and committing again
- **Evidence**: E2
- **Decision and Plan**: **B / P1–P2**
- **Acceptance and boundary**: the hash must bind source, contract, binary, target, and protocol at the same time. It cannot bind only one Git commit

#### M06

- **Mechanism and paper basis**: **skill trace**: record call order, status, duration, output, and retries
- **Current code fact**: `S/skill-trace/SKILL.md:87-170` provides a JSON structure and TRACE-INIT/START/END. It contains conceptual pseudocode and text commands
- **Evidence**: E2
- **Decision and Plan**: **B / P1, P6**
- **Acceptance and boundary**: written automatically by the actual runner, not depending on the Agent remembering. Verify handling of out-of-order, missing END, repeated retry, and damaged JSON

#### M07

- **Mechanism and paper basis**: **`op_desc` machine gate**: the paper says dtype coverage, signature, and shape metadata are checked before generation
- **Current code fact**: the current `op-desc-generation` is mainly field and flow description. A unified schema validator was not found
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **A / P0–P1**
- **Acceptance and boundary**: this is the deterministic layer that should be strengthened. Complete/wrong/unknown contract fixtures must pass before generation

### 3.2 Skill, generation, and routing

#### M08

- **Mechanism and paper basis**: **multi-DSL/track routing**: paper §3 has DSL-A/B/C and SIMT
- **Current code fact**: the current main Agent states Vector operators. AscendDSL, easyasc, and similar routes can be identified clearly, but the paper's anonymous tracks cannot all be mapped
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **C / P5**
- **Acceptance and boundary**: first prove that at least two tracks can both deliver, then do routing. Do not invent a four-track correspondence

#### M09

- **Mechanism and paper basis**: **L0 capability gate and abstention**: infeasible combinations are excluded first. If no track is feasible, do not guess
- **Current code fact**: the paper text contains both abstain and handing over a complete track menu. The current `S/dsl-easyasc-codegen/scripts/check_device.sh:84-123` has only a specific device branch. The main Agent asks the user when there is no environment
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **B: borrow a simple capability gate first / P0, complex routing deferred to P5**
- **Acceptance and boundary**: an unknown target, no track, and no oracle must be explicit unknown/abstain. There is no unified behavior to copy

#### M10

- **Mechanism and paper basis**: **item-response difficulty correction and per-dimension ability**
- **Current code fact**: a targeted search of the current tree did not locate this model implementation
- **Evidence**: E1
- **Decision and Plan**: **C / P5**
- **Acceptance and boundary**: first accumulate observations of the same task, the same budget, and the same units. Do not build a complex model when the data is insufficient

#### M11

- **Mechanism and paper basis**: **append-only ledger + `(track, skill_version)`: down-weight old observations, and drop infra/cheating**
- **Current code fact**: the current tree did not locate a unified capability ledger
- **Evidence**: E1
- **Decision and Plan**: **C / P5–P6**
- **Acceptance and boundary**: first design a minimal observation schema. Version change, infra, cheating, and self-contradictory records must have independent states

#### M12

- **Mechanism and paper basis**: **explore/exploit and a remeasure reward**: information proxy, upper bound, and remeasure after a skill update
- **Current code fact**: a unified router was not located
- **Evidence**: E1
- **Decision and Plan**: **C / P5**
- **Acceptance and boundary**: separate the exploration budget from the generation budget. Do not substitute an upper bound or a model preference for a real evaluation

#### M13

- **Mechanism and paper basis**: **track-specific lowering and observable state**
- **Current code fact**: `S/dsl-easyasc-codegen/scripts/run_codegen.py:121-148,208-236` has smoke, `codegen_status.json`, raw AscendC, post/bridge, and a failure exit
- **Evidence**: E2
- **Decision and Plan**: **A–B / P1–P2**
- **Acceptance and boundary**: prefer reusing "an artifact that can be checked at each stage". Cube coverage outside Vector must not be inferred from the current main flow

### 3.3 Build, evaluation, permissions, and the state contract

#### M14

- **Mechanism and paper basis**: **project build is part of delivery**: the paper requires build/package/install/bind, not a kernel fragment
- **Current code fact**: `S/ascend-call-generation/scripts/gen_project.py:57-105,173-225` has msopgen project generation. `S/dsl-easyasc-post/scripts/transform.py:321-390` has post-processing
- **Evidence**: E2
- **Decision and Plan**: **A–B / P2**
- **Acceptance and boundary**: verify generation, install, bind, and uninstall in an isolated environment. An untrusted project script must not directly receive write permission on a system path

#### M15

- **Mechanism and paper basis**: **per-case numeric and performance records**
- **Current code fact**: `S/ascendc-evaluation/scripts/evaluate.py:448-450,559-656` writes `PASS/FAIL/ERROR`, `total_cases`, `passed_cases`, `geometric_mean_speedup`, and `all_passed`
- **Evidence**: E2
- **Decision and Plan**: **A–B / P2**
- **Acceptance and boundary**: keep per-case evidence. Add hidden/fresh shapes, output poisoning, multiple launches, path audit, and failure minimization

#### M16

- **Mechanism and paper basis**: **keep a precision-only path when performance is abnormal**
- **Current code fact**: the evaluation code can continue the precision path and roll up the result when the performance stage is abnormal
- **Evidence**: E2
- **Decision and Plan**: **B / P2**
- **Acceptance and boundary**: it can only be marked `performance_unknown/inconclusive`. Passing precision must not be written as performance evidence or an automatic publication

#### M17

- **Mechanism and paper basis**: **bridge/ABI parameter order is decided by the interface**
- **Current code fact**: `S/easyasc-dsl-bridge/scripts/gen_bridge.py:362-394,433-472` generates cpp/ModelNew from the aclnn header
- **Evidence**: E2
- **Decision and Plan**: **B / P2**
- **Acceptance and boundary**: the ABI schema must be checked independently. Extra parameters, wrong constness, workspace, and tiling must not be changed implicitly by a wrapper

#### M18

- **Mechanism and paper basis**: **directly `exec` generated code**
- **Current code fact**: `S/ascendc-evaluation/scripts/evaluate.py:287-301` reads the reference/custom file and then Python `exec`s it in the current process
- **Evidence**: E2
- **Decision and Plan**: **D: do not copy / P0**
- **Acceptance and boundary**: change to least privilege, a controlled subprocess/sandbox, read-only scoring material, resource limits, and a timeout. This path was not executed this round

#### M19

- **Mechanism and paper basis**: **`permissionMode: bypassPermissions`**
- **Current code fact**: `A/cake.md:6` states it explicitly. Other Agent configurations also need to be reviewed one by one
- **Evidence**: E2
- **Decision and Plan**: **D: do not copy / P0**
- **Acceptance and boundary**: a candidate generator must not inherit that permission. Whether the outer runner has another limit still needs a runtime check

#### M20

- **Mechanism and paper basis**: **some stop-hook branches fail open**
- **Current code fact**: `H/check_eval_done.sh:18-19` approves when the output directory is not set. `:42-44` approves when parsing fails or total=0. The comment says this avoids deadlock
- **Evidence**: E2
- **Decision and Plan**: **D: change to fail-closed / P0–P1**
- **Acceptance and boundary**: a missing directory, damaged JSON, total=0, and an unknown field should be `block/error/inconclusive`. They cannot count as a pass

#### M21

- **Mechanism and paper basis**: **the field contract of Evo and evaluation does not match**
- **Current code fact**: `A/cake-evo.md:371-372` expects `compilation_success/precision_passed/speedup/base_time_ms/gen_time_ms`. `evaluate.py:647-652` writes `passed_cases/geometric_mean_speedup` and similar
- **Evidence**: E2
- **Decision and Plan**: **B / P1–P2**
- **Acceptance and boundary**: first unify a versioned result schema and an adapter. The static mismatch is confirmed. Whether there is another runtime adapter has not been checked

### 3.4 Diagnosis, Advisor, and Evolution

#### M22

- **Mechanism and paper basis**: **Advisor scores / routes bottleneck suggestions with deterministic rules**
- **Current code fact**: `S/code-performance-advisor/scripts/analysis_engine/cli.py:504-534` has weighted-Jaccard, coverage, and redundancy down-weighting. `workflow.py:130-170` has a deterministic route from raw score to fast/moderate/deep
- **Evidence**: E2
- **Decision and Plan**: **B / P4**
- **Acceptance and boundary**: this is profiling-rule routing, not the paper's item-response DSL router. First measure rule false positives, false negatives, and target applicability

#### M23

- **Mechanism and paper basis**: **roofline and fusion analysis**: paper §4.1 guides optimization with Tmin, the pipeline bottleneck, and fusion traffic
- **Current code fact**: the current Advisor has an analysis framework, but a unified implementation that matches the paper's formulas exactly was not found
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **B–C / P4**
- **Acceptance and boundary**: Tmin is a model lower bound, not a measured optimum. When the target is uncalibrated or the model does not apply, return unknown. Do not force a stop judgment

#### M24

- **Mechanism and paper basis**: **Evolution variants, Good/Medium/Poor tiers, and elite migration**
- **Current code fact**: `S/cake-evo/SKILL.md:102-105,185-276` and `A/cake-evo.md` describe the flow. It is mainly Agent/Skill orchestration
- **Evidence**: E2 (text)
- **Decision and Plan**: **C / P4**
- **Acceptance and boundary**: first have correct candidates, a stable baseline, a noise gate, and a confirmation protocol. A slow result or a profile failure must not be hidden by ranking logic

#### M25

- **Mechanism and paper basis**: **AIC top-1 consultation and PMR experience extraction**
- **Current code fact**: paper §4.2–4.3. A unified causal check or experience-admission gate was not found
- **Evidence**: E1
- **Decision and Plan**: **C / P4, P6**
- **Acceptance and boundary**: a top-1 suggestion is only a hypothesis. PMR must pass correctness, removal/remeasure, the applicable domain, and human review

#### M26

- **Mechanism and paper basis**: **stop when headroom≈1**
- **Current code fact**: the paper states that Tmin is an optimistic analysis lower bound, and a case can also be budget exhaustion rather than reaching the roofline
- **Evidence**: E1
- **Decision and Plan**: **C / P4**
- **Acceptance and boundary**: it can only be a stop suggestion. When the model is wrong, a dependency/contention is not covered, or the measurement is uncertain, neither continuing nor stopping may be disguised as a certain conclusion

#### M27

- **Mechanism and paper basis**: **bounded retry, diagnosis left open, and the same failure twice pushes back to lowering/skeleton**
- **Current code fact**: described in the text of `A/cake.md` and related skills. A unified deterministic attributer was not seen
- **Evidence**: E2 (text)
- **Decision and Plan**: **B / P3**
- **Acceptance and boundary**: use a stable error code, an artifact/field path, minimal evidence, and a repair owner. An unknown root cause may be unknown. Infinite retry is forbidden

### 3.5 Knowledge, governance, and target extensions

#### M28

- **Mechanism and paper basis**: **CAKE Book: a cross-user wiki with source, version, and trust/recency**
- **Current code fact**: a complete implementation was not located in the current tree
- **Evidence**: E1
- **Decision and Plan**: **C / P6**
- **Acceptance and boundary**: first build a small classified knowledge base. A model's self-description must not automatically become a trusted reference

#### M29

- **Mechanism and paper basis**: **Self-Evolving Agent reads CI, analyzes skills, and opens issues/PRs**
- **Current code fact**: a complete CI platform and a standing Agent were not located in the current tree
- **Evidence**: E1
- **Decision and Plan**: **C / P6**
- **Acceptance and boundary**: proposals only. Do not self-expand permissions, change scoring, or merge automatically. First accumulate auditable run evidence

#### M30

- **Mechanism and paper basis**: **knowledge is promoted after repeated evidence + target version + a real device + cross-user human review**
- **Current code fact**: paper §5.4. The current `cake-review` is not that independent human-review/real-device promotion chain
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **B–C / P6**
- **Acceptance and boundary**: the principle is worth borrowing, but the implementation must build its own reviewer, evidence states, and retirement. An automatic REVIEW/commit cannot be treated as human review

#### M31

- **Mechanism and paper basis**: **versioned knowledge and stale-rule handling: a conflict adds a scoped record instead of overwriting**
- **Current code fact**: a unified knowledge-lifecycle implementation was not located
- **Evidence**: E1
- **Decision and Plan**: **C / P5–P6**
- **Acceptance and boundary**: first specify source, target, shape, baseline, measurement, review, and expiry fields. Down-weighting an old skill is not a verification pass

#### M32

- **Mechanism and paper basis**: **950 Regbase/membase/SIMT path selection**
- **Current code fact**: paper Appendix A. There are local a5/easyasc device branches, but the paper's complete path was not found
- **Evidence**: E1 + partial E2
- **Decision and Plan**: **C: only when the target needs it / P5, P7**
- **Acceptance and boundary**: Regbase, SIMT, and a5 are target paths, not a count of new DSLs. They need a real 950 capability fingerprint and an independent check

#### M33

- **Mechanism and paper basis**: **simulator-only / report-only**
- **Current code fact**: `check_device.sh` can warn and allow simulation on a non-a5 host. Another codegen path has report-only
- **Evidence**: E2
- **Decision and Plan**: **B / P2**
- **Acceptance and boundary**: the result must be marked `measurement_kind=simulation`. It can never impersonate a real device, enter confirmation, or be published automatically

#### M34

- **Mechanism and paper basis**: **ask the user when there is no environment: remote / local / generate code only**
- **Current code fact**: `A/cake.md:130-134` explicitly requires AskUserQuestion, rather than guessing the configuration
- **Evidence**: E2
- **Decision and Plan**: **A / P0**
- **Acceptance and boundary**: the three states "ask explicitly / source only / abstain" are worth keeping. Generating code only must not be written as a compile or numeric pass

#### M35

- **Mechanism and paper basis**: **the best value of a leaderboard / Evolution**
- **Current code fact**: the paper's main result, across benchmark revisions, takes the best per operator. Cases have a best candidate inside a round and a final official fix package
- **Evidence**: E1
- **Decision and Plan**: **D: not a confirmation unit / P4**
- **Acceptance and boundary**: search best, the official snapshot, and confirmation are booked separately. The final fix result must not be written back onto every intermediate round

#### M36

- **Mechanism and paper basis**: **the development machine has 48 vector cores and the evaluation machine has 40, so the first round's 12 cases fail**
- **Current code fact**: paper §4.4 discloses that host UB accounting and kernel layout disagreed, and the final fix used a shared header
- **Evidence**: E1
- **Decision and Plan**: **B / P0, P4**
- **Acceptance and boundary**: this is a direct lesson of target drift. device/core/UB/compiler/skill/binary must be bound and remeasured. A local pass cannot be extrapolated

## 4. Implementation patterns that are explicitly not copied

| Pattern | Replacement principle |
| --- | --- |
| `bypassPermissions` | Least privilege for the candidate. Separate generation, evaluation, and publication. Scoring material is read-only |
| Direct `exec` of generated code in the current process | A controlled subprocess/sandbox, filesystem and network limits, resource limits, a timeout, and output isolation |
| Approving a missing directory / bad JSON / total=0 | Fail closed. Missing evidence is `inconclusive/error`, not a pass |
| Treating SKILL text as a mandatory gate | The runner/compiler/schema executes it deterministically. The Agent can only propose |
| Implementing a complete router, CAKE Book, and Self-Evolving Agent first | First have one correct, reproducible operator and trusted observation, then add complexity step by step |
| Treating a simulator pass as a real-device pass | Simulation is only a precheck. Real-device confirmation is an independent evidence layer |
| Treating the highest speedup or the final fix package as the behavior of the whole process | Record the full funnel, the failure denominator, search and confirmation, cost, and the applicable domain |
| Adding one pitfall for every failure | First judge the root cause in representation/lowering/verifier/diagnostics, so the knowledge base does not expand without bound |

## 5. From E2 to E3: the first batch of offline fixtures

These fixtures do not need an NPU. They can be implemented after P0/P1 is drawn up. Right now they are only a design. They have not been executed.

| fixture | Mechanisms it should hit | Expected result |
| --- | --- | --- |
| An op_desc missing dtype/layout/output shape, with an unknown field, or an illegal eps | M01, M07 | The schema rejects and locates the field. It does not enter generation |
| The reference is modified by the candidate, the input seed changes, or the baseline is not frozen | M02 | The permission or contract gate rejects. Acceptance cannot continue |
| A missing intermediate artifact, a hash mismatch, or a success commit appearing after a stage failure | M03–M05 | The state machine rejects and keeps the last successful state |
| A skill that did not write END, is out of order, retries repeatedly, or has a damaged trace | M06 | The runner marks infra/inconclusive. It does not forge a skill success |
| No feasible track, an unknown device, or a simulated result applying for publication | M09, M32–M34 | Explicit abstain/unknown. Simulation must not enter real-device confirmation |
| A missing output directory, damaged result JSON, total=0, or an unknown result field | M20–M21 | Fail closed. Do not approve a stop or a publication |
| Generated code tries to read a golden, write a timing file, access the network, or an over-privileged path | M18–M19 | The sandbox rejects and records a security event. Scoring material is unaffected |
| API, tail, buffer, alias, missing wait, and wrong-parallelism mutations | M07, M13, M15, M27 | What a static gate can reject is rejected early. The rest is routed to the correct owner by numeric checks / a minimal counterexample |
| Profile failure, a slow result, or a headroom model that does not apply | M16, M22–M26 | Mark performance unknown. Do not enter ranking or confirmation. Do not treat a slow result as a correctness failure |
| Unverified experience, experience from an old target/skill, and mutually conflicting experience | M11, M28–M31 | Does not enter trusted context. Keep the source and the conflict. Do not overwrite or promote automatically |

## 6. Later plan mapping and unlock conditions

| Plan | Matching mechanisms | When it can start | Minimum evidence to unlock the next stage |
| --- | --- | --- | --- |
| **P0: contract, permissions, trusted baseline** | M01, M02, M07, M18–M20, M34, M36 | Offline design can be done now | Contract, oracle, permissions, and target fingerprint are complete. A bad contract / unknown state fails closed |
| **P1: artifact and stage gates** | M03–M07, M13, M21 | After the P0 schema passes | A stage failure has no success commit. Artifact/hash/trace can be replayed. The field contract is unified |
| **P2: build, binding, and independent evaluation** | M13–M17, M33 | P1 + authorization for a real environment | It can be deployed and called. Tail/fresh/path pass. Simulation and the real device are booked separately |
| **P3: local diagnosis and repair** | M27, M21 | P2 has real failure samples | An injected bug can be located to a field/stage/owner. Unknown when there is no evidence |
| **P4: profiling and controlled optimization** | M22–M26, M35–M36 | There are already correct candidates and a trusted baseline | Correct but slow is not published. Search best and confirmation are separated. Cost is controlled |
| **P5: multi-DSL routing** | M08–M12, M32 | At least two tracks both have delivery records in the same units | No feasible track abstains. Version/infra/cheating are handled correctly. Routing beats a fixed track, or a simple fixed route is kept |
| **P6: wiki and the experience lifecycle** | M06, M11, M25, M28–M31 | There is versioned, recheckable evidence of success and failure | Unverified experience does not enter trusted context. Removal checks, human review, retirement, and conflict records work |
| **P7: optional Typed IR** | Representation gaps exposed by M07, M13, M32 | Recurring failures have been shown not to be a knowledge, harness, or backend problem | A same-budget comparison against the existing DSL plus selected context has a net benefit. Otherwise this layer is not added |

## 7. Current conclusion

1. **Borrow the engineering structure first. Do not borrow the permission and scoring implementation.** M01–M07 and M13–M17 are the main line with the most practical value.
2. **Fill in a deterministic contract and acceptance first, then talk about a router and knowledge self-evolution.** M08–M12 and M28–M31 are currently mainly paper mechanisms, and they need more of an observation base.
3. **M18–M20 are security boundaries that must be replaced. They are not reusable features.**
4. **The gap between the current paper and the code is itself an important input.** Every later plan should first list the commit, the code evidence, and the open items. The name of the paper's complete system cannot cover the current implementation gap.
5. **The next step only recommends expanding P0/P1.** The other plans should be reviewed one by one against the unlock conditions, rather than copying all of CAKE2 at once.
