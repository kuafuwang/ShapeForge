[English](工业使用：AI算子生成、Kernel CI-CD与受控发布.en.md) | [简体中文](工业使用：AI算子生成、Kernel CI-CD与受控发布.md)

# Industrial use: AI operator generation, kernel CI/CD, and controlled release

Date: 2026-10-28

> **Core view**: in industry, this architecture should be understood as **"AI-assisted kernel CI/CD + a build-evidence supply chain + a controlled release system"**, not as letting an LLM write operators directly online.
>
> **Recommended mode**: generate and verify offline, and register a trusted version. Online, do only deterministic dispatch and fallback. This page is a landing design. It does not mean a production deployment or a real NPU acceptance has already been completed.
>
> **Time boundary**: the date marks a design snapshot from 2026-10-28; current status is in [AGENTS.md](../../AGENTS.md). The external KDA/CAKE cases below are not a capability inventory of ShapeForge.

### Terminology and current boundaries

| Term | One-sentence meaning | Where it is used |
| --- | --- | --- |
| Kernel CI/CD | Treat kernels as software artifacts for continuous integration (build, test, regression) and controlled delivery (review, registration, release) | The main thread of this page, not online just-in-time kernel writing |
| dispatch | Deterministically select a verified implementation by shape, dtype, device, and registered identity | Sections 0, 3, and 10 |
| fallback | Take an independent old implementation, or explicitly refuse, when no verified variant matches | Fallback time cannot be credited as generated-variant gain |
| fresh confirmation | Independently remeasure the same candidate with a fresh seed | Separate from search best; publication also requires the unique publication predicate |
| canary / gradual rollout | Expose a small controlled amount of traffic to a new version before expanding or rolling back | Part of the industrial blueprint, not a deployed capability of this repository |
| release manifest | A release record binding source, build, target, coverage, confirmation evidence, and owner | Section 4 is a teaching example, not an existing schema |
| headroom | Room that may still be available between the current implementation and a declared bound | Neither a guaranteed gain nor a reason to bypass validation |
| P0–P4 / NPU-P0 | Historical acceptance-phase identifiers, not online traffic-processing steps | P4 is Qingwei offline simulation; NPU-P0 for real hardware remains blocked |

The current production backend is Apple GPU / Metal only, and OpSpec v2 is the only task entry. Available Tracks are `msl-single/1`, `msl-bundle/1`, `tilelang-pipeline/2`, and `/3`; `tilelang-pipeline/1` remains interface-only. AscendC, CANN, and real NPUs appear in later external cases, not as delivered production Tracks of ShapeForge.

## 0. What the repository already has, and the industrial deployment blueprint

The RMSNorm, KDA, and CAKE cases later in this page are industrial uses. First see which links this repository can already recheck, and which are still a deployment design.

| | What this repository already has | The industrial deployment blueprint |
| --- | --- | --- |
| Task contract | OpSpec v2 in `tasks/<op>/`: the formula, the shape domain, the types, the tolerances, and the cases are all written in the contract | An online service consumes only a contract that has already been registered. It does not change the contract on the request path |
| Build | `artifact_builder` / `ArtifactBuilder`: the same entry produces the build products and the build evidence | A production artifact store, and a signed release sheet |
| Evaluation | `tcenv`'s five gates: compile, interface, safety, numeric, and timing. Before compilation there is also a device check and a static screen. Safety and numeric are the same execution, and safety is looked at first | Continuous monitoring on production traffic, and automatic rollback |
| Shape portfolio | P0–P4. P0 sets the offline rules. P1 walks the minimal closed loop on a real Mac. P2 remeasures with unseen shapes, and manages activation and recovery. P3 requires, on a real Mac, that every shard's latency ratio does not exceed 1.10. P4 connects exact selection over a finite domain to the Qingwei fake service | An online dispatcher: select a verified variant by shape and target. A request that is not covered takes the old implementation |
| Publication | The best of the search stage and the confirmation remeasurement are saved separately. A simulated result keeps `publication_allowed=false` | A canary and a gradual rollout, and a production release on a real NPU |

P4 is an offline simulation of the Qingwei protocol. Real Qingwei hardware, the SDK, the driver, device correctness, and device timing are still NPU-P0, with status blocked. Online kernel selection, gradual rollout, and a real-device release in the right column of the table above are written in this page only as a design. They do not mean they are already online.

### The end-to-end pipeline

The left half is this repository's offline generation and acceptance. The right half is the registration, selection, gradual rollout, and rollback that an industrial kernel CI/CD still has to have after it is connected online. The candidate generator stops at the submission on the left. Acceptance, registration, and release are completed by an independent responsible party.

```mermaid
flowchart TB
  subgraph repo["already in this repository: offline generation and acceptance"]
    spec["OpSpec v2<br/>tasks/ task contract"]
    cand["a person or another model submits a candidate"]
    build["artifact_builder<br/>build products and build evidence"]
    eval["tcenv five gates<br/>compile, interface, safety, numeric, timing"]
    port["shape portfolio P0 to P4<br/>exact selection, unseen shapes, the Mac performance gate<br/>Qingwei only as far as offline simulation"]
    spec --> cand --> build --> eval --> port
  end
  subgraph blueprint["industrial blueprint: not yet delivered as a production system"]
    review["human review, signature, register a version"]
    disp["online dispatcher<br/>look up only registered shapes and targets"]
    hit{"is there a verified variant inside the declared domain?"}
    run["run the registered kernel"]
    fall["vendor library or the old implementation"]
    canary["canary / gradual rollout"]
    watch["record latency and fallback"]
    back["roll back to the previous registered version"]
    review --> disp --> hit
    hit -->|yes| run --> canary
    hit -->|no| fall --> canary
    canary --> watch
    watch -->|abnormal| back
    watch -->|stable| next["a failure counterexample returns to the task contract"]
  end
  port --> review
  next --> spec
```

**The model takes part only in choosing the generation route, generating the candidate, and a bounded optimization search. Acceptance, registration, and release are not handed to the candidate generator.**

## 1. How an operator is landed in industry

Take RMSNorm as the example:

| Stage | Who is responsible | The concrete action | The product |
| --- | --- | --- | --- |
| ① Define the task | The operator/algorithm owner | Write `opspec.json`: the formula, the shape domain, dtype/layout, acc, EPS, the tolerances, and the cases | OpSpec, `opspec_digest` |
| ② Choose the target | The backend owner | In current Metal v2, the candidate's ExecutionGeometry supplies grid/threads/tiling; the per-task v1 LoweringProfile registry is retired. Qingwei NPU is offline simulation only and cannot be described as a real build target. Toolchain and compile options are recorded in build evidence | ExecutionGeometry, `TaskContract.fingerprint()`; BuildProvenance |
| ③ Choose the generation track | The engineering lead | Choose a currently available Track: MSL single/bundle or TileLang `/2`, `/3`. AscendC and Typed IR are not current ShapeForge production Tracks | The track configuration and version |
| ④ Generate the candidate | AI/an expert | Write the kernel from the OpSpec and the track | Candidate source, `candidate_sha256` |
| ⑤ Build | CI / the builder | Go uniformly through `artifact_builder()` | ArtifactBundle, BuildProvenance, BuildEvidence |
| ⑥ Independent acceptance | The verification owner | golden, tail, fresh/hidden inputs, output poison, synchronization, and path and fallback checks | A numeric, memory-safety, and execution-path report |
| ⑦ Performance confirmation | The performance owner | Compare with a suitable vendor library / the existing implementation, repeat, interleave, measure the noise, and then do a confirmation remeasurement | Reports that keep search best and confirmation separate |
| ⑧ Human-reviewed release | The release owner | Review the source, the cost, the applicable domain, the fallback, and the maintainability, and sign and register | A release manifest, a target allowlist |
| ⑨ Production connection | The SRE/runtime owner | The dispatcher selects a verified variant by shape/target. A domain that is not covered takes the library or the old implementation | The dispatch configuration, and a gradual-rollout and rollback plan |
| ⑩ Operations | The knowledge/quality owner | Collect failures, regressions, the actual call volume and the gain, and retire expired experience | New counterexamples, measured experience, and version-expiry records |

## 2. The three uses with the most industrial value

| Use | Where it applies | Industrial value |
| --- | --- | --- |
| **Bring-up of a new operator** | A new operator the library does not cover, a new model structure, a long-tail fused operator | Shorten the time from a mathematical definition to a runnable kernel |
| **Optimizing a kernel that is already correct** | A reference implementation exists, but the performance is not enough | Use profiling and a controlled search to optimize the tile, the layout, the pipeline, and the fusion |
| **A hardware/version migration** | A new GPU/NPU, a compiler upgrade, a device-group change | Reuse the OpSpec, rebuild candidate geometry and build adaptation for the target, and verify independently rather than copying an old performance conclusion |

Situations that are less worth using:

- An operator whose vendor library is already highly mature, with no clear headroom;
- A task with no independent golden, tolerance, and real execution-path evidence;
- A scene that needs a formal equivalence proof, but currently has only a sampling test;
- An online production system that hopes to let an LLM generate a kernel on the request path and execute it directly.

## 3. Do not put an LLM on the online run

An industrial deployment should separate "generation" and "execution" completely:

```mermaid
flowchart TD
  subgraph Offline["offline CI / a dedicated evaluation site"]
    A["AI generation"] --> B["build"]
    B --> C["independent numeric and safety"]
    C --> D["performance and confirmation"]
    D --> E["human review and signed registration"]
  end
  E --> F["online serving: a request arrives"]
  F --> G["look up shape/dtype/layout/target"]
  G --> H{"is there a verified matching variant?"}
  H -->|yes| I["run the registered kernel"]
  H -->|no| J["vendor library / old-implementation fallback"]
  I --> K["record latency and fallback"]
  J --> K
```

The online dispatcher accepts only:

- a bound `opspec_digest`, `lowering_profile_digest`, `candidate_sha256`, and artifact;
- a confirmed shape/dtype/layout/target domain;
- an explicit generated / vendor-fallback path;
- a rollback-able version and a site/epoch allowlist.

These are report field names: in v2, `lowering_profile_digest` contains `TaskContract.fingerprint()`, not the retired v1 per-task LoweringProfile. Frozen ExecutionGeometry must also enter the artifact set before `provenance.artifact_set_digest` is recomputed; binding source text alone is insufficient.

**Online, meeting a request with a shape that has not been seen does not temporarily call a model to generate a new kernel.**

## 4. What an industrial release manifest should look like

Below is a teaching example. It is not the current final implementation, and it does not contain a real measured value:

```json
{
  "op_name": "rmsnorm",
  "opspec_digest": "sha256-of-semantic-contract",
  "track": "msl-single/1",
  "lowering_profile_digest": "sha256-of-task-contract-fingerprint",
  "candidate_sha256": "sha256-of-candidate-source",
  "artifact_set_digest": "sha256-of-artifact-manifest",
  "target": {
    "backend": "metal",
    "device": "apple-m4-max",
    "backend_version": "1"
  },
  "validated_sizes": ["paper", "small", "tail_odd"],
  "coverage": {
    "kind": "sampling",
    "fresh_inputs": true,
    "execution_path": "generated"
  },
  "confirmation": {
    "status": "ok",
    "source_sha256": "same-as-candidate",
    "median_speedup": "measured-on-target",
    "uncertain": false
  },
  "fallback": "vendor_rmsnorm",
  "release_owner": "named-reviewer"
}
```

This manifest should let a production system answer:

| Question | The corresponding evidence |
| --- | --- |
| What is the operator's mathematical contract? | The OpSpec and `opspec_digest` |
| Which source and toolchain produced the binary? | The candidate, BuildProfile, BuildProvenance, artifact_set_digest |
| On which shapes/targets was it verified? | `validated_sizes`, coverage, and the target/device identity |
| Did it really take the generated kernel? | execution_path / a separate account of generated/fallback/unknown |
| Does the performance number come from search or from confirmation? | Reports that separate search best and confirmation |
| Where does it fall back when it does not apply? | An explicit fallback and a rollback policy |
| Who approved going online? | `release_owner` and the signature/review record |

## 5. The metrics industry actually has to look at

| Metric | Use |
| --- | --- |
| `time_to_first_valid` | How long from the start of the task to the first correct candidate |
| `time_to_confirmed` | How long to a candidate that is bound to the source/target and has passed confirmation |
| Compile rate, numeric pass rate, hidden/fresh pass rate | Whether generation is reliable |
| The generated/fallback/unknown proportion | Whether the target kernel was really taken |
| p50/p95 latency, memory, and the fallback rate after confirmation | Whether production performance really improved |
| The total LLM/device/human cost of each accepted kernel | Whether it is cheaper than writing by hand or modifying a ready implementation |
| The new-version regression rate, the rollback count, and the maintenance time | Whether the architecture itself is sustainable |
| Actual call volume × time saved per call | Whether the optimization is worth continued investment |

## 6. The most practical adoption order

1. **First pick a small operator the library does not cover.** Do not start from a mature-library core such as GEMM/Conv.
2. Freeze the contract with an OpSpec, and use the existing DSL to get the build and the independent acceptance through.
3. First get the CI, the permissions, the numeric gate, the path, and the confirmation gate right, and then let the AI generate more candidates.
4. First register offline and connect with a gradual rollout, and then consider multiple IRs/DSLs and automatic routing.
5. Add a Typed IR or a new compiler layer only when repeated failure proves it is a representation problem.
6. A new version is canaried in a small range first. Expand the shape/target range only after real production calls prove it has value.

## 7. The industrial use of KDA: a multi-view case

KDA here means the **Kernel Design Agents workflow**, not the Kimi Delta Attention being optimized. The content below is split into team/project material and facts that can be checked in local code. Performance numbers are not treated as reproduced by this repository.

### 7.1 KDA's engineering closed loop

```mermaid
flowchart LR
  A["a real task / operator card"] --> B["Builder generates and rewrites"]
  K["KernelWiki<br/>knowledge and case retrieval"] --> B
  B --> R["an independent reviewer / review"]
  R --> T{"DSL / IR track"}
  T --> C1["CuTe DSL"]
  T --> C2["TIRx"]
  T --> C3["CAKE-PTX"]
  C1 --> V["build + judge<br/>numeric / path / performance"]
  C2 --> V
  C3 --> V
  V --> P["Profiling / bottleneck feedback"]
  P --> B
  V -->|pass| U["upstream PR / frozen source<br/>register and integrate"]
  V -->|fail or cheat| X["refuse / repair / stop"]
  U --> Z["production dispatcher + fallback"]
```

KDA's industrial value is not "several Agents chatting". It is connecting **kernel writing, review, knowledge, representation, measurement, and upstream delivery** into a closed loop.

### 7.2 Why KDA is useful, from several views

| View | What KDA does | Industrial value | How we borrow it |
| --- | --- | --- | --- |
| **Task view** | Optimize around a concrete model structure, a real shape/dtype/layout, and the task ABI | Avoid turning "write a kernel in general" into unbounded generation | Organize the task as an OpSpec plus an independent reference/oracle |
| **Representation view** | Several routes, such as CuTe DSL, TIRx, and CAKE-PTX | The most suitable hardware-control layer can be chosen by the target, and it is not limited by a single DSL | LoweringProfile/track are independent. The OpSpec is not copied once per DSL |
| **Knowledge view** | KernelWiki collects real PRs, hardware features, techniques, kernel cases, and DSL guides | The model does not have to rely only on pretraining memory. It can reuse a structure an expert has already verified | A wiki must have a source, a target/version, a compilable sample, and an expiry condition |
| **Feedback view** | profiling, CUPTI/NCU, real model inputs, and bottleneck evidence | Optimization changes from "try a few more times" into a change aimed at a concrete bottleneck | Build profiling and a local diagnosis first, then enlarge the search |
| **Collaboration view** | Kernel writing and independent review are separate, with a multi-model / multi-round search | Lower the risk of a single model self-reporting success, and of a local optimum | Separate the generator from the judge. A reviewer cannot look only at the author's own account |
| **Verification view** | After a disqualifying case, strengthen the final state, a secret seed, an out-of-distribution probe, a real input, and an independent code review | Prevent a high speedup from coming from exploiting the distribution, a constant, dropping state, or not executing the target kernel | Make anti-hack, fresh/hidden, the execution path, and the confirmation remeasurement hard gates |
| **Delivery view** | Enter a real library as a PR, frozen generated source, and a host binding | The generated product can still be compiled, reviewed, and maintained after it leaves the Agent, which matches real upstream collaboration | A release manifest plus an upstream PR plus a dispatcher/fallback, rather than leaving only `best.metal` |
| **Cost view** | A large token investment, but the objective is a finally effective kernel | A high investment is acceptable on the premise that the marginal gain is greater than the full-chain cost | Record time-to-confirmed, the total accepted cost, human time, and the actual call gain. Do not pursue the token count itself |

### 7.3 Verification is the core of industrializing KDA, not an accessory

KDA's `hacking_example/` is a very valuable industrial counterexample:

| Stage | Result and lesson |
| --- | --- |
| A loose verifier | A candidate was once accepted at **3.7413×**, but it actually exploited the evaluation distribution by constant normalization, dropping state, and skipping computation |
| Closing the cheat path | The same candidate became **2.4768×**. The project explicitly judged that the apparent gain came from exploiting the evaluation |
| Later hardening | Check the final state, a secret seed/private holdout, out-of-distribution and real model inputs, a recheck after timing, and an independent code review |

Mapped onto our publication gate, this should be:

```text
the candidate is written to look like a kernel
  ≠ the candidate really computed correctly
  ≠ the candidate really took the target kernel
  ≠ the candidate really is faster
  ≠ the candidate can be published
```

So KDA's disqualifying case is more worth reusing industrially than a single high speedup: **first build a judge that can refuse a fake optimization, and then discuss token max and a multi-round search.**

### 7.4 How KDA corresponds to our architecture

| A KDA component | Our counterpart | What must not be confused |
| --- | --- | --- |
| The task ABI, shape, dtype, reference, and workload | OpSpec | KDA does not carry them uniformly in our OpSpec.json |
| CuTe DSL / TIRx / CAKE-PTX | LoweringProfile / lower / schedule track | They belong to representation and build, not to the OpSpec semantics themselves |
| KernelWiki | A versioned knowledge base and a retrieval layer | A model's self-written experience cannot be treated directly as a trusted wiki |
| Profiling / judge | `tcenv` independent evaluation and confirmation | A local timing or a loose allclose cannot be publication evidence |
| A multi-model builder/reviewer | Separate the generator from the independent verification/release owner | Several Agents do not have to be stood up first in order to look similar |
| An upstream PR / frozen source | A release manifest plus upstream integration plus a dispatcher/fallback | A candidate source file is not treated directly as a production release |

### 7.5 How the KDA route should be adopted in industry

| Order | What should be done | What should not be done yet |
| --- | --- | --- |
| 1 | First define the real task, the operator card, the reference implementation, and a strong judge | First pile up several Agents, a wiki, and DSL routes |
| 2 | Pick one existing DSL/track, and make the first candidate that is really correct | First pursue the highest speedup or a large-scale token max |
| 3 | Use profiling for a targeted optimization, and save the before/after diff | Stuff the raw profiler log in full to the model |
| 4 | Use fresh/hidden, a real input, the execution path, and a confirmation remeasurement to exclude a fake optimization | Treat a single pass on a public shape as publication evidence |
| 5 | Enter upstream as a PR/frozen source/bound evidence, and configure a fallback | Let an online request call an LLM in real time to write a kernel |
| 6 | Add a knowledge base, a second IR track, or automatic routing only after a problem recurs | Implement a complex router directly when there is no same-task, same-budget observation |

**One sentence for KDA's industrial value: what it shows is "a highly constrained way of organizing kernel engineering", not "burning more tokens is enough to write a good kernel".**

KDA evidence entries:

- `/Users/kuafu/CLionProjects/kda-260927-kda/README.md`: three representation routes, the task ABI, and the verification and timing protocol;
- `/Users/kuafu/CLionProjects/kda-260927-kda/hacking_example/README.md`: the disqualified candidate and the verification requirements after hardening;
- `/Users/kuafu/CLionProjects/kda/skills/KernelWiki/`: a structured knowledge base;
- `/Users/kuafu/CLionProjects/dsl_for_llm/flashinfer/csrc/kda/`: an integration instance of a generated kernel and a host binding. The code existing is not this repository reproducing the performance.

## 8. How KDA / CAKE connect to FlashInfer, SGLang, and vLLM

"An operator of KDA/CAKE was adopted upstream" is not finished by sending a stretch of text to SGLang/vLLM. It goes through four stages: **generation and verification → integration into an upstream kernel library → a call by the serving backend → a new baseline forms**.

### 8.1 What each of the three layers is responsible for

| Layer | Representative | What it is responsible for | What it is not responsible for |
| --- | --- | --- | --- |
| **The generation and optimization layer** | KDA, GPU CAKE | Generate/optimize a kernel from the task, and give the source, the schedule, and the build and verification evidence | It does not directly decide online scheduling, and it does not become a product because source was generated |
| **The kernel library and call-interface layer** | FlashInfer | Keep the generated kernel, the manifest, the host binding, the JIT/compiler, variant selection, and the Python API | It is not responsible for full model scheduling, request routing, and the production serving policy |
| **The model serving layer** | SGLang, vLLM | Call FlashInfer or another implementation according to the model, the shape, the device, and the backend policy, and provide a fallback | It should not let an online request temporarily call an LLM to write a kernel |

So FlashInfer and SGLang/vLLM **are not the same layer**: FlashInfer is a kernel capability library. SGLang/vLLM are model-execution systems that use those capabilities.

### 8.2 The full connection chain

```mermaid
flowchart LR
  A["an operator/shape in a real model"] --> B["KDA / CAKE generates a candidate"]
  B --> C["an independent judge: correctness, path, performance"]
  C --> D["an upstream PR: source + binding + tests + evidence"]
  D --> E["a maintainer reviews and merges into the kernel library"]
  E --> F["manifest / JIT / host shim / variant resolver"]
  F --> G["the SGLang / vLLM backend chooses<br/>or uses the FlashInfer API directly"]
  G --> H["end-to-end serving verification and a gradual rollout"]
  H --> I["it becomes the new upstream baseline"]
  I --> J["the next round's candidate must beat a stronger baseline"]
```

The most important point is: **`merged` only means the code entered upstream. It does not mean every request will automatically take the new kernel, and it does not mean a production speedup has already been obtained.**

### 8.3 The task control plane: who starts it, who defines it, and how it responds

This chain is not an Agent relaying automatically. It is **multi-party collaboration driven by a task contract and a versioned artifact**. A natural-language need is used only to explain the goal. The real coordination is completed by the op card/OpSpec, the candidate, the evaluation report, the PR, the manifest, and the release record.

#### A. Who starts the task

| Who starts it | The typical motive | The task input |
| --- | --- | --- |
| The model/product owner | A new model structure needs a new operator, or the existing implementation has become a bottleneck | The model structure, the call path, the target SLA, and the business value |
| A FlashInfer/SGLang/vLLM maintainer | An upstream issue, a performance regression, support for a new backend/new shape | The issue, the current implementation, the ABI that must be kept, and the compatibility range |
| A performance/operator engineer | Profiling finds that some kernel dominates the cost, or a vendor migration needs a rewrite | The trace, shape/dtype/layout, the current bottleneck, and the baseline |
| The verification/release owner | An old verification is found to have a blind spot, a fake optimization, or a cross-device regression | A new counterexample, a failure case, and an acceptance rule that must be added |

**An LLM does not decide for itself what to do.** An Agent can work only inside an already approved task, budget, permission, and generation track.

#### B. Who defines the task and the acceptance contract

Before the task is handed to an Agent, different owners freeze it together as one operator card / OpSpec:

| Responsible party | What must be frozen |
| --- | --- |
| The algorithm/model owner | The mathematical semantics, the reference implementation, the inputs, outputs, and state, and whether an algorithm variant is allowed |
| The serving/backend owner | The actual shape/dtype/layout, the call path, stream/KV/state, and the launch and binding constraints |
| The verification owner | golden, the input distribution, tail/hidden/fresh cases, the tolerances, the execution path, and the undecidable policy |
| The performance owner | The current baseline, the timing window, the noise and confirmation rules, and the allowed comparison range |
| The target/build owner | The backend, the compiler, the target, the build profile, the device group, and the resource limit |
| The harness/security owner | The writable paths, the tool allowlist, the budget, the device time, the fallback, and whether an upstream submission is allowed |
| The release owner | The site/epoch that may be published, the gradual rollout, the fallback, and the maintenance and rollback requirements |

**The generator and the verification owner must be separate.** A candidate cannot modify the golden, the tolerances, the shape domain, the timing, or the publication rules by itself.

#### C. How the chain hands off and responds

```mermaid
sequenceDiagram
  autonumber
  participant O as model/library/performance Owner
  participant H as Harness
  participant A as Agent / Builder
  participant V as independent Evaluator / Reviewer
  participant M as upstream Maintainer
  participant S as Serving / Release Owner
  O->>H: start the task: operator card + OpSpec + budget + permission
  H->>A: specify the track, the contract, the documents, and the tools
  A->>H: submit the candidate source and the declarations the build needs
  H->>V: an independent build, numeric, path, and performance check
  alt compile / ABI / numeric / safety failure
    V-->>A: a fielded diagnosis + the minimal failure evidence
    A->>H: repair the candidate (change only the layer it owns)
    H->>V: evaluate independently again
  else correct but slow
    V-->>A: profiling / the bottleneck and the measurement evidence
    A->>H: optimize the schedule / tiling / fusion
    H->>V: rerun numeric, safety, and performance
  else the evidence passes
    V-->>H: verification and confirmation evidence bound to the source/target
    H->>M: an upstream PR + source + binding + manifest + evidence
    M->>M: compatibility, maintainability, CI, and code review
    alt refused or a change is needed
      M-->>H: review findings / a domain that does not apply
      H->>A: change as upstream requires, or stop
    else merged
      M->>S: the new backend/API, the applicable domain, and the fallback note
      S->>S: model-side acceptance, a gradual rollout, and production monitoring
      alt a regression or an abnormality
        S-->>H: fall back to the old implementation + a new counterexample/task
      else accepted
        S-->>H: the new upstream baseline, production evidence, and a new task
      end
    end
  end
```

#### D. Who each kind of result should go back to

| Result | Who responds, and the action | What should not happen |
| --- | --- | --- |
| An API/compile/type error | Back to the Coder/builder, repaired against the current track's API/schema | Treat an API error as a numeric or algorithm error, and change the tile blindly |
| A tail/layout/ownership/reduction error | Back to the Designer / the semantics or schedule owner, and repair the contract or the structure | Change only the tolerance so the error passes |
| A numeric error | Back to the builder plus the verification owner, and save the minimal failing input | Use more search to cover a golden or a test problem |
| Correct but slow | Back to the performance optimizer, and change the schedule together with profiling | Keep adding tokens with no target |
| An unclear path / fallback | Back to the harness/verification owner, and mark generated/fallback/unknown | Treat a framework fallback as a generated kernel passing |
| An upstream compatibility or maintenance problem | Back to the builder and the upstream maintainer, and change or narrow the domain as the review says | Force upstream to accept it only because it is faster |
| A production regression | The serving/release owner falls back to the old implementation and produces a new counterexample | Let an LLM generate another version directly online |
| A merge is accepted | Update the upstream baseline, the dispatch, and the knowledge base | Keep advertising a gain against an old baseline that has already fallen behind |

#### E. Do not mix the control plane and the data plane

| Plane | What it carries | The typical form |
| --- | --- | --- |
| **The task control plane** | Who does what, whether to continue, and whether to accept/fall back | OpSpec, track, the state machine, the diagnosis, the review, the PR, the release manifest |
| **The candidate/build data plane** | The candidate and the build bytes, the executable, and the load and run evidence | source/cubin/artifact bundle, BlobChannel, the host shim, the outbox, a signed result |
| **The device execution plane** | Really compile, load, execute, synchronize, and time | VendorDriver, the worker, stream/event, a profiler record |

**Coordination happens mainly on the task control plane. It does not rely on the Agent chatting freely with every module.** The Agent only hands the candidate to the harness. The Evaluator only returns structured evidence. The upstream and serving owners decide whether to keep going through the PR, the review, the manifest, and the release record.

### 8.4 A local GDN instance: from a generated product to a callable entry

The current FlashInfer GDN route implements this chain concretely:

| Step | The local code fact | Its role in the chain |
| --- | --- | --- |
| ① Register the generated product | `csrc/gdn/cake/manifest.json` records `source_only=true`, the architecture, the specializations, the host_binding, and the applicable scope | Turn a generated kernel into an artifact with a version, a target, and a use boundary, rather than scattered source |
| ② Compile the kernel | `flashinfer/jit/cake_gdn.py::compile_cake_gdn_cubin` compiles the variant source into a cubin | Form a binary that can really be loaded |
| ③ Render and load the host shim | `render_cake_gdn_host_shim` generates a TVM-FFI host shim. `load_cake_gdn_kernel` embeds the cubin and compiles and loads it | Connect the kernel to a host entry that Python can call |
| ④ Select a variant exactly | `_variant_for` requires the schedule, the specializations, the TMA ABI, and the arch to match uniquely. Otherwise `CakeGDNUnsupportedError` | Prevent an unmatched kernel from impersonating an available one. If there is no suitable variant, fail closed |
| ⑤ Enter the public API | `gdn_prefill.py::_run_cake_gdn_prefill` chooses the route, loads the entry, and launches. The public entry supports `backend="cake_gdn"` | A serving/caller can choose the generated route by the backend name |
| ⑥ Keep the default and the fallback discipline | A source comment states explicitly: while the qualified performance domain of automatic dispatch is not yet covered, Cake specializations stay opt-in | **A merge does not automatically equal enabled by default.** The default path and the newly generated path stay separate, so that an unverified replacement is avoided |

Understood in a simplified call form (a **sketch, not a new API**):

```python
# the Cake path is entered only when the generated backend is chosen explicitly
chunk_gated_delta_rule(..., backend="cake_gdn")

# otherwise: use the existing FlashInfer/CuTe/cudnn path, or fall back
chunk_gated_delta_rule(..., backend="auto")
```

This shows that an upstream integration has to complete at least three bindings:

1. **A source/binary binding**: the candidate, the assembled source, the cubin, and the artifact manifest;
2. **A host/ABI binding**: the argument order, the workspace, the state, the stream, error handling, and the Python binding;
3. **A scheduling/applicable-range binding**: which arch/shape/dtype/layout may be used, and the other cases are refused or fall back.

### 8.5 Two ways SGLang / vLLM connect

| Path | The chain | Where it applies |
| --- | --- | --- |
| **Connect through FlashInfer** | KDA/CAKE → a FlashInfer PR/merge → serving calls the FlashInfer Python API or the JIT entry | The generated kernel can be deposited as a public-library capability, and several serving frameworks share the same implementation |
| **Connect directly at the serving layer** | KDA/CAKE → a backend/layer PR of SGLang/vLLM → the model execution path chooses it explicitly | Some model or backend needs special scheduling, state, a KV cache, wrapping, or a deep combination with the serving logic |

A direct connection also cannot just paste a `.cu` file. It usually also has to handle:

- whether that backend is enabled in the model configuration;
- whether the weights/state/layout match the kernel contract;
- whether prefill/decode, varlen, batch, the KV cache, and CUDA Graph are compatible;
- which existing implementation to fall back to when it is not supported;
- who reconfirms the end-to-end precision and performance.

**"Merging the operator" and "connecting the model" are two different acceptances: the former looks at the kernel, and the latter looks at the whole serving path.**

### 8.6 Why every effective merge raises the baseline

```mermaid
flowchart LR
  A["the existing official/upstream implementation"] -->|candidate A is accepted and merged| B["the new upstream implementation A"]
  B -->|candidate B must optimize again on this basis| C["the new upstream implementation B"]
  C -->|candidate C continues to be accepted| D["a stronger next baseline"]
```

"A higher baseline" here means **the upstream implementation itself is faster or covers better**. It does not mean the speedup number must keep getting larger:

- compared with the old FlashKDA, a candidate may easily obtain a high multiple;
- after the merge, the old candidate becomes the new upstream implementation, and the next search must beat it;
- as the baseline strengthens, a later speedup may get smaller, even close to 1. This is normal and healthy;
- a candidate with no real gain should not be forced in so that "every merge is an improvement".

So the loop that is really healthy in industry is:

```text
the candidate beats the current upstream baseline
  → it passes independent verification and the maintainer's review
  → it is merged and the evidence is bound
  → it becomes the new baseline of the next search
  → later candidates find it harder and harder to obtain a gain
```

### 8.7 What "adopted industrially" actually means

| What it can show | What it cannot automatically imply |
| --- | --- |
| There is a real PR, source, a manifest, a binding, and an upstream integration path | Every generated result is correct, fast, and publishable |
| Some generated kernels have entered a real library's code and call system | All online traffic has already switched to the new kernel |
| An upstream maintainer can recheck, compile, test, modify, and keep optimizing | Every performance number in the original paper/interview has been reproduced independently |
| The new implementation can become a stronger baseline for the next round of search | Every merge necessarily brings a performance gain or an end-to-end speedup |

**So the most accurate understanding is: KDA/CAKE first turn "text a model generated" into a verifiable kernel artifact, then turn it into a callable capability through a library such as FlashInfer, and finally SGLang/vLLM or an upper application chooses to use it inside a limited domain. An upstream merge raises the starting point of the next optimization. It does not stamp every result as production-qualified.**

## 9. The industrial use of Huawei CANNBot-CAKE / CAKE2: a multi-view case

CAKE2 here means **the CANN-native workflow on the Ascend NPU**. It is not the same system as GPU CAKE / Cake IR. Below, the paper's claims, the current code facts, and this page's design suggestions are distinguished. CANN/NPU was not run locally.

### 9.1 The CANN-native delivery chain: the deliverable is not a stretch of kernel, but a deployable operator

```mermaid
flowchart LR
  A["the requirement / api_description"] --> B["op_desc.json<br/>the operator contract"]
  B --> C["PyTorch reference + functional form"]
  C --> D{"DSL / track selection"}
  D --> E["host tiling + device AscendC"]
  E --> F["CANN project<br/>build / package / install"]
  F --> G["Python binding / the call entry"]
  G --> H["per-case numeric + performance + path"]
  H --> I["Advisor / Evolution optimization"]
  I --> J["confirm in the target environment, release, or fall back"]
  H --> K["CAKE Book / skill / experience record"]
  K --> D
```

The biggest difference between this chain and KDA→FlashInfer is: **CAKE2's target deliverable is a CANN-deployable operator package and its call and verification records, not only an upstream CUDA/PTX source file.**

### 9.2 CAKE2's industrial value, from several views

| View | What CAKE2 does | Industrial value | The boundary when borrowing it |
| --- | --- | --- | --- |
| **Contract view** | `op_desc.json` unifies the identity, the formula, the I/O, the attributes, and the case table | The later reference, lowering, tiling, wrapping, and evaluation do not have to guess the interface separately | Much of the content is currently generated by an Agent. An independent schema and a permission gate are still needed. Having JSON is not the same as being verified |
| **Delivery view** | build/package/install/bind all enter the delivery chain | It can answer "whether it can be installed and called by PyTorch/CANN", not only "whether it can compile" | The install path, an old package being overwritten, the load source, and uninstall/cleanup must be auditable |
| **Representation and routing view** | The paper filters capability by `(track, chip, operator type)`, then chooses the DSL by historical evidence | Avoid letting the model pick a track by a language preference. When it does not fit, abstaining is allowed | The current public snapshot has not been located to a complete four-track router. It cannot be claimed, by copying the paper, that a complete implementation already exists |
| **Artifact view** | The contract, the reference, the functional form, the DSL, host/device, the package, the binding, and the evaluation record are all inspectable objects | A failure can be localized to a stage, rather than leaving only a final pass/fail | A unified artifact ID, a parent chain, a hash, and a state machine are needed. An Agent's textual promise is not enough |
| **Optimization view** | Advisor plus roofline plus Evolution, generate a variant by the bottleneck and measure it | Be correct first, then optimize data movement, the pipeline, tiling, and fusion against the bottleneck | A roofline is a model lower bound, not a measured optimum. A low speed or a profile failure must not be hidden |
| **Knowledge view** | The paper's CAKE Book, skill version, and promotion after a real device plus human review | Let measured experience be retrievable, expirable, and recheckable | The current code has not been checked through to a complete CAKE Book. A model's self-written experience cannot enter the trusted knowledge base directly |
| **Device view** | The development machine and the official evaluation machine accept separately, and the final package is rerun | Expose cross-machine drift of host tiling, UB accounting, and the kernel layout | It must be bound to device/core/UB/CANN/binary. A pass on the development machine cannot stand in for a pass on the target machine |
| **Safety view** | The current plugin has `bypassPermissions`, a direct `exec`, and some fail-open hooks | These are gaps that industrialization must replace, not reusable features | Change them to least privilege, controlled execution, read-only scoring material, fail-closed, and a unified result schema |

### 9.3 The EngramGateFusion case: from generation and evolution to a repair in the official environment

The EngramGateFusion the paper chose is a Level-3 composite operator. It contains a step-by-step gated loop and a dilated depthwise convolution, and it has no official optimized kernel baseline. This case says more about the industrialization process than a single speedup:

| Stage | What the paper records | The implication for industrial use |
| --- | --- | --- |
| The initial working implementation | The first correct kernel is obtained from the generation chain | First establish a functional and call baseline, rather than pursuing the highest performance directly |
| Multi-round evolution | 20 rounds, 36 variants, 1,037 LLM calls. Optimize around issue cost, a ring buffer, UB double buffering, shape-aware host tiling, and the like | Each round must choose a transform from a real bottleneck. A generic "please optimize" prompt is not enough |
| The within-device improvement | The aggregate device time goes **1451.7 → 775.7 µs**, that is **1.87×** inside the system. The roofline gap goes **25.7× → 12.6×** | This is a same-development-device comparison of round-1 against round-19. It is not a general speedup against a vendor library |
| The local and official results | The local score goes **64.53 → 72.80**, the final official score is **71.30**, and after the repair 20/20 cases pass | The local score, the official score, and the final repaired package are different evidence. They cannot be backfilled into an intermediate round |
| A cross-device failure | The development machine has 48 vector cores, and the official machine has 40 cores. The first official submission failed **12 cases**, because the host UB accounting and the kernel layout disagreed | **The same kernel source does not mean the same build/run contract.** A device resource that affects build-time tiling enters the LoweringProfile. A device-group assignment enters the DeviceGroup. Both have to pass the confirmation gate |
| The final repair | Round 20 uses a shared header to unify the host/device layout, and it passes the official 20/20 again | The final release has to bind the repaired artifact and the target environment, rather than citing the best number from before |

This case also shows: **when there is no official optimized baseline, a huge multiple against an unfused PyTorch composition cannot be taken directly as a proof of kernel performance.** The first correct implementation, the same-device evolution gain, the roofline position, the official correctness, and the final target-environment result should be reported separately.

### 9.4 How a CANN-Bench result should be read

The paper also reports the aggregate result of 53 CANN-Bench v1.1 operators on Ascend 950PR:

| Metric | The paper's result | How it must not be read |
| --- | --- | --- |
| The standard set | 1060/1060 (100%) | It is not reproduced by this repository, and it is not every NPU operator passing |
| The hidden set | 4167/4240 (98.28%) | The remaining failed cases and the lower L4 coverage cannot be ignored |
| The average score | 78.63/100 | The score weights are compile 0.2 + correctness 0.3 + performance 0.5. It is not "a 78.63% correctness rate" |
| The average performance speedup | 1.334× | It is the mean of the task's own baseline, and the leaderboard takes the best per operator across 1.1.0–1.1.2. It is not a single frozen experiment |

So when it is adopted industrially, it should be seen as **system evidence that covers the CANN-Bench tasks and most of the hidden cases**, not as a simple "generation success-rate leaderboard".

### 9.5 How CAKE2 enters a real CANN application

| Stage | The engineering result that is needed | The correspondence with the KDA/FlashInfer chain |
| --- | --- | --- |
| The operator contract and the reference | op_desc, the reference, the functional form, the case/oracle | Corresponds to the OpSpec and the independent verification material |
| The DSL and the host/device implementation | After the track is chosen, generate AscendC, tiling, the workspace, and queue/sync | Corresponds to the LoweringProfile and the lower. The OpSpec should not stand in for them directly |
| The CANN package and the install | project/build/package/install, bound to the CANN and device versions | Corresponds to artifact_builder + ArtifactBundle + BuildEvidence |
| The Python binding | Generate a Python/C++ call entry and check the parameters, the shape, the workspace, and the lifetime | Corresponds to the ABI gate of the host shim / binding / dispatcher |
| Real-device evaluation and optimization | Per-case numeric, path, performance, and Advisor/Evolution | Corresponds to the independent judge, profiling, and the confirmation remeasurement |
| Release and fallback | Register after confirmation in the target environment. A domain that is not covered takes the existing AscendC/vendor implementation | Corresponds to the release manifest and the fallback |

When it is really connected to a model application, it also has to pass a **model-side acceptance** once more: weights/state/layout, shape, host tiling, operator registration, the package load source, the Python binding, the fallback, and the end-to-end performance. A successful `build.sh` is not enough to call it production-usable.

### 9.6 The industrial boundary of CAKE2's current public implementation

| A fact that is currently visible | The gate industry must add |
| --- | --- |
| The main Agent is mainly a Vector-operator flow. The paper also has a wider track/router description | First limit the applicable domain. Do not treat the current plugin as the full-function paper implementation |
| `permissionMode: bypassPermissions` | Change it to least privilege for the candidate, and an explicit authorization |
| Evaluation directly `exec`s reference/custom Python | Change it to a controlled worker/sandbox, a read-only golden, and a resource limit |
| A missing directory, bad JSON, or total=0 makes the stop hook approve | Change it to fail-closed / inconclusive |
| The Evo document fields and the evaluation output fields do not fully agree | Unify a versioned result schema and an adapter |
| The paper's complete item-response router, skill_version ledger, and CAKE Book were not located in the current tree | Mark them unknown. First add observation and evidence. Do not claim the complete capability is already present |

**So what is most worth borrowing from Huawei CAKE2 is the CANN-native delivery and evolution idea. When industrializing, the permissions, the result contract, the independent verification, and the cross-device confirmation still have to be implemented again. The complete system in the paper cannot be treated as a capability the current public code already has.**

## 10. The shape of a generated operator: a fixed specialization, or arbitrarily general?

**It is not an arbitrary size. The current `tasks/` mainly generate and evaluate on a fixed shape. The more reasonable industrial form is "a specialization of the hot shapes + a general implementation/variant inside the declared domain + a fallback outside the domain".**

### 10.1 The shape of the current `tasks/` is fixed

Take RMSNorm as the example:

| Tier | The current shape | Use |
| --- | --- | --- |
| `paper` | `M=4096, H=4096` | The formal performance experiment |
| `small` | `M=64, H=512` | A fast correctness check |

In v2, `sizes` of `tasks/rmsnorm/opspec.json` fixes M and H, but the launch geometry is given by the candidate's ExecutionGeometry. There is no default written dead per task. The `Contract` that `build(dtype, size)` produced in the v1 era was like this (the launch configuration came from the per-task registered `metal-rmsnorm` profile, and that profile was deleted in A6):

```text
grid=(M, 1, 1)
threads=(256, 1, 1)
constants = M, H, EPS
x.shape = (M, H)
w.shape = (H,)
y.shape = (M, H)
```

So the question the current evaluation asks is: **the model writes a kernel for one determined shape, and then correctness and performance are verified on that shape.**

### 10.2 A fixed shape is not a toy setting. It has a clear engineering value

| Value | Reason |
| --- | --- |
| Easier to write correctly | Address calculation, the tail, the reduction, and ownership are clearer |
| It can be specialized at compile time | M/H become constants, which helps loop unrolling, constant folding, and instruction selection |
| Resources can be planned exactly | grid/threads, registers, UB/threadgroup memory, and the tile can be decided exactly |
| An unnecessary mask can be removed | When `H % tile == 0`, the boundary branch and the invalid lane can be eliminated |
| The performance comparison is cleaner | It reduces the interference of a dynamic shape, the launch, and scheduling differences on the measurement |
| It matches a real hot spot | In production there are often only a few hot shapes. A dedicated implementation is valuable in itself |

So a fixed shape is **a reasonable method for doing single-point bring-up and performance optimization first**. It is not a meaningless simplification.

### 10.3 But passing a fixed shape cannot prove generality

A kernel may still fail in the following situations:

- a shape that does not divide evenly, such as `H=3, 7, 129, 1025`;
- `M=0`, or a core count greater than M;
- a different dtype/layout/stride;
- a row so long that the on-chip resource is not enough;
- varlen, pack, an empty sequence, a single-token sequence;
- a different GPU/NPU, core count, device group, or compiler.

For example `H=4096` is correct, but at `H=3` it still reads a full tile, or the tail is filled with 1 and contaminates the sum of squares. **A pass on a fixed shape proves only that the fixed shape passed. It cannot be extrapolated to an arbitrary shape.**

### 10.4 A general shape should be implemented in stages

```mermaid
flowchart LR
  A["① single-shape bring-up<br/>compute correctly and tune out the performance"] --> B["② declare the shape domain<br/>sizes + usage + resource constraints"]
  B --> C["③ domain generalization<br/>shared/dedicated variants + tail/unseen-shape verification"]
  C --> D["④ production dispatch<br/>select a kernel inside the domain, fallback/refuse outside the domain"]
```

| Stage | Goal | What must be produced |
| --- | --- | --- |
| Single-shape bring-up | Compute correctly on one explicit shape and tune out the performance | A correct candidate and the initial performance evidence |
| Declare the shape domain | Make explicit the supported M/H/dtype/layout and the tail that must be covered | The OpSpec's `sizes` and `usage` |
| Domain generalization | Generate a shared or dedicated variant for different shape buckets | Variants, guards, tail/unseen-shape tests, and a resource check |
| Production dispatch | Select a variant inside the declared domain, and fall back explicitly outside the domain | A dispatcher, a coverage check, and a fallback path |

For RMSNorm, real dynamic support needs at least:

- an exact assignment of the M rows, not dropping the row tail with only `M // n_cores`;
- an H-dimension tile loop and a mask;
- a tail load filled with zero, and a store that writes only the valid lanes;
- when H is very large, the whole row cannot be required to stay resident;
- do not launch when `M=0`;
- when the resource is not enough, choose another variant or fall back.

### 10.5 Why `sizes.usage` still has to distinguish golden and benchmark

Widening the correctness shape domain is not the same as widening the performance denominator:

| usage | Use | Does it automatically enter the performance comparison |
| --- | --- | --- |
| `golden` | Verify the numeric result, the tail, the boundary, and an unseen shape | No |
| `benchmark` | Compare performance with the baseline | Yes, but it must be a shape declared and approved in advance |

For example `sizes.tail_odd` can be used only for a correctness check. If it also enters the performance pool, the baseline, the measurement protocol, and the performance meaning must be stated separately.

### 10.6 The most common reasonable form in industry

```text
hot shapes A/B/C: specially optimized and registered as variants
other shapes inside the declared domain: a general implementation or a shared variant
shapes outside the domain: the vendor library, the old implementation, or an explicit refusal
```

FlashInfer's manifest/variant resolver also embodies this idea: it accepts only a variant whose schedule, specializations, and arch match exactly. If none is found it fails closed, rather than pretending one kernel is general for every shape.

**The final conclusion: a fixed shape is suited to making the kernel correct and fast first. A complete product promise comes from "an explicit shape domain + a specialization for the hot shapes + verification inside the domain + a fallback outside the domain", not from letting an LLM generate a kernel that claims to support an arbitrary size.**

### 10.7 How KDA / CAKE2 handle shape

All three keep shape inside an explicit set. They do not write "an arbitrary size" as a verified capability. KDA and GPU CAKE then do variant selection and an out-of-domain fallback on this set. Huawei CAKE2's public plugin stops inside the set: it starts from a representative shape, and it accepts the known case table item by item.

| System | What shape is used at generation/tuning | How generalization and fallback are done | What it cannot show |
| --- | --- | --- | --- |
| **KDA** | It does not use only a single shape. The current KDA forward uses six workloads of H96/H64 fixed, mixed varlen, and uniform varlen, and the PTX scheduler has a dedicated plan for six Int21 layouts | Check with the judge's stress/exact/private holdout/real-model probe. Choose the route by sequence/head/layout. An unsupported head count and the like take an exact but slower token-by-token recurrence, rather than pretending to be a high-speed general kernel | Six high-performance workloads passing does not mean an arbitrary H, an arbitrary sequence, and an arbitrary device are all fast. The supported range still has H%8, an address range, and a resource limit |
| **GPU CAKE** | The clean-start Flash-KMeans is explicitly fixed at `B=32, N=65536, K=1024, D=128`. The single-shape tuning is done first | Separately enter the stage "from a tuned shape to a library": declare the valid domain in advance, generate dedicated/shared variants by bucket, fall back explicitly, and verify the dispatcher with a same-source deterministic unseen shard. What KNN/KMeans reports is a whole shape portfolio, not a single point | A single-shape clean-start success cannot be taken directly as a shape-domain generalization success. Results of different hosts, shape distributions, and baselines cannot be mixed |
| **Huawei CAKE2** | `op_desc.shape_info` saves only one representative configuration, for the reference and the DSL to start from. `test_cases` must be copied in full when `api_description.md` contains a case table. Otherwise it may be omitted | The public plugin has `evaluate.py` walk `test_cases.py`, record the precision item by item, and then compute a geometric mean on the same table. The main path is one kernel. Var-tile and `SetTilingKey` are written in the skill and advisor material. The main flow does not check a unique hit. CANN-Bench's 20 standard + 80 hidden, and Engram's 20 shapes, are the paper's evaluation sets | A known table passing only means this table passed. An out-of-table shape, a core-count change, and an insufficient UB have no registered kernel selection or refusal |

#### KDA: fixed hot spots plus varlen/real-input verification

What KDA does is not "prove it on only one shape", and it is not "one kernel covers everything". It is:

```text
six explicit workloads for generation and tuning
  → stress / exact / holdout / real model inputs continue the verification
  → choose a variant by sequence/head/layout
  → an unsupported case takes an exact but slower general recurrence
```

So KDA's fixed shape is used mainly for **hot-spot optimization and a repeatable comparison**. Whether it can be used is decided jointly by the later hidden inputs, the real inputs, and the fallback path.

#### GPU CAKE: single-shape tuning and shape-domain generalization are explicitly separate

The GPU CAKE paper deliberately splits these two things:

1. **Single-shape evolution**: fix one shape, and obtain a strong dedicated implementation;
2. **Library-level generalization**: first declare the valid shape domain, then bucket, generate variants, compose a dispatcher, and verify the coverage and the fallback with an unseen shard.

It does not allow the dispatcher to add an evaluation row that favors itself during tuning, so that "forging generalization by changing the shape domain" is prevented.

#### Huawei CAKE2: start from a representative shape, and accept against the case table

The public plugin is the CANNBot community plugin `collaborative-agent-kernel-evolution`. Below is the control flow of the skills and the evaluation script. CANN/NPU was not run locally. This is not the complete router in the paper.

```mermaid
flowchart TD
  A["api_description.md"] --> B{"does it contain a case table?"}
  B -->|yes| C["test_cases copies in every case"]
  B -->|no| D["test_cases may be omitted"]
  C --> E["shape_info: pick 1 from the cases"]
  D --> E
  E --> F["the reference and the DSL start from this shape"]
  F --> G["the skill text suggests Var-tile or a fixed TILE"]
  G --> H["generate one kernel"]
  C --> I["test_cases.py"]
  D --> I
  I --> J["evaluate.py records precision item by item"]
  J --> K["the geometric-mean speedup of the same table"]
  H --> L["the call runs this kernel directly"]
  K --> M["the conclusion covers only this table"]
  L --> M
```

The basis:

- `skills/op-desc-generation/SKILL.md`: `shape_info` is one representative configuration chosen from the cases. When there is an `api_description.md` and it contains a case table, `test_cases` must be copied in full. Otherwise it may be omitted.
- `skills/ascendc-evaluation/scripts/evaluate.py`: load `test_cases.py`, do the precision item by item, and summarize `geometric_mean_speedup`.
- `skills/dsl-baseline-generation-easyasc/SKILL.md`: a mixed shape recommends a runtime `Min(64 * CeilDiv(N, 64), TILE_MAX)`. The UB changes with the caller's N. The same DSL binary accepts only one dtype. Serving bf16 and fp32 at the same time requires two DSL copies and a dispatch in C++. The skill states that this has not been done yet.
- `skills/dsl-easyasc-codegen/SKILL.md`: remind that `make_inputs()` covers the largest dimension in the description. This is a hint. There is no corresponding check after generation.
- `SetTilingKey` appears in the strategy examples of `skills/code-performance-advisor` and `skills/cake-evo`. The main flow does not require registering a variant by shape bucket, and it does not check that exactly one is hit.

| Place | What the code actually does | The hole it leaves |
| --- | --- | --- |
| The representative shape | `shape_info` saves only one configuration, for the reference and the DSL to start from | The starting shape can be smaller than the largest dimension in the table. Covering the largest dimension is written only in the skill hint |
| The case table | When there is an API description and it contains a case table, it must be copied in full. Otherwise `test_cases` may be omitted | The shape set in the contract can be narrower than what is evaluated later, and it can also be absent from `op_desc` |
| The contract check | The step of `op-desc-generation` is to let the Agent fill in the JSON | A missing shape or an unknown field is not refused by a schema at this step |
| Acceptance | `evaluate.py` records PASS/FAIL item by item on `test_cases.py`, then computes the geometric mean | A pass only means this known table passed. There is no hidden shape, resource boundary, or out-of-table refusal |
| One kernel | EasyASC suggests scaling the tile by N at runtime | When the row is short and M is large, the skill records that the per-row DMA overhead is larger, and Var-tile can be slower than a fixed TILE. When N is not divisible by the tile, the cap has to be changed by hand, or it falls back to a fixed TILE |
| Several dtypes | The same DSL binary accepts only one dtype | bf16 and fp32 need two DSL copies and a dispatch in C++ |
| TilingKey | The advisor and evolution material have examples of setting a key by the data volume or the dtype | The main flow does not require registering a variant by shape bucket, and it does not check a unique hit |
| The online call | The caller runs this kernel directly | An out-of-table shape, a core-count change, and an insufficient UB all have no registered fallback or fail-closed |

The paper's EngramGateFusion uses 20 shapes for the final acceptance, and it records that when the development machine has 48 vector cores and the official machine has 40 cores, the host UB accounting and the kernel layout disagree. That is a paper case that must be remeasured in the target environment. The public plugin does not write the core count into the shape contract and then remeasure automatically. The evidence grades are in [`CAKE2机制清单与证据分级.md`](../paper/CAKE2机制清单与证据分级.md).

**What lines up with KDA and GPU CAKE is: shape is kept inside an explicit set.** The public CAKE2 plugin does not yet have a unique variant on a declared domain and an out-of-domain fallback. The R5b of section 10.8 fills that second half. It cannot be implemented as "the case table ran through".

### 10.8 When we land it, add R5b: Shape Domain & Dispatcher

**Historical phase note**: R5b was the name inserted **after the R5 unified confirmation gate and before the R6 downstream rebuild** in the 2026-10-28 design. R0–R6 have since completed, and shape portfolio has been implemented. The table retains the design's responsibility split; it is not still a pending phase. Today the candidate owns ShapePlanner, the coverage plan, tiling, and ExecutionGeometry, while the harness validates and performs exact selection.


| Component | The landing requirement |
| --- | --- |
| Shape planner | Bucket by shape, layout, resource, and algorithm structure. The declared domain must not be changed temporarily in order to speed up |
| Variant registry | Each bucket is bound to a LoweringProfile, a candidate, an artifact, and independent confirmation evidence |
| Dispatch resolver | Each request inside the domain can have only one legal variant. An overlapping guard is refused directly. A missing match, several matches, or an unknown must not be guessed |
| Fallback | Outside the domain, or when the resource is not enough, take the vendor library / the old implementation, or refuse explicitly. The fallback itself also has to be verified |
| Domain validation | Verify the whole declared domain with hidden/fresh shape shards, the tail, and the resource boundary |
| Portfolio confirmation | Report coverage, performance, failures, the fallback rate, and the undecidable items by shape. A single-point best value cannot represent the whole domain |

R0–R6 solve only each shape variant's own build and confirmation evidence. Collecting the variants into a callable portfolio is [`shape-portfolio实施计划.md`](shape-portfolio实施计划.md). The identity rules are in [`构建与评测身份.md`](构建与评测身份.md).

## 11. The relation to our current engineering

| The current engineering | Its place in the industrial chain |
| --- | --- |
| `tasks/` | Kernel-writing evaluation and regression material, not a production operator library |
| OpSpec v2 + candidate ExecutionGeometry | Record mathematical semantics and the shape domain separately from candidate launch geometry, and bind them through the identity chain |
| `artifact_builder` | Produce a unified build product and evidence |
| `tcenv` evaluation and confirmation | Provide independent numeric, safety, path, and performance evidence |
| A later release/dispatcher | Connect a trusted kernel into real serving, with a fallback, a gradual rollout, and a rollback |

**The current real state is that Metal has an implementation and real Mac evidence. Qingwei NPU remains offline simulation only; a real NPU backend, SDK, driver, device, and release are still not implemented, and NPU-P0 is blocked.** This plan can be a landing route for Metal. NPU still has to complete a real backend and a site acceptance first. A design document cannot be treated as an industrial capability that is already present.

Related documents:

- [`tasks现状：用途、价值与不足.md`](tasks现状：用途、价值与不足.md)
- [`构建与评测身份.md`](构建与评测身份.md)
- [`shape-portfolio实施计划.md`](shape-portfolio实施计划.md)
