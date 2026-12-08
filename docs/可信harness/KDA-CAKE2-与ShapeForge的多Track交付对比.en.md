[English](KDA-CAKE2-与ShapeForge的多Track交付对比.en.md) | [简体中文](KDA-CAKE2-与ShapeForge的多Track交付对比.md)

# How one operator can be delivered: a multi-Track comparison of KDA, Ascend CAKE2, and ShapeForge

> **The "current facts" at the front follow the registry. The body is still a preview of the planned completed state, and a placeholder is not a chosen technology.**
>
> The purpose is to separate the uses already accepted in the [multi-DSL, equal Track, and lightweight batch-exploration plan](../架构/多DSL-Track实施计划.md)
> from the goals that are still not done.
>
> - **Current facts**: `msl-single/1`, `msl-bundle/1`, `tilelang-pipeline/2`, and `/3` are available Metal Tracks. `/1` is still `interface_only`. A new run takes the highest available version on the same track id, so TileLang selects `/3`. There is no third DSL, and MT3 Graph has not started. Batch exploration is in `taic/track_explore.py`; r15 is an exploration winner, not a speedup publication. `publication_allowed=false`.
> - **The target completed state below**: assumes that the later Graph and the same-input remeasurement have also been accepted. `dsl-x` and `dsl-y` are only placeholders.
> - **Graph/JIT, a true same-input remeasurement, a cross-Track shape platter, and a real Qingwei NPU Track** are not inside the completed range.
>
> If a goal in this preview is not what you want, change the plan first. Do not write the implementation first.

---

## What to read here, and what the abbreviations mean

Read “current facts” at the front first, then treat the body as a preview of a target completed state. `dsl-x` and `dsl-y` are placeholders, not installed compilers; an exploration winner is not a published speedup.

| Abbreviation or term | One-sentence meaning |
| --- | --- |
| DSL | A domain-specific language, such as dedicated kernel syntax. It answers “how to write” |
| Track | A delivery, validation, build, execution, and evidence route. It answers “how to deliver and judge” |
| `available` | A registry state that a new run can select, backed by evidence for the corresponding capabilities |
| `interface_only` | Interface or source-level capability only; a new run cannot select it as a dispatchable Track |
| MT3 | The Graph phase code in the multi-DSL plan. It is not a third DSL and has not started |
| `r15` | The ID of the MT6 three-Track exploration evidence snapshot, recorded under `track-explore-r15/`; it is not a production search |
| exploration winner | The summary winner across independent Track explorations. It is not a published speed after fresh confirmation |

> Snapshot note: current Track states were checked against `backends/metal/tracks.json` on 2026-11-26. Later Graph/JIT ideas in the body remain plan previews. No record with `publication_allowed=false` may be rewritten as published.

```mermaid
flowchart TB
  R["Track registry"] --> A["msl-single/1<br/>available"]
  R --> B["msl-bundle/1<br/>available"]
  R --> C["tilelang-pipeline/2<br/>available"]
  R --> D["tilelang-pipeline/3<br/>available; selected by a new run"]
  R --> I["tilelang-pipeline/1<br/>interface_only"]
  A --> E["Independent build and run_dir per Track"]
  B --> E
  C --> E
  D --> E
  I --> X["Cannot be selected by a new run"]
  E --> F["Lightweight track-explore summary"]
  F --> G["exploration winner<br/>not a speedup publication"]
```

## 1. After completion, what do we actually want to have

In one sentence:

> **The same operator can let a person or an LLM write candidates in several DSLs separately; each DSL is an equal first-class Track, with its own scheduling and build-and-execute method; after each Track finishes independently, a lightweight script summarizes the results and selects one winning Track.**

The target completed state is:

```text
                         同一道算子
              OpSpec + reference + 统一验收规则
                             │
       ┌───────────────┬─────┴──────┬───────────────┐
       │               │            │               │
 msl-single       msl-bundle      dsl-x           dsl-y
 MSL 单文件       MSL Host+Bundle  DSL X 候选      DSL Y 候选
       │               │            │               │
 MSL 启动几何     MSL + C99 Host   X frontend      Y frontend
       │               │            │               │
 MSL 编译执行     候选 Host 调度   X 调度与构建    Y 调度与构建
       │               │            │               │
       └───────────────┴─────┬──────┴───────────────┘
                             │
                共享 Metal 执行与可信评测底座
                             │
                  各 Track 独立 run_dir/结果
                             │
                 轻量批量脚本汇总、比较、选优
```

This figure has three most important boundaries.

### 1. `msl-bundle` is not a required downstream of every DSL

DSL X does not need to become `msl-bundle` first, and DSL Y does not need to borrow its `host/tiling.c`.

Each can own:

- the form of the candidate source file;
- the frontend/compiler;
- a Host planner or a scheduling mechanism that matches its own form;
- the work list, handoff, and internal lifetime;
- build parameters, cache, and build identity.

A backend generating MSL, AIR, or `.metallib` on Apple GPU does not automatically cancel independence. What really needs to be distinguished is:

```text
是否拥有独立候选级 frontend / 调度语义 / 交付合同 / 构建身份
```

and not "whether MSL bytes appear at the end."

### 2. Independent routes do not mean each brings its own black-box judge

Every Apple GPU Track must still share:

- the Metal buffer lifetime and read-only input protection;
- output/workspace guard and poison;
- the bounded worker;
- fresh-rotation and interleaved baseline/candidate timing;
- CommandBuffer commit/wait and hardware state;
- correctness, build/evaluation identity, fresh confirmation, and the publication rules.

**What is equal is the generation and delivery route. What is unified is the execution audit and the judge.** The shared base cannot be widened into a shared
DSL, a shared Host schedule, a shared ExecutionGeometry, or a shared compile route.

### 3. The final comparison is a lightweight tool, not a new central scheduler

Each Track runs on its own. There is no unified Host Scheduler, DSLs are not merged into one IR pipeline, and
TrackRegistry does not secretly change the route.

```text
Track A 独立跑 → result A ┐
Track B 独立跑 → result B ├→ 轻量汇总脚本 → exploration winner
Track C 独立跑 → result C ┘
```

---

## 2. Current facts and the target completed state

| Capability | Current fact | If the whole plan were finished |
| --- | --- | --- |
| MSL single-file Track | `msl-single` exists | Kept; behavior and evidence are not mixed |
| MSL Host+Device Track | `msl-bundle` exists | Kept; it is only one equal route |
| Non-MSL DSL Track | `tilelang-pipeline/1` is registered as `interface_only` (a new run cannot select it; source-only codegen can execute but has 0 dispatch, no Metal build/dispatch, and cannot be confirmed/published); TileLang has finished the trusted install, identity check, outer source-only isolation probe (6/6 artifacts, 0 dispatch, 4 real negative cases, r1–r4 failures kept) and the MT1b contract/identity/adapter. Current `tilelang-pipeline/2` and `/3` are available. A new run takes the highest available version on the same track id, so it selects `/3`, and can do a Metal build/dispatch. There is no third DSL | Two real DSL Tracks, with an independent frontend, scheduling, and Metal evidence |
| DSL selection | The first round selects only TileLang `0.1.15` (commit `a35f8dd…`, wheel `dcffc9aa…`, install manifest `06f3b0ad…`); Halide is not installed/built, and a third DSL is not added; `/1` is still `interface_only`, and what is available is `/2` and `/3`. MT1b has finished the TileLang-first contract/identity/adapter (then `interface_only`) | MT0 has chosen the concrete name, version, source, and toolchain; the placeholders in this document have been replaced |
| First-phase ExecutionKind | The existing kernel pipeline | Both new DSLs are `kernel_pipeline`, and graph geometry is not forged |
| Host scheduling | Owned by the candidate | Each DSL/candidate continues to own it, and no central planner is built |
| Embedded-DSL isolation | The chosen route is not to change hmz's lower-level Profile; adaptation/static and ordinary CPU verification are done, with no mds write root; the r1 failure and the r2 real outer observed result are both kept and independently reviewed. TileLang's outer source-only probe is really finished (Profile applied, `online=false`, an empty host allowlist, no mds, 0 dispatch, 4 real negative cases), and the r1–r4 failures and the fix chain are kept byte for byte; MT0's source-only probe itself is not a Metal dispatch; after that `/2` and `/3` have Metal evidence, and MT3 Graph has still not started | The control machine outside the sandbox reuses the audited hmz OS fence; ShapeForge manages only attempt/artifact/evidence, and later capability acceptance is entered only after evidence |
| Multi-Track batch tool | `python -m taic.cli track-explore --config` already exists; it runs each Track independently and summarizes, and it is not a speedup publication | There is a lightweight `track-explore` tool that runs item by item and summarizes |
| Multi-instance selection | `track-explore` already does an exploration summary by Track; shape winners of different Tracks are not spliced into a runtime portfolio | Each Track is compared as a whole package, and only one Track is selected at the end |
| Graph/JIT Track | None | **Still a later extension**, and it is not counted in the first-phase completion condition |
| Cross-Track shape platter | None | **Still not done**, and instance winners of different Tracks are not mixed into a runtime portfolio |
| Qingwei NPU | Simulation only | Still simulation only, `simulated=true/publication_allowed=false` |

**Finishing the plan is not "making a general DSL platform that can run anything." It is delivering the explicit, verifiable minimum closed loop above.**

---

## 3. A Track is not a DSL: this distinction still holds after completion

### 3.1 The simplest definition

| Concept | Meaning | Examples |
| --- | --- | --- |
| DSL / IR | What language or representation the candidate writes in | MSL, DSL X, DSL Y |
| Track | How the candidate is delivered, checked, built, executed, and evidenced | `msl-single`, `msl-bundle`, `dsl-x`, `dsl-y` |
| Candidate | One concrete implementation on a Track | An RMSNorm candidate written in DSL X |
| Variant | An implementation inside one candidate for a different input domain | small/large implementations |
| Agent | Who generates or modifies the candidate | A person or an LLM |
| Backend / Target | On what class of device it executes | Apple Metal, Qingwei simulation |
| Harness | The independent judge and the owner of the evidence | correctness, timing, confirmation, publication |

### 3.2 The same DSL can take different Tracks

Current MSL already proves this:

```text
MSL ─→ msl-single：单文件 + 声明式启动几何
MSL ─→ msl-bundle：MSL + C99 Host Program + Geometry Bundle
```

So a Track is not "another name for the language."

### 3.3 Different DSLs can own equal Tracks

The structure after the plan is finished is:

```text
MSL   ─→ msl-single / msl-bundle
DSL X ─→ dsl-x Track
DSL Y ─→ dsl-y Track
```

DSL X/Y do not pass through the contract or adapter of the existing MSL Track. They may reuse the packaging and identity idea of the general
CandidateArtifact/ArtifactBundle, but they do not need to adopt the concrete file format of `msl-bundle`.

### 3.4 `available` does not equal "the whole DSL is fully supported"

Every capability a Track declares must have real evidence.

Uncovered DSL syntax, resources, or ExecutionKind must be returned by the validator as a typed
`unsupported_contract_capability`. It must not wait for a compiler error, a process crash, or let the LLM keep burning rounds to try.

Widening the capability range needs a raised `track_version`. The registry supports:

```text
(track_id, track_version)
```

Several versions coexist: a new run selects an available version, and the old version is kept for frozen reconstruction/resume/replay.

### 3.5 Candidate expressiveness comes before a shared abstraction

The biggest risk of multiple Tracks is not "too many routes." It is pressing every route into the same way of writing in order to reuse an abstraction:

```text
所有 DSL → msl-bundle 的 HostTilingPlan
所有候选 → 现有 GeometryPair
所有执行 → 固定 stage / grid / threads
```

If that is done, there may formally be several Tracks, but the DSL's distinctive graph compilation, automatic tiling, layout
derivation, Device scheduling, persistent state machine, or internal lifetime may be erased, and it becomes harder to produce an excellent kernel.

So the responsibility boundary must be:

```text
Track 自己拥有：
  Candidate Source
  Frontend / Compiler
  Host Scheduler
  Internal ExecutionPlan
  Build / Encode Strategy

Harness 统一要求：
  Frozen Execution Identity
  Declared Buffers / Workspace
  Observable Actual Execution
  Correctness
  Timing Boundary
  Fresh Evidence
```

**The existing GeometryPair is one implementation of `kernel_pipeline`, not a unified ceiling of every Track.** Execution identity should
use a labeled, extensible ExecutionPlan: a kernel route that matches the existing geometry may reuse GeometryPair; a future
other route uses its own real execution plan, and must not forge `stage=1`, `grid=(1,1,1)`, or apply
`msl-bundle`'s HostTilingPlan in order to pass an interface.

| Constraint | Necessary? | Reason |
| --- | --- | --- |
| Inputs and outputs, dtype, read/write permission | Necessary | Otherwise correctness cannot be defined and verified |
| Workspace declaration, guard/span | Necessary | Otherwise memory and state cannot be protected |
| Timing of input-related Host/JIT work | Necessary | Otherwise different routes are not measuring the same thing |
| Bounded worker, timeout reaping | Necessary | It controls runaway execution, and it does not limit algorithm style |
| Actual execution is auditable | Necessary | A self-reported JSON cannot impersonate a hardware fact |
| Must use `msl-bundle` | **Unnecessary and harmful** | It flattens DSL differences |
| Must use the existing HostTilingPlan | **Unnecessary and harmful** | It limits Host scheduling freedom |
| Must use the existing GeometryPair | **Only suitable for a kernel route that matches it** | It cannot become a permanent unified format of every Track |
| Fixed tiling/chunk/stage, a shared Host Scheduler | **Unnecessary and harmful** | It directly limits the exploration space of an excellent kernel |

Implementing only kernel DSLs in the first phase is to control the engineering scope, **not to declare other execution models inferior or forever unsupported**.
The real principle is: a Track freely decides how to make a good kernel, and the Harness decides only whether the result is trustworthy and whether it can be compared fairly.

---

## 4. The four Tracks in the target completed state

| Track | What the candidate author delivers | Who owns the internal route | What is shared |
| --- | --- | --- | --- |
| `msl-single` | One MSL file and a declarative launch geometry | The candidate algorithm, stage, grid/threads | The task, correctness, safety, timing, and evidence |
| `msl-bundle` | MSL, a restricted C99 Host Program, ExecutionGeometry, workspace | The candidate Host planner, work list, handoff, geometry | The same |
| `dsl-x` (placeholder) | DSL X source, its own scheduling/build declaration | The DSL X frontend, candidate scheduling, compile parameters, and lifetime | The same |
| `dsl-y` (placeholder) | DSL Y source, its own scheduling/build declaration | The DSL Y frontend, candidate scheduling, compile parameters, and lifetime | The same |

### 4.1 Two DSLs cannot be only a change of skin

The following do not count as two independent DSL Tracks:

- the same frontend with a changed name;
- a JSON/S-expression file plus simple string concatenation that emits `.metal` and calls itself a new DSL;
- bypassing the existing Python class, but still fully reusing the `msl-bundle` contract and adapter;
- repackaging preserved Triton v1 as a production Track;
- filling the count with a CUDA/CANN route;
- one real Metal DSL plus one Qingwei simulation DSL, claiming two real Metal Tracks are finished.

The backend may generate MSL, but the candidate-level abstraction, the optimization/scheduling semantics, the build identity, and the delivery method must be substantially different.

### 4.2 Host scheduling is not forced to be shared

Public KDA has a similar division of labor:

```text
共享：任务入口、输入输出、benchmark、correctness、晋级规则
独立：各路线 Host planner、缓存、work-list 格式、handoff 和 launch 生命周期
```

ShapeForge's target completed state keeps the same freedom:

```text
msl-single：候选自己的 MSL 与启动几何
msl-bundle：候选自己的 C99 Host Program
DSL X：自己的 frontend 与调度方式
DSL Y：自己的 frontend 与调度方式
```

A Track may provide a general build and execution adapter, but it does not decide LPT, range-cut, chunk, tile, or handoff for the candidate.

> Reading note: on a first pass, you can continue with sections 5–7 and return to sections 4.3–4.4 later. Those two sections are detailed acceptance snapshots for isolation and TileLang; read them when checking the evidence.

### 4.3 Embedded host code is not freedom obtained for free

MT0 distinguishes:

- `declarative`: candidate bytes are parsed/compiled by a trusted frontend;
- `embedded_host_code`: the candidate will be imported/executed as host Python/C++ or similar code.

If the latter has no empirically verified file-write set, network, credential, and subprocess isolation, it can be at most `interface_only`, and cannot be marked
`available`. The current bounded worker is not a complete OS sandbox, and an import/ctypes blacklist cannot replace a sandbox either.

#### Isolation route and failure semantics

The isolation implementation route finally chose **not to modify hmz, and to reuse its lower-level macOS Seatbelt Profile / offline Proxy**, not to maintain
another ShapeForge Seatbelt renderer, and not to fall back to a declarative subset that weakens expressiveness. The trusted driver is run outside the sandbox by hmz uv-tool's
own interpreter, and the project Python does not import hmz across environments; it accepts only a strict attempt/argv, starts
`Proxy(())`, hands the actual proxy port to `Profile(port=...)`, and then starts the rlimit shim
and the candidate through `Profile.command()`. Candidate builds fix `online=false`, and trusted-dependency install/preparation is finished in another stage. `port=None` is not offline,
and the loopback/Unix socket/Mach service boundary also cannot be written as "all local IPC has disappeared."

The old internal-fence `wrap._seatbelted()` would additionally grant per-user `C/mds`. The new path does not call that wrapper at all, so the persistent
write set contains only the attempt/build and non-persistent OS devices, **does not need mds, and does not keep an internal/lower-level dual path**.
ShapeForge keeps its own attempt environment, temporary HOME/cache, read-only inputs/toolchain, rlimit, process-group watchdog,
and artifact/evidence contract; the controlled Python/Clang and their descendants stay inside the same Profile. A missing hmz, interpreter/layout/version/
source/driver/protocol drift, or an unavailable Seatbelt all fail closed with a typed error, and there is no unisolated fallback.

#### Evidence already tested, and the remaining boundary

MT0-isolation-profile first finished adaptation, static/CPU mock, and the ordinary shim/watchdog, then in a new epoch kept the first
`outer_probe_failed` and the second `outer_probe_observed`, and did an independent review of raw, probe corrections, Profile/Proxy, negative controls,
and identity without rerunning the probe. The r2 raw `checks` are actually 18/18; this is not the 17 items in the old text, and it is not a formal
production pass. The observations above of real files/network/credentials/ordinary and `setsid` descendants and artifacts cover only the attack surface that was tested;
loopback/Unix socket/Mach service are not claimed to have all disappeared, and the gap of `setsid` leaving the process group remains. MT0 as a whole is still blocked,
because the second DSL selection and real Metal acceptance are not finished (MT1b's contract/identity/adapter was finished separately, and that does not change this point). The old
[MT0-isolation](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt0-isolation/acceptance.md) is only internal-fence history;
the current evidence is in [MT0-isolation-profile](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt0-isolation-profile/acceptance.md).

### 4.4 The first-round DSL decision: TileLang first, and the source-only probe is finished through the independent-review scope

The user has decided that the first round selects only TileLang, and does not install or build Halide in this round; a second non-MSL DSL is evaluated separately later.
Trusted preparation is finished:

- the macOS arm64 wheel of fixed `tilelang==0.1.15` (upstream commit `a35f8ddf45eba16c21211ec8822d56ce5363036f`, TVM submodule
  `4211874e9e4b8770fd20ad0d98ab80afd1df5028`) and 19 dependency wheels were installed into
  a controlled, auditable staging; each wheel matches the PyPI release sha256, and license/dependencies/the actual install identity
  (RECORD 21,199/21,199) are recorded;
- the Python source of the tag and the TVM submodule matches the copy inside the wheel byte for byte; native libraries were not rebuilt, and full
  binary reproducibility cannot be claimed.

The source-only frontend probe was really finished on the outer control machine (`probe-result-r5.json`): the lowest Seatbelt capability
probe passed, the lower-level `Proxy(()) + Profile` was actually applied, `online=false`, an empty host allowlist, and no mds
write root; six build artifacts are archived at their original bytes in the package `evidence/` (`artifact_set_sha256=bc6a7300…`),
`full_build=true`, `probe_executed=true`, `device_dispatch_calls=0` — no Metal library was compiled,
no pipeline/buffer was created, there was no dispatch, and `host_module.txt` is only uncompiled generated C source.

The first four rounds
failed (r1–r3 candidate `@prim_func` parser/diagnostic rendering, r4 missing Target context), and the candidate/entry inputs, logs,
and the fix chain are all kept; the correction is only `@T.prim_func` and `with target:`, and the algorithm/grid/threads/options are unchanged.

All 4 real negative cases matched, and another 5 are covered by the frozen adapter contract and fixed nodes.

The MT0 package kept a blocked record under the threshold of "two new DSLs" at the time, and the package itself is not rewritten; the scope review cancelled the second DSL, and this round does only TileLang. MT1b has finished
the task-agnostic `kernel_pipeline` Track contract, the `(track_id, track_version)` multi-version registry, the identity/adapter
seam, and CPU/protocol acceptance (`interface_only`, 42+ fixed nodes, verifier `--check`); real Metal
correctness/performance and production DSL availability had not started at MT1b, and were filled in by the later separately authorized MT2/MT4/MT6; `tilelang-pipeline/2` and `/3` are now available, see the current facts at the front.

Evidence and the boundary are in [MT0-tilelang-probe](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt0-tilelang-probe/acceptance.md).

---

## 5. After completion, how one person actually uses it

### 5.1 Adding an ordinary operator does not need a new Track

The task author still provides only:

```text
tasks/<op>/opspec.json
tasks/<op>/reference.py
tasks/<op>/baselines.*   # 有已登记性能比较对象时
```

There is no need to add:

- a per-task pattern;
- a central tiling registry;
- a Track split by op/shape;
- a StagePartitioner or a TileConnector.

The candidate author is the one who decides which DSL, algorithm, Tiling, Host Tiling, and ExecutionGeometry to use.

### 5.2 Explore each Track separately

The `track-explore --config` command below already exists. The configuration block after it is still a sketch of the target completed state, and `dsl-x` / `dsl-y` are not registered Tracks:

```bash
# 每条 Track 是独立运行，独立 run_dir、cache、build 和 confirmation
python -m taic.cli track-explore --config track_explore.json
```

The core of what the configuration expresses is:

```text
task / target
participating_tracks = [msl-single, msl-bundle, dsl-x, dsl-y]
benchmarks = [{dtype, size, usage=benchmark}, ...]
run_seed / master_seed / 输入生成器与派生算法版本
每 track×instance 的生成轮数、构建超时与费用上限
独立 run_dir / 输出 summary
```

The script calls the existing single-Track flow item by item, does not rewrite the internal search, and does not manufacture another evaluator.

### 5.3 Each Track produces its own best valid result

Inside each Track, the following is still executed:

```text
人或 LLM 生成候选
→ Track 自己的校验与构建
→ correctness / safety
→ 真实执行与性能测量
→ fresh confirmation
→ 留下有效结果或诚实失败
```

Track A's correctness or confirmation result cannot endorse Track B; build, cache, confirmation, and speedup
cannot be mixed.

---

## 6. How the comparison is done at the end: simple, but it must not pretend the inputs are the same

### 6.1 Single-instance exploration

When `benchmarks` has only one `(dtype, size)`:

1. Each Track finishes independently;
2. Drop results that are incorrect, unsafe, identity-mismatched, confirmation-failed, or timing-uncertain;
3. Sort by the confirmed `latency_ratio = candidate / baseline` ascending;
4. Select the exploration winner and its Track.

If there is no qualified result, output `no_winner`. The gate must not be lowered to manufacture a champion.

If `speedup > 1.0` is required extra later, it needs a separate approval as a stricter exploration admission gate, and it cannot be claimed that the current
subject confirmation already naturally includes it.

### 6.2 Multi-instance exploration: each Track competes as a whole package

For example, there are two instances, `small` and `paper`:

```text
msl-single → 自己的 small 最佳候选 + paper 最佳候选 → 向量 M = [M_small, M_paper]
msl-bundle → 自己的 small 最佳候选 + paper 最佳候选 → 向量 B = [B_small, B_paper]
dsl-x      → 自己的 small 最佳候选 + paper 最佳候选 → 向量 X = [X_small, X_paper]
dsl-y      → 自己的 small 最佳候选 + paper 最佳候选 → 向量 Y = [Y_small, Y_paper]
```

Each vector is called a **per-track per-instance best bundle**.

What is compared is:

```text
M vs B vs X vs Y → 唯一获胜 Track
```

and not:

```text
small 从 Track A 拿一个，paper 从 Track B 拿一个 → 跨 Track 拼盘
```

The latter belongs to a cross-Track runtime portfolio, and the first phase does not do it.

### 6.3 Multi-instance ordering

Pass the hard gates instance by instance first:

- correctness, identity, fresh confirmation, and quiet timing;
- each instance's effective/specialized `latency_ratio <= 1.10` (the target definition of whole-package ordering for multiple instances; what the current `taic/track_explore.py` reports is a single candidate's `latency_ratio` against the registered baseline, and it does not have these two books);
- no missing instance, and no fallback score mixed in.

After the gates, the default order is:

```text
geomean(per-instance latency_ratio)
```

equal-weight ascending, so paper's long time does not monopolize the result. Geomean sorts only after every instance has passed the gate, and it cannot hide a local failure.

Keep:

```text
latency_ratio = candidate / baseline
speedup = baseline / candidate
```

`latency_ratio <= 1.10` is a regression-tolerance gate, not `<= 1/1.10`, and not at least a 1.10× speedup.

### 6.4 Why the first round is called only an exploration winner

The existing fresh-seed derivation contains `portfolio_freeze_digest`, and the freeze binds candidate bytes:

```text
相同 run/master seed
+ 不同 Track/候选
→ 不同 freeze digest
→ 不同 confirmation_seed
→ 可能不同的实际 fresh 输入
```

So the first round uses plan A:

- the same run/master seed, derivation algorithm, task, instance, and input generator;
- each Track uses its own existing fresh confirmation;
- what is compared is **an exploration result of the same distribution, each confirmed on its own**;
- "the same fresh input" is not claimed;
- the output is an exploration winner, and formal publication still returns to the existing publication chain.

A true same-input comparison needs a later plan B: a candidate-independent confirmation-seed derivation, a new confirmation epoch, and a same-input remeasurement.
It is not the existing unique publication predicate, and it is not inside the first-phase completion condition.

### 6.5 `comparability_digest` prevents a hard comparison of different definitions

Each Track must share and record:

- `opspec_digest`;
- the instance `(dtype, size, usage)`;
- the reference implementation digest;
- the baseline implementation/environment digest;
- target/device;
- protocol_version;
- the timing discipline;
- the input generator and the seed-derivation algorithm version.

These shared fields form `comparability_digest`. When they disagree, the result is only displayed and does not take part in selection.

Each Track's complete build/evaluation identity is still kept separately, and it cannot be omitted because comparability is the same.

---

## 7. What results are left after completion

The batch tool writes `track-explore-summary.json`, which contains at least:

- the participating Tracks and benchmark instances;
- each Track's independent run_dir;
- each instance's candidate/build/evaluation identity;
- `comparability_digest`;
- the run/master seed and the derivation algorithm version;
- each Track's actual confirmation_seed and fresh-input identity;
- correctness, confirmation, and timing status;
- each instance's latency_ratio and the elimination reason;
- agent turns, build time, and search wall/cost;
- the selection policy digest;
- the exploration winner or `no_winner`.

A multi-instance winner is recorded as:

```text
(
  winning_track,
  per-instance candidate identity vector
)
```

The vector is sorted by `instance_key`, and each item contains:

```text
(instance_key, candidate_sha256, build/evaluation identity)
```

Its canonical digest is `exploration_bundle_digest`. It is not a runtime PortfolioCandidate, it does not enable cross-
Track dispatch, and it is not automatically written into the catalog or the historical best.

---

## 8. What KDA's several implementations have to do with this goal

### 8.1 KDA's three routes are equal concrete implementations

In the fixed review version there are:

| Route | Main form | Host scheduling and lifetime |
| --- | --- | --- |
| CuTe | CuTe DSL / Python | `impl/forward.py::_plan()` + `impl/planner.py`, its own plan/cache/schedule |
| TIRx | TIRx / TVM | `prepare()` + `setup()`, `_host_item_table()`, its own work list and CUDA Graph |
| static PTX | static PTX + TVM FFI | `KDAPiecesLaunch` and `kda_ptx/scheduler.py`, its own descriptor/fallback/handoff |

They share the external task ABI, benchmark, and correctness, and **they do not share one unified Host Scheduler**.

This is exactly the route relation the target ShapeForge wants to learn: each optimizes internally, and the outside accepts fairly.

### 8.2 KDA's public `bench.py` does not automatically finish the three routes and pick a champion

The actual calls are:

```bash
python bench.py cute
python bench.py tirx
python bench.py ptx
```

The `KERNELS` dictionary is responsible only for selecting this run's module. The program evaluates workloads separately and prints speedup/geomean. It does not automatically loop
the three implementations, does not automatically select a global winner, and does not automatically combine by shape.

A person can run them separately and then compare. This is the same as ShapeForge's lightweight batch-script goal: **a simple summary on the outside, and no complex central
Race Orchestrator is built.**

### 8.3 KDA's technology stack is not moved in directly

CuTe, TIRx, PTX, and CUDA scheduling and synchronization rules cannot enter ShapeForge production, the pack, or `agent_guidance`.
What we learn is:

- equal exploration of multiple routes;
- each route's own Host scheduling;
- the prepare/run lifetime;
- an independent fallback;
- accepting correctness and speed together.

---

## 9. What CAKE2's Host+Device and Evo variants are

### 9.1 CAKE2's main body is an Ascend native engineering pipeline

The typical structure is:

```text
op_desc / reference
→ DSL 与 lowering
→ op_host Host Tiling + op_kernel Device Kernel
→ 编译、安装、绑定
→ 多 case correctness / performance
```

What ShapeForge learns is Host+Device collaborative delivery. It does not copy CANN/AscendC, TilingData/TilingKey,
msopgen, ACL/PyBind, or msprof.

### 9.2 CAKE2 Evo variants are closer to automatically selecting the best, but they are not multi-DSL Tracks

`cake-evo` produces `round_*/parallel_*`, evaluates them separately, and selects the better variant. It is mainly evolving an optimization plan inside the same AscendC project
route, not a race of several DSLs as equal Tracks.

`TilingKey` selects a tiling/specialized implementation inside the same project, and it is also not a TrackRegistry selection.

---

## 10. The three compared together

| Comparison | KDA | Ascend CAKE2 | ShapeForge's planned completed state |
| --- | --- | --- | --- |
| Multi-route subject | Concrete implementations such as CuTe/TIRx/PTX | The AscendC project and Evo variants | MSL + two independent DSL Tracks |
| Route relation | The external task is the same, and the internals are each implemented | Several variants evolve inside the same project | First-class and equal, with no `msl-bundle` master/slave relation |
| Host scheduling | Each route implements its own | Each operator/variant has its own Host Tiling | Each DSL/candidate owns its own |
| The backend generates MSL | Does not apply to its NVIDIA route | Does not apply to its Ascend route | Not an automatic veto; independence is judged by frontend/scheduling/contract/identity |
| Execution audit | A concrete benchmark/judge | The CAKE2 project evaluation chain | A shared Metal buffer/dispatch/commit/wait/timing root |
| Automatically finish and select the best | Public `bench.py` does not; one kernel at a time | Evo has variant selection and a best, but it is not a multi-DSL Track | There is a lightweight batch script; each Track runs independently and then the results are summarized |
| Multi-instance result | Compared externally by a person | Evo's best variant | A whole-package comparison of the per-track instance vector, and only one Track is selected |
| Comparison evidence | The task workspace and grading | The project and the Evo report | Each one's fresh confirmation + the comparability digest |
| Meaning of the first-round winner | Decided by an external comparison | The best inside the project | An exploration winner, which does not impersonate the same input or a formal publication |
| Real-hardware boundary | NVIDIA | Ascend NPU | A real Metal machine; Qingwei is only simulated |

### 10.1 Is "every Apple GPU Track shares an execution base" a mechanism upstream already has?

**There is a similarity of a shared task and a platform runtime, but the fixed review version does not show that KDA/CAKE2 also have
the forced, Harness-owned unified execution-audit base of this kind in ShapeForge.** The three "shares" need to be separated:

| Shared layer | KDA | Ascend CAKE2 | ShapeForge |
| --- | --- | --- | --- |
| Task and judge | A unified task ABI, inputs, FlashKDA, correctness, benchmark | reference, ModelNew, test cases, golden, evaluate.py | OpSpec, reference, baseline, correctness, timing, confirmation |
| Platform runtime | CUDA, Torch, TVM, CUPTI, and so on | CANN, the AscendC runtime, build/install, and PyBind | Metal, MTLBuffer, MTLCommandBuffer, the bounded worker |
| Harness execution-audit base | No unified cross-route abstraction was seen | The fixed review version shows no equivalent mechanism | It explicitly requires every Apple GPU Track to enter the same execution and timing trust root |

**KDA is "share the benchmark, and each manages its own internals."** Public `bench.py` uniformly generates inputs, runs FlashKDA, checks
output/final_state, and times; but CuTe manages its own plan/cache and schedule, TIRx generates its own work list,
prepares tensor maps and the CUDA Graph, and PTX manages its own scheduler, descriptor table, handoff, and fallback.
They all use CUDA, which does not equal sharing the Harness's buffer guard, actual dispatch parity, workspace poison,
or a unified Host timing root.

**CAKE2 is "share the CANN project and the evaluation pipeline."** It unifies op_desc/reference, Model/ModelNew, test
cases, the CPU fp64 golden, build/install, PyBind, and evaluate.py; but each operator or Evo variant still has its own
Host Tiling, TilingData/TilingKey, workspace, Device Kernel, internal synchronization, and build artifacts. The fixed review version
does not show that it requires every route to pass through a ShapeForge-style unified buffer/dispatch/timing audit interface. Many low-level guarantees
are provided by the CANN platform and the concrete project.

ShapeForge additionally requires a shared execution base because what it receives is an unknown DSL and internal path freely submitted by a person or an LLM.
If execution and timing are also each managed separately, it may happen that:

```text
Track A：把 Host、workspace 初始化与同步都计入
Track B：只测 Device kernel
Track C：在 warmup 中提前完成输入相关 JIT
Track D：自报 dispatch 和耗时，Harness 无法独立核对
```

So the local design is:

```text
独立：DSL frontend、Host planner、work list、编译和内部算法
共享：buffer 生命周期、输入输出保护、guard/poison、实际执行记录、
      commit/wait、计时根、fresh rotation、correctness 和证据身份
```

What is shared is **the safety and measurement trust root**, not forcing every DSL to grow into `msl-bundle`. This is also why a later Graph route needs
an independent ExecutionKind: a kernel audits grid/threads/dispatch, a graph audits executable/binding/
encode, and the two can share the underlying safety and timing without having to own the same internal geometry.

---

## 11. Why the trust boundary does not drop because of multiple Tracks

### 11.1 Each Track has an independent identity

Candidate submission identity and build-artifact identity are separate:

```text
candidate source/frontend/options
→ Build 时 probe 真实 compiler/device/OS
→ 冻结执行身份与 artifact set
→ 真实 correctness / benchmark / confirmation
```

A frontend upgrade must change the build identity even if the source is unchanged; an old cache or an old confirmation cannot be reused.

### 11.2 Search and confirmation cannot be self-proved by the DSL

Every DSL's build adapter must be able to rebuild expected independently. An MSL `probe()` or
`combined_candidate_source()` cannot testify for another DSL.

If Graph is added in the future, it must first solve the geometry seam of `evaluate_task`/`CanonicalBundle`: freeze the compiled
executable digest, the binding table, and the encode plan, rather than forging a stage/grid=1.

### 11.3 Input-related work cannot be hidden outside the timing

For a JIT/mutable cache:

- warmup may reuse only an input-independent build result;
- an input-dependent plan must be invalidated and recomputed;
- the cache key and the hit are recorded in fresh-rotation/mixture;
- interleaved inputs of different addresses and `cu_seqlens` must belong to a pre-registered evaluation plan;
- the internal behavior of a closed-source runtime cannot be used as an exemption.

### 11.4 The batch script is not a new publication authority

It only reads the evidence each Track already has, and summarizes by a frozen rule:

- it does not reinvent a speedup;
- it does not pick a lucky round;
- it does not delete a failed instance;
- it does not treat search best as fresh confirmation;
- it does not treat an exploration summary as a formal publication;
- it does not let a geomean hide a local regression.

---

## 12. What the first phase explicitly does not do

After MT0–MT7 are finished, the following are still later work, and should not be mistaken for already owned:

1. **A Graph/JIT Track**: the CanonicalBundle/tagged ExecutionPlan/artifact/expected seam must be filled in first;
2. **True same-input plan B**: a candidate-independent seed derivation and a new confirmation epoch are needed;
3. **A cross-Track runtime portfolio**: winners are not spliced by shape across Tracks;
4. **A unified Host Scheduler or a unified DSL IR**: this is the opposite of the equal-route goal;
5. **An embedded host DSL without isolation**: it cannot be marked available just because the worker has a timeout;
6. **A real Qingwei NPU Track**: simulation is still `simulated=true/publication_allowed=false`, and NPU-P0 is blocked;
7. **Restoring preserved Triton v1 or introducing a CUDA/CANN production route**: not allowed;
8. **A general correctness proof of every DSL syntax and every shape**: only declared and verified capabilities and instances are covered.

---

## 13. A decision list for an intern

### I want to add a new operator

Write only `opspec.json + reference.py`, and add `baselines.*` when needed. Do not add a Track.

### I want to write a candidate

Choose one accepted Track, and use its DSL and delivery format. A person or an LLM may do it, and the judgment does not change because of the author.

### I want small/large shapes to use different implementations

Prefer variants inside the candidate + exact dispatch + an independent fallback. Do not add `small-track/large-track`.

### I want several DSLs to each run on their own, and then select the best

Use the lightweight batch tool of the target completed state. Each Track generates, builds, evaluates, and confirms independently, and the results are summarized by the frozen rule at the end.

### I want to take the best implementation of one shape from each different Track

This is not a first-phase feature. It needs an extra cross-Track runtime portfolio design and acceptance.

### I want a Graph/JIT DSL

First confirm that the build composition root supports a real graph identity. A fake grid/threads cannot be mixed into the kernel pipeline.

### I want real-device performance of the Qingwei NPU

It cannot be done now. Simulation can prove only protocol/data/identity, and it cannot publish real performance.

---

## 14. The most common misunderstandings

### "A Track is a DSL."

No. A DSL is a way of writing, and a Track is a delivery and execution route. The current two MSL Tracks already prove that the same DSL can have different Tracks.

### "Every DSL must generate `msl-bundle`."

No. A backend generating MSL does not equal having to pass through the existing MSL Track. Independence is judged by the frontend, scheduling, the contract, and identity.

### "The routes are independent, so each DSL can bring its own safety and timing."

No. The frontend/scheduling is free, and the Metal execution audit and the judge must be unified.

### "KDA's public tool automatically finishes CuTe/TIRx/PTX and selects the best."

No. Public `bench.py` does one kernel at a time, and the comparison is outside.

### "A batch comparison needs a complex central race system."

It does not. A lightweight script that runs item by item and reads the results is enough; what is complex is each DSL's real build-and-execute path.

### "Multiple instances means each instance selects the champion of a different Track."

No. The first phase is a whole-package comparison of each Track's own instance vector, and only one Track is selected at the end.

### "The same run_seed means the same fresh input is used across Tracks."

No. The freeze digest contains the candidate identity, and it changes the fresh seed. The first round can honestly be called only a same-distribution exploration comparison.

### "After the plan is finished, Graph, a real Qingwei machine, and a cross-Track platter are also finished."

No. They are all explicitly outside the first-phase completion condition.

---

## 15. Whether this completed state matches the goal: look at these ten

If the following description is what you want, the plan direction agrees; if it differs, change the plan first:

1. Several DSLs are first-class, equal Tracks, and they do not have to pass through the existing MSL Track in order to exist;
2. At least two real DSL Tracks have independent Metal build-and-execute evidence;
3. Each DSL keeps its own frontend, scheduling, work-list/lifetime, and build identity;
4. `msl-single/msl-bundle` are only equal routes, not a unified IR;
5. An LLM or a person generates candidates separately by each Track, and a Track does not require the author to be an LLM;
6. Every route shares the task, correctness, safety, timing, and evidence rules;
7. A lightweight script runs item by item, each Track produces a result independently, and then a unique winning Track is selected;
8. Multiple instances are compared as a whole package of each Track's instance vector, and are not plated across Tracks;
9. The first-round result is an exploration winner, and it does not impersonate the same fresh input or a formal publication;
10. Graph, a same-input remeasurement, a cross-Track portfolio, and a real Qingwei machine are still later work.

---

## 16. Sources checked

### This repository

1. [Multi-DSL, equal Track, and lightweight batch-exploration plan](../架构/多DSL-Track实施计划.md): the future-state scope this document corresponds to.
2. [v2 protocol reference](../架构/v2协议参考.md) and [AGENTS.md](../../AGENTS.md): Track, candidate freedom, and evidence invariants.
3. `backends/metal/tracks.json`, `tcenv/track/registry.py`: the current real Track registration and the closed capability set.
4. `tcenv/taskcontract/runner.py`, `tcenv/track/bundle.py`: the current real GeometryPair/CanonicalBundle composition root.
5. `tcenv/portfolio/candidate.py`, `tcenv/backends/metal/search_candidate.py`,
   `tcenv/backends/metal/portfolio_confirmation.py`: the current single-candidate search and confirmation seam.
6. `tcenv/portfolio_validation/validation.py`, `taic/portfolio_confirmation.py`: the actual freeze/fresh seed derivation.
7. [Native Host Program ABI](../架构/native-host-program-ABI.md): the current native64 Host path of the MSL Bundle.
8. [Host scheduling cost comparison](KDA-CAKE2-与ShapeForge的Host调度成本对比.md): the Host lifetime and the timing definition.
9. [ABI design deep comparison](KDA-CAKE2-与ShapeForge的ABI设计深度对比.md): the layers of task/delivery/execution/evidence.
10. [Shape Portfolio research](../架构/shape-portfolio研究.md): variants inside a candidate, exact dispatch, and fallback.
11. [MT0-tilelang-probe](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt0-tilelang-probe/acceptance.md):
    the first-round TileLang trusted install, source/wheel identity, the outer source-only isolation probe (6/6 artifacts, 0 dispatch),
    4 real outer-fixture negative cases, and 4 real CPU identity-drift mutations (pinned version, package manifest,
    METADATA, RECORD, all rejected with `IdentityDrift` before lowering) and the r1–r4 failure history; 75 fixed nodes with no
    skip/xfail. The package itself is not rewritten. Current TileLang `/2` and `/3` are available; see the current facts at the front.
12. [MT1b](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt1b/acceptance.md): the TileLang-first task-agnostic
    Track contract (`tilelang-pipeline/1`, `kernel.py`/`text/x-python`/`dsl_source` + the candidate's own
    kernel_pipeline geometry + frontend/options identity + the source-only/Metal boundary), the `(track_id, track_version)`
    multi-version registry (schema 2), and the build identity and portfolio/search/preflight/confirmation seam. Only
    CPU/protocol acceptance. The Track stayed `interface_only` at the time. The later `/2` `/3` and MT2 real Metal are at the front, and the package itself is not rewritten.

### External read-only source snapshots

- **KDA workflow**: `NVlabs/kda`, `acdd79343c5e9d0c7cb96289f26fd3f1051ce785`,
  `README.md`, `docs/agent-flow.md`.
- **KDA kernels**: review commit `f539baab8e46712eb03c88562fc9d9c4b0798aa3`,
  `README.md`, `bench.py`, `kda-cake-cute/impl/{forward.py,planner.py}`,
  `kda-tirx/{kernel.py,kda_fwd_varlen.py}`, `kda-cake-ptx/kda_ptx/{api.py,scheduler.py}`.
- **CAKE2 / CANNBot**: `https://gitcode.com/cann/cannbot.git`, review commit
  `b699c3247241dbe0884f0ea95c619d0cc85d30f4`,
  under `plugins-community/collaborative-agent-kernel-evolution/`:
  `docs/EVALUATION_INSTRUCTION.md`, `agents/cake-evo.md`, `skills/cake-evo/`,
  `skills/op-desc-generation/`, and `skills/ascendc-evaluation/`.

These materials are used only for an architecture comparison. They are not a production dependency of ShapeForge or local performance evidence.

