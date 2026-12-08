[English](多DSL-Track实施计划.en.md) | [简体中文](多DSL-Track实施计划.md)

# Multi-DSL, equal Tracks, and a lightweight batch-exploration implementation plan

Status: **the multi-DSL Track implementation of this round, scoped to MSL + TileLang and `kernel_pipeline`, is complete.**
MT1a/MT5/MT1b are complete within their own scopes. MT2 has completed a real Metal acceptance and an independent RLAR final review. MT4 has completed
correctness-only generation/evaluation hookup and an independent review. MT6 is complete within the MSL + TileLang scope. MT7's documents,
read-only observability, and the final independent final review have all been signed. The second new-DSL target of the MT0 initial review was cancelled by an independent scope review.
MT3 Graph was not started. It is not a completion condition of this round. `publication_allowed=false`.
Except for the GPU, DeepSeek generation, and independent reviewer that were explicitly authorized, this plan does not automatically authorize calling a paid model, running a GPU/NPU,
enabling GitHub Actions, or rewriting historical evidence.

## The completion boundary of this round

This round delivers three real routes: an MSL single file, an MSL bundle, and TileLang `/3`. It completes an independent frontend/build/execution,
fresh confirmation, activation/resume, a three-Track batch exploration, documents, and read-only observation. r15 is an exploration
winner. It is not a same-fresh-input comparison or a speedup publication.

The following items **are not unfinished blockers of this round**. Starting them requires a separate phase and authorization: a third DSL, Graph/JIT (MT3),
candidate-independent same-fresh-input plan B, unbounded production search, and performance publication. The third DSL or Graph must not be put back on the list of tasks that currently must be implemented in order to reach "100% of the original plan."

The source of the shared goal: [KDA、昇腾 CAKE2 与 ShapeForge 的多 Track 交付对比](../可信harness/KDA-CAKE2-与ShapeForge的多Track交付对比.md). Read section 〇 of that article first.

## How to read this article

- Read the status at the top and "the completion boundary of this round" first, and confirm the scope signed this round.
- To look up a long-term constraint, read §2, §5, and §6. To look up the implementation detail of a single phase, read the corresponding MT in §4.
- Read each MT's "current progress" together with the status at the top. The original completion definition, the review handling, and the old implementation order are in §7, §8, and §9 respectively.

## Which Track to choose

A **Track** here is a versioned candidate-delivery route, not an algorithm bucket divided by operator or shape. A **DSL** (domain-specific language) is the language and frontend in which the candidate writes its source. The table follows the registration order in `backends/metal/tracks.json`. Four entries have MSL production capability or `metal_dispatch`; `tilelang-pipeline/1` has only the interface and a source-only build identity, so a new run cannot use it as an executable Track.

| Registration | Status | Candidate delivery and capabilities | How to choose it |
| --- | --- | --- | --- |
| `msl-single/1` | `available` | One MSL source file; its only candidate role is `device_kernel` | **The default search delivery.** Start here when Host Tiling and a multi-file bundle are unnecessary |
| `msl-bundle/1` | `available` | A multi-file `candidate_bundle`: device source, Host Tiling, and static `ExecutionGeometry`; supports workspace and multi-stage execution | Select explicitly when the candidate needs a Host planner, multiple stages, or multiple MSL files. A new search is still subject to this Track's start-time workspace gate |
| `tilelang-pipeline/1` | `interface_only` | A TileLang source-only pipeline using `kernel.py`; no `metal_dispatch` | Interface and frozen replay only. A new run must not treat it as executable |
| `tilelang-pipeline/2` | `available` | A TileLang `dsl_source_pipeline` with `metal_dispatch` | Keeps this version's build, execution, and evidence identity. It is not an alias for `/3` |
| `tilelang-pipeline/3` | `available` | The same delivery family as `/2`, bound to the `/3` build adapter and acceptance evidence | A new run with only `--track tilelang-pipeline` resolves to the highest available version, `/3` |

`available` means only that **the registered capabilities have corresponding evidence**. It does not mean every DSL program can run. Whether an old version can be replayed follows its recorded identity; the newest version cannot replace old evidence.

```mermaid
flowchart LR
  start["Prepare a new run"] --> need{"What will the candidate deliver?"}
  need -->|"One MSL source file"| single["msl-single/1<br/>also the default when no Track is named"]
  need -->|"Multi-file MSL, Host Tiling, multi-stage geometry"| bundle["msl-bundle/1<br/>check the start-time workspace gate first"]
  need -->|"A TileLang kernel.py pipeline"| tile["tilelang-pipeline"]
  tile --> highest["A new run selects the highest available version: /3"]
  highest --> replay["Old evidence still replays at its recorded /1, /2, or /3<br/>/1 does not become executable"]
  need -->|"None of these"| extend["Define and accept another Track contract<br/>do not disguise it as an existing delivery"]
  single --> judge["The same Harness verdict, identity, and publication gate"]
  bundle --> judge
  highest --> judge
```

| Command | Can it start model or device work? | Meaning |
| --- | --- | --- |
| `taic track-explore --config <config>` | **Yes.** When a Track × instance `run_dir` has no `result.json`, it starts a real single-Track run | This is not a dry run. It can incur paid model calls and GPU work, and needs explicit authorization and a budget cap |
| The same command with `--summarize-only` | Starts nothing | Skips every missing run, reads existing evidence, and writes the summary file. It cannot manufacture missing evidence |
| `python -m taic.cli brief` | Starts nothing | Shows existing run summaries without calling a model or GPU |

## 1. The goal and the one-sentence scheme

### 1.1 The basic goal

Let several DSLs each become a **first-class, equal Track**. They share the task and the trusted-acceptance base with the existing MSL Track, but each keeps:

- the DSL source-file form;
- the candidate Host planner / scheduler;
- the work list, the handoff, and the internal execution plan;
- the frontend/compiler and the build path;
- the Device delivery form and the execution lifecycle.

`msl-single` and `msl-bundle` **are not a required downstream or a unified IR of every DSL**. The current third delivery is an independent `tilelang-pipeline`: `/1` is `interface_only`, and `/2` and `/3` are `available`. The registration is in `backends/metal/tracks.json`.

"An independent route" here means **the frontend the candidate faces, the optimization/scheduling model, the delivery contract, and the build identity are independent**. It does not pass through the existing
`msl-single/msl-bundle` Track adapter. It does not forbid a DSL backend from generating MSL, AIR, or
`.metallib` on an Apple GPU, and it does not forbid calling the Apple Metal compile chain. MSL source, AIR, and `.metallib` are different layers. MSL
cannot be simply analogized to PTX. In the other direction, bypassing the existing Python classes and emitting
`.metal` with a toy JSON/S-expression script does not become a qualified DSL Track merely because "it did not call the old class."

On top of that, add a **lightweight batch-exploration and result-summary tool**:

```text
Track A generates, builds, evaluates, and confirms independently → result A ┐
Track B generates, builds, evaluates, and confirms independently → result B ├→ summarize and compare → the best valid candidate and its Track
Track C generates, builds, evaluates, and confirms independently → result C ┘
```

This tool is only an outer Shell/Python-level batch runner and result reader. It is not a new central Host Scheduler,
a unified DSL IR, a TrackRegistry that automatically selects a route, or a second performance verdict. The first cross-Track comparison uses **a same-distribution exploratory comparison of
each one's existing confirmation**. It outputs an exploration winner. It does not impersonate the same fresh input or a formal publication.
A true same-input remeasurement belongs to a later optional new confirmation epoch. It still has to return to the existing publication chain.

### 1.2 The final unit of selection

What is selected is:

```text
(track_id, track_version, candidate identity, build/evaluation identity)
```

It is not an abstract announcement that some DSL or some Track is best forever.

The basic goal is **to select one best valid candidate and its Track after one batch exploration**. For multiple instances the unit of selection is actually
`(winning_track, per-instance candidate identity vector)`. The end is still a unique winning Track. It is not a cross-Track
assortment. Mixing winning candidates from different Tracks for different shapes belongs to a cross-Track runtime portfolio. It is not inside the first implementation's scope.

### 1.3 The two capabilities are accepted separately

1. **Equal-Track capability**: the original plan required at least two non-MSL DSLs, and the first period accepts only `kernel_pipeline`. The scope signed this round is two MSL Tracks plus one TileLang. `graph_executable` / `command_encoder` were not delivered. The second non-MSL DSL has been cancelled. It is no longer a completion condition.
2. **Batch-exploration capability**: a lightweight tool runs the existing single-Track flow one by one, reads each independent result, and summarizes deterministically. It has been done for `msl-single`, `msl-bundle`, and TileLang `/3`. See the top.

The simple script of the second item cannot be used to cover the first route having no real Metal evidence. Several DSL directories or names in `tracks.json` cannot impersonate a real Track. A CPU/protocol or a Qingwei simulation can only be supplementary evidence.

---

## 2. Non-goals and boundaries that cannot be broken

### 2.1 Non-goals

The first implementation does not do:

- a unified lowering bus from every DSL to `msl-bundle`;
- a general PatternResolver, LoweringRuleRegistry, StagePartitioner, or TileConnector;
- a Track divided by `op_name`, shape, or algorithm;
- one central Host planner shared by every DSL;
- a cross-Track runtime variant portfolio;
- a TrackRegistry that secretly switches Tracks automatically;
- each DSL's own correctness, baseline, timing, or publication register;
- changing the six RPCs, field numbers, HMAC, or BlobChannel;
- restoring `task.py`, `track.json`, `kernel_triton.py`, a per-task LoweringProfile, or a preserved v1 production path;
- re-enabling the GitHub Actions that are currently stopped.

### 2.2 Hardware and upstream boundaries

The target platforms are still only:

- Apple GPU / Metal production execution;
- Qingwei NPU offline simulation, `simulated=true`, `publication_allowed=false`, and NPU-P0 stays blocked.

CuTe, TIRx, PTX, CUDA, AscendC, CANN, EasyAsc, msopgen, ACL/PyBind, msprof, and the like can only be external
methodology references. They cannot enter production, the pack, or `agent_guidance`. These routes cannot be introduced in order to make up two DSLs,
and preserved Triton v1 cannot be repackaged as a new production Track.

### 2.3 Candidate freedom and harness responsibility

The candidate (a person or an LLM) continues to own:

- the algorithm, fusion, Tiling, Host Tiling, and ExecutionGeometry;
- the DSL-internal Host planner, work-list encoding, handoff, and state machine;
- public native matrix, synchronization, loop, persistent, and multi-stage capabilities.

The harness continues to own:

- the task contract, the external ABI, and the safety and resource boundary;
- the bounded worker, and the build and real-execution audit;
- correctness, the baseline, the measurement boundary, and the evidence identity;
- fresh confirmation and the unique publication predicate.

DSLs may differ. The judge cannot differ. **Candidate expressiveness takes priority over a shared abstraction**: the shared Metal execution base unifies only
buffer/resource safety, actual execution observation, timing, and evidence. It must not be enlarged into a unified DSL, a unified Host Scheduler,
a unified compile route, or a unified ExecutionGeometry. A Track owns its own Candidate Source, Frontend/Compiler,
Host Scheduler, Internal ExecutionPlan, and Build/Encode Strategy. The existing GeometryPair is only
one implementation of `kernel_pipeline`. It is not a unified ceiling of every Track. A labeled ExecutionPlan may be extended in the future.
Forging a stage/grid in order to fit an old interface, or forcing a DSL to apply `msl-bundle`'s HostTilingPlan, is forbidden.

A DSL's candidate execution model must be classified at MT0 as `declarative` or `embedded_host_code`. The former is parsed/compiled only by a trusted
frontend. The latter is imported/executed as host Python/C++ and similar code. The current bounded worker mainly
provides a process-group watchdog and environment-variable cleanup. **It is not a complete OS sandbox**: it may still keep HOME/PATH, the repository cwd, and
same-UID file/network capability. When an embedded candidate has no empirically demonstrated independent process, temporary HOME/cache, write-set allowlist, no network,
and isolation that credentials cannot reach, it can be at most `interface_only`. It must not be marked `available`. An import/ctypes/subprocess
blacklist can only supplement a check. It cannot replace real isolation.

**The final isolation-implementation decision fixed by MT0-isolation-profile (which is not the same as MT0 passing):** do not modify, configure, or fork hmz,
do not write another Seatbelt renderer, and do not weaken the host-code expressiveness of an embedded DSL. The only production path is a trusted driver using
hmz uv-tool's own interpreter, running outside the sandbox, and importing the source-audited lower-level `hmz.coganchor.fence.proxy.Proxy`
and `hmz.coganchor.darwin.seatbelt.Profile`. Project Python does not import hmz across environments. An untrusted candidate build is fixed at
`online=false`: the driver starts `Proxy(())` with an empty host allowlist, and passes the actual loopback port to
`Profile(port=...)`. `Profile(port=None)` is not an offline path. The existence of proxy/loopback also does not prove that a Unix socket,
a Mach service, or every local IPC has disappeared. Installing/preparing a trusted dependency belongs to another trusted phase. It does not share online capability with candidate execution.


The first trusted TileLang install and the source-only probe are in
[`MT0-tilelang-probe/`](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt0-tilelang-probe/acceptance.md). That package has completed the trusted install, the identity check, the frozen probe plan, a real source-only isolated build (6/6 artifacts, 0 dispatch), and 4 real outer-fixture negative cases. There are also 4 real CPU identity-drift mutations (pinned version, package manifest, METADATA, RECORD) rejected with `IdentityDrift` before lowering. The r1–r4 failure history is kept. 75 fixed nodes have no skip/xfail. The close-out within the independent read-only review's scope is complete. That package itself is not rewritten. The status at the top covers the conclusion of this paragraph at that time: the second DSL has been cancelled, and TileLang `/2` and `/3` are already `available`.

The old `wrap._seatbelted()` internal-fence path has been replaced as a whole. A dual path is not kept. That wrapper would additionally grant a per-user
`C/mds`. The lower-level `Profile` does not go through it, so a strict attempt/build write set does not need mds, and there is no mds contract exception.


ShapeForge keeps the attempt environment/HOME/cache, read-only inputs and the toolchain, the write-set declaration, rlimit, the process-group watchdog, the artifact,
and the evidence. A controlled Python/Clang and its descendants can be started only through the same `Profile.command()`. The fixed interpreter, the uv-tool layout, the hmz
version, the related source SHAs, and the driver/shim/protocol identity are fixed. A missing hmz, any version/source drift, or an unavailable Seatbelt is a typed
`backend_capability_unavailable`. An unisolated fallback is forbidden.

An RLAR/nested-tool context does only a source audit, a production adaptation,
a static/CPU mock, and an ordinary shim/watchdog test. It does not nest a call to hmz/Agent/subagent, and it does not directly run `sandbox-exec`
or a real attack probe.

Afterwards the real outer control machine left two immutable
raw observations, r1 `outer_probe_failed` and r2 `outer_probe_observed`, and completed a read-only independent review in the new `mt0-hmz-lower-level-profile-outer-review-1` epoch. The review does not rerun
the probe.

The actual exact set of r2's raw `checks` is 18/18 (not the 17 items in the old text). The loopback/Unix socket/Mach service
residue and the `setsid` gap of leaving the process group are still explicitly kept.

That result covers only the outer isolation evidence of the lower-level Profile. At the time it did not mean the frontend, a production DSL, or real Metal was already complete. The status at the top covers this paragraph: the second DSL has been cancelled, TileLang `/2` and `/3` are already `available`, and MT3 Graph was not started. The old
`tests/support/golden/shared/acceptance-epochs/fixtures/mt0-isolation/` is a closed internal-fence historical package. It is not rewritten. The new decision, the fixed nodes, the raw probe
result, and the independent review are in the independent `tests/support/golden/shared/acceptance-epochs/fixtures/mt0-isolation-profile/`. The restore command of the original directory is in `tests/support/golden/shared/retired.json`.

### 2.4 History and working-tree discipline

- Do not delete or rewrite historical evidence such as R0–R6, G0, A1–A6, and P0–P2.
- The task surface, the candidate/geometry/artifact identity, and the real dispatch of the existing `msl-single/msl-bundle` are
  compatibility anchors. If a registry/schema identity must advance, open a new epoch and new evidence. Do not backfill an old package.
- Each phase records HEAD, the tracked/untracked working-tree list, and SHA-256. The current working tree may have changes from other sessions.
  Do not `reset --hard`, `git clean`, `stash`, or overwrite someone else's work.
- The frozen performance gate of P3-B small GEMM is separate from this plan (that gate has passed; see
  the entry marked "P3-B（性能门已过）" in `docs/架构/shape-portfolio实施计划.md`). A new DSL Track
  cannot be used to claim that it closed this gate.

---

## 3. An inventory of the current implementation and the main change points

### 3.1 The reusable base that already exists

| Asset | Current location | How it is reused |
| --- | --- | --- |
| The formal TrackRegistry | `tcenv/track/registry.py`, `backends/metal/tracks.json` | Register a task-agnostic DSL Track, its version, capabilities, implementation, and evidence |
| Candidate/Geometry/Bundle | `tcenv/track/plane.py`, `delivery.py`, `bundle.py` | Reuse the general packing and identity idea. It is not the same as reusing the `msl-bundle` content format |
| Track selection and freeze | `tcenv/taskcontract/runner.py` | Keep the formal `track_id/version` and the cross-worker freeze audit |
| Bounded build and execution | `tcenv/v2_worker.py` | A new DSL's first compile, load, and execution must also be inside the worker |
| The unique build/report/confirmation chain | `tcenv/remote/artifact_builder.py`, schema 4, `taic/policy.py`, the confirmation module | A new Track joins the same identity and publication rules. It does not bypass them with a self-report |
| Single-Track LLM search | `taic/orchestrator.py`, `kernel_agent.py`, `task_binding.py`, `track_prompt.py` (the prompt/submission style is resolved by the registered renderer. An unknown renderer fails closed) | Each Track runs independently. The batch tool only calls. It does not merge internal scheduling |
| Single-Track CLI | `taic/cli.py` | Reuse `--track` and the run/resume record check. Add a lightweight batch entry separately |

### 3.2 The inventory before hookup

The table below is the hard-coded inventory from before TileLang was hooked up. It is not a not-done list. The current `--track` choices come from `_run_track_choices()` in `taic/cli.py`, which is the track ids of `load_track_registry().available()`: `msl-single`, `msl-bundle`, and `tilelang-pipeline`. `/1` is still `interface_only`. A new run that selects this id gets the highest available version `/3`. An MSL sub-package still chooses between `msl-single` and `msl-bundle` by whether there is host geometry. When the caller passes a registered DSL Track, `project_provider` in `tcenv/portfolio/candidate.py` keeps that DSL identity and refuses to collect DSL source into MSL.

| Location | The problem before hookup | The planned direction |
| --- | --- | --- |
| `tcenv/track/registry.py` and the schema | delivery, roles, and capabilities are a closed set | MT1 first proves whether the existing roles are enough. If not, extend them with a version. Impersonating MSL is forbidden |
| `tcenv/track/plane.py` | Delivery checks and the single-source identity rules are bound to the existing two Tracks | Keep the old rules. Add an explicit identity and role check for a DSL delivery |
| `tcenv/taskcontract/runner.py` | The builder/evaluator/geometry resolver is injected by the caller | The backend-side adapter factory injects by the registered identity. It cannot branch by op. If this file is changed, the pack digest has to be rechecked against the actual change |
| `tcenv/portfolio/candidate.py` | `EvaluationBinding` recognizes only two Tracks. `project_provider()` chooses one of two by geometry, and checks the MSL include/launch/HostTilingPlan | MT1 freezes the new DSL's projection and Track binding. The DSL must not be swallowed by a binary projection. P2 rechecks against the new identity |
| `tcenv/backends/metal/search_candidate.py` | submission/preflight/evaluate/confirm are all special-cased for the two MSL Tracks | Delegate by the Track's candidate/validator/build adapter. Keep the single-candidate portfolio semantics. Do not cross-use evidence |
| `tcenv/backends/metal/portfolio_confirmation.py` | expected is rebuilt with `MetalSourceBuilder.probe` and `combined_candidate_source` | Each DSL rebuilds expected independently. An MSL self-proof cannot be used as a DSL build. confirmation stays fresh |
| `tcenv/remote/artifact_bundle.py`, `tcenv/build_projection.py`, `tcenv/track/delivery.py` | `NATIVE_EXECUTABLE_KINDS` has only `compute-pipeline`. The single-source construction is fixed at `msl-single`. The descriptor has a closed set/a cap | Add graph/JIT executable types and descriptor audit with a version. Do not serialize a graph handle into the bundle. Do not invent grid/threads |
| `tcenv/v2_worker.py` | The current request and execution are built around the existing Metal v2 path | Keep the frozen contract. Hook DSL build/execute inside the worker. The control machine is forbidden from loading a native candidate |
| `tcenv/backends/metal/track_adapter.py` | The build/execution adaptation of the existing two Metal Tracks | Separate the shared Metal boundary from Track-specific logic. Add an independent DSL adapter |
| `taic/cli.py` | `--track` choices are fixed as two names | Change them to optional values from the formal registry. resume still strictly rejects Track drift |
| `taic/orchestrator.py` | Track resolution, the workspace check, and evaluator parity contain assumptions of the existing Tracks | Change them to judge by the registered delivery/capability. Keep default `msl-single` compatibility |
| `taic/task_binding.py`, `prompts.py` | The task surface and the submission text are special-cased by the current delivery | Render the DSL delivery facts by Track. Do not provide a per-task algorithm |
| `taic/kernel_agent.py` | The envelope, the quick/check command, and the file text contain an `msl-bundle` special case | Change them to the submission/tool contract provided by the Track. Keep the output of the original two Tracks unchanged |

**The regression target of MT1: when the input is unchanged, the statement, candidate parsing, execution result, and compatible behavior of the existing two Tracks
do not change because the special cases were removed.** But `task_pack_digest` is a hash of file content, not a hash of the file list alone. Modifying a
`taskcontract`/portfolio/schema file in the closure may advance the digest. Before every implementation the actual closure and the digest
difference must be recorded. Byte-for-byte invariance cannot be promised in advance. If the registry/schema/build/evaluation identity advances, open a new epoch and
re-record the necessary evidence. Do not backfill an old package.

---

## 4. Phased implementation

The phase numbers use **MT0–MT7**, so they are not confused with the existing R/G/A/P phases. The original
`tests/support/golden/shared/多DSL-Track-阶段验收/MT<n>` directories are no longer in the working tree: the parsed evidence of MT0/MT0-isolation/
MT0-isolation-profile/MT0-tilelang-probe/MT1a/MT1b/MT4/MT6 has been copied to
`tests/support/golden/shared/acceptance-epochs/fixtures/mt*` (the entries are the successor in `retired.json`).
MT2/MT5/MT7 remain only in git history. The restore command is
`git checkout 795c34e1d4b8eda094f78cfec223ef26a1218eba -- tests/support/golden/shared/多DSL-Track-阶段验收/MT<n>`. The evidence package newly built at each phase then contained:

- `verify.py`;
- `manifest.sha256`;
- fixed positive cases, negative cases, and node ids;
- the acceptance document of the current phase;
- the necessary structured evidence and the independent reviewer conclusion.

An MT number is a work-package identity. It is not a mechanical file order. MT1 is split into **MT1a (DSL-agnostic)** and
**MT1b (the concrete DSL contract that depends on MT0)**. The actual dependency order is
**MT1a → MT5** and **MT0 → MT1b → MT2 → MT3 → MT4 → MT6 → MT7**. MT0 and MT1a may run in parallel.
MT5 is first opened with the existing two MSL Tracks. A later new DSL reuses its input/output protocol directly. The dependency rule then was: MT0 not passing does not block MT1a/MT5, but MT1b must not freeze a guessed DSL schema, and MT2/MT3 must not start. Later, under a separate authorization, TileLang's MT2, MT4, MT6, and MT7 were completed. MT3 Graph is still not started.
A phase that has not passed must not enter the next phase that depends on it. A CPU/protocol pass cannot be written as a real Metal pass. A source-only or simulated
Track must not be marked `available`. An independent RLAR uses a different actor/reviewer. Nesting
`hmz_flow`/hmz/Agent/subagent is forbidden. Inside an RLAR, `git add/commit/reset/clean/stash` is not executed. The main session does not sign itself.

### MT0: DSL selection, source, and the independent-route feasibility gate

**Goal:** before writing an adapter, determine at least two non-MSL DSLs that can really be delivered on the local target. **Before MT1b starts, the concrete DSL
name, version, and build/execution route must be filled in. A hypothetical DSL X/Y is not enough.** If they cannot be found, stop the new-DSL hookup.
Do not forge a multi-DSL. The first period accepts only a `kernel_pipeline` class of route. A graph route may be recorded as a later candidate, but it cannot be used to
satisfy the first period's completion condition of two DSLs.

**Do only a read-only audit and a local toolchain inventory. Do not generate a kernel, do not run a GPU, and do not call a model.** If the local machine already has a frontend,
an offline version and help-text probe that does not produce/execute a device kernel may be done. A real compile and Metal execution are left to a later authorized phase.

Each candidate DSL records:

```text
dsl_id / version
repo / commit / license
source form and media type
candidate execution_model = declarative | embedded_host_code
candidate roles
Host scheduler ownership
frontend/compiler and version
build artifacts
Device execution path（区分 MSL source / AIR / metallib / runtime）
worker isolation requirements
cache/lifecycle requirements
whether it reuses the current msl-single/msl-bundle Track contract or adapter
independent frontend/optimizer/scheduler evidence
why it is a genuinely different delivery mechanism
```

**Hard conditions for selection:**

1. An LLM or a person can write a candidate in that DSL;
2. there is an explicit, freezable frontend/compiler and build artifact;
3. the build and execution can be completed inside a bounded worker;
4. it can connect to a real local execution path of an Apple GPU, or it is explicitly classified only as a Qingwei simulation route;
5. it can record the actual dispatch/execution and Host work. A self-reported time alone is not accepted;
6. it can satisfy correctness, resources, safety, and fresh evidence;
7. at least one new DSL Track **does not pass through the existing `msl-single/msl-bundle` Track contract or adapter**, proving that an equal route is not a reskin. A backend generating MSL/AIR/metallib for an Apple GPU does not automatically reject it, but there must be an independent candidate-level frontend, optimization/scheduling semantics, and identity. It cannot be only a thin wrapper;
8. the two DSLs cannot be only the same frontend with a changed name, and they cannot be padded with a toy text format plus simple string concatenation;
9. MT0 must list the concrete DSL name, version, the actual tool, and a checkable source. It cannot give only a category name such as "Tile DSL/MLIR/C++ template";
10. `execution_model` must be declared. `embedded_host_code` may enter a real candidate build only after file write-set, network, credential, and
    child-process isolation have been independently demonstrated. Without that evidence it can only be `interface_only`. A bounded worker
    or an import/ctypes blacklist cannot impersonate safety;
11. the first period must be `kernel_pipeline`: it can provide a real kernel/stage/grid/threads and a geometry identity compatible with CanonicalBundle.
    This controls the engineering scope of the first period. It does not permanently limit every Track to the existing GeometryPair. If a DSL's
    advantage needs a richer execution representation, it should enter a later tagged ExecutionPlan extension, rather than being cut to fit. A graph
    route can be a later work package only after the tagged ExecutionPlan, CanonicalBundle, and artifact seam of MT1b are filled in.
    It cannot hand in a fake one-stage/grid=1 geometry.

**Three directions to probe (only an investigation list, not a list of DSLs already demonstrated):**

1. A Python or other frontend with a real AST/tile/layout derivation. MLX `mx.fast.metal_kernel` and a template/macro
   mechanism may be evaluated further only when they have independent compile semantics and are not string concatenation. Triton/TileLang/TVM and the like need their
   actual backend, license, and target boundary checked. They cannot be selected on the name.
2. An Apple-native graph/tensor compile route, such as MPSGraph or MLX compile/custom graph. Whether the API supports
   candidate-defined generation, a bounded worker, and the required external CommandBuffer encoding or an equivalent auditable execution boundary must be verified on the spot. A third-party runtime
   black box calling the GPU directly cannot be treated as a qualified delivery.
3. A restricted C++ template microkernel/layout-algebra route. It must have a real template/layout derivation, a public native capability, and a freezable build identity.
   A 100-line text concatenator cannot be used to manufacture a toy DSL.

**Output:** `dsl-selection.json`, MT0's own `upstream-map.json` (a new source ledger. The closed G0 package is not rewritten), a capability/risk matrix, and the vertical-slice specifications of the two DSLs. Embedded host code has the existing closed `MT0-isolation` historical package and the independent `MT0-isolation-profile` work package. The latter's lower-level Profile adaptation, the static/ordinary CPU verification, and the r2 real outer observed evidence that keeps the r1 failure have completed an independent review, but this still does not mean DSL selection, the frontend, real Metal, or MT0 as a whole is complete.

**Exit/block (the rule at drafting time; the current boundary is at the top):** if there were not two qualified DSLs, MT0 was recorded as blocked then. MT2/MT3 must not start, and an MSL rename
must not be used to pad the count. Removing the special cases of the existing Tracks in MT1 and the existing two-Track batch tool of MT5 may continue as independently useful work, but that does not
lift the overall multi-DSL block. One real Metal DSL plus one Qingwei simulation DSL likewise cannot count as the whole target being met. The latter can only
prove simulation/protocol, and it stays `simulated=true/publication_allowed=false`. MT0 passing is also not the same as a DSL Track already being available. A later scope review cancelled the second DSL. This round is signed as one TileLang. This block is no longer used to record this round as unfinished.

**MT0 current progress (the TileLang first round; the user has decided to select only TileLang):** the first round advances only TileLang
`0.1.15` (upstream audit commit `a35f8ddf45eba16c21211ec8822d56ce5363036f`, TVM submodule
`4211874e9e4b8770fd20ad0d98ab80afd1df5028`). **Do not install, build, or probe Halide.** When this paragraph was written the second
non-MSL DSL was still left for a later evaluation. The scope review at the top has already cancelled it. Trusted preparation has installed the fixed macOS arm64 wheel and 19 dependency wheels into
a controlled staging (`/tmp/shapeforge-frontends/tilelang-0.1.15`, which does not pollute the project `.venv`, the hmz uv-tool,
the system Python, or the global configuration), and it recorded the license, the per-file PyPI sha256, RECORD 21,199/21,199, the install tree, and the
`tilelang/` package digest. The tag and the TVM submodule's Python source agree byte for byte with the copy inside the wheel. The native library was not rebuilt.
It is not presented as a complete binary reproduction.

The real source-only frontend probe **has been completed on the outer control machine** (round 5, `probe-result-r5.json`): the lowest
Seatbelt capability probe has `returncode=0`. The lower-level `Proxy(()) + Profile` was actually applied, with `online=false`, an empty
host allowlist, and no mds write root. Six build artifacts (`kernel.metal` 732 B, the device IR, the kernel params, the host
C source, `frontend_identity.json`, `build_identity.json`) are archived at their original bytes in the package's `evidence/`,
`artifact_set_sha256=bc6a7300…`. `full_build=true`, `device_dispatch_calls=0`: no Metal
library was compiled, no pipeline/buffer was created, and there was no dispatch. `host_module.txt` is uncompiled generated source (its `__OBJC__`
branch text contains an MPS command-buffer call. That is not an execution fact). The first four rounds of failure were not hidden: r1–r3 are an unrestricted candidate
`@prim_func` triggering a parser rejection plus a diagnostic-rendering crash. r4 is Metal `LayoutInference` needing a Target
context. The correction is only `@prim_func` → `@T.prim_func` and placing the same `tilelang_lower(...)` inside `with target:`.
The algorithm, grid/threads, options, and isolation parameters are unchanged. The original result/input/log and `probe-history.json` are kept byte for byte.
4 real negative cases (a file read/an out-of-bounds write/a non-proxy loopback/an undeclared artifact) all matched. Another 5 are covered by the frozen
adapter contract and the fixed nodes. The two classes are recorded separately.

Therefore the MT0 package is still a blocked record against the two-new-DSL threshold of that time. The package itself is not rewritten. The top has cancelled the second DSL. TileLang `/2` and `/3` are already `available`.
Halide, a toy format, an MSL rename, or a Qingwei simulation must not be used to lift the record of that time. The old `MT0`, `MT0-isolation`,
`MT0-isolation-profile`, `MT1a`, and `MT5` packages were not rewritten.

While MT0 was still blocked against the threshold of that time, the user explicitly approved doing **TileLang-first MT1b** first (freezing only one DSL's contract/identity/
seam, registered as `interface_only` then). That approval does not rewrite the MT0 package. The later `/2` `/3`, MT2, MT4, MT6, and MT7 are at the top. The completion scope of MT1b is at the end of §9.

### MT1: a general Track contract, removing special cases, and compatibility of the existing path (MT1a / MT1b)

**Goal:** let TrackRegistry and the generation/execution chain accept a new delivery mechanism, while keeping the behavior of the existing two Tracks stable.

- **MT1a (may run in parallel with MT0)**: only the DSL-agnostic registry/CLI dynamic read, the adapter lazy-injection skeleton,
  the old prompt/TASK golden snapshot, the MT5 summary protocol, and the existing-path regression. It does not freeze any DSL-specific role/kind/schema.
- **MT1b (a hard dependency on MT0)**: freeze the delivery/role/capability, ExecutionKind,
  native descriptor, multi-version registry, and the corresponding evidence from the DSL that has been selected. It must not start when MT0 has no real DSL source form and build artifact.

**Main work (MT1a + MT1b):**

1. Freeze the DSL CandidateEntry, the media type, the delivery, and the frontend/build/execution identity.
2. Prefer reusing general roles such as `device_kernel`, `host_tiling`, and `schedule`. Upgrade a versioned
   schema only when they cannot express it. DSL content must not be disguised as `kernel.metal`.
3. Make the implementation identity of the renderer/validator/build adapter explicit. The adapter factory and the backend/
   DSL lookup live on an already-isolated side such as `tcenv/backends/`, injected lazily by the caller/worker. Do not introduce a top-level backend dependency into the hardware-neutral
   `taskcontract/opspec`. If an execution adapter cannot be derived from an existing identity, fill it in with a version after review.
   Do not add a branch by op_name. When a general contract really must be modified, record the closure and the digest advance honestly. Do not forbid every change.
4. Remove the generation and CLI special cases listed in section 3.2. Change them to reading the registered delivery/capability/adapter.
5. Keep `TrackRegistry` responsible only for the specified Track. It is not responsible for a batch race or an automatic replacement.
6. A new DSL Track is initially registered only as `interface_only`. It can be changed to `available` only after real evidence is complete.
   Being registered as `available` is not enough: a DSL Track must also declare `metal_dispatch`. Only then do `TrackSpec.selectable` /
   `require_available` allow a new run to select it. A source-only build is not device-execution evidence.
   `available` covers only the capabilities that are declared and have real evidence. An unaccepted syntax/resource/ExecutionKind must be returned by the
   validator as a typed `unsupported_contract_capability`. It cannot appear as a compile error or a crash. Expanding a capability
   must raise `track_version`. A global available boolean cannot be used to imply support of the whole domain.
   At MT1b the Registry is upgraded to allow `(track_id, track_version)` to coexist in multiple versions: a new run selects the registered available version,
   and an old version is kept for frozen reconstruction/resume/replay. The version-resolution rule of the default get, the frozen worker selection,
   and an old run not drifting all have fixed tests. If multi-version coexistence is not adopted, the only alternative is to explicitly announce that the old version is retired and that an old run is read-only and cannot be resumed.
   This plan chooses the former by default. Historical recovery ability is not lost in secret.
7. The pack closure continues to be derived from static import/registration relations. A per-task `pack_files` is not handwritten.
8. Explicitly split **Track Frontend** and **Target Execution Substrate**: the former is responsible for DSL source checks, frontend/
   lowering, candidate Host preparation, and the internal plan. The latter is uniformly responsible for the bounded worker, the Metal buffer lifecycle, read-only
   input protection, output/workspace guard/poison, fresh-rotation, baseline/candidate interleaved timing,
   CommandBuffer commit/wait, and hardware state. Every Apple GPU Track must join this base. It cannot copy
   the safety logic for itself or bypass it with a closed-source runtime black box.
9. Execution encoding and audit are dispatched by the registered **ExecutionKind**, rather than forcing every route to hand in grid/threads:
   - `kernel_pipeline`: keep the per-stage kernel/grid/threads/threadgroup_bytes, the reflected binding, and the actual
     dispatch parity;
   - `graph_executable/command_encoder`: the base holds the MTLBuffer/MTLCommandBuffer lifecycle, and it audits the compiled
     executable digest, the real input/output/workspace binding and permission, the actual encode/commit count, and the execution state.
     It does not invent `(grid, threads)`. The `NativeExecutable.kind` and descriptor of graph/JIT need a versioned extension.
     A live handle still does not enter the serialized bundle;
   - a new kind must have a corresponding independent expected rebuild, a negative case, and real execution evidence. An unknown kind fails closed.
   - `graph_executable` (a later extension) must explicitly complete AOT/lowering or trigger the
     first compile in the worker's **Build** phase, obtain the compiled executable, and compute its digest. The first
     tracing/JIT cannot happen only at the execute/timing phase. A compile-time shape change is usually a new instance and a new build. The same executable serves only the declared instance and
     input domain. Out of domain is rejected by dispatch/validator. A change of resolved total/count inside L2 capacity continues to be handled by the already-accepted
     runtime-resolved rules. A recompile cannot be required in every case. When a recompile is needed it must return to Build and update the identity. Silently
     recompiling outside timing and then keeping the old identity is forbidden. Finishing compilation does not exempt the timing responsibility of input-dependent Host preparation.
10. A shared execution base is not the same as reusing `msl-bundle`'s candidate contract, HostTilingPlan, or DSL frontend. Route equality is shown in
    frontend/scheduling freedom. Unified safety and measurement are shown in the lowest execution and evidence root.
11. `tcenv/portfolio/candidate.py`, Metal `search_candidate.py`, and `portfolio_confirmation.py`
    must be designed together: a new DSL projection explicitly binds the formal Track and is handled by the Track validator/build adapter. It is not
    swallowed by a binary MSL branch of whether geometry exists. Search, preflight, and confirmation expected likewise delegate to the corresponding
    frontend. Reusing the PortfolioFreeze/subject document semantics is not the same as zero modification of P2 code and evidence. A DSL
    negative case, an independent expected, and a necessary new-epoch re-record must be added.
    The current `evaluate_task`/`CanonicalBundle` forces `GeometryPair + ResolvedGeometry` and a frozen geometry entry.
    A first-period DSL must take a real `kernel_pipeline`-compatible path. If graph is enabled later, a versioned tagged
    ExecutionPlan must be introduced first: kernel keeps GeometryPair/selection_parity. graph freezes the compiled executable digest,
    the input/output/workspace binding table, and the encode plan, and it replaces the corresponding artifact entry, expected, and
    dispatch check. It does not synthesize a stage/grid. Before this build seam is filled in, graph must not enter MT2/MT3.
    Each build adapter must probe the real `{frontend/compiler name and version, key options,
    OS/device facts}` at Build time. They enter the compile profile, the expected rebuild, and the cache key. A frontend upgrade changes the build identity even if the source is unchanged. MT3 adds a compiler-version-drift negative case.
12. When functions covered by the prompt fingerprint, such as `signature_stub`, `render_contract`, and `_check_command`, are modified,
    `current_prompt_sha1` advances by design because the source bytes change, even if the old output string is unchanged. The new
    fingerprint and the authorization effect must be recorded, and at the same time a golden snapshot pins the old `msl-single/msl-bundle` TASK.md and
    `TaskBinding.presentation_sha256()`. An unchanged output must not be miswritten as an unchanged prompt fingerprint.

**Fixed negative cases:** an unknown DSL, an unknown media type, a missing role, a forged MSL suffix, an op/shape field mixed into the registry,
an unregistered frontend, an execution-adapter drift, the worker reading the default registry, and an old Track resume changing the Track.

**Acceptance:** the CPU/real Metal anchors of the existing two Tracks pass. The old and new schemas are not both read. A registry digest change is handled as
a new identity. The bytes of the old evidence files are unchanged.

### MT2: a real vertical slice of the first DSL Track

**Goal:** open the first non-MSL DSL Track with a fixed human candidate. Do not call an LLM.

**Minimal positive cases:**

1. one simple elementwise/normalization candidate, proving source parsing, build, execution, and correctness;
2. one small example that can prove this DSL's **independent scheduling ownership**. It may be a Host work-list, Device-side scheduling, or a stage/schedule representation that matches its
   ExecutionKind. The input-driven part is all timed. If graph is approved later, a graph partition may be used as the proof.
   Every DSL must not be forced to imitate `msl-bundle`'s Host planner file;
3. one comparison example with the same semantics as an existing MSL candidate but a different internal Host/work-list.

**Must prove:**

- the DSL source and the frontend identity enter the candidate/build identity;
- the first compile/load/execution happens only in the bounded worker;
- a compile failure has only a partial build. A timeout/crash has no full build. The first tracing/lowering/compile of graph/JIT
  must happen in that Build phase. The compiled executable digest enters the identity. A timed first-compile negative case must be rejected;
- the generated artifact and the frozen geometry enter the artifact set before the artifact identity is computed;
- the actual execution has an independent record. A launch/time self-reported by the DSL cannot be the only source;
- correctness uses `tolerances + scaled_error`, including the `read_write` final value;
- input-driven Host work enters the candidate E2E;
- an undeclared resource, a path escape, an arbitrary host include, an illegal import, and a guard/span violation are rejected;
- the Track adapter, candidate contract, or HostTilingPlan of `msl-single/msl-bundle` is not imported or called to impersonate an independent route. What must be reused is the Metal execution-audit base split out by MT1, rather than writing another unaudited runtime;
- for a DSL runtime with JIT/a mutable cache, first prove that the first graph compile has already finished in Build. When a shape/segment change needs
  a recompile, it must return to Build and update the identity. Then use the registered fresh-rotation, stateful timing, or L2 ordered
  mixture protocol, interleave different input addresses and different `cu_seqlens` values, and prove that a timed call still reads this input;
- when warmup and timed use the same input, only an input-independent build result may be reused. An input-dependent plan must be invalidated and recomputed. When fresh-rotation/mixture uses a different value or address, the cache key, the hit, and each input-dependent
  prepare must be auditable. "Internal behavior of a closed-source runtime" cannot be used as an exemption;
- an interleaved input must belong to a pre-registered evaluation instance and timing plan. The shape, the baseline, or the measurement register cannot be changed temporarily in order to catch a cache.

**Only after it passes may that Track be marked available, and it covers only the accepted capabilities. It does not claim that every DSL program can run.**

**MT2 current progress (TileLang /2; real Metal and the independent final review are both complete):** the user separately authorized this round's real Metal
GPU acceptance. `tilelang-pipeline/2` was added and `/1`'s `interface_only` frozen replay was kept. `/2` is open only to a fixed human
candidate-owned `kernel_pipeline`. A single stage, a candidate-owned two-stage work-list, and a same-semantics MSL comparison all passed a real
build/ABI/read_write correctness/dispatch/fresh rotation. The shipped registry also passed directly. r4 and r6 each had **7/7**
GPU nodes passing. The r4/r6 candidate/bundle/artifact identity agrees. The final focused CPU regression was **105 passed**. A frontend/
sandbox failure is partial. An out-of-bounds access is unsafe. A generated-artifact/native tamper is rejected by an independent audit. The r5 noisy history is kept.
The attempt-absolute SourceName of `device_ir` has been normalized to the logical `kernel.py`. The artifacts of two independent builds are reproducible.
The acceptance package has left the working tree. The restore command is `git checkout 795c34e1d4b8eda094f78cfec223ef26a1218eba -- tests/support/golden/shared/多DSL-Track-阶段验收/MT2`. That package's verifier/manifest has passed. The independent DeepSeek Flash
reviewer has returned `done=true`. The log digest is in `MT2/review.json`. `/2`'s `available` covers only the `kernel_pipeline` accepted then. LLM generation and the fixed-slice fresh were completed in MT4 and MT6. Graph was not done. speedup publication is still closed.

### MT3: the second DSL Track and the equality proof

**Status: not started, and it is no longer work of this round.** An independent scope review has cancelled the second non-MSL DSL. If MT3 is opened later, it means Graph/JIT. It does not mean hooking up another DSL. The list below is the original plan. Do not treat it as a current task.

**Goal:** use a second non-MSL DSL to prove that MT1/MT2 are not a one-off special-case hard-coding.

**Main work:**

1. hook up the second DSL at the same contract and test level as MT2;
2. reuse the shared harness and the Metal execution-audit base. Do not reuse the first DSL's Host planner, internal work-list, or private execution format;
3. form a comparison of three independent candidates, "MSL, DSL X, DSL Y," on the same semantic task;
4. a structural test proves the three routes can be registered as equals, with no master/slave lowering relation;
5. for the same candidate bytes, under the same contract/Track, obtain an author-neutral structural verdict.

**Fixed negative cases:** DSL X calling DSL Y's evaluator, two Tracks sharing a cache but with identities not isolated, the first Track's evidence
endorsing the second, impersonating a second DSL by changing only the file extension, and self-reporting a complete execution while a Host step is missing.

**Pass condition:** both new DSL Tracks have real Metal mechanism evidence. A route that passes only a CPU simulation can keep only
`interface_only` or a simulated identity.

### MT4: LLM/human candidate generation and tool-contract hookup

**Goal:** let an LLM generate the corresponding DSL candidate by Track, while also allowing a human to submit a candidate of the same format.

**Main work:**

1. TrackRenderer renders the unified OpSpec/reference/ABI, and that Track's DSL delivery text. It does not provide per-task tiling.
2. `taic/task_binding.py`, `prompts.py`, and `kernel_agent.py` use the submission text and the tool contract provided by the Track.
   They no longer know only the `msl-bundle` envelope.
3. The DSL source, the Host scheduler, the schedule, and the auxiliary files are kept throughout extraction, quick check, evaluate, and replay.
4. The same task may start an independent `taic run` on different Tracks. The default committee/model budget/agent turns/seed agree.
   A difference must be recorded explicitly. Results of different generation conditions cannot be interpreted directly as the DSL itself being better or worse. Compile speed does not have to be disguised as the same,
   but each Track must have a finite, registered per-track build timeout and a total search wall/cost cap. It cannot build without a bound.
   The search report records the best metric, agent turns, build time, and total_search_wall_sec together, separating the algorithm effect from the search cost.
5. resume/replay continue to use the recorded Track and the full identity. The CLI changing the Track is rejected.

**Test strategy:** first finish the unpaid tests with a deterministic fake agent/fixed submission bytes. A real LLM vertical slice needs a later
separate authorization. Without authorization it can be marked only "protocol/fixture passed." It cannot be written as a real model generation already accepted.

**MT4 current progress (TileLang /2; correctness-only generation/evaluation and the independent review are complete):** the prompt, the ABI→PrimFunc
signature, the non-executing packer, the `.taic` envelope, the explicit DSL projection, production evaluate, the Orchestrator, snapshot
restore, and the resume dry-run are hooked up. fresh confirmation still belongs to MT6. One real DeepSeek Flash ReLU initial generation
(seed 4, max_rounds=0) spent **$0.295137132**. 6 cases (including IEEE) passed. `best_speedup=1.0` is only a placeholder.
There is no fresh performance/publication. Production `evaluate_candidate` and the fake-agent snapshot restore both passed.
The real replay recorded `relu_kernel_kernel grid=(64,1,1) threads=(512,1,1)`. The fixed CPU 5, the fake-agent GPU 2,
the MSL focused regression 114, and the full CPU safe suite 4963/26/13 are all kept at the original boundary. The 26 failures are only the known P2 epoch.
`test_tolerance_verdict` has been parallelized by the frozen combination (102 nodes/132 seconds. The combination and the assertions are unchanged).
The MSL test-seam regression of `track_adapter._evaluate_in_process` has been minimally fixed. The independent review with actor/reviewer separation
returned **done=true** (restore command `git checkout 795c34e1d4b8eda094f78cfec223ef26a1218eba -- tests/support/golden/shared/多DSL-Track-阶段验收/MT4`). The signed scope is still only correctness-only
generation/evaluation/replay. It does not mean MT0/MT3, the second DSL, Graph, fresh confirmation, or speedup publication is complete.

### MT5: lightweight multi-Track batch exploration and result summary (moved up to after MT1a)

**Goal:** first implement an outer tool with the existing `msl-single/msl-bundle`. It calls the existing single-Track flow one by one and reads
the results. It does not rewrite TrackRegistry, the Orchestrator's internal search, or performance confirmation. After MT2–MT4 are complete, a new DSL only needs to
join the participation list and reuse the same summary schema. The protocol is not discovered to be missing a field only after every DSL is complete.

**Current interface and cost boundary:** `taic/track_explore.py` and the `taic track-explore` subcommand are implemented. `--config` reads a versioned configuration
and serially starts a real single-Track run whenever a Track × instance `run_dir` has no `result.json`. This is not a read-only preview: it may call a paid model and run a GPU.
Only adding `--summarize-only` skips those launches, reads existing run evidence, and writes the summary file. A non-empty directory without `result.json` triggers the resume interlock;
the batch tool cannot silently resume it. See `taic/track_explore.py::explore_tracks` and the subcommand definition in `taic/cli.py`. This tool must not become a new central scheduling framework.

**Input document:** a versioned `track_explore.json`, containing at least:

```text
schema_id / task / target / participating_tracks
benchmarks: 非空、去重的 [{dtype, size, usage}]；len==1 是单实例，len>1 是多实例探索
run_seed + master_seed + 输入生成器/seed 派生算法版本（相同；不要求跨候选字面 confirmation_seed 相同）
comparability_digest（由下方共同可比元组计算）
shared correctness/baseline/evaluation/confirmation config
per-track generation config、独立 run_dir 与 build_timeout_sec（每项都是 participating_tracks[] 里的字段，
可经 TAIC_TRACK_BUILD_TIMEOUT_SEC 传给子 run；必须有限，可按 frontend 能力登记）
generation_policy（schema 1 只接受 serial，见执行规则 2）
max_agent_turns（每个 track×instance 默认一致）
budget_scope=per_track_instance 或 per_track（必填、无默认；两种不得混算）
max_total_search_wall_sec / budget_usd（按 budget_scope 有限，summary 另记实际总和）
output path / selection policy version
```

**Execution rules:**

1. Each Track uses an independent run_dir, cache, build, evaluation, and confirmation;
2. the default is serial, to avoid concurrent GPU measurement disturbance and uncontrolled cost. quiet confirmation is serial. The current schema 1's
   `generation_policy` accepts only `"serial"`: the single-Track interface has not yet split generation from quiet confirmation,
   so parallel generation is rejected with a typed error. It is not turned on by default;
3. the first round adopts **plan A: a same-distribution exploratory comparison of each one's existing confirmation**. The HMAC message of the existing fresh seed
   contains `portfolio_freeze_digest`. When the candidate/Track differs, even if the run/master seed is the same, the freeze,
   the confirmation_seed, and the actual fresh input also differ. Therefore what must be the same is the run/master seed, the derivation-algorithm version,
   the task/instance, the input generator, and `comparability_digest`. **A literal cross-Track
   confirmation_seed must not be required or claimed to be the same, and the same fresh input must not be claimed.** search/fresh stay separate. master/unseen do not enter
   the candidate view. The summary can give only an exploration winner. Formal publication returns to the existing publication chain.
   If a true same input is needed later, **plan B** may be opened separately: a candidate-independent track-explore fresh-seed derivation, an independent confirmation
   epoch, and a same-input remeasurement. It is not the existing unique publication predicate. It cannot be disguised as "read-only of existing results." The winner still returns to the formal chain.
4. `comparability_digest` is computed from the canonical digest of the shared tuple: `opspec_digest`, the instance
   `(dtype,size,usage)`, the reference implementation digest, the baseline implementation/environment
   digest, the target/device, protocol_version, the timing discipline, and the input generator and seed-derivation algorithm version.
   A shared digest that disagrees is only displayed. It does not participate in selecting the best. Each Track's full build/evaluation identity is still kept separately.
   The full identity must not be omitted or assumed to be the same just because comparability is the same.
5. `benchmarks[]` used for a performance ranking must have `usage="benchmark"`. golden/correctness-only may be explored and reported separately,
   but it cannot manufacture a performance winner. A task with no baseline can only be correctness-only;
6. the summarizer accepts only a valid candidate recognized by the existing unique publication predicate. A self-reported best, timing uncertain, a failed batch,
   a fallback mixed in, or an identity mismatch are all eliminated;
7. the summarizer does not recompute a speedup in another register, and it does not directly modify the catalog or a historical best.

**Default selection rules (frozen by MT5; adjustable by an independent review):**

- Keep the unique register: `latency_ratio = candidate/baseline`, `speedup = baseline/candidate`. The existing
  `latency_ratio <= 1.10` is the maximum regression-tolerance gate. It is **not** `<= 1/1.10`, and it is not a requirement of at least a 1.10x speedup.
- **Single instance (len==1)**: follow the existing validity and the unique publication predicate of the run type that instance belongs to. A failure of any of correctness, identity,
  fresh confirmation, or quiet timing eliminates first, then sort by the confirmed `latency_ratio` ascending.
  If an extra requirement of `speedup > 1.0` is wanted (rather than allowing a 10% regression), it must be approved separately in the MT5 implementation review as a stricter
  exploration admission gate. It cannot be claimed that the current `verify_subject_document` already contains it, and the existing publication gate cannot be rewritten.
- **Multiple instances (len>1)**: first make explicit whether it is "one candidate per Track covering every instance," or "each Track selects
  one best candidate per instance." The default adopts the latter and names it **per-track per-instance best bundle**: each Track
  first composes its own best confirmed candidate on each instance into one competing vector, then compares that whole vector with the other Tracks' complete vectors. The end
  still selects only one winning Track. It is not assembling a champion from different Tracks for each instance, and it is not a cross-Track runtime portfolio.
  It does not change the non-goal of §1.2. Each route must cover every declared instance. A missing instance, incorrect, an identity/confirmation failure,
  `timing_uncertain`, or any instance's effective/specialized `latency_ratio > 1.10` eliminates the whole route.
- After the multi-instance gate, the default sort uses a **pre-registered, equal-weight `geomean(per-instance latency_ratio)` ascending**, so instances of different
  time scales have an equal voice. The equal-weight geomean sorts only after every instance has passed the hard gate. It cannot be used to hide a local failure.
  The un-normalized `sum(candidate_us)/sum(baseline_us)` is not used by default, because it is dominated by a long-running instance such as paper.
  If the business explicitly needs a total-work register, the weights and the reason must be frozen before the run and enter the evaluation identity. The weights must not be
  adjusted or truncated after the result.
- `worst-shard latency_ratio` is only a hard gate and a tie-break on a tie. After that a complete tie is broken deterministically by the candidate identity.
  When there is no valid candidate, output `no_winner`. The gate must not be lowered to manufacture a winner.
- The current single-Track `taic run` mainly produces one `(dtype,size)` result. It does not naturally contain multiple shards. MT5 must call/summarize, benchmark by benchmark,
  the corresponding run_dir, result, confirmation, and identity. It must not pretend a single run already has multi-shard evidence.
  If the P2 multi-shard portfolio activation path is reused, it must be accepted separately under its whole-domain, fallback, and publication semantics. They cannot be mixed.

**Output:** `track-explore-summary.json`, recording the participating benchmarks, each Track's run identity, the candidate/build/
evaluation identity, comparability_digest, the run/master seed and the derivation-algorithm version, each one's actual confirmation_seed and
fresh input identity, the confirmation status, the per-instance metrics, the elimination reason, the winner, the selection policy digest, agent turns,
the build time, and `total_search_wall_sec`. The best performance and the search cost are presented separately. The same directory also writes
`<stem>-observations.json` (`taic.track-explore-observations.1`), recording wall/cost/returncode per run.
The summary is generated in the same period as it and cross-checked (observe refuses to display when it reads an inconsistency).

A multi-instance winner is recorded as `(winning_track, per-instance candidate identity vector)`: sorted by `instance_key`,
each item contains at least `(instance_key, candidate_sha256, build/evaluation identity)`, and its canonical digest
is `exploration_bundle_digest`. It is not a runtime PortfolioCandidate, and it does not enable cross-Track dispatch.
The first-round winner is an exploration winner. The summary does not impersonate the same fresh input or formal publication authority. Formal publication still takes the existing policy.

**Fixed tests:** all success, partial incorrect, partial unsafe, no baseline, no_winner, a different baseline,
timing uncertain, cache cross-use, Track drift, a plan-A positive case of the same master/algorithm but a different freeze producing a different confirmation_seed, forbidding a claim of the same fresh input, a comparability_digest mismatch that is only displayed, plan B not impersonating the existing confirmation,
a non-fresh seed, the single-instance 1.10 boundary,
an extra `speedup>1.0` exploration gate (if approved), a missing instance, per-track per-instance best bundle, forbidding a cross-Track assembled champion, equal-weight geomean taking priority after the gate,
a long-running instance no longer monopolizing, worst-shard only as a hard gate/tie-break, a counterexample of geomean hiding a failure, a different build timeout
but the same agent turns, serial quiet confirmation, idempotence of a repeated run, and resume interlocking.

### MT6: real Metal batch acceptance and the performance boundary

**Current progress (real Metal fresh has passed, and the scope has been closed):** `/3` uses a stable
`expected_fresh_subject.cache_key` to enter BuildProfile. The new `tcenv.track.tilelang.metal-build.2` descriptor
contains only a stable candidate/frontend/artifact identity. The full attempt evidence is kept in BuildEvidence.log, so native_digest
does not drift with the attempt. `/2`'s contract and task-pack closure were not changed. Registering `/3` advanced the registry and the prompt once each
(registry `596474db…`→`9b85fa11…`, prompt `cfb02704…`→`162d027f…`). builder/probe, confirmation/
activation, V2 expected, confirm/_evaluate, run_config/Orchestrator/Snapshot dry-run, and the identity negative cases are all hooked up.
Two independent real Metal builds, the dispatch, and the fresh identity of the fixed DeepSeek ReLU candidate all passed. BuildProfile,
the artifact set, and the native digest are stable. Every golden that was executed is confirmed. All twenty-one full fresh sidecars are kept,
12 confirmed + 9 timing_uncertain in total. r7 of a barrier every round still had every ratio >1.10 and was not adopted. After changing to
**native concurrent + a barrier every 2 rounds**, r8 was confirmed all three times, with ratios 0.9596/0.8347/0.8963,
all ≤1.10, reaching `stable_fresh_timing=true`, `fresh_confirmation_stable=true`, and
`performance_gate_passed=true`. `/2`, MSL, and P3 do not add a barrier. `/3` has been registered available on the r8 evidence.
The default build/evaluate, the fresh benchmark (ratio 0.803613), golden, activation, and a non-dry-run resume all passed.
The new registry digest `9b85fa11…` and prompt SHA-1 `162d027f…` are recorded. The old MT2/MT4 packages were not rewritten.
`/3` is `registered=true/selectable=true/default_registry_validated=true/reviewer_done=true`.
The fixed `/3` ReLU slice has passed an independent review. `publication_allowed=false`. The same paragraph later records the full MT6 `done=true`.
The three-Track real batch exploration of `affine_ramp` is complete: `msl-single`, `msl-bundle`, and TileLang `/3` are all
confirmed/eligible, with ratios 0.156119/0.153255/0.074707. TileLang is the `exploration_winner`.
`formal_publication=false`, `same_fresh_input=false`, `cross_track_runtime_portfolio=false`, and
`track_explore_reviewer_done=true`. r10 was rejected by the reviewer because a field was added after the observation, the fallback lacked execution evidence, and the build duration
was under-counted. `review-r10-rejected.json` is kept. r15 regenerated the same-period observation/summary, filling in
`observed-execution.json`, a real `native_batch_calls=0`, the full build evidence, and the cost/turn check.
The evidence is in `MT6/evidence/track-explore-r15/`. The MT6 verifier passed. r15 has passed an independent review (`review-r15.json`).
The reviewer independently recomputed the summary and it agrees completely with the archive, and reran 142 compatibility nodes, 55 contract/registry nodes, and the
MT0/MT5 verifier. `scope-decision.json` has formally adjusted the MT6 scope to **MSL + TileLang**. A third DSL is no longer added.
`scope-review.json` has independently signed the scope review as passed. The full MT6 is `done=true`. `publication_allowed=false`.

**Goal:** verify the multi-DSL Tracks and the lightweight batch tool on real Metal with a fixed candidate, rather than doing only a mock.

The acceptance list below is the original plan. The signed scope follows "current progress" above and the top: the real routes are `msl-single`, `msl-bundle`, and TileLang `/3`.

**Acceptance content:**

1. the original plan wrote the existing two MSL Tracks and two new DSL Tracks. What this round actually built and executed independently is the two MSL Tracks and TileLang `/3`;
2. the same task, input, baseline, seed, timing, and confirmation rules;
3. the batch tool generates each run_dir and the summary. The live result agrees with the archive;
4. at least one scenario has more than one valid candidate, proving it really can select the best by the frozen rules;
5. there are also incorrect, no-valid-candidate, and timing-noise scenarios, correctly outputting an elimination or `no_winner`;
6. each shard independently satisfies the existing performance gate. paper/geomean cannot hide a failure of small or another shard;
7. when there is no real fresh evidence it stays blocked. A lucky round is not picked.

**Performance discipline:** candidate wall / fastest registered baseline wall. Diagnostic GPU-only, an upstream public multiple,
a simulator, and a successful build cannot replace production fresh evidence.

**Qingwei:** if DSL parity is done, only the offline simulation is reused, outputting `simulated=true/publication_allowed=false`.
A real NPU claim is not started. NPU-P0 is not lifted.

### MT7: documents, observability, regression, and the independent final review

**Current progress (documents, read-only observability, and the final review are complete):** `README.md`,
`README.zh-CN.md`, `backends/metal/wiki/tilelang.md`, `wiki/INDEX.md`, and `docs/agent-skills.md`
have been updated with the `/1`–`/3` facts and boundaries. `observe/track_explore.py` and `/api/v2/track-explore` provide a read-only
r15 winner/ratio/cost display. It is not publication authority. MT7 has left the working tree. The restore command is `git checkout 795c34e1d4b8eda094f78cfec223ef26a1218eba -- tests/support/golden/shared/多DSL-Track-阶段验收/MT7`. That package's verifier
and manifest passed. 3 observe nodes plus structure, 9 nodes in total, and 45 track-explore nodes passed.
r15 has passed an independent review. r10 stays rejected. The scope has been closed to MSL + TileLang.
`done=true`, `publication_allowed=false`. Graph and unbounded search are not open.

**Main work:**

1. Update the multi-Track comparison document: move a completed DSL Track from "goal" to "current fact." Unfinished items stay as goals.
2. Update `AGENTS.md`, `.pi/skills/shapeforge/SKILL.md`, and the necessary backend DSL guides. Write only verified capabilities.
3. If the public way of using it changes, sync `README.md`, `README.zh-CN.md`, `CONTRIBUTING.md`, and
   `docs/agent-skills.md`. Do not create `docs/README.md`.
4. `observe` may optionally add a read-only filter by Track and a batch-summary display. The dashboard must not become publication authority.
5. Trim repeated goal statements in the multi-Track comparison document: the detailed definition stays in section 〇 and the common misunderstandings. The body focuses on the mechanism. The same negative sentence is not emphasized again and again.
6. Every MT phase's verify/manifest, fixed negative cases, real Metal evidence, and independent reviewer conclusion are complete.
7. The final independent RLAR reviewer checks candidate freedom, route equality, evidence not being cross-used, no weakened tests, and no unauthorized cost.
   The reviewer finally outputs only a legal `{done, notes}`. The main session must not sign itself.

---

## 5. Test and evidence requirements

### 5.1 The fixed test layers of each phase

| Layer | Content | Must not impersonate |
| --- | --- | --- |
| Pure CPU/schema | registry, candidate, frontend identity, CLI, batch summary, and negative cases | A real build or Device execution |
| worker/protocol | a compile failure, a trap, a timeout, resources, identity, replay, and a fresh input | Metal correctness/performance |
| Real Metal | DSL build, Host+Device, dispatch, correctness, timing, and fresh confirmation | A general proof of every shape/every DSL program |
| Qingwei simulation | semantic/protocol/identity parity | Real NPU correctness/performance |
| fake agent | DSL generation, file fidelity, batch calls, and failure handling | Real LLM generation quality |

### 5.2 Ordinary commands

A read-only/CPU phase uses:

```bash
uv run pytest -q -m 'not gpu and not llm and not slow'
```

Serial diagnosis of a single failure:

```bash
uv run pytest -q -n 0 <nodeid>
```

Real Metal runs the corresponding fixed nodes only after the user explicitly authorizes it. `taic run`, `taic resume`, a real
`taic track-explore`, and a real LLM evaluation each need a separate authorization and a cost/time cap.

A phase must not be completed by deleting a test, skip/xfail of a GPU node, deleting a shard, lowering a tolerance/performance gate, or picking a faster round.

### 5.3 The evidence identity of each phase

Record at least:

- HEAD, the working-tree manifest, and the baseline epoch;
- the TrackSpec/registry/schema digest;
- the DSL source/frontend/compiler/options identity;
- the candidate/source/geometry/bundle/artifact/native identity;
- the actual build/execution/dispatch;
- the baseline/oracle/environment/evaluation identity;
- fresh confirmation and quiet timing;
- the `simulated/publication_allowed` boundary;
- the fixed node ids, the negative cases, and the verifier's own self-test.

Build evidence does not replace evaluation evidence. A Raw Observation or self-reported JSON does not replace a real execution.

---

## 6. The main risks and the corresponding blocking conditions

| Risk | Blocking condition |
| --- | --- |
| Two DSLs suitable for the local target cannot be found | MT0 blocked. Do not introduce CUDA/CANN. Do not pad the count with an MSL rename |
| Named multi-DSL, but in practice all forced into the existing `msl-single/msl-bundle` Track | At least one route structurally proves it does not pass through the existing Track contract/adapter. A backend generating MSL does not automatically reject it, but a toy thin wrapper does not count as an independent frontend |
| Using a toy DSL or a Qingwei simulation to make up the second route | A toy self-built format must not be counted. Simulation is always `simulated=true/publication_allowed=false`. The overall Metal goal stays blocked |
| Each DSL rebuilds a safety/timing executor | If MT1 has not split out the shared Metal execution-audit base, it must not enter MT2/MT3. A closed-source runtime must not bypass it |
| DSL JIT/a global cache hides input-related preparation in warmup | A failure of the fresh-rotation/mixture interleave and the cache-hit audit blocks it. A timed self-report cannot be the only thing looked at |
| Turning a Track into a per-task algorithm registry | A schema/structural test rejects op/shape/tile/planner fields |
| A new DSL bypasses the worker or the timing | A control-machine compile/load negative case, or a failed audit of input-driven Host timing, blocks it |
| The DSL source/frontend identity is lost | A source/frontend/options/artifact digest negative case. If it cannot replay, it is blocked |
| Evidence of the Tracks is cross-used | A cache/build/confirmation identity isolation test. Old evidence must not be inherited directly |
| Calling the fresh inputs of different candidates the same input | Plan A declares only a same-distribution exploratory comparison and records the actual seed/input identity. The same input must be plan B separately. The old derivation rules are not changed |
| Different evaluation registers cause a fake race | A comparability_digest mismatch is only displayed. Each Track's full identity is stored separately. No winner is selected |
| Picking a lucky run in order to produce a winner | `timing_uncertain`, quiet fresh, and no_winner negative cases. Deleting a failed shard is forbidden |
| The batch script swelling into a central scheduler | The code boundary allows only batch start, read, check, and summary. TrackRegistry does not race |
| A real LLM is not authorized | A fake agent can prove only the protocol. The real generation status must not be marked complete |
| A Qingwei simulation being treated as a real NPU | Force `simulated=true/publication_allowed=false`. NPU-P0 is not lifted |

---

## 7. The completion definition

The 10 items below are the completion definition at drafting time. The boundary actually signed this round is at the top: two MSL deliveries plus TileLang `/2` and `/3`, plus the batch exploration, the documents, and the final review. "At least two non-MSL DSLs" in item 1 has been cancelled by the scope review. It cannot be used to record this round as unfinished. Graph, a third DSL, unbounded search, and speedup publication are still not open.

The completion conditions at drafting time are:

1. at least two non-MSL DSL Tracks each have independent, real Metal build-and-execution evidence;
2. they coexist as equals with the existing MSL Track. At least one does not pass through the existing `msl-single/msl-bundle` Track contract or adapter. Whether the backend generates MSL is not the criterion. An independent frontend/optimization/scheduling and identity are the criterion;
3. each route may own an independent Host schedule. A central per-task planner or a pattern-compilation system was not introduced;
4. the full-chain identity of LLM/human candidate generation, extraction, build, execution, and resume/replay is complete;
5. a lightweight tool can run several Tracks one by one and output the best valid candidate or an honest `no_winner` by the frozen rules;
6. correctness, safety, real dispatch, fresh confirmation, and the unique publication predicate were not weakened;
7. the existing MSL Track regression passes. Historical evidence was not rewritten;
8. every MT phase package, fixed negative case, manifest, and independent reviewer acceptance is complete;
9. a real LLM, real Metal, and a performance conclusion cover only the scope that was actually authorized and accepted;
10. Qingwei continues to be simulation only. A real NPU capability is not claimed.

If only the batch-comparison script is complete, only "the multi-Track result-summary tool is complete" may be claimed. If only a DSL adapter is complete,
only the corresponding DSL Track mechanism may be claimed complete. Neither can by itself impersonate the whole goal being complete.

---

## 8. Review-comment handling record

For the review in `.pytest_cache/argon11.md`, this plan makes the following choices (the historical review text is not changed. The adoption and corrections of the later
`.pytest_cache/argon12.md` are listed separately at the end of this section):

| Review suggestion | Handling | Reason |
| --- | --- | --- |
| "An independent route" should not forbid a backend from generating MSL. Look at frontend/optimization/scheduling independence | **Adopted and narrowed** | The independence criterion is not passing through the existing Track contract/adapter, rather than forbidding an Apple backend. A toy thin wrapper is rejected at the same time |
| MSL is equivalent to PTX, and 99% of routes go through MSL | **Not adopted as a factual basis** | MSL source/AIR/metallib are different layers. The PTX analogy is inaccurate. The percentage has no checkable source |
| If there is only one mature DSL, a Qingwei simulation or a C++ template route may be used to make up the second | **Partly rejected** | Supplementary mechanism evidence may be done, but it cannot stand in for two real Metal Tracks, and a toy DSL cannot pad the count |
| Move MT5 up to after MT1, and verify with the existing two Tracks first | **Adopted** | Lowers the dependency risk, freezes the batch protocol early, and a new DSL joins directly later |
| Split Track Frontend and Target Execution Substrate | **Adopted** | frontend/scheduling independence and a unified Metal execution audit do not contradict. Copying the safety logic is avoided |
| The winner uses a hard gate + a total effective-time sort after the gate | **Adopt the hard gate, and correct the sort later according to argon12** | Pass the hard gate instance by instance first. A single instance compares `latency_ratio`. Multiple instances use an equal-weight `geomean(latency_ratio)`. Total effective time may be only a pre-registered optional register. Do not truncate, and do not delete an instance |
| `latency_ratio <= 1/1.10` and a requirement of at least a 1.10x speedup | **Rejected** | It disagrees with the existing formula and threshold. Keep candidate/baseline <= 1.10. It cannot be changed into another gate |
| Separate the generation-round count from the build timeout, and record the search cost | **Adopted** | Compare search depth fairly, and at the same time set a finite build cap for a slow frontend. Record wall/cost |
| Prevent JIT/a mutable cache from hiding input-related preparation in warmup | **Adopted and narrowed** | Use the registered fresh-rotation/mixture/stateful timing. Temporarily changing the shape or the measurement register is forbidden |
| Trim the repeated defensive statements of the comparison document | **Taken into MT7** | Trim them together after the goal is confirmed and the implementation is complete. Avoid changing the same document again and again now |

For the code-level review of `.pytest_cache/argon12.md`, the following handling is appended:

| Review suggestion | Handling | Reason |
| --- | --- | --- |
| Add the three hard-codings of portfolio candidate, Metal search_candidate, and portfolio_confirmation | **Adopted** | A direct build passing does not mean a single-candidate search and fresh confirmation can run through. The three must be designed and rechecked together |
| Recommend extending project_provider and promise zero P2 modification | **Partly rejected** | The PortfolioFreeze/subject semantics may be reused, but the code path and the identity will advance. A new epoch, a negative case, and a necessary re-record are needed |
| The Metal base distinguishes kernel_pipeline from graph_executable/command_encoder | **Adopted** | Unify the buffer/timing/evidence root. A graph route is not required to invent grid/threads. The graph kind/descriptor is versioned |
| The established fact that MPSGraph/MLX can inject a CommandBuffer directly | **Narrowed to an MT0 verification item** | The external encoding, the Host audit, and the worker boundary need to be verified with the actual API/execution. A black-box runtime is not treated as a qualified Track |
| Distinguish a single-instance taic run from a multi-instance exploration | **Adopted** | The current run does not naturally contain multiple shards. Explicit benchmarks and a per-track per-instance best bundle. Impersonation is forbidden |
| Multi-instance sorting does not use an un-normalized sum/sum. Change it to an equal-weight geomean | **Adopted** | Avoid paper's long time dominating. The equal-weight geomean sorts only after each instance passes the hard gate. It does not hide a failure |
| A single instance must have `confirmed_speedup>1.0` is an existing rule | **Reject that factual assertion** | The current subject verifier does not gate this. If a stricter exploration admission is wanted, approve it separately. Do not modify the unique publication predicate |
| Forbid modifying taskcontract/opspec and the pack digest must be unchanged byte for byte | **Partly rejected** | Isolating the backend factory is right, but the digest contains file content. A general-contract modification needs the actual difference registered and rechecked. Zero change cannot be promised |
| The prompt fingerprint may advance, but the old TASK/presentation bytes need to be pinned | **Adopted** | `inspect.getsource` covers the function bytes. A source change advances the fingerprint. The old authorization effect needs to be recorded explicitly |
| MT0 gives three Apple DSL probe directions | **Adopted as an investigation list** | It is not a list of verified DSLs. Each has to pass the frontend/Host/CommandBuffer/worker/evidence feasibility gate |
| A fixed run/master/confirmation seed across Tracks | **Adopt the shareable part, and correct it according to argon14** | The run/master seed, the algorithm, and the input generator agree. But the freeze contains the candidate, so the confirmation_seed differs. The first round can declare only a same-distribution exploration. It does not claim the same fresh input |
| Include NativeExecutable.kind, the single-source helper, and the descriptor closed set in the inventory | **Adopted** | graph/JIT needs a new kind/descriptor and a schema-4 negative case. A live handle does not enter the bundle |

For the review of `.pytest_cache/argon14.md`, the following revisions are made (its `REQUEST_CHANGES` targets only the plan draft of that time.
It does not automatically change this plan's authorization status):

| Review suggestion | Handling | Reason |
| --- | --- | --- |
| A literal cross-Track confirmation_seed being the same conflicts with the existing freeze derivation | **Adopted. The first round chooses plan A** | The same master/algorithm/instance/input generator, each one's own fresh input, and an exploration winner as the output. A true same input is left to plan B's new epoch. The old derivation is not changed and the existing confirmation is not impersonated |
| graph lacks a geometry seam in evaluate_task/CanonicalBundle | **Adopted and the first period is narrowed** | The first period does only kernel_pipeline. graph must first have a tagged ExecutionPlan, a frozen binding/encode plan, and an artifact/expected replacement. grid is not forged |
| An embedded Python/C++ candidate exceeds the existing worker threat model | **Adopted** | MT0 classifies declarative/embedded_host_code. Without OS-level file/network/credential isolation the latter can only be interface_only. A blacklist does not replace a sandbox |
| TrackRegistry coexists in multiple versions of the same ID | **Adopted** | `(track_id,track_version)` coexist. The old version is for frozen/resume/replay. The new version is for a new run. A fixed-version recovery negative case |
| The MT0/MT1 dependency contradiction | **Adopted. Split MT1a/MT1b** | DSL-agnostic work is separated from the DSL-specific schema. When MT0 is blocked, MT1a/MT5 may be done, but MT1b cannot be frozen |
| comparability_digest | **Adopted and the reason is corrected** | Make the shared comparable tuple explicit, and at the same time keep each one's full build/evaluation identity. Do not claim the full identity must contain the candidate |
| available is scoped by capability evidence. Expanding a capability raises the version | **Adopted** | An unaccepted subset is rejected with a type. A global boolean implying whole-domain support is avoided |
| The frontend's real version/options/device enter the Build identity | **Adopted** | Each Build probe, expected, and cache key are all bound. Compiler-version drift is covered |
| benchmarks limited to benchmark, the budget scope, and the multi-instance identity vector | **Adopted and narrowed** | golden/correctness-only may be explored but cannot be ranked by performance. The budget scope is required (`per_track_instance` or `per_track`, no default). Multiple instances are the winning Track + the identity vector and the digest |
| MT2 does not force a Host work-list. The graph shape/Build boundary | **Adopted** | Independent scheduling ownership is proved by the DSL's form. A compile-time shape is distinguished from an L2 runtime resolved total/count |

For the final consistency review of `.pytest_cache/argon13.md`, three revisions are appended:

| Review suggestion | Handling | Reason |
| --- | --- | --- |
| Correct the conflict between "total effective-time sort" in the argon11 table and MT5's equal-weight geomean | **Adopted** | The review-decision table and the body are unified as: a per-instance hard gate, a single-instance ratio, a multi-instance equal-weight geomean, and total time only as a pre-registered option |
| The first compile of Graph/JIT must belong to Build. A recompile updates the build identity | **Adopted and filled in** | A timed first tracing/JIT and a silent recompile outside timing are forbidden. Finishing compilation does not exempt input-dependent Host timing |
| Rename `per-instance best bundle` to `per-track per-instance best bundle` | **Adopted** | Each Track's own per-instance best vector is compared as a whole package. One winning Track at the end. Do not assemble a champion across Tracks or build a runtime portfolio |

## 9. The suggested implementation order and the authorization points

```text
MT0 DSL 选型与可行性（只读，填实两个 kernel_pipeline DSL）──┐
  ↓ 用户确认两种 DSL 与目标边界                              │
MT1b DSL 合同、多版本 registry、ExecutionKind/native 身份       │
  ↓                                                          │
MT2 DSL X 垂直切片                                           │
  ↓                                                          │
MT3 DSL Y 垂直切片与平等性                                    │
  ↓                                                          │
MT4 新 DSL 的 LLM/人工生成接入（先 fake，真实模型另授权）      │
  ↓ 将新 DSL 加入已验收的 MT5 批量协议                         │
MT6 真实 Metal 批量与性能验收（GPU 另授权）                    │
  ↓                                                          │
MT7 文档、回归与独立终审                                      │
                                                             │
MT1a DSL 无关去特判、CLI/prompt/adapter 骨架（可与 MT0 并行）  │
  ↓                                                          │
MT5 先用现有 msl-single/msl-bundle 打通批量探索与汇总 ──────────┘

Graph/embedded_host_code 若没有各自构建缝与隔离证据，只保留后续工作，不进入首期完成定义。
```

The entry condition of MT1b was originally that two things hold at the same time: MT0's selection is confirmed, and the outer TileLang source-only probe (including the negative cases and the independent review) is complete. The second item has been achieved. The first, "two kernel_pipeline DSLs," was not achieved. An independent scope review later cancelled the second DSL. This is no longer recorded as a current block. TileLang's MT1b, MT2, MT4, MT6, and MT7 have ended within the scope at the top. MT3 Graph was not started. Halide, a toy format, an MSL rename, or a Qingwei simulation must not be used to open another DSL to fill the original plan.

**The completed scope of MT1b (TileLang-first, explicit user approval, 2026-11):** the user then approved advancing MT1b of **one TileLang** DSL Track first. The scope written then covers only CPU/protocol:

- Freeze the task-agnostic `kernel_pipeline` TileLang Track contract (`tilelang-pipeline/1`): the candidate source
  `kernel.py`/`text/x-python`/`dsl_source`, the candidate-owned `host/execution_geometry.json` geometry,
  the frontend/entry/options identity, and the explicit boundary of source-only and a Metal build. A Python DSL is no longer disguised as
  `kernel.metal`, and it is not required to take msl-bundle's HostTilingPlan;
- TrackRegistry is upgraded to `(track_id, track_version)` multi-version coexistence (schema 2, a new epoch): a new run takes
  the highest available version. Frozen recovery/resume/replay rebuilds exactly by the recorded version. A version drift/a duplicate (id, version)/an unknown
  version are all rejected with a type. A schema-1 document is downgraded to replay-only. After the old registry bytes are archived, the original digest can still be rebuilt.
  `(track_id, track_version)` already runs through `run_config` → CLI → Orchestrator → TaskBinding →
  the renderer/evaluator/confirmation gate. When v1/v2 are both selectable, the recorded version still restores v1 (an end-to-end negative case). The recorded version
  is no longer forced through `int()`. If a v1 run's version line has been retired, resume is refused rather than drifting;
- Candidate/CanonicalBundle/ExecutionGeometry take a real `kernel_pipeline` (no graph, no forged
  stage/grid). The build identity binds **the full candidate manifest (including geometry)** + the frontend/options + a device-independent environment +
  the real attempt's terminal state + the closed-set artifact content. The cache key and the expected subject share a source. The same source and a different geometry no longer collide;
- The source-only build seam is connected to a real bounded attempt: the control machine first observes the staged install byte for byte (the MT0-frozen
  `06f3b0ad…`/`380d3486…`/`6ba83c2e…`, 3651 files/134219728 bytes. A correct format but drifted content is
  `IdentityDrift`), then runs the harness-owned entry with the existing lower-level hmz Profile, reads back and checks the artifact
  content, and only then produces `full_build`. An idle spin/garbage bytes/a self-reported digest cannot mint a full build. A Metal build is still a
  typed capability rejection;
- The three seams of portfolio/search/preflight/confirmation reject a DSL by the Track contract. The family is no longer decided by whether geometry exists;
- At the end of MT1b the new Track is registered as `interface_only`: it could not be selected by a new run then, there was no Metal build/dispatch, it could not be confirmed, and it could not be published.
  The current `tilelang-pipeline/2` and `/3` are already `available`. `/1` is still `interface_only`. See the top.
  source-only codegen is a real implementation and can be executed (a bounded fence, 0 dispatch, `publication_allowed=false`),
  but it is not Metal evidence, and it does not turn the `/1` of that time into `available`.
- **r3 review corrections (still in the same epoch)**: (a) the prim_func type of the production entry inside the fence was changed to the current TVM's
  `tvm.tirx.PrimFunc` — the TVM of the pinned `tilelang 0.1.15` has only `tvm/tirx`, not `tvm/tir`. `@T.prim_func`
  actually produces `tvm.tirx.function.PrimFunc`. The old check would `AttributeError`. (b) The build positive case was changed to the legal program of MT0-r5.
  The historical r3 parser-failure input is kept byte for byte (the two differ only in the old import and the `@T.prim_func` decorator). (c) The frozen
  `(track_id, track_version)` explicitly enters preflight, the evaluator's independent expected rebuild, and the whole confirmation/activation
  chain (`Orchestrator._confirm_v2` → `confirm_candidate` → `confirm_subject` → `activation_expectation` /
  `DispatchManifest.from_confirmations` / `validate_confirmation_for_activation` and
  `track_factory._confirmation_identity`). A newly selectable version of the same id does not change an old run's projection, confirmation, or activation. (d) The archived B1–B4 GPU medians were re-recorded by one real Metal backend session inside the review window — only
  `median_us` changed. The candidate/geometry/artifact-set identity is unchanged. It does not belong to MT1b and was not rolled back. It is recorded separately in
  `MT1b/b-evidence-drift.json`. Later the new observation was saved in the independent `B-evidence-rerecord-2026-11-07` and the closed package was restored.
  The original incident record was not changed. The write boundary has been changed so historical records are no longer overwritten automatically.

**What MT1b explicitly had not finished then:** a real Metal build/dispatch/correctness/timing, a production DSL, the `available` status,
a second non-MSL DSL, a real model/paid search, and GPU/NPU evidence. source-only is not the same as Metal or production-usable.
Among these unfinished items, Metal, the available of `/2` `/3`, MT2/MT4/MT6/MT7, and P2-F were completed later. The third DSL and Graph were not done. `publication_allowed=false`.
This round's execution environment refuses a nested `sandbox-exec`, so that real-fence codegen attempt ended with a typed
`backend_capability_unavailable` (the attempt request/driver record/limit report are all kept as evidence). The code path, the artifact
check, and the identity derivation have been implemented against the real attempt and have fixed negative cases, but "really producing one new source-only artifact set" was still not
observed on this machine. See "环境阻断" in the MT1b acceptance.
The MT1b acceptance package is in [`MT1b/`](../../tests/support/golden/shared/acceptance-epochs/fixtures/mt1b/acceptance.md). **MT2 has, under its separate GPU authorization,
completed the implementation, the real evidence, and the independent RLAR final review (done=true)**. The acceptance package has left the working tree. The restore command is `git checkout 795c34e1d4b8eda094f78cfec223ef26a1218eba -- tests/support/golden/shared/多DSL-Track-阶段验收/MT2`.
MT3 Graph was not started. MT4, MT6, MT7, and P2-F were completed later. See the top. A third DSL is no longer added. `publication_allowed=false`.


