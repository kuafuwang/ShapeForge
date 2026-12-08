[English](tasks现状：用途、价值与不足.en.md) | [简体中文](tasks现状：用途、价值与不足.md)

# The current state of `tasks/`: what it is for, why it is not enough, and how it evolves

Date: 2026-10-28

> **One-sentence conclusion:** `tasks/` is the problem set for kernel-writing evaluation, not a production operator library.
>
> **Status of this document (snapshot of 2026-10-28):** the body describes the pre-migration `task.py` / `kernel_triton.py` layout. The current problem surface is `tasks/<op>/opspec.json` + `reference.py`. Preserved v1 lives only in `tests/support/golden/shared/v1-track/`. Keep the analysis below as a record of the shortcomings at that time. Do not treat it as the current directory structure. Section 4 has been updated to the current v2 CLI. The other sections are still the facts of that time.

### Read the historical snapshot against the current state first

| Shortcoming or plan at the time | Current fact (code is authoritative) |
| --- | --- |
| `task.py` / `kernel_triton.py` carried the problem surface | Only OpSpec-v2 directories are live production tasks; v1 files are test fixtures only |
| No independent OpSpec or typed schema yet | `opspec.json` now has a structural schema and semantic validator; `load_task_contract` is the single loader |
| Shapes and default `threads` were hidden in the builder | Geometry is now declared by the candidate's `/* taic-launch */` / `execution_geometry.json`; there is no per-task LoweringProfile fallback |
| `BuildProfile` / `lower(instance, build_profile)` was still a plan | These are historical planning names, not a requirement for the current task directory or a new registry; candidates own geometry |
| A shape dispatcher / fallback was still a plan | Exact dispatch and independent fallback mechanisms exist; production bindings, canary, and rollback are still missing, not the mechanisms themselves |
| NPU had design-reference value only | Qingwei offline protocol and data simulation are complete; real-device acceptance NPU-P0 remains blocked, so no real-device correctness or performance claim is allowed |

Sections 5–8 therefore record **the shortcomings and migration plan at that time**, not a current migration backlog. The old names `OpSpec.json` and `numerics.tolerance_policy` are not current file or field names; use `opspec.json` and `numerics.tolerances`.

## 0. Answer "is it useful" first

| Question | Answer |
| --- | --- |
| Is `tasks/` a production operator library? | **No.** Do not treat it as an RMSNorm/GEMM call library like PyTorch or MLX. |
| Is it a toy? | If it is mistaken for an industrial product, it does look like a toy. As **problems, reference answers, baselines, and self-check material for a kernel-writing agent**, it is a practical tool. |
| Who is it useful for? | Kernel-writing agents, evaluators, performance and verification engineers, and people running search and regression experiments. |
| Can it be deployed directly? | No. It lacks a production binding, registration, a dispatcher, a publication evidence package, canary, and rollback. |
| Is it useful for NPU? | It has offline protocol and data-simulation reference value. The only real production implementation is Apple Metal. No real Qingwei NPU backend/device is connected, and NPU-P0 remains blocked. |

## 1. What this `tasks/` actually is

A kernel-writing task actually needs five kinds of information:

```mermaid
flowchart LR
  A["题面：算什么"] --> T["Task"]
  B["启动合同：怎样调用"] --> T
  C["标准答案：怎样判对"] --> T
  D["性能基线：跟谁比"] --> T
  E["输入与容差：怎样测"] --> T
  T --> S["taic 搜索：模型写候选"]
  T --> E2["tcenv.evaluate：独立判卷"]
```

| Information | Carrier on 2026-10-28 | Current carrier |
| --- | --- | --- |
| Problem statement | `kernel_triton.py` | `opspec.json` + `reference.py`; Triton text remains only in golden and draft-files retained by R0 (the early build-identity phase) |
| Launch / ABI contract | `Contract` | The OpSpec v2 contract, loaded by `load_task_contract` |
| Reference answer | `reference` | `reference.py` |
| Self-check kernel | `naive.metal` / `reference_sources` | Optional `known_good.metal` |
| Input generation | `gen_inputs` + `cases` | `reference.py` and opspec cases |
| Tolerance | `rtol`, `atol_rel`, `exact` | Decides which error is acceptable |
| Performance baseline | `baselines` | A vendor or framework implementation such as MLX or torch_mps, for timing comparison |
| Task identity | `task_fingerprint`, contract/triton hashes | Binds the task, the cache, the run record, and the confirmation conclusion |

**So `tasks/` is the input package required to "write a kernel and grade it." It is not the kernel package that is finally delivered.**

## 2. How the three RMSNorm files were used

The three rows below are the v1 files of 2026-10-28. The current `tasks/rmsnorm/` has no `task.py`, `kernel_triton.py`, or `naive.metal`.

| File | Use at the time | Common misunderstanding |
| --- | --- | --- |
| `tasks/rmsnorm/task.py` | `build(dtype, size)` assembles the evaluation task: it selects the shape, contract, reference, inputs, baseline, and tolerance | It is not the Python API of a production RMSNorm, and it is not a complete OpSpec |
| `tasks/rmsnorm/kernel_triton.py` | The operator specification and the optimization starting point shown to the agent | It is not a reference implementation for the main Python environment to execute directly |
| `tasks/rmsnorm/naive.metal` | A known-correct Metal kernel used to check the compiler, ABI, numerics, and the safety gate | It is not a performance-optimal implementation, and it should not be used directly as a production publication candidate |

`SHAPES = {"paper": (4096, 4096), "small": (64, 512)}` was the two shape tiers of the task at the time. `threads=(256,1,1)` was the Metal launch policy at the time. **The former is a shape instance. The latter is a backend launch decision. They should not be hidden together inside the same builder.** The current shapes are in `opspec.json`.

## 3. What it is concretely useful for now

### 3.1 Give the model a problem with a clear boundary

The model does not receive only the sentence "write an RMSNorm." It can receive:

- the mathematical semantics and the Triton specification;
- input and output dtypes, shapes, and parameter slots;
- a launch contract that is fixed or allowed to be adjusted;
- known constraints, examples, and feedback.

What this reduces is guessing about semantics and the ABI. **It does not guarantee that the model is actually correct or actually fast.**

### 3.2 Self-check the evaluation system itself

`naive.metal` is a known-correct implementation. Handing it to the same `evaluate()` can separate:

- the evaluator, compiler, ABI, or safety gate itself being broken;
- the model candidate being written wrong.

This value is important and easy to overlook.

### 3.3 Independent grading

The evaluator checks the candidate with `reference`, the input distribution, the tolerance, the guard band, and multiple launches. It does not only listen to the model reporting "I finished it."

The current gate order is:

```text
编译 → ABI → 安全 → 数值 → 计时
```

Passing numerics only means this check passed. It is not formal equivalence, and it is not "faster."

### 3.4 Compare different candidates and schedules

The same problem can compare:

- candidates generated by different models or committees;
- different tiles, threadgroups, buffers, pipelines, or algorithm variants;
- at the time, a candidate could be compared with naive, vendor libraries, and a compiler baseline; current comparisons use only implementations registered in `baselines.json` (the Triton→Metal compiler baseline is retired);
- the search best and a later independent confirmation value.

### 3.5 Do regression and experiments

At the time, `Task` was used by both `taic.orchestrator` and `tcenv.evaluate`. Currently `TaskBinding` / `TaskContract` gives the same problem surface to search and `V2LocalEvaluator`, which then projects an evaluation `Task` inside the worker. `task_fingerprint` binds run and confirmation to task identity, reducing the risk of using another problem's evidence for this one. Do not treat the deleted outer `evaluate()` as the current entry point.

## 4. How to use it in practice now

### 4.1 Read-only inspection, with no device or model

```bash
# 看任务清单：只列 v2 标准目录（dtype/size/inputs/min_bytes/flops）。--size 默认 paper；某题没有这个档时退回它的默认档。没有 --legacy。
uv run python -m tcenv.cli tasks --size small

# 查看已有搜索的结论（只读）
uv run python -m taic.cli brief RUN_DIR
```

`tcenv tasks` lists only standard v2 directories. Its only argument is `--size`. `tcenv show <task>` prints the current problem statement, ABI, and reference through `bind_task`. `naive` and `eval` are no longer on the `tcenv` command line. The evaluation entry is `tcenv eval-v2`. The problem statement itself is read directly from `tasks/<op>/opspec.json`.

### 4.2 Self-check with a known-correct kernel (needs an explicit GPU authorization)

```bash
uv run python -m tcenv.cli eval-v2 kda tasks/kda/known_good.metal --quick
```

In v2, `known_good.metal` is only read by `load_task_contract` and counted in `known_good_sha256`. There is no dedicated
self-check subcommand. To run it, hand it to the same `eval-v2` path as a candidate (only some tasks include this file).
This path does not call an LLM and has no model cost, but it does compile and execute a real Metal kernel.

### 4.3 Evaluate your own kernel (needs an explicit GPU authorization)

```bash
uv run python -m tcenv.cli eval-v2 rmsnorm /path/to/kernel.metal --quick
```

The arguments of `eval-v2` are `<task> <kernel.metal|envelope>` plus `--quick` / `--timed` (also `--dtype` / `--size`, and `--seed` / `--reps` / `--json`). `--dtype` defaults to `fp16` (only `fp16` / `bf16` are accepted). When `--size` is omitted, a problem that declares a `paper` tier uses `paper`; otherwise it uses that problem's default tier (`discovery.default_instance.size`; if the document does not write `discovery`, the first declared tier). `--quick` does only compilation, ABI, safety, and numerics. `--timed` adds timing. When neither switch is given, the path is `full`, which also runs timing after correctness; current v2 `full` no longer includes tight shader validation, and local/remote production adapters reject `mode=validate`. An evaluation envelope must add `--track` explicitly: an `msl-bundle` package uses `--track msl-bundle`, and a TileLang package uses `--track tilelang-pipeline` (its highest accepted version). The default `msl-single` is delivered as a single MSL file. It does not switch automatically from file contents.

### 4.4 Let a model search (needs a separate explicit authorization for model cost and GPU)

Use `taic run` / `taic resume`. They are not "run the tasks directory." They start the full chain:

```text
新会话生成候选 → 外层独立评测 → 反馈 → 搜索 → 确认复测
```

**The commands above are usage examples only. This document did not execute them.**

## 5. Shortcomings seen on 2026-10-28 (historical)

### 5.1 It was an MSL-specific problem fixture, not a neutral semantic contract

| Problem | Concrete form | Consequence |
| --- | --- | --- |
| Semantics and launch policy are mixed | RMSNorm's mathematical semantics, shape, and `threads=256` are all written in `build()` | It cannot be reused neutrally on NPU, and the launch policy is also hard to review on its own |
| There is no independent OpSpec schema | `Contract`, `Task`, and `Task.meta` each carry different facts | A new field easily creates two sources of truth, and an AI does not know which one to trust |
| Tolerance, reference, and baseline are coupled to task assembly | This information exists only as a Python implementation and a calling convention | It is hard to version, retrieve, validate, and migrate independently |
| `meta` is a dict | `ieee_*`, `domain_case`, `source`, and similar keys have no typed schema | An AI cannot reliably enumerate them, reject unknown keys, or diagnose at field level |
| `spec_text` is fixed as a Triton template | Each IR/DSL route has no independent problem statement or skill binding | With multiple IR/DSL routes it is easy to force one template onto every backend |

### 5.2 The current problems are not a hidden production oracle

The reference, naive source, shapes, and baselines in `tasks/` are readable engineering material, mainly for development and evaluation. **They are not a complete hidden anti-cheat test set.**

Trustworthy acceptance still needs:

- fresh/hidden shapes and input distributions;
- output poisoning, input invariance, and multiple launches;
- separate accounting for generated, fallback, and unknown execution paths;
- a fresh-input recheck after timing, and a confirmation bound to source and target;
- a candidate that cannot modify golden, tolerance, timing, or scoring material.

Passing the public cases in `tasks/` therefore does not let you claim that a candidate is correct on all inputs, or that it may be published.

### 5.3 There is no production delivery layer

| What exists now | What industry still lacks |
| --- | --- |
| A candidate `best.metal` | A deployable package, a binding, installation, and version registration |
| `result.json` / `confirm_report.json` | A signed release manifest, an evidence package, and a publication owner |
| The site/epoch allowlist in `execution.json` (run evidence) | Production deployment binding, publication owner, and operational approval |
| Exact dispatch / fallback mechanisms plus search and confirmation results | Production bindings, a service dispatcher, canary, and rollback |
| Feedback and experience text | A knowledge lifecycle with provenance, measurement, version, applicability domain, and retirement conditions |

### 5.4 Only Metal has a real implementation

The current problem statement, naive source, baselines, launch geometry, and timing logic in `tasks/` are mainly built around Metal/MSL. Even if the NPU side reuses part of the semantics, it still lacks:

- an independent backend and target profile;
- CANN/SDK/driver, and the build and install path;
- host tiling, UB/L1/L0, synchronization, and launch evidence;
- real numerics, path, performance, and site acceptance.

**Metal task evidence cannot be used to claim that NPU is supported or has been sped up.**

## 6. The historical mapping from Task to the target structure

This table retains the planning language of that time. It guided the v2 migration and is not an instruction to migrate the current directories again.

| `tasks/` field or file at the time | Intended home at the time |
| --- | --- |
| `formula`, Triton semantics, dtype/layout/acc, tolerance policy, case domain | **OpSpec.json**: the only semantic source of truth |
| `SHAPES` | OpSpec `sizes`, plus `usage = golden / benchmark`, so a tail does not automatically enter the performance domain |
| `grid` / `threads` / math / launch form | **BuildProfile**: backend and launch configuration |
| `contract` | A DTO derived by `lower(instance, build_profile)`, no longer handwritten |
| `kernel_triton.py` | An independent `spec_text` / skills for each generation track |
| `reference`, `gen_inputs` | An independent, read-only verification artifact, not turned into an OpSpec string |
| `naive.metal` / `reference_sources` | A known-correct reference artifact bound per backend |
| `baselines` | A baseline registry with version, target, and measurement protocol |
| `rtol` / `atol_rel` / `exact` | OpSpec `numerics.tolerance_policy` |
| `flops` / `min_bytes` | A single deriver or a single explicit field; do not hand-write both places |
| Candidate source | A candidate artifact plus `candidate_sha256` |
| `result.json` / `confirm_report.json` | BuildEvidence plus a release manifest plus dispatcher input |

## 7. The migration order recommended at that time (not a new backlog)

The figure shows the migration order of 2026-10-28. OpSpec v2, candidate-owned geometry, and the unified build/confirmation gate are now in place. It explains how migration risk was controlled then; it does not ask for `lower` or per-task BuildProfiles to return.

```mermaid
flowchart LR
  A["保留当前 tasks<br/>作为真实对照"] --> B["RMSNorm 写 OpSpec.json"]
  B --> C["instantiate + lower<br/>逐字节生成旧 Contract"]
  C --> D{"与现有 describe/header/spec_params<br/>逐字节一致？"}
  D -->|是| E["再迁移其他 task"]
  D -->|否| X["停止并修语义/映射<br/>不要扩大重构"]
  E --> F["唯一构建与确认门"]
  F --> G["生产 binding / dispatcher / fallback"]
```

### What not to do

- Convert every task to another format in one step, without a byte-for-byte regression;
- Stuff `threads`, CANN, and soc/core/UB all into the OpSpec, and recreate backend coupling;
- Use "it passed the current tasks" as proof of production correctness and performance;
- Copy the semantic contract once per IR/DSL;
- Treat `best.metal` directly as a production release.

### The suggested order

1. Write RMSNorm's current facts as an OpSpec first;
2. Use `instantiate + lower` to reproduce the current Contract and `spec_params` byte for byte;
3. After proving there is no behavior change, migrate the other tasks;
4. Connect the single build and confirmation gate;
5. Only then discuss a production dispatcher and a real NPU.

## 8. Final judgment

| Angle | Judgment |
| --- | --- |
| As a problem fixture for a kernel-writing agent | **Useful, and already practical:** the problem statement, contract, reference, inputs, baseline, grading, and confirmation chain all exist |
| As a self-check tool for the verifier | **Very useful:** `known_good.metal` (only some tasks include it; on 2026-10-28 this step was called `naive`) can separate a harness problem from a candidate problem |
| As an AI-friendly long-term semantic format | **Not enough:** it needs OpSpec.json, a typed schema, a clear authority, and field-level diagnosis |
| As a production operator system | **Clearly not enough:** it lacks a binding, registration, a dispatcher, publication evidence, canary, and rollback |
| As an NPU implementation | **Not established:** the current real implementation is Metal. NPU still needs an independent backend and real-device acceptance |

**The most accurate position is therefore: keep `tasks/` as real evaluation and regression material, and at the same time upgrade it with OpSpec/BuildProfile into an industrial contract that can be reused, checked, and published. Do not delete the current tasks entirely, and do not keep using them as a production library.**

That was the conclusion at the time. Read against the current state: the OpSpec-v2 migration and candidate geometry are complete, and shape dispatch/fallback mechanisms exist. `tasks/` is still not a production operator library; production deployment, canary, rollback, and real NPU acceptance are still missing.

Related design: [`Build and evaluation identity`](构建与评测身份.md).
