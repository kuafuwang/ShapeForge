[English](Evolving-Agent-Teams-调研.en.md) | [简体中文](Evolving-Agent-Teams-调研.md)

# Evolving Agent Teams (EAT) survey: dynamic teams, persistent experience, and the trust boundary

Status: a read-only survey note from 2026-10-30. This document is based on **the public-account PDF, the arXiv original, and the EAT project source**, and does not treat the public-account paraphrase as a paper conclusion; no model, GPU/NPU, or `taic` was run, and no dependency was installed, no task was executed, and no evaluation was run. This is a literature survey and **does not change the priority, authorization, or code of the current plans**.

## What to read here, and what the abbreviations mean

This review separates EAT's “change how the team works” from “actually produce a better kernel”: first inspect the mechanism, then the sample size and this repository's trust boundary. It is not authorization to add resident Agents.

| Abbreviation or term | One-sentence meaning |
| --- | --- |
| EAT | Evolving Agent Teams, an external system that reorganizes roles, coordination, and knowledge management from failure evidence |
| Agent harness | The team configuration, tools, execution, state, and feedback system around the model |
| `R / Π / M` | Roles, coordination protocol, and knowledge management; together they form team configuration `T=(R,Π,M)` |
| Profiling | Performance analysis with counters, timelines, or other evidence to locate bottlenecks. It is not a model's self-reported cause |
| Provenance | Origin and history: which round, report, or measurement supports a role change or experience item |
| Clean room | An isolated environment that restricts references, network, write surfaces, and visible data. A directory named cleanroom is not sufficient by itself |

> Snapshot note: the paper and source survey is dated 2026-10-30; the project-side confirmation description was updated against code on 2026-11-26. External experiment counts, performance figures, and repository availability remain historical snapshots.

```mermaid
flowchart LR
  A["Previous generation output, failures, and cost"] --> B["Supervisor REFLECT / EVOLVE"]
  B --> C["Generate team configuration<br/>R, Π, M"]
  C --> D["Host launches the new team"]
  D --> E["Team edits code and leaves artifacts"]
  E --> F["Independent official eval on the host"]
  F --> A
  F --> G["Verification, cost, and evolution records"]
```

The supervisor mainly generates configuration; deterministic host programs launch, time, score officially, and keep the ledger.

## 0. One-sentence conclusion

What is most valuable in EAT is not "opening a few more Agents." It is splitting the optimization object into:

- **Team configuration** `T=(R,Π,M)`: roles `R`, coordination protocol `Π`, and knowledge management `M`;
- **The actual solution**: a kernel or a policy;
- **A persistent file system**: learnings, evolution history, and per-generation artifacts, supporting diagnosis across generations.

It is indeed closer than K-Search to "changing how work is done as the stage changes," but the code also shows: **the supervisor mainly generates the team configuration through prompts and Claude Code, and the deterministic part is responsible only for parsing, launching, timing, and bookkeeping.** The main experiment runs each setting only twice, and each cross-domain setting only once, so a curve cannot be treated as a stable effect size.

The most useful hint for the current repository is: **first record and reuse verified decision evidence, and change the prompt/role when necessary, rather than first adding a resident multi-Agent system or an automatic knowledge base.** This points the same way as the currently unauthorized `plan-10` (the research plan for decision ledgers and plateau replanning); it does not mean EAT should be transplanted directly.

## 1. Sources and download status

| Material | Location / link | Status |
| --- | --- | --- |
| Public-account PDF | `docs/一个公众号的论文解读/让 GPU 优化 Agent 灵活就业！伯克利开源 Evolving Agent Teams：从零生成超越生产级的 GPU 内核，比 KDAgent 省钱！.pdf` | Present locally, 22 pages, 2026-10-29 |
| Original paper | [arXiv:2610.36848](https://arxiv.org/abs/2610.36848) | Downloaded: `docs/paper/2610.36848_evolving-agent-teams.pdf`, 17 pages; arXiv v1, 2026-10-27; SHA-256 `a2a15b5f0a0aa36797452a2413c59077b74cd3d5966fea6ea39711adbcad0a4d` |
| EAT project | [caoshiyi/EAT](https://github.com/caoshiyi/EAT) | Downloaded to `/Users/kuafu/CLionProjects/dsl_for_llm/EAT`; commit `737e1665eeeffd3fce35d319174f88ea4613d7aa`, Apache-2.0; the source snapshot has no `.git`, see `SOURCE.md` |
| Task data | [eva98/eat-gym](https://huggingface.co/datasets/eva98/eat-gym) | Public dataset; only the README/API was checked, large files were not downloaded, and setup was not run |
| Evolution traces | [eva98/eat-evolution-traces](https://huggingface.co/datasets/eva98/eat-evolution-traces) | Public dataset; only the README/API was checked, and transcripts/kernels were not downloaded |
| Generated kernels | `caoshiyi/eat-kernels` | **The current API returns Not Found**; it cannot be treated as downloaded or as checkable code; the repository linked from the README could not be accessed |
| RoboDojo policy | [caoshiyi/eat-robodojo-policy](https://github.com/caoshiyi/eat-robodojo-policy) | API only was checked: it exists, commit `a905684d83ef8e0024ee9f658b4b7f68bb34b833`, Apache-2.0; not cloned, to avoid widening the research scope |

What was actually saved this time is the paper and the EAT main project; HuggingFace large files, model weights, and RoboDojo data were not downloaded. The 404 of `eat-kernels` needs to be recorded explicitly; the README's "everything is released" cannot be treated as every artifact already being accessible.

## 2. What the paper actually does

### 2.1 Two levels of optimization object

The paper writes open program optimization as: given a goal description, a codebase, and a correctness constraint `C`, search within a token budget for an executable program `s` that maximizes `F(s)`. Traditional systems mainly change `s`; EAT also changes the team configuration:

| Configuration axis | Meaning | Examples |
| --- | --- | --- |
| `R` roles | Who is responsible for what | A disciplinarian, a performance profiler, a knowledge integrator, a parallel debugger |
| `Π` coordination | How roles interact | Serial research→implement→profile; parallel isolated branches; mixed |
| `M` knowledge | How experience is saved/shared | `LEARNINGS.md`, `SYNTHESIS.md`, evolution history, per-team artifacts |

The supervisor is not a "strong model" that writes the kernel directly. It designs the next generation's team configuration from the previous generation's failure modes. The paper claims roles are not chosen from a fixed pool, but generated on the spot.

### 2.2 A two-level closed loop

```text
Previous team's output, official score, cost, and records
        ↓
Supervisor REFLECT: identify the causes of stagnation
        ↓
Supervisor EVOLVE: revise roles / prompts / stages / knowledge management
        ↓
Launch the next team (serial or parallel)
        ↓
The team writes code and runs compilation / profiling / self-tests
        ↓
The host runs the official eval and records SCORE and cost
        ↺
```

The persistent file system `K` saves three kinds of records:

- **Learning documents**: experience observations, technical conclusions, failure records;
- **Team output**: each generation's kernel, role records, analysis reports;
- **Evolution history**: why the supervisor reorganized, what changed, and what it expected to solve.

### 2.3 The MLA case: reorganization solves a process problem, not only a model problem

In the long trajectory of the paper's Figure 1, several typical changes:

| Stage | Observed failure | Team change | Result the paper reports |
| --- | --- | --- | --- |
| V1→V2 | Abandoned WGMMA and turned to an easy scalar route; multi-variable commits | Added a disciplinarian; each commit changes only one place; introduced `LEARNINGS.md` | First obtained a correct WGMMA kernel |
| V5→V6 | Several generations stuck on the same P@V WGMMA root cause | Debugger and main optimizer in parallel, isolated branches | Confirmed one route was a dead end; main branch 12 commits, +44% |
| V7→V8 | A key suggestion from V4 never entered shared experience | Added a knowledge integrator; introduced `SYNTHESIS.md`, and required later teams to read it | First passed the independent P@V WGMMA test |
| V9→V10 | The architecture changed and the old bottleneck analysis expired | Profile again, then use a performance-driven optimizer | 9 commits +32%, Split-K retune +4.1% |

What transfers is **"change how work is done according to an observed failure,"** not "the supervisor role is naturally effective" or "every plateau must keep spending money."

## 3. Results, definitions, and limits

### 3.1 Main experiment

| Task | GPU / language | Workloads | Baseline | What the paper reports |
| --- | --- | --- | --- | --- |
| FA4 | B200 / CuTe DSL | 24 | FlashAttention-4 | At the same budget EAT beats Claude Code; there is no complete unified table of absolute gains |
| GDN prefill | B200 / CUDA | 100 | FlashInfer | At the same budget EAT beats Claude Code; extended budget averages 4.06×, the worst workload is 0.40×, and 37/100 are below the baseline |
| MLA decode | H100 / CUDA | 47 | FlashInfer | At the same budget EAT is about 0.74×; extended budget averages 1.21×, 36/47 win, and the remaining 11 are 0.86–0.99× |
| GEMM+AllReduce | H100 / CUDA | 5 | CUTLASS+NCCL | About 1.18× at the same budget; extended budget 1.56×, close to ThunderKittens 1.54× |

**An important baseline definition**: the `1.0×` of MLA Figure 1 is the FlashInfer `run()` stage with `plan()` overhead excluded; after production FlashInfer caches `plan()`, the solid-line benchmark is `0.77×`. The paper's final `0.96×` (relative to the baseline that excludes plan) corresponds to `1.21×` of the production baseline. Converting by the `0.77×` above should be `0.96/0.77≈1.25×`; `1.21` and `0.77` do not match the same set of readings (to be checked; this section does not change the paper's original values in the table). Therefore "beyond production grade" depends on the specific timing definition, and a lone 1.21 cannot be quoted.

### 3.2 Comparison with other systems

On MLA decode, the paper's Table 2: the same Claude Opus 4.6, the same $800 model-inference budget, two runs:

- CudaForge: 0.448× / 0.283×, a scalar/SIMT route;
- K-Search: 0.602× / 0.598×, a WMMA route;
- EAT: 0.721× / 0.685×, a WGMMA route.

The paper attributes the gap to the technical route the system finally converged on, not only to "more Agents." This is an instructive comparison, but **each setting has only two runs**, and it cannot be treated as a large-sample proof.

A fixed four-role team is 0.31× on MLA, a Codex single Agent is 0.28×, and EAT is 0.74×; the fixed team and EAT use the same model but fixed roles, which shows **simply adding roles can be worse because of information barriers**. These are still results of one or a few runs, and statistical significance is limited.

### 3.3 Cross-domain results

The paper reports:

- AMD MI350X KDA prefill: 3.01× on average relative to vLLM; 73 iterations, 186 hours, about $3.0K; 7.3× relative to the Triton FLA kernel.
- B200 KDA prefill: 3.44× relative to FlashKDA; not from scratch, but by first porting an existing strong kernel, initially about 1.96×.
- Apple M4 Pro MoE offload: a naive engine at 13.4 tokens/s, the first paper-definition final result 27.3 tokens/s; remeasured after the second run as 30.3 tokens/s. The README also gives different GGUF/MLX comparisons, which cannot be mixed into the same number.
- RoboDojo: 42 tasks, held-out seeds 0/2 scored 62.1, above the leaderboard at the time of 55.3; $472 (excluding runtime LLM calls).

These are cases on different hardware, from different starting points, and with different scoring functions, and **cannot be synthesized into one "general optimization-ability improvement" number**. B200 and MoE are also explicitly started from an existing strong implementation, not generated from scratch.

### 3.4 Limits the paper itself admits

- Each main setting is run twice, and each cross-domain setting is run once;
- Choosing the best of two results introduces a selection effect;
- Cost–performance Pareto analysis and a controlled study in a noisier environment are not finished;
- Several architecture changes, knowledge-base reuse, and supervisor intervention happen at the same time, so single-factor attribution is not sufficient.

Therefore this document treats the results only as **design hypotheses and reviewable material**, and does not treat the public account's "ahead across the board" or "evolution is the core moat" as a conclusion already established in this repository.

## 4. Engineering implementation: what the paper's mechanism looks like in code

### 4.1 Files and responsibilities

The local project is small, mainly shell, Python, and prompts:

| File | Actual role |
| --- | --- |
| `SKILL.md` | Install/run instructions for Claude Code; defines `eat/task.md`, `eat/eval.sh`, `eat/env.sh` |
| `agent_team/SUPERVISOR.md` | Supervisor behavior philosophy: must REFLECT→EVOLVE→LAUNCH→MONITOR, and does not accept a team's self-reported "hardware limit" |
| `agent_team/launch_stateless.sh` | Main loop; calls the supervisor, extracts the configuration, records cost, starts the team, runs the official eval, and commits each round |
| `agent_team/parse_team_config.py` | Parses role prompts, timeout/model, and the stage plan from the supervisor output |
| `agent_team/launch_team.sh` | Starts Claude Code in parallel/serial by stage; runs the official eval; aggregates cost and team output |
| `agent_team/extract_result.py` | Takes the `result` text from Claude JSON output |
| `ops/verify_iter.py` | Reruns the official eval 3 times in a worktree for a given round's commit, and writes a verification record |
| `ops/curve_loop.sh` | Generates a curve every 5 minutes; after a new best, calls an independent remeasurement |
| `cleanroom/sandbox.sh` | bubblewrap isolation; limits visible paths, network, GPU, and environment variables |
| `cleanroom/allowlist_proxy.py` | Allows only Anthropic/Claude API domains, and records rejected requests |
| `cleanroom/audit_clean_traces.py` | Scans transcripts for Web, network commands, out-of-bounds paths, forbidden citations, and held-out reads |
| `cleanroom/audit_code_overlap.py` | Checks line overlap between candidate source and forbidden sources |
| `ops/fetch_task.sh` | Downloads a task's starting state from EAT Gym and runs setup |

### 4.2 The actual division between supervisor and team

**Supervisor**:

- `launch_stateless.sh` calls it with `claude --print`;
- The system prompt is `SUPERVISOR.md` + the task `eat/task.md` + the iteration budget / previous team output;
- The output must be a `---BEGIN TEAM_CONFIG---` block, containing roles, prompt, workflow, and success criteria;
- The supervisor is forbidden `Agent,Write,Edit,NotebookEdit`, but Claude CLI is still invoked with `--dangerously-skip-permissions`;
- `--persistent` can keep the same supervisor session, and `--stateless` can open a new session each time.

**Team**:

- `parse_team_config.py` extracts roles from free text, at most `max_team_size`;
- Each role gets an independent prompt, and may declare timeout/model;
- Roles in the same stage run in parallel, and different stages run serially;
- A role is actually a new Claude Code session, not this repository's hmz `kernel_once`;
- The official eval is run by the host after the team ends, and outputs `SCORE: <x>`;
- Cost comes from `total_cost_usd` in the Claude JSON, and supervisor cost is accumulated separately;
- Each round runs `git add -A` and `git commit --allow-empty`.

**Deterministic verification**:

- `verify_iter.py` reruns `eat/eval.sh` three times in the worktree of a specified commit;
- `curve_loop.sh` calls it when there is a new best;
- This is "remeasure after commit," not a search-candidate substitute for the confirmation gate. It does not have the fresh inputs, identity comparison, and quiet-timing semantics of this repository's current `confirm_subject`; `confirm_top` and `confirm_batches` are only legacy fields.

### 4.3 Checkable harness advantages

1. **Official score is separated from the Agent's self-report**: the final score is given by the host `eval.sh`, and role text is not trusted directly.
2. **Role configuration is an explicit artifact**: every supervisor reorganization has a `team_config.md`, which makes "why the role changed" auditable.
3. **Stages and parallelism are scheduled by the host**: the Agent does not decide for itself whether to run in parallel, which avoids roles getting out of control.
4. **Remeasurement and the curve are separate**: a commit can be remeasured by iteration, and verification time and score are recorded.
5. **The clean room is actual code**: bubblewrap, a read-only allowlist, a network allowlist, transcript audit, and source-overlap checks.
6. **Cost has a ledger**: supervisor and team are recorded separately, and the official score is recorded.

### 4.4 Conflicts and risks against this repository's boundary

- `claude --print --dangerously-skip-permissions` is not a path-restricted sandbox this repository can accept; it cannot be copied directly into a kernel-writing session.
- The team shares the task repository, and roles can write code and run commands; isolation of the official eval relies mainly on `eat/task.md` rules, host remeasurement, and an optional clean room, and not every run forces VM isolation.
- Each round commits with `git add -A`, which includes every change the Agent produced; this repository has concurrent sessions and untracked work, and **must not copy this**.
- `TEAM_CONFIG` is free text generated by the supervisor; `parse_team_config.py` can parse the format, but cannot verify the authorization, permission, or truth of the prompt content.
- Knowledge management is mainly document inheritance, not the `verified/reported/stale/retired` filter this repository requires; a learning document may carry an unverified assertion to the next generation.
- The prompt "the supervisor never accepts a plateau" differs from our `patience`, `stop_at_roofline`, and budget gate; "keep reorganizing" cannot be used to bypass a stop or a budget.
- The clean room is used only when explicitly configured; it is not a default safety capability, and its network allowlist covers only Anthropic, not a general harness sandbox.
- Whether the official eval in the codebase is truly immutable needs to be checked task by task; "there is an eval.sh" cannot be treated as scoring material naturally sitting outside the trusted computing base (term: TCB, the components we must protect ourselves, because once they are changed the judgment conclusion is wrong).

## 5. Hints for this repository's harness/flow

### 5.1 There is already a counterpart; do not do it again

| EAT concept | Already in this repository | Judgment |
| --- | --- | --- |
| Official eval separated from the Agent's self-report | Outer `tcenv` evaluation, `EvalReport`, self-tests do not enter the seed | Already present; keep it |
| Paired measurement inside the same task | `tcenv/bench.py` interleaves candidate/baseline, median/CV | Already present; no new A/B is needed |
| Search best separated from the confirmed winner | `required_gain` controls seed replacement during search. At the end, only the current winner goes through one `confirm_subject` (search seed `reps=3`, then fresh seed `reps=15`, followed by identity and quiet-timing checks). `confirm_top` and `confirm_batches` are legacy fields | Already present; EAT's iterative remeasurement is not an equivalent substitute |
| Staged tasks/skills | `SessionBrief`, seed report, `taic-tools`, `tcenv profile` (v2 can run it alone); `search.hw_feedback`/`profile_best`/`profile_poor` are `RunStartError` as soon as v2 starts | Partly present; do not copy the full team framework |
| Cross-session experience | `NOTES.md`, `FEEDBACK.md`, `experience.md`, plan ledger | Records exist, but admission and routing are still gaps |
| Stop conditions | `patience`, `max_rounds`, budget, `stop_at_roofline` | Already present; EAT's "never accept a plateau" cannot override them |

### 5.2 The smallest point worth borrowing: decision evidence and role changes are auditable

EAT's supervisor is not a simple "change the model every round." It turns **the previous generation's failure mode** into the next generation's team configuration. For the current repository, the smallest trustworthy mapping is:

1. First write down the evidence each round actually established: a win, a tie inside noise, a direction refuted, an implementation failure that was not timed;
2. The next session changes the prompt/role only when there is evidence, for example "needs parallel isolated debugging" or "profile again after the architecture changes";
3. The role change itself records provenance: which round, which report, which failure;
4. Keep recipient/scope/trust unchanged; a role change does not authorize automatically and does not change scoring material;
5. Do a fake session/CPU fixture first, and do not prove "real search got faster."

This is the same research candidate as `plan-10`, and EAT's supervisor Agent should not be copied directly.

### 5.3 Persistent experience should learn "pass verified facts," not "pass every document"

EAT's V7→V8 case is useful: a key suggestion from V4 existed, but it never entered the shared `LEARNINGS.md`, so later teams could not see it; this tells us to distinguish:

- Verified facts and measurement evidence;
- Directional suggestions;
- Unverified assertions;
- Expired or inapplicable experience.

For the current repository, the staging filter of `plan-07` should still come first: `reported`/stale/retired or a developer tool request must not enter the kernel-writing TASK. EAT's "force a read of SYNTHESIS.md" cannot replace filtering; a larger document does not mean more trustworthy knowledge.

### 5.4 Parallelism can isolate a failure, but it is not a free gain

EAT's V5→V6 shows: running main optimization and hard-problem debugging in parallel can keep one root cause from stalling the whole route; a fixed four-role team can be worse because of information barriers. The mapping for this repository should be:

- Parallelize only work that is explicit, independent, and mergeable;
- Each branch has its own workdir/write permission, its own budget, and its own artifacts;
- The main branch is not polluted by unfinished edits from a debug branch;
- The host still accepts at the end, and parallelism does not lower the confirmation gate;
- Do not treat multiple roles as an independent reviewer or as multi-model consensus.

### 5.5 The clean-room and verification idea can be borrowed; the implementation cannot be moved directly

EAT's actual clean-room code is worth consulting:

- Reference source that is allowed read-only;
- Network allowed only for the API;
- Transcripts scanned for network/paths/forbidden sources;
- Source line-overlap checks;
- An independent remeasurement after each round's commit.

But the current `kernel_once` permission is `local=ALL, user=READ, system=READ, online=NONE`: the workspace is writable, and the repository, history, and control-host are readable; it is not a VM, and the control-host is not unreadable. EAT's `--dangerously-skip-permissions` cannot be treated as an equivalent implementation. What really transfers is the principle **"separate scoring material, reference source, and the candidate write surface, and audit afterward."**

### 5.6 Cost and baseline definitions must be written down first

EAT's main comparison is a token/dollar budget, not GPU hours; extended tasks also have costs such as 186 hours and $3.0K at the same time. For this repository:

- Record tokens/dollars, GPU seconds, Agent active time, and wall time, and do not mix them;
- Record whether the baseline includes plan/preprocessing/cache;
- Record whether the start is a naive reference or an existing strong implementation;
- Record how many times the main experiment ran and whether the best was taken;
- Do not treat a single cross-domain result as a local effect.

This agrees with the cost-definition side note of `plan-08`, and does not add a weekly report or a paid experiment.

## 6. Relation to ForgeKernel / K-Search

| System | What it mainly changes | Main memory | The most useful comparison with this repository |
| --- | --- | --- | --- |
| K-Search | Chooses the next step inside a fixed world-model/search tree | A structured decision tree, nodes, and plans | Structured records of `plan_ledger`; the code is public and includes an MLX adaptation |
| ForgeKernel | Reopens the architecture, promotes references, and certifies recipes | Milestones, hardware recipes, no-go | Architecture decisions and measurement certification; official code was not found, and CuTe DSL/NVIDIA is the main line |
| EAT | Reorganizes roles, collaboration, and knowledge management | learnings, evolution history, per-team artifacts | Change how work is done according to failure modes; the project is public, but the default permissions/commit style do not fit this repository |

All three oppose "only tuning parameters inside a fixed architecture," but **EAT is not a code implementation of ForgeKernel, and K-Search is not a substitute for EAT**. The three systems' numbers cannot be spliced into one leaderboard.

## 7. Current suggestions and things not to do

### May be registered as later research candidates (unauthorized)

1. Add one comparison to the offline specification of `plan-10`: ordinary history versus a decision record with evidence classes, and check whether the next session's TASK accurately inherits verified facts.
2. Design provenance fields for "role/prompt changes": `source_round`, `source_report`, `failure_mode`, `scope`, `expires`; planning fields only, not implemented now.
3. Assess whether **controlled isolated parallel debugging** is needed: first define branch artifacts, conflicts, and merge rules on a fake session, and do not start a real multi-Agent system.
4. Do a read-only comparison of EAT's clean-room "separation of reference / scoring material / candidate write surface," keep this repository's path-level sandbox and human review, and do not introduce default full permissions.

### Not done now

- Do not run EAT, EAT Gym, RoboDojo, or any GPU/NPU/model experiment;
- Do not install a Claude Code plugin, dependency, driver, model, or dataset;
- Do not copy `--dangerously-skip-permissions`, `git add -A`, a shared working directory, or automatic commit;
- Do not add a resident supervisor, a third committee, an automatic knowledge base, an automatic overlay, or automatic team evolution;
- Do not treat EAT's "a plateau must be reorganized" as a reason to bypass `patience`, the budget, or the confirmation gate;
- Do not treat EAT's small-sample curves, cross-domain numbers, or MoE/AMD/B200 results as effects of this repository;
- Do not claim every kernel has been downloaded just because an `eat-kernels` link exists.

## 8. Material index

| Category | Local location |
| --- | --- |
| This survey | `docs/可信harness/Evolving-Agent-Teams-调研.md` |
| Paper | `docs/paper/2610.36848_evolving-agent-teams.pdf` |
| EAT project | `/Users/kuafu/CLionProjects/dsl_for_llm/EAT` |
| EAT source-snapshot information | `/Users/kuafu/CLionProjects/dsl_for_llm/EAT/SOURCE.md` |
| K-Search comparison paper | `docs/paper/2602.19128_k-search-llm-kernel-generation-via-co-evolving-intrinsic-world-model.pdf` |
| ForgeKernel comparison paper | `docs/可信harness/papers/59558_ForgeKernel_Self_Evolvin.pdf` |
| EAT Gym / traces | Only the HuggingFace links are kept; large files were not downloaded |
| eat-kernels | API 404, not downloaded; the pending-recheck status is kept |

This file is only a survey record. If a later item is to be connected to a plan or an implementation, it needs a separate human review and an explicit offline acceptance, permission, and budget; this document does not modify a plan automatically.
