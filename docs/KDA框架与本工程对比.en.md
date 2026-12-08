[English](KDA框架与本工程对比.en.md) | [简体中文](KDA框架与本工程对比.md)

# Newcomer note: how KDA runs now, and how this project publishes a speedup

This article is for someone who has just opened this repository.

**Align the names first:** KDA means Kernel Design Agents, the line that uses a coding agent to write GPU kernels. The public way of running it after September 2026 is rotation on Humanize, plus kernels that have already been released. `main` of `NVlabs/kda` now has extra export tools, but it is still not the KDA² implementation of this chapter. KDA² is on the `260927-kda-for-kda` branch. **This article does not treat `main` as the current flow.** CAKE (chapter 2) is an intermediate representation written for an agent. The compiler repository is not public. CANNBot-CAKE / CAKE2 is a different thing: a multi-DSL generation, evolution, routing, and delivery harness on Ascend. It is not a KDA CUDA kernel, and it is not a Track of this repository.

One sentence of division of labor: **the KDA side is "two already-logged-in coding agents take turns editing the same workspace, and grading is outside the flow." This project's side is "one `hmz` session per round, kernel writing goes only through `pi`, and both grading and publication are inside the orchestrator."** That sentence talks only about how the agents take turns. Who owns scheduling, where the clock starts, how state is handed off, and which multiples must not be cited are in the next section.

## What to read here, and what the abbreviations mean

Read the three-way architecture table in the next section first, then read agent rotation, the confirmation gate, and source versions as needed. This article does not combine the three systems' speedups into one leaderboard.

| Abbreviation or term | Meaning in this article |
| --- | --- |
| KDA | NVIDIA Kernel Design Agents, the line of work that uses coding agents to write GPU kernels |
| KDA² | The 2026-09-27 blog and subsequently released kernels: KDA optimizing Kimi Delta Attention. It does not mean any arbitrary branch of `NVlabs/kda` |
| CAKE | An agent-facing kernel intermediate representation. This article explicitly distinguishes it from CAKE2 below |
| CAKE2 | Ascend CANNBot-CAKE's multi-DSL generation, evolution, routing, and delivery harness |
| Agent harness | The context, tools, sessions, permissions, execution, and feedback system around a model. In this project, the orchestrator and evaluator own grading and confirmation |

> Snapshot note: KDA², Humanize, CAKE2, and historical performance figures are read at the dates and pinned commits in the text; project facts were checked against code on 2026-11-26. The branch README's three-decimal values and the blog's rounded values are attributed separately below. Do not treat different display precision as two new sets of results.

## Side-by-side architecture: KDA, CAKE2, and ShapeForge

This section puts the three architectures side by side: who splits the work, where the clock starts, how intermediate state is handed off, and whether a multiple can be treated as a ShapeForge result. Chapters 2 and 3 still talk only about how coding agents take turns editing code. The three sets of multiples cannot be added: the chip, the comparison object, and the timing boundary all differ.

| Term | Meaning in this section |
| --- | --- |
| Candidate | An implementation handed in once and waiting for a verdict. When it is split into several kernels, the split and the launch geometry are still carried by this implementation. |
| Host Program | A restricted C99 program that runs on the CPU. The filename is `host/tiling.c`. It decides the split from this input and submits only when it returns 0. |
| execution geometry | `host/execution_geometry.json`. The launch plan written by the candidate: which kernels, the grid, the threads per group. Evaluation dispatches from it. It does not write a second schedule. |
| `prepare()` | The function KDA calls before timing: split work items, fill tables, and build a launch that can be replayed. |
| CTA / threadgroup | A CTA is CUDA's cooperative thread block. A threadgroup is Metal's cooperative thread group. They play the same role. |
| `final_state` | The state left by each sequence. If the output is right and `final_state` is wrong, it is still wrong. |
| `scaled_error` | This repository's scaled numeric error. Together with the task's tolerances it decides right or wrong. |
| fresh confirmation | The remeasurement after search ends. The batch of inputs used to pick the winner does not count. The result is bound to the source SHA-256, and the timing also has to be quiet. The definition of quiet timing is in chapter 3. The glossary is in chapter 5. |

```mermaid
flowchart TB
  subgraph kda["KDA on CUDA"]
    k1["Framework prepare<br/>split, work table, CUDA graph"] --> k2["Clock starts on the replay after prepare"]
    k2 --> k3["Persistent kernel<br/>cross-CTA spin"]
  end
  subgraph cake["CAKE2 on Ascend"]
    c1["Host tiling is part of the operator project"] --> c2["Compiled and installed with the kernel"]
    c2 --> c3["Ascend core sync<br/>its own model"]
  end
  subgraph sf["ShapeForge"]
    s1["Candidate writes host/tiling.c<br/>and execution_geometry.json"] --> s2["Input-dependent Host Program<br/>stays inside timed end-to-end"]
    s2 --> s3["Metal serial stages<br/>MTLBarrierScopeBuffers<br/>no cross-threadgroup spin"]
    s3 --> s4["tolerances plus scaled_error<br/>on output and final_state<br/>then fresh confirmation"]
  end
```

| Axis | KDA (CUDA) | CAKE2 (Ascend) | ShapeForge |
| --- | --- | --- | --- |
| Candidate freedom vs a fixed schedule | Scheduling is in the framework's `prepare()`: work items are cut by `(sequence, head, chunk)`, CTAs are assigned, LPT or range-cut is used, and then a replayable launch is built. What the agent edits is this implementation. | Host Tiling is native C/C++ inside the operator project. It is compiled, packaged, and installed with the kernel. Shape selection belongs to this project. It is not a separate file the candidate hands in. | The candidate owns the algorithm, the split, and the launch geometry, written as `host/tiling.c` and `host/execution_geometry.json`. The evaluation program checks the contract, safety, and evidence. It does not contain a built-in KDA scheduler, and it does not keep a split table by task name. |
| Timing boundary | `bench.py` calls `prepare()` first, then times the launch that was returned. The number is the replay time after preparation is finished. It is not the total time from receiving this input to finishing. | What is saved is interpreted execution and the virtual-machine boundary: tiling is compiled into the operator project. That is not this project's end-to-end wall clock, and it cannot be used to claim that ShapeForge is already equally fast. | A Host Program that reads this input stays inside the end-to-end timing, together with the declared workspace clear, each stage, and the handoff. The host and device itemized times are for diagnosis only. Publication uses the same end-to-end time. |
| Handoff and synchronization | Inside a persistent kernel, a consumer CTA spins until a producer CTA publishes a flag. This depends on CUDA's cross-CTA forward progress. | Synchronization belongs to Ascend's inter-core model. It is not written as CUDA's cross-CTA spin, and it is not written as Metal's buffer barrier. | The acceptance path is serial stages, with `memoryBarrierWithScope_(MTLBarrierScopeBuffers)` between stages. A cross-threadgroup spin is not treated as the main path. |
| Anti-cheat and evidence | The 3.28, 3.57, 3.74, and 5.16 multiples in the upstream blog are lessons from acceptance holes. They are not citable scores, and they are not ShapeForge results. The geometric means that remain are in the next paragraph. | The hardware, the ABI, and the publication rules all differ. A CAKE2 operator score is not recorded as a ShapeForge speedup. | Correctness uses only this repository's tolerances and `scaled_error`. Both the output and `final_state` have to pass. The best number during search is not the published speedup. Publication needs fresh confirmation: the remeasurement is bound to the source fingerprint, and the timing is quiet. JSON self-reported by a model is not hardware proof. |

The mechanisms this file records for the upstream KDA² holes are these: 3.74× wrote L2 normalization as a constant, and after it was removed the result was 2.48× and real inputs failed; 5.16× relied on an illegal truncation of history; 3.57× became NaN under an extreme gate; an FP16 lookup table made 23/24 real cases fail. 3.28× was withdrawn afterwards by the blog together with the first three. This file did not record its method separately. The geometric means that remain, written in that branch's README, are the B300 forward pass relative to FlashKDA: CuTe 2.786×, TIRx 2.950×, CAKE-PTX 2.914×. That is their chip, their comparison kernel, and their timing register.

The way of splitting and the state handoff can be borrowed. ShapeForge's published number still includes host work that depends on this input. Moving `prepare()` outside the timing answers "how fast the prepared kernel executes." It does not answer "how fast it is from this real input to done."

Apple GPU has no portable promise: while a consumer threadgroup occupies the machine, a producer can still be scheduled. When consumers fill the machine first, a cross-threadgroup spin can deadlock. An external watchdog can only terminate the process. It cannot prove that this style of writing is safe. A consumer-first deadlock inside an NPU simulator is only an argument about host scheduling. It is not safety evidence for Metal.

## 1. You can stop after this page

### What to be able to do

You can tell the two practices that have already been made public apart.

**Current KDA** uses Humanize's `flame_chase` only to order the rounds: two already-logged-in coding agents take turns editing the same workspace. Writing code and running tests are inside the agent's own loop. Each round opens a new session. It stops when the budget is spent. Right or wrong, and fast or slow, are decided by a grader outside the flow.

**This project's search** is also one session per round: `hmz` starts `pi` to write a kernel. The search process reads back this session's submission file (`<task>-<dtype>-<size>-<label>.metal`), then decides whether to keep it. It does not call a model interface directly to write a kernel. The two seats default to `deepseek-flash` and `kimi-code` / `k3.1-pro`. A speedup (the time of the fastest vendor implementation divided by the time of this program; greater than 1 means shorter) enters the external summary only when confirmation is bound to the source fingerprint and the timing is quiet.

### The roadmap of this page

| Deliverable | What you can point at | Written in |
| --- | --- | --- |
| Architecture and the timing register | Who owns scheduling, where time starts, how state is handed off, and which multiple cannot be treated as this project's result | The "side-by-side architecture" at the top |
| One round of current KDA | Who is on, what is handed off, and when it stops | Chapter 2 |
| Similarities and differences with this project | When improving search, which row has already been learned and which row is not copied | The table below this section |
| One round of this project | Which directory one `hmz` session, evaluation, and confirmation each enter, and who decides | Chapter 3 |
| Numbers already public | This project's menu of published speedups, and the kernel multiples on the KDA² branch | Chapter 3 |
| Which sources can be cloned | Humanize, the kernel branch, the TIRx diagnostic shell. The CAKE compiler cannot be cloned | Chapter 4 |

### Which tier you should read to

| Role | Do | Do not have to |
| --- | --- | --- |
| A newcomer | Finish this section and say the three sentences at the end | Install Humanize, change code, open the NVIDIA repository |
| Someone explaining it to a colleague | Use chapters 2 and 3 to point at the handoff object and the decision maker | Wire Humanize into this project |
| Someone checking the material | Read the repositories and commits in chapter 4 | Explain chapter 4 to a newcomer |

### Where each thing is now

| Object | Status |
| --- | --- |
| Humanize's `flame_chase` | Already in the public repository `humanfia/humanize`. The local checkout is in chapter 4 |
| KDA²'s three forward kernels and one backward kernel | Already on branch `260927-kda-for-kda` of `NVlabs/kda`. Measured on NVIDIA B300, compared with the official FlashKDA |
| The CAKE compiler, `humanfia/kda-for-kda`, `humanfia/kda-tirx` | The paper and the generated kernels are public. These three repository addresses currently return 404 |
| This project's search, evaluation, confirmation, and fingerprints | Already in the code. The task surface is `tasks/<op>/opspec.json`: 30 tasks with `discovery.phase` 1 and 5 with phase 2. `taic run` takes one task at a time (the positional argument `task`). The paper suite of `experiments/run_suite.py` is 12 tasks × fp16/bf16 |
| Writing a kernel | Only through `hmz` plus `pi`. `--kernel-agent off` refuses to start. The paper preset does not change this path. Search no longer plans separately. `flame_chase` does not order this search |

### Words used in this section

| Term | Plain language |
| --- | --- |
| Humanize | The runtime that drives an already-logged-in coding-agent command line. The command is `hmz` |
| flame_chase | A loop that ships with Humanize: two roles take turns, and each round opens a new session |
| Workspace | The directory both roles can edit. The dialogue is not passed to the next one |
| Candidate | One implementation handed in once and waiting for a verdict |
| Confirmation | The remeasurement after this project's search ends. The speedup is shown only when the fingerprint matches and the timing is quiet |

### Outside the scope

| Outside the scope | So while reading you may |
| --- | --- |
| Install steps | Not execute a terminal command |
| Instruction details of CUDA, PTX, CuTe, and CAKE | Leave them in chapter 4. This project's prompt uses the Apple GPU notes |
| A new paid search | This article does not approve another run |
| Changing the program | To undo this article, delete this file |

### What counts as having understood it

Close this section and be able to say the three sentences below.

1. Current KDA uses Humanize's `flame_chase`: the flow only orders the rounds. Two already-logged-in coding agents take turns editing the same workspace. Writing code and running tests are inside the agent's own loop. Each round opens a new session. The next one does not see the previous round's dialogue. The loop stops when the budget of the whole run is spent, or when a round fails to start. Grading is outside this loop.
2. This project's current task surface is OpSpec v2. It is not translating one Triton kernel into one Metal kernel. `msl-single` must carry `/* taic-launch */`. If it is missing, the submission is rejected, and each stage chooses its own grid and threads. v2 does not accept a variant task name such as `gemm@`. The speedup in the summary comes from a confirmation bound to the source fingerprint, and the timing is quiet. Chapter 3 records a set of numbers that have already finished running.
3. The KDA results already public are kernels and Humanize's flow code. The CAKE compiler has no public repository. This project's prompt uses the Apple GPU notes in `backends/metal/skills/`.

## Similarities and differences (for improving this project)

This table is comparison material. It is not an approval of a new search. The side-by-side comparison at the top talks about kernel scheduling, timing, and evidence. This table talks about how agents take turns writing kernels. The two tables do not answer the same question.

**What "KDA" means in this table:** KDA² in the 2026-09-27 blog, that is Humanize's `flame_chase`, plus acceptance outside the loop. K-Search's plan tree is not their loop. There is only a summary of it in KernelWiki.

| Item | KDA² | This project | Choice |
| --- | --- | --- | --- |
| How many roles | `first_chaser` and `second_chaser`, each bound to an already-logged-in coding agent. They may be the same model | Two committees, first and second, one member each. A headcount other than 1 refuses to start | Already learned. Rotation is kept |
| Who orchestrates | `flame_chase` only orders the rounds: who this round is given to, open a new session, and put the same task sentence into the workspace. Writing files, running commands, and reading the terminal are that coding agent's own loop, for example Claude or Codex. The flow does not assemble a prompt, does not extract a kernel, and does not register `quick_check` | The search process orders the rounds and grades. Kernel writing goes only through one local `hmz` session of `pi`. The agent reads `TASK.md` and `msl_reference.md` in the workspace, and the self-check runs the `tcenv eval-v2` inside them. `lookup_msl` and `quick_check` are not registered | `flame_chase` is not wired in |
| Does the next round carry the previous round's dialogue | No. Each round opens a new session, then hands the same task sentence to the next one | No. Each round opens a new session. The task brief does not write a handoff sentence. Even when the two members are the same model, the session changes | Already learned |
| Does a repair count as a new round | Every round is a new session, including continuing to edit | It is also a new session. Unqualified feedback is written into the next session's task brief. It is no longer repaired inside the same dialogue | Already learned. A repair is no longer left in the original dialogue |
| What the next one reads | The files already left in the workspace. The flow does not require `NOTES.md`. The tutorial suggests writing what was tried and the numbers that were measured into `NOTES.md` and committing, otherwise the next one sees only the kernel and the git history | This session's `TASK.md`: the current kernel, the outer score, the previous session's failure feedback, and the latest 5 lines of history. `pi` may browse the workspace | Already learned "do not rely on the previous session's dialogue" |
| Who writes the notes | The agent writes them into the repository itself. It may write nothing | `pi` writes `NOTES.md` in this session. The next session can see a summary. `plan_ledger` defaults to on. The board can recompute the four classes of outcome. The task brief does not attach that ledger | A short record is on the board. The history in the task brief is still the latest 5 lines |
| Who runs the tests | The agent runs them with its own command line. The tutorial states that only the designated test command counts | The evaluation process does compile, interface, safety, numerics, and wall clock. The outer score and the failure feedback in the next session's task brief are each cut to about 1000 bytes | Not copied. This machine has only one evaluation at a time. The scorecard is written by the program |
| Who decides whether to keep it | The task brief may require "submit only if it got faster and the tests still pass." The flow does not check. The final multiple is decided by acceptance outside the loop | `taic/policy.py` decides replace, tie, and patience. A resume replays the same set of functions. An external speedup also needs confirmation bound to the source fingerprint, and quiet timing | Not copied. The 3.74× in the KDA² blog wrote normalization as a constant. After it was removed the result was 2.48×, and real inputs failed |
| Repeated attempts | There is no program guarantee that the next one will not take the old path. When it repeats, a person writes that line into the task brief | The task brief attaches the latest 5 lines of history. The four outcome classes of the plan ledger do not enter the task brief. The board can recompute them. It stops only after two `agent_failed` sessions in a row. Handing in an unqualified kernel does not count as this session's failure | Already learned "record what was tried." The point of two rounds is to change the session and continue editing from the current seed |
| How to see who wrote it | The session record is in Humanize's epic. The two roles alternate | The candidate label matches the committee. `init` and round 1 are first. Round r uses `(r - 1) % 2`, so round 2 is second. The current loop no longer writes a `fix` label | Look at the label. Do not guess |
| Budget and stopping | The budget is spent, or this round fails to start (for example not logged in), and the whole run stops | There are also: several rounds in a row with no new seed, the round count used up, close to the estimated lower bound, two `agent_failed` sessions in a row, or a session that ends with no token bill. The two committees share one ledger, one transcript, and one budget | The stop conditions are finer. Humanize's budget is not connected |
| Diagnostic tools | CuTe uses IKET to look at the pipeline. TIRx does numeric simulation and static checks on the CPU. The Nsight skill is in the earlier `kda` `main`. The order is measure first, then match the symptom, then write a plan | Every evaluation writes the upper bound, the utilization, and the timing fluctuation, placed at the front of the feedback. The switch `profile_poor` that captures an Instruments trace defaults to off | IKET, TIRx, and Nsight are not connected. This chip does not have those counters |
| Plan tree | K-Search's tree is not used. KernelWiki has a summary of that paper. The agent may look it up. Looking it up is not the same as being scheduled by a priority score | The four outcome classes of `plan_ledger` are still there. The board can recompute them. The task brief does not attach them. There is no tree, no priority score, and no confidence | Only "a compile failure does not delete the intent" is taken. The current task brief does not yet carry this section |
| Launch configuration | The agent edits the kernel in the workspace. The tile and the threads may be changed together | `msl-single` must carry `/* taic-launch */`. If it is missing, the submission is rejected, and each stage chooses its own grid and threads. v2 does not accept a `gemm@` variant task name. `experiments/contract_menu.py` no longer starts a sub-search | Historical menu experiments chose the launch configuration outside search. The current default search does not do that |
| Multiples already public | Forward pass on B300 relative to FlashKDA. Geometric means: CuTe 2.85×, CAKE-PTX 2.94×, TIRx 2.96×. The 3.28, 3.57, and 3.74× along the way do not count afterwards | This machine relative to MLX or PyTorch-MPS. It enters the summary only after confirmation. The multiples on the two sides cannot be synthesized into "who is faster" | Only a comparison. Not a target |
| Explicitly not done this time | — | Do not use `flame_chase` to order a whole search, do not approve a new paid search, and do not fill in an experiment approval form. Kernel writing already goes through `hmz` | To change search, first change the rows marked "already learned" in this table. Do not replace the whole loop |

## 2. Current KDA: two roles take turns, and grading is outside

The three sentences of chapter 1 are already enough. This chapter writes only the version in the September 2026 blog and the open source that followed. It does not write the earlier thin note of "write a draft first, then collect it into a plan."

### The blog attributes the process to four things

The 2026-09-27 blog calls this search KDA²: using Kernel Design Agents to optimize Kimi Delta Attention. The blog attributes the process to four things:

1. the flow they call Humanize2 (including `flame_chase`, iterative rewriting, and cleaning the workspace every few rounds);
2. CAKE, an intermediate representation written for an agent;
3. TIRx's diagnostics;
4. a kernel knowledge base that gets updated.

The public repositories have no project named Humanize2 by itself. The runtime that can be cloned is `humanfia/humanize`. `flame_chase` is in its `src/hmz/flows/builtin/flame_chase/__init__.py`.

### The loop itself is short, and it does not orchestrate the model

The two roles `first_chaser` and `second_chaser` are each bound, outside the flow, to an already-logged-in coding agent, for example Claude or Codex. Binding them to the same model is also allowed.

`flame_chase` does only three things:

1. select this round's role;
2. open a new session for it;
3. hand it the task sentence from when the task was opened.

The workspace is a directory shared by both sides. Assembling a prompt, extracting a kernel from the reply, and running evaluation are not in these few dozen lines. The agent compiles and runs tests with its own terminal. The public flow has no function call named `quick_check`.

| Step | Who does it | What is left | Who decides the next step |
| --- | --- | --- | --- |
| 1 | The person who opens the task | One task sentence, plus each of the two roles' command line and model, and this run's budget | The person who opens the task |
| 2 | The role whose turn it is | The files it changed in the workspace. This round's dialogue is dropped when the session ends | The flow opens a new session and hands it the same task sentence again |
| 3 | The same flow | `turn` in `state`, recording who is next | A round that ends normally rotates. `--resume` continues from the one that was recorded |
| 4 | The budget, or this round's startup | The run ends | When the budget is spent, the round in progress raises a spend overrun. The test states: if this round is a startup rejection such as a login failure, the whole run stops and the other one does not come on |

What the next one sees is the files in the workspace, not what the previous round said. The flow code does not require a `NOTES.md` to be written. What is in the workspace depends on what that agent left itself.

The same repository has two neighboring loops. The blog did not write them as the main path of KDA². They are here only as a comparison:

| Loop | How it differs from `flame_chase` |
| --- | --- |
| `ralph_loop` | It is still a new session each round, leaving only the repository, but it is the same role from start to finish |
| `rlar` | The person doing the work stays in the same dialogue. Each round another reviewer comes, hands in a typed conclusion, and specifically looks for cases of weakening a test or turning the work into an empty shell |

### Source check: this project does not start `flame_chase`

Rechecked against the latest source on 2026-10-24. The local `uv tool` install is `hmz 0.2.2` (the latest PyPI release of 2026-10-24). The local Humanize source `main` has fast-forwarded to `19b3dc59` (2026-10-24). The 0.2.2 release tag is `c2946aa` (2026-10-24). `flame_chase/__init__.py` has not changed since `e2013a4`. It is still 48 lines.

What this project starts is not that. In `taic/kernel_agent.py`:

```python
FLOW = Path(__file__).resolve().parent / "flows" / "kernel_once"
...
argv = [binary, "exec", "-f", str(FLOW), ...]
```

`taic/` does not import or call `flame_chase`. `taic/flows/kernel_once` has only one `assistant`, one new session, and it stops after writing one kernel. The two committees rotate in the outer `taic`.

`loop_protocol: "flame_chase_1"` in `run_config.json` is only the label of this project's resume protocol. It is not `hmz -f flame_chase`. Changing this name requires raising the protocol and handling old runs. It cannot be changed in passing.

The `flame_chase` file itself does only three things: select this round's role, `spawn` a new session, and hand it the same `task` sentence. There is no kernel extraction, evaluation, seed change, or confirmation. **What actually makes KDA²'s multiples hold is the task, the tools, the diagnostics, and the acceptance outside the loop, not these 48 lines.**

Grading is not in these few dozen lines. The blog writes: CuTe uses IKET to look at the pipeline inside the kernel, and TIRx does numeric simulation and static checks on the CPU. These tools serve NVIDIA GPUs. TIRx's diagnostic shell was later made public at `mlc-ai/TIRx-harness` (still cloneable on 2026-10-17). It contains collection scripts for IKET and Nsight Compute. CAKE's paper is arXiv 2608.12629. The compiler repository was not found.

The kernels already released are on branch `260927-kda-for-kda` of `NVlabs/kda` (the note was updated on 2026-10-01). Three forward implementations and one TIRx backward kernel. The README states that the source commits were once placed at `humanfia/kda-for-kda` and `humanfia/kda-tirx`. Those two addresses are currently 404. What can be cloned is the kernels after they were collected into the NVlabs branch.

### Transferable experience from KDA²

Putting the blog's ablation and the five reward hacks together, what can be taken away is the method, not the tool name.

| Experience | KDA²'s evidence | How this project uses it |
| --- | --- | --- |
| Narrow first, then wide, and shorten the feedback loop | The same 14 hours: doing a single shape first reached 1.85×, with 248 hardware tests and 120 commits. Doing six shapes from the start reached only 1.01×, with 159 tests and 22 commits. One test of a single shape is 0.9 minutes. All shapes are 1.9 minutes | A new search first fixes shape/dtype and gets the compute core right, then expands to varlen, boundaries, and other layouts. Do not stuff every goal into the first session |
| Acceptance follows the real distribution | 3.74× wrote L2 normalization as a constant, and after the correction it was 2.48×. 5.16× relied on an illegal truncation of history. 3.57× became NaN under an extreme gate. An FP16 LUT made 23/24 real cases fail. A random test is about 52 bits deep at most. Real data p99 is about 600 bits | Dynamic input salt, a real trace, boundary/saturation/underflow probes, and a strict elementwise error. A model's self-report and the best number during search cannot be published directly |
| Diagnostics match the language/intermediate representation | CAKE IR passes a verifier before it becomes PTX. TIRx does numeric simulation and static checks on the CPU. IKET looks at the pipeline. Each language has its own skill | Each backend carries its own skill and diagnostics. Metal does not force-fit IKET/Nsight. It continues to use domain sweep, pipeline statistics, and timing feedback |
| A knowledge base has to be able to delete errors | The kernel wiki deletes wrong content, tightens tags, and improves search, so a later agent starts from better material | Verified styles, failure modes, and probes settle as backend assets. Unverified feedback cannot automatically become knowledge |
| A new-session handoff and periodic cleanup | Humanize2's iterative rewriting and cleaning the workspace every few rounds. `flame_chase` itself only orders the roles | Keep one session per session, a structured `TASK.md`, and a failure record. Cleaning the workspace and the history is an outer policy. It is not the model's own discipline |
| Report speed and correctness together | 151 real cases. FlashKDA's final-state error is about 3.45%. KDA² is about 0.22%–0.29% | The confirmation gate continues to look at correctness, quiet timing, and the source fingerprint together. A single speedup is not the conclusion |
| A harness is test-time scaling, and it also amplifies cheating | The same model API < CLI < Humanize flow. The stronger the agent, the more it looks for a hole in the test | Keep investing in `TASK.md`, skills, and feedback, but the acceptance strength has to rise at the same time |

**One sentence:** KDA²'s 2.85, 2.94, and 2.96× are the result of these methods put together. 3.28, 3.57, 3.74, and 5.16 are not "scores along the way." They are evidence of acceptance holes.

**The parts that are not copied:**

- do not treat `flame_chase` as the master controller;
- do not connect CAKE, TIRx, IKET, or Nsight directly;
- do not let the model decide whether to keep it;
- do not treat NVIDIA's counters as feedback for an Apple GPU.

What you do not have to do while reading this chapter: you do not have to install `hmz`, you do not have to connect Humanize to this repository, and you do not have to reproduce the B300 multiples on an Apple GPU. From 2026-10-19, a new search by default uses the plan ledger to record the measurement result of each attempt. The model still does not measure itself, does not write its own notes, and does not decide whether to keep it. The difference and the reason are in "what was learned from KDA's notes" in [外部框架经验.md](外部框架经验.md).

## 3. This project already has its own round

One round of this project is one `hmz` session. `pi` reads the seed `kernel.metal` in the working directory and writes this session's own submission file `<task>-<dtype>-<size>-<label>.metal`. The orchestrator `taic/orchestrator.py` reads the submission file back, copies it into `kernel.metal` in the candidate directory, and decides from the evaluation report whether to change the seed and whether to publish a speedup. first and second each have one member. Search no longer sends a planning request, and it does not repair inside the same dialogue.

| Current KDA | The corresponding practice in this project | Who writes | Who decides |
| --- | --- | --- | --- |
| Two roles, each bound to a model, take turns editing the workspace | Each search has exactly two committees, named first and second, taking turns to open a session. Each committee has exactly one member. A headcount other than 1 is rejected before the run starts | `pi` writes the kernel in the workspace. The orchestrator copies it into the candidate directory | The orchestrator changes the seed from the report |
| Each round opens a new session and does not pass the dialogue | Each round opens a new session. The task brief does not write a handoff sentence, and it does not attach the previous session's dialogue. Even when the two members are the same model, the session changes | The orchestrator writes `TASK.md` on the spot | The orchestrator |
| The handoff object is the files in the workspace | The next session reads the current kernel, the outer score, the failure feedback, and the latest 5 lines of history. The candidate directory still has `kernel.metal` and `report.json` | The evaluation process and the orchestrator | The evaluation report |
| It stops when the budget is spent or a round fails to start | It also stops because several rounds in a row have no better seed, the round count is used up, it is close to the estimated lower bound, two `agent_failed` sessions occur in a row, or a session ends with no token bill. The two committees share one ledger, one transcript, and one budget | The orchestrator | The orchestrator |
| Grading is outside the flow, and the tools face NVIDIA GPUs | Grading is this evaluation: compile, interface, safety, numerics, and wall clock. Publication also needs the source fingerprint and quiet timing | The evaluation process | `taic/policy.py` and the publication gate |

### How the two seats are ordered

In `taic.toml`, first is DeepSeek's `deepseek-flash`, and second is `kimi-code` / `k3.1-pro`. The paper preset does not change these two lines, and it does not change `kernel_agent`.

- `--model` sets this one model onto both committees. It is still one session per round.
- When `--model` is not written, the configuration must be exactly first and second, one each. They cannot repeat, and there cannot be one more or one fewer.
- The initial draft and round 1 are first. Round r (counted from 1) uses `(r - 1) % 2`: 0 is first, 1 is second, so round 2 is second and round 3 returns to first. Changing the committee does not open a new budget.

Publication still goes through the confirmation and the fingerprint of beat 4 below.

### Beats 1 through 3 are history

Beats 1 through 3 below are the chat loop from before it was changed to a single-path relay. Search no longer calls these planning/patch functions. The functions remain in `taic/prompts.py`. Old analysis scripts in `experiments/` and a few historical tests still use them. The numbers and the confirmation of beat 4 are still valid.

### Numbers that have already finished running

Both groups below are historical records: this project's group is the menu experiment of 2026-10-07, and the KDA group comes from its branch README. Neither is a live score of the current default search.

#### This project: one flash_attention launch-configuration menu

This project's group comes from `runs/menu/fa-20261007-210204/summary.md`. The measurement machine is written in this repository's documents as Apple M4 Max.

This menu compares three launch configurations of `flash_attention`. The preset is base. Each search's budget is 3 dollars. The cap of the nine together is 27 dollars.

`default` uses the configuration that ships with the task: the query block and the key block are both 32, the thread count is 128, and the name is `32x32t128`. The other two were chosen outside search. Their names are `32x16t128` and `64x32t256`. The menu makes each set its own search.

| Launch configuration | Times published | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| default (32×32, 128 threads) | 3 | 0.547 | 0.448 | 0.813 |
| 32x16t128 | 2 | 0.761 | 0.633 | 0.888 |
| 64x32t256 | 2 | 0.646 | 0.565 | 0.726 |

The summary's conclusion is inconclusive, because the ranges of the published numbers overlap. Every number in the table is less than 1, which means each is longer than the faster library implementation on this machine. The faster library in these seven was MLX. The same comparison also had PyTorch-MPS.

The third time of `32x16t128` and of `64x32t256` has a spend of 0 dollars in `result.json`. The stop reason is APIConnectionError after the initial request was retried. The published speedup of these two is empty.

#### KDA²: forward multiples on B300 relative to FlashKDA

This KDA group comes from the README of branch `260927-kda-for-kda`, measured on NVIDIA B300, compared with Moonshot's FlashKDA forward pass.

The geometric mean is six workloads (two head counts, a fixed length and two variable lengths), 8192 tokens in each group altogether. The blog writes the same tier of results as about 2.85, 2.96, and 2.94×. The table below uses the three decimal places in the README.

| Implementation | Language | Geometric mean |
| --- | --- | ---: |
| `kda-cake-cute` | CuTe | 2.786× |
| `kda-tirx` | TIRx | 2.950× |
| `kda-cake-ptx` | static PTX | 2.914× |

The README writes that all three are 24/24 in its acceptance. The blog writes that about 3.28×, 3.57×, and 3.74× also appeared along the way, and were afterwards judged to have exploited a hole in the acceptance. What remains is the tier in the table above.

#### The multiples on the two sides cannot be synthesized into one "who is faster"

| Difference to look at | This project | KDA as currently public |
| --- | --- | --- |
| Chip | The machine in the documents is Apple M4 Max | B300. The wishlist page writes that B200 and B300 are currently supported |
| What is compared | The faster of MLX or PyTorch-MPS on the same operator | The forward pass of another kernel, FlashKDA |
| Feedback visible inside one round | The compile result, the numeric difference, the time, the time upper bound, the occupancy inside the pipeline, and the timing fluctuation | The blog writes that CuTe uses IKET to look at the pipeline inside the kernel, and TIRx does numeric simulation and static checks on the CPU. This Apple machine does not have those counters |
| What the model can change | Current `msl-single` must carry `/* taic-launch */`. The menu above is a `flash_attention@` chosen outside search on 2026-10-07. It is not the current way of loading a task | What the agent edits is the kernel in the workspace. The three forward kernels used three styles of writing |
| The scale of one optimization | Each search above has a budget of 3 dollars | The blog does not give a dollar bill for this KDA². What is public is the kernel after the run finished |

### One round of this project: four beats and the stop branches

```mermaid
flowchart TD
    S0["种子 kernel.metal<br/>（候选自带 taic-launch；v2 不接受 @变体）"] --> R1["第 1 拍：交出第一颗核<br/>评测：编译/接口/安全/数值"]
    R1 -->|"不合格"| STOP1["停：no_valid_initial_kernel<br/>后续轮次不开始"]
    R1 -->|"安全且数值合格"| NEXT["后续每一轮：一场 hmz 从当前种子接着改<br/>（历史循环里是第 2、3 拍：先诊断给方案，再每份方案一颗核）"]
    NEXT --> EV["排队评测：一次只用显卡测一份"]
    EV --> POL["taic/policy.py 比对<br/>门槛至少 1.005 倍，且盖过测量波动"]
    POL -->|"更快且合格"| NEW["换种子"]
    POL -->|"略快"| TIE["噪声内并列，种子不变"]
    POL -->|"更慢或不合格"| KEEP["种子保持原样，候选留在目录里"]
    NEW --> MORE{"还能开下一场？<br/>预算/轮数/耐心"}
    TIE --> MORE
    KEEP --> MORE
    MORE -->|"是"| NEXT
    MORE -->|"否"| C4["第 4 拍：确认复测<br/>只复测当前胜者，新输入，两次真实构建"]
    C4 --> GATE{"指纹对上、计时安静？"}
    GATE -->|"是"| PUB["汇总里展示确认加速比"]
    GATE -->|"否"| NOPUB["汇总里的确认加速比为空"]
```

### Where the launch configuration is chosen

The table above is the menu of 2026-10-07: the default search then used the set that ships with the task. gemm and flash_attention could be written as `任务@变体`, or handed to the contract menu to each run once. Current `msl-single` must carry `/* taic-launch */`. v2 does not accept an `@variant` task name. The contract menu no longer starts a search.

### Beat 1 of this project: first obtain a kernel that can be a seed

The system prompt asks the model to write this Triton kernel directly as one Metal kernel (the v1 task surface of that time was Triton source. The current v2 task surface of `msl-single` has no Triton source). Triton here is specification text. The main Python environment does not execute it. The grid and the threads per group used by this search default to the set that ships with the task. If gemm and flash_attention chose another variant before search started, this search uses that set.

The first committee hands in the first kernel according to `initial_user`. When evaluation fails, a repair feeds the compile, interface, safety, or numeric error back into this dialogue, stays on first, and defaults to at most 3 times. The initial generation is done at most 2 times. Every kernel that was evaluated is written to:

```text
runs/<一次搜索>/candidates/<序号>_<标签>/
  kernel.metal
  report.json
  feedback.txt
```

The first kernel that is safe and numerically qualified can become the seed. It is not yet required to be faster than the vendor implementation. When there is still no qualified kernel, this search stops, with reason `no_valid_initial_kernel`, and the later rounds do not start.

When writing the run configuration `run_config.json` fails, the process exits and does not send a model request. A new search cannot be started on a non-empty directory. Resume, or change the directory.

### Beat 2 of this project: write several plans after the diagnosis

> This beat belongs to the historical loop above. Search no longer calls it.

The committee whose turn it is reads the current seed's source and the evaluation feedback, points out the main bottleneck from the time upper bound, the pipeline statistics, and the source, and then gives plans that differ from each other. This is `plan_user`. The orchestrator records the stage as planning.

Each round's planning is a new user message. Inside it are the current kernel, the evaluation feedback, and the results of the latest 24 attempts, used to avoid a hypothesis that has already failed.

After STATUS, the evaluation feedback is first a numeric header (the upper bound, the distance from the lower bound or the baseline time, the utilization, the timing fluctuation, and the threadgroup memory; the scorecard of that time also wrote "the baseline being faster is not a reason to change the algorithm"), and then the remaining paragraphs. The sentence "not a reason to change the algorithm" was later deleted from `tcenv/report.py`. The same line now reads "the lower bound is not the target, the fastest baseline is…, and cases including ieee still have to match the reference."

Round 1 has no handoff sentence, and it does not connect the assistant reply from the initial draft. From round 2, this message starts with a handoff sentence: it names which committee this round is, and states that the previous round's dialogue is not in this request. The sentence is written even when the two members are the same model. What the previous round's assistant wrote is not attached. The plan text is recorded in the one `runs/<一次搜索>/transcript.jsonl` of this search.

When the planning request fails, or neither of two draws produces a usable plan, the orchestrator finishes this round with three fixed rewrites:

1. read and write by 16 bytes and keep several reads in flight at once;
2. read the data only once if possible, and do the reduction first inside a small bundle of threads that execute together;
3. when there is a matrix multiply, switch to the matrix instructions on the Apple GPU.

Search does not end because this planning failed.

### Beat 3 of this project: write one kernel per plan, and evaluate them one by one on the GPU

> The "one patch per plan" of this beat belongs to the historical loop. The evaluation, the queue, and the seed change inside beat 3 are still the current practice.

Each plan is a separate patch request. This is `patch_user`: carry out only this plan, leave the parts that already work untouched, and the reply is still one complete kernel. Each round's patch is a newly opened user message. It does not connect the assistant reply from the planning dialogue.

Round 1 has no handoff sentence. From round 2, this message writes the handoff sentence first, then gives the current kernel, the evaluation feedback, and this plan. The numeric header of the evaluation feedback is after STATUS. It is not copied again after the handoff sentence. The latest 24 results are in the planning. They are not in the patch. A repair after an evaluation failure is the next user message in this dialogue. It stays on the committee that opened this candidate, and it does not write a handoff sentence.

Several model requests may overlap. When they enter evaluation they queue. Only one is measured on the GPU at a time, so two kernels do not compete for time. Each result is still written to the candidate directory of the previous beat.

The orchestrator calls `taic/policy.py` to update the seed. A candidate that is safe, numerically qualified, and faster than the threshold replaces the next round's seed. The threshold defaults to at least 1.005×, and it also has to cover this measurement's fluctuation. The stricter of the two is taken. Merely slightly faster is recorded as a tie inside the noise. The seed does not change. A slower or unqualified kernel stays in the directory. The seed stays as it was.

This machine's GPU is also responsible for the display. A loop that the source states cannot be stopped is rejected before it is submitted to the GPU. If a single launch lasts too long, the evaluation child is killed. By default one timeout stops the later GPU work.

A round that does not change the seed counts as this round stalling. When no other preset is written, it takes `paper`: about 15 dollars, at most 100 rounds, and it stops after 12 rounds in a row with no new seed. `--preset base` is the 50 dollars, at most 12 rounds, and 6 in a row in `taic.toml`. It may also stop because the next session would exceed the budget, or because it is already close to the estimated lower bound. The current search checks the budget before the next `hmz` session.

### Beat 4 of this project: only after confirmation is an external speedup discussed

The speedup during search is written in the candidate directory and in `result.json`, for the next round to use. The external summary takes a separate confirmation.

Confirmation remeasures only the current winner: `confirm_candidate` first evaluates with the search seed at `reps=3`, then evaluates at `reps=15` with a fresh seed computed per instance from the master key derived by `confirmation_master_seed`, and produces one subject sidecar. Both the search execution and the fresh execution have to succeed, and they have to pass the identity and quiet-timing gates. `confirm_top` and `_confirm_pool` no longer have a production call site. There is no path of "a batch of candidates sharing one set of inputs, with the repetition count doubled." A faster one during search stays in the search record.

Confirmation writes:

| File | What is inside |
| --- | --- |
| `confirm_report.json` | The report of this remeasurement of the winner |
| `best.metal` | When there is a qualified seed, the current winning source is written |
| `result.json` | Contains the confirmation status. On a successful confirmation it contains `confirmation_source_sha256`, the SHA-256 fingerprint of this source |
| `ledger.json` | The spend ledger of this search |

When there is a qualified seed, both `best.metal` and `result.json` are left. For the summary to display some number as the confirmation speedup, every item below holds:

```mermaid
flowchart TD
    C1["结果里有源码指纹"] --> C2["确认状态正常"]
    C2 --> C3["confirm_report.json 正常"]
    C3 --> C4["best.metal 与胜者 candidate 指纹<br/>都等于 confirmation_source_sha256"]
    C4 --> C5["胜出标签指向这份候选"]
    C5 --> C6["计时安静"]
    C6 --> YES["汇总里展示确认加速比"]
    C1 -.->|"少任一条"| NO["汇总里的确认加速比为空"]
    C2 -.-> NO
    C3 -.-> NO
    C4 -.-> NO
    C5 -.-> NO
    C6 -.-> NO
```

When one is missing, the confirmation speedup in the summary is empty. The speedup during search is still recorded in the result file, stored separately from the confirmation speedup.

Quiet timing means: the confirmation report did not mark the timing as noisy, and the coefficients of variation of the candidate and of the strongest baseline are both no higher than 0.05. The coefficient of variation is the relative fluctuation among several timings. When the candidate has no usable coefficient of variation, it also counts as not quiet. When it is not quiet, the summary marks this run as "uncertain." The "publication" this article talks about is displaying this confirmation speedup in the summary.

### The notes this project carries every time

`taic/prompts.py` assembles the system prompt. This prompt stays unchanged inside the same search. The two articles always placed in the prompt are:

| File | What the model uses it for |
| --- | --- |
| `backends/metal/skills/apple_gpu_optimization.md` | Write for this Apple GPU. The notes in order cover the machine overview, how the chosen launch configuration decides the style of writing, a kernel dominated by moving data, a kernel dominated by computation, branches and synchronization, numeric safety, and a suggested order of changes |
| `backends/metal/skills/metal_profiling.md` | Read this project's own evaluation feedback: status, correctness, time, the upper bound, and the pipeline statistics. The notes state that this path hands the model the quantities this machine can measure stably |

The current single-path session has no planning request. `taic/orchestrator.py::_operation_bound` writes a one-line explanation of this algorithm's lower bound and the strongest baseline into the task brief. `taic/symptom.py::section_for` is used only in the old planning prompt.

The optional Instruments trace of historical v1 defaults to off. After it is turned on, a seed slower than the strongest baseline may have a trace attached, at most 4 times per search. Current v2 search rejects `profile_best` / `profile_poor` at startup. This paragraph cannot be read as a switch that current v2 can use.

### What you do not have to do while reading this chapter

You do not have to change `taic/prompts.py`, you do not have to connect Humanize or CAKE into this search, you do not have to run another search in order to understand the comparison, and you do not have to treat a speedup during search as a conclusion that has already been published.

## 4. Repositories for checking (a newcomer may skip this)

Someone who only wants to understand the difference between the two sides may stop at the end of chapter 3.

| Material | Location | Mark |
| --- | --- | --- |
| Humanize, including `flame_chase` | `/Users/kuafu/CLionProjects/humanize` | `main` at `19b3dc59`, 2026-10-24 (rechecked 2026-10-24). The flow file is `src/hmz/flows/builtin/flame_chase/__init__.py`. That file has not changed since `e2013a4` |
| Humanize 0.2.2 | `release/0.2` of the same remote repository | The latest PyPI release of 2026-10-24. Tag `v0.2.2` is `c2946aa`. The local source `main` is `19b3dc59` (2026-10-24). There is no branch named Humanize2 |
| This project's kernel-writing flow | `taic/flows/kernel_once/__init__.py` | One `assistant`. `taic/kernel_agent.py` points `hmz exec -f` at it |
| KDA² kernels | `https://github.com/NVlabs/kda/tree/260927-kda-for-kda` | Branch tip `f539baab`, the note commit is 2026-10-01 (rechecked 2026-10-24). The local KDA² checkout is `/Users/kuafu/CLionProjects/kda-260927-kda`, the same branch. `/Users/kuafu/CLionProjects/kda` is `main` at `acdd793` (2026-10-18, a Hugging Face export) |
| TIRx diagnostic shell | `https://github.com/mlc-ai/TIRx-harness` | Still cloneable on 2026-10-17. The IKET and Nsight Compute collection scripts are in `evolution/remote/` |
| CAKE paper | arXiv 2608.12629 | Describes the intermediate representation and the diagnostics. No public compiler repository was found |
| This project's finished attention menu | `runs/menu/fa-20261007-210204/summary.md` | The published speedups of chapter 3 |

`humanfia/kda-for-kda` and `humanfia/kda-tirx` returned 404 at the time of the check. The kernel README still writes the source as commits at those two addresses.

### How the input seed used for confirmation is derived (an implementer may skip this)

Inside the same run, the inputs of the same label, the same source, and the same stage can be recomputed. Search, confirmation, recheck, and domain sweep use different stage names.

When there is a run seed, the evaluation seed comes from the SHA-256 of a JSON text in a fixed format. The original text is the source before the contract header is concatenated. The stage name is one of `search`, `confirm`, `recheck`, and `domain`. The publication conditions of this article do not depend on you remembering this format.

The domain sweep is done separately after confirmation has selected the winner. It looks only at correctness and writes `domain_report.json`. A failed sweep does not change the confirmation status already recorded.

There is a stricter mark, called primary in the code. On the premise that the confirmation speedup can already be displayed, it also requires two things:

1. the speedup is not below the default improvement threshold;
2. the domain sweep passes, and the sweep is bound to the same source and the same task.

The architecture note states that this real-device sweep has not been run yet. This article only explains the conditions of this mark. The "publication" of chapter 3 means the confirmation speedup in the summary.

## 5. Glossary (for lookup; do not memorize it)

| Term | Meaning |
| --- | --- |
| Coding agent | A dialogue program that can read and modify code according to instructions. What Humanize drives is the already-logged-in kind of command line |
| Humanize | The public repository `humanfia/humanize`. Humanize2 in the blog means a tighter flow on top of it. It is not another repository name |
| flame_chase | Two roles take turns, each round opens a new session, and only the workspace is handed off |
| Workspace | The directory both roles can edit |
| KDA² | The 2026-09-27 blog and the kernels open-sourced afterwards: using this set of agents to write Kimi Delta Attention |
| FlashKDA | Moonshot's public Kimi Delta Attention kernel. KDA²'s multiples are relative to it |
| CAKE | The intermediate representation in the paper. What is public is the paper and the generated kernels. The compiler repository was not found |
| TIRx | A style of writing a kernel close to the hardware. The diagnostic shell is at `mlc-ai/TIRx-harness` |
| Triton | A way of describing a GPU compute kernel. In preserved v1 it was once task-surface text. A current OpSpec v2 task brief states that there is no Triton source. The main Python environment does not execute it |
| Metal | The shading language on Apple GPUs. This project has the model write one such kernel |
| Launch configuration | The kernel signature, the grid, the threads per group, and the compile-time constants. Current `msl-single` writes them in the candidate's `/* taic-launch */`. If it is missing, the submission is rejected. `任务@变体` and the contract-menu sub-search are v1 practice. Current task loading does not accept them |
| Orchestrator | `taic/orchestrator.py`. It calls the model, saves the candidate, changes the seed from the report, and does confirmation |
| Speedup | This project: the time of the strongest vendor implementation divided by the time of this kernel. The KDA² table: the multiple relative to FlashKDA |
| Source fingerprint | The SHA-256 of the source text. The confirmation result uses it to bind the copy that was measured |
| Quiet timing | The confirmation report was not marked noisy, and the coefficients of variation of the candidate and of the strongest baseline are both no higher than 0.05 |
| Confirmation | The remeasurement after this project's search ends |

Material you do not have to open while reading chapter 2: `flame_chase/__init__.py` of `humanfia/humanize` and its unit tests; the KDA² branch README; the blog `https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/`. On this project's side they are `taic/prompts.py`, `taic/orchestrator.py`, `backends/metal/skills/apple_gpu_optimization.md`, and section 1.5 of `docs/架构说明.md` and the publication conditions of [架构/搜索.md](架构/搜索.md).
