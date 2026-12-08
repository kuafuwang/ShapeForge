[English](hmz.en.md) | [简体中文](hmz.md)

# hmz

`hmz` is a launcher written by someone else, used to drive a programming agent that is already logged in. Search writes kernels only through `hmz exec`, running one `kernel_once`. `--kernel-agent off` refuses to start. Changing the seed and confirmation stay in `taic`. Search no longer sends a separate planning request. `flame_chase` is `hmz`'s own two-agent rotation. This repository's search does not use it.

> This page explains call relationships; it does not authorize a real run. `taic run` / `taic resume` incur paid model calls and may run a GPU. They require separate explicit authorization and a budget.

## Terminology

| Term | One-sentence meaning |
| --- | --- |
| `hmz` | The external launcher that starts the agent, applies the permission fence, and records the session. It neither writes kernels nor grades them |
| `pi` | The coding-agent process started by `hmz`; the actual provider/model call happens here |
| `kernel_once` | This repository's `hmz` flow: one `assistant` role finishes one kernel and stops |
| Permission fence | OS isolation limiting what this session can read, write, and connect to. It is not a correctness check |
| `epic` | The directory and event log for one `hmz` run. It is neither a candidate scorecard nor publication evidence |
| Committee | A model-scheduling unit in the search process. `first` and `second` currently have one member each; rotation is not done inside `hmz` |
| `flame_chase` | hmz's own two-agent rotation flow. This repository retains only a protocol label and does not use it to schedule a whole search |

## What this page is about

- `hmz` is responsible only for **launch and the fence**: it does not write kernels, and it does not grade. Grading is in `taic`.
- The real model call happens inside `pi`. `pi` is started by `hmz`. The chain is `taic` → `hmz` → `pi` → the model.
- This repository gives `hmz` one flow, `kernel_once`: one role, `assistant`, which stops after writing one kernel. Rotation of the two committees is the search process's job.
- `loop_protocol: flame_chase_1` is only a resume-protocol label. It does not mean `flame_chase` was called.
- Production search and a direct call from an experiment script are two paths. The comparison diagram is below. The detailed rules of transport retry are in [直调与hmz取舍.md](../直调与hmz取舍.md).
- The order of one `kernel_once` is in the sequence diagram in this document: `taic` prepares the task book, `pi` writes the submission file and the notes, and `taic` takes only the candidate and the bookkeeping metadata back into `runs/`.

```mermaid
flowchart LR
  T["taic search process<br/>prepare TASK.md, grade, change seeds"] --> E["hmz exec -f kernel_once"]
  E --> F["Permission fence<br/>readable/writable paths and allowed hosts"]
  E --> P["pi --mode rpc<br/>agent session"]
  P --> M["Model<br/>provider/model[:effort]"]
  P --> W["Working directory<br/>read TASK.md and write the submission"]
  E --> EP["epic<br/>~/.hmz/epics/.../epic.jsonl"]
```

The diagram above is what is inside one `hmz` run. The next two sections add how it differs from a direct call, and the order of one run from preparing the task book to taking the candidate back. The item-by-item rules of transport retry are still in [直调与hmz取舍.md](../直调与hmz取舍.md).

## The two paths side by side

Path A is production search. Path B is reserved for experiment scripts. Search writes kernels only on path A.

```mermaid
flowchart LR
  subgraph A["Path A: production search"]
    T["taic"] --> H["hmz exec -f kernel_once"]
    H --> P["pi"]
    P --> W["agent_work<br/>read and bash quick"]
    H --> F["Seatbelt or Landlock"]
    H --> R["JSON receipt"]
  end
  subgraph B["Path B: experiment script"]
    S["Experiment script"] --> L["taic/llm.py"]
    L --> HTTP["One HTTP stream"]
    HTTP --> N["At most 6 tool turns"]
    HTTP --> Retry["On a broken stream, resend the same messages"]
  end
```

| | Path A: `taic` → `hmz exec -f kernel_once` → `pi` | Path B: a direct call through `taic/llm.py` |
| --- | --- | --- |
| Who uses it | Every kernel-writing search | Experiment scripts. `--kernel-agent off` cannot switch search back onto this path |
| Workspace | An isolated `agent_work/<session>/`. The repository is read-only for this session. `device.md`, `experience.md`, and `msl_reference.md` are frozen into `agent_guidance/` at start. A resume uses that snapshot | There is no workspace session. When one request ends, control returns to the script |
| Tools | `pi`'s `read` and `bash`. The quick self-check is the `--quick` in the task book, executed by `bash`. It is not `quick_check` inside `taic/llm.py` | `chat_with_tools` at most `MAX_TOOL_TURNS = 6`. Search does not register those two tools |
| Fence | `hmz`'s Landlock (Linux) or Seatbelt (macOS). If it cannot be stood up, start is refused. A new session in the declaration is `online=NONE` | Tools run inside the calling process. There is no such fence |
| Records taken back | A `--json` receipt: spend, why the session ended, tool counts. The candidate is the submission file. The full conversation stays in the `pi` session directory under the epic | The body. Connection failure, 5xx, rate limiting, and a silent stream resend the same message |

[security.md](../security.md) records the fence contract and also the boundary: this repository asserts "if it cannot be stood up, refuse to start." On 2026-11-25 there were already Seatbelt 18/18 and Landlock 16/16 probes; see `docs/可信harness/hmz-fence-2026-11-25/`. The table above still only compares the shape of the two paths. That probe does not cover the full production `online=NONE` chain or a real provider, and it does not call outer cleanup of detached descendants production automatic reclamation.

## Sequence of one kernel_once

`taic` prepares the task book and the frozen guidance files, `hmz` starts `pi`, `pi` writes the kernel and the notes in `agent_work/`, and `taic` puts only the candidate and the bookkeeping metadata into `runs/`.

```mermaid
sequenceDiagram
  participant Taic as taic
  participant Guide as agent_guidance
  participant Hmz as hmz
  participant Pi as pi
  participant Work as agent_work
  participant Runs as runs
  Taic->>Guide: Freeze device.md, experience.md, and msl_reference.md
  Taic->>Work: Write this session's TASK.md and seed kernel.metal
  Taic->>Hmz: hmz exec -f kernel_once --json
  Hmz->>Pi: Start the session under Seatbelt or Landlock
  Pi->>Work: Read TASK.md and the frozen guidance
  Pi->>Work: Use read, and run the task book's quick command with bash
  Pi->>Work: Write the submission, NOTES.md, and FEEDBACK.md
  Hmz-->>Taic: JSON receipt: spend, end reason, tool counts
  Taic->>Work: Read the submission
  Taic->>Runs: Write the candidate and bookkeeping events
  Note over Runs: The full conversation stays in the hmz epic, not runs
```

Reading down in time:

1. A new run copies `device.md`, `experience.md`, and `msl_reference.md` into `runs/<this run>/agent_guidance/`, and records the sha256 of those three files and of the skill `SKILL.md` in `run_config.json`. A resume reads that snapshot.
2. Each session writes a new `TASK.md` in `agent_work/<session>/`. The outer scorecard and the previous session's failure feedback are each capped at about 1000 bytes. The seed file name is `kernel.metal`. The outer layer does not treat it as the submission.
3. `taic` calls `hmz exec -f taic/flows/kernel_once --json`. `hmz` starts `pi --mode rpc` and puts the fence on.
4. `pi` reads the task book, uses `read` to look at files, and uses `bash` to run the `--quick` / `--timed` in the task book. The kernel is written to the submission file named by `TASK.md`. Notes are appended to `NOTES.md` and `FEEDBACK.md`. The task book requires: if the whole feedback has no content, do not create `FEEDBACK.md`.
5. `hmz` packs `spent`, session end, and tool counts into line-by-line JSON. `taic` books from that and collects the submission file as a candidate.
6. `pi`'s verbatim conversation stays in the session directory under `~/.hmz/epics/...`. The `transcript.jsonl` in `runs/` records bookkeeping events (spend, tokens, `runtime` diagnostics). It does not store the full chat. When a normal end has no submission, `agent_diagnostics/` keeps at most a 240-character redacted preview, and the transcript records only the path, the length, and the sha256. Earlier direct-call runs left chat bodies in `transcript.jsonl`. Those are old records of path B.

`taic` now calls the session above through `LocalHmzKernelSessionRunner` in `taic/session_runtime.py`. The current runner accepts only a local harness/workspace. When `split-control` is selected, `pi` still runs on the control_host. Only formal evaluation and self-check go to the trusted service on the device side through `EvaluationExecutor`. `hmz` itself is not moved into a container or a VM. See [执行运行时与设备扩展.md](执行运行时与设备扩展.md).

The source does not enter this repository. The release package installed on 2026-10-19 was PyPI `hmz` 0.2.0. On 2026-10-24 it was upgraded to 0.2.2 (the latest PyPI release of 2026-10-24). The local source has been fast-forwarded to `19b3dc59` (2026-10-24). The release tag of PyPI 0.2.2 is `c2946aa`. They are different branches. Of those, `flame_chase` is the same as `e2013a4` and is still 48 lines. Search still calls only `kernel_once`. `loop_protocol: flame_chase_1` in `run_config.json` is only a resume-protocol label. The search loop, context, and grading are still in [搜索.md](搜索.md).

## What it is

`hmz` is a Python program. It does not write kernels, and it does not grade. It starts a programming agent already installed on this machine, and it puts a session, a permission fence, and a run record around that session. The programming agent then calls the model. The agent this project chose is `pi`. `pi` is a Node program, and it was not written by this repository either.

One kernel-writing call is:

```text
hmz exec -f taic/flows/kernel_once
    -a assistant=pi/<provider>/<model>[:effort]
    -p turn_output_tokens=<output tokens for this session>
    -p turn_minutes=<minutes for the main turn>
    -p wrap_output_tokens=<output tokens for wrap-up>
    -p wrap_minutes=<minutes for wrap-up>
    -p submit_name=<submission filename>
    -p seed_name=kernel.metal
    -p budget.duration=<whole-session minutes>m
    --json
    -- "Read TASK.md in this directory and do it. Write the finished kernel to <submission filename>. The search does not read kernel.metal."
```

Parameter points:

- `submit_name` is `{task}-{dtype}-{size}-{session}.metal`. Without it, `kernel_once` falls back to `submit.metal`, while search reads only the submission file written in `TASK.md`.
- `seed_name` also defaults to `kernel.metal`. It is used only to name the seed file in the wrap-up prompt. The seed file that is actually written is placed by search according to this session's contract. The submission file is still decided by `submit_name`.
- `--json` makes `hmz` write records such as `spent` as line-by-line JSON. Search books from that.

The single-session output-token budget is converted into `turn_output_tokens` from the smaller of the remaining budget and `relay_budget_usd` (default 2 dollars). `relay_budget_usd` is only guidance. If the actual spend of one session exceeds it, only a log line is recorded. The next session is still blocked by the run budget. The remaining dollars are not handed to `budget.cost` as they are.

`kernel_once` is this repository's flow: one role, `assistant`, which stops after writing one kernel. Rotation of the two committees is inside the search process. Whoever's turn it is, that committee's model is written into the `pi/...` above.

## Its four internal layers

| Layer | Where the code lands | What happens in one session |
| --- | --- | --- |
| Flow | `flame_chase`, or this repository's `kernel_once` | Decides how many roles there are, whether each session opens a new conversation, and what the task sentence is. `flame_chase` has only one loop: two roles take turns, and each session `spawn`s and then `run`s the same task sentence |
| Agent session | `pi --mode rpc` | The model is here. `pi` uses its own `read`, `write`, and `bash` to change files and run commands |
| Permission fence | `hmz internal fence` | Limits which paths this session can read, which paths it can write, and which hosts it can connect to. `/tmp` is writable. `TMPDIR` points at this session's own temporary directory. Registered cache variables such as `XDG_CACHE_HOME` are redirected to this session's scratch when the original location is not writable, rather than writing `~/.cache` or the Clang module cache as uniformly unwritable |
| epic | `~/.hmz/epics/<workspace>/<time>-<id>/epic.jsonl` | One line, one event: start, which session was opened, spend, end. It does not copy what `pi` said. Those words are in `<epic>/sessions/<cli>/sessions/<workspace>/<started>_<id>.jsonl`. The current `cli=pi`. There is no extra nesting by session (since 0.2.2; earlier hmz put them in `~/.pi/agent/sessions`) |

`hmz`'s web page shows one session by epic: who was on, when it started and ended, how it ended, and how much it cost. The search board reads the same four lines, and also reads the end of the `pi` session. Neither side treats the epic as the scorecard.

## How a skill is handed to pi

`skills/<name>/SKILL.md` under the flow directory has to be named by the role with `_skills`. Only then does `hmz` put it into this session process's virtual home directory. It is not put into the workspace. `pi --mode rpc` does not trust `.pi/skills` in the workspace, and it does not load `.pi/mcp.json` in the workspace.

This repository's skill is `taic/flows/kernel_once/skills/taic-tools/SKILL.md`. It makes the agent read `msl_reference.md` and run `--quick` and `--timed` by the commands in `TASK.md`. Timing uses the GPU lock on the machine. The main turn has an output-token cap and a duration cap. When the cap is reached, the same session writes NOTES once more and writes the kernel into the submission file in `TASK.md`. `kernel.metal` is the seed. The outer layer does not read it.

“KDA teaching Nsight” only illustrates the same skill-delivery path: KDA here is the upstream Kernel Design Agents example, not `tasks/kda`. Nsight/`ncu` are NVIDIA profiling tools and commands, not timing or grading steps in the current Apple Metal search. `skills/ncu-report-skill/SKILL.md` says measure first, then match the symptom, then write a plan, and it gives `ncu` commands that can be copied. `flame_chase` itself does not run a profile. The agent executes the commands in the skill from the terminal.

## What this project uses, and what it does not

| Used | Not used |
| --- | --- |
| `hmz exec`, `kernel_once`, local `pi`, the permission fence, the agent session, the epic's four-line summary, the skill directory | Scheduling a whole search with `flame_chase`; using `hmz web` as the main search board; using Claude, Codex, or Kimi Code as an agent CLI replacing `pi`, or litellm as the search transport; moving Humanize source into this repository |

**“No Kimi Code CLI” does not mean the second committee has no Kimi model.** The current `taic.toml` sets `first` to `deepseek` / `deepseek-flash` and `second` to `kimi-code` / `k3.1-pro`. Both become `pi/<provider>/<model>` and are still launched by `hmz` through `pi`; no separate Kimi Code CLI is started. An explicit `--model` override follows that run's configuration instead.

`taic/` does not import or call `flame_chase`. The `flame_chase_1` string above is not a call to it. Search is not scheduled with `flame_chase` because the two committees already rotate inside search. What the next session reads is a newly written `TASK.md`: the current kernel, the scorecard, and the previous session's failure feedback. If it scheduled the whole search, timing and seed changes would be handed back to the agent. The session that writes the kernel is not weaker: what takes the field is still `pi`. Grading is more than `flame_chase` does. It does not grade.

Search no longer plans separately. Model calls happen only inside the `pi` that `hmz` starts. `lookup_msl` and `quick_check` are not registered into the current search.

The observability layer starts an `hmz web --no-open --port 0 --attached` sidecar on demand, as an auxiliary window for looking at epic/session. It uses Humanize's epic/session only as an auxiliary data source. It does not read search candidates, the confirmation gate, or trust, and it is not publication evidence. The service itself is not read-only. It contains start, stop, steer, and settings-write interfaces. A page action that would start a real run still needs human authorization. The main board is still `python -m observe`. See the "hmz web auxiliary window" in [可观测.md](可观测.md).
