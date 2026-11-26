[English](直调与hmz取舍.en.md) | [简体中文](直调与hmz取舍.md)

# Kernel writing goes only through hmz

This page is for people who want to look at the code. The conclusion first: search no longer calls a model itself to write a kernel. Each round is a new `hmz` session, `pi` writes the kernel into this session's submission file, and uses `tcenv eval-v2 --timed` from the task sheet to look at time (`tcenv.cli` has no `eval` subcommand). `kernel.metal` is the seed. How search stops, whom it keeps, and which multiple it reports externally still live in `taic`. A paper preset now means only budget, rounds, and patience; it no longer means a direct call.

## What this page covers

- Do not mix the two paths: **search** goes only through `hmz` → `pi`; **direct call** (`chat`/`chat_with_tools` in `taic/llm.py`) serves only experiment scripts. The side-by-side figure and comparison table are in [两条路径并排](#两条路径并排).
- What the direct call kept: the exam room, the prompt, the budget, and the stop conditions are all in repository code; the model cannot see GPU timing and cannot decide whether to keep the seed.
- What handing it to `hmz` bought: a ready-made coding agent that can browse the repository, edit files, and run commands; the cost is that the inner loop is not in this repository.
- Finally, the answer to "does this count as loop engineering."

First, the words that keep appearing in this document:

| Word | What it is |
| --- | --- |
| `hmz` | A launcher written by someone else, used to drive an already logged-in coding agent; it puts a session, a permission fence, and a run record around one session |
| `pi` | The coding agent (a Node program) that `hmz` starts, with its own read, write, and run-terminal loop |
| Direct call | The calling process itself sends one HTTP request and gets the body back; this is `taic/llm.py`. Search does not write kernels through here |
| `kernel_once` | The flow this repository hands to `hmz`: one role, exit after one kernel is written. The next kernel opens another session |
| `agent_work/` | This session's isolated directory. `pi` edits files here. The repository is read-only for this session |
| Fence | The operating-system limit `hmz` puts on. Linux is Landlock, macOS is Seatbelt. If the fence cannot be raised, start is refused |
| Receipt | The line-by-line JSON printed by `hmz exec --json`: how much was spent, how the session ended, how many times tools were called. Search uses it for the ledger. It is not the model's verbatim chat |

Loop engineering here means: a person first specifies when to start, what counts as success, who accepts, and when to stop. The outer ring is written by this repository. If the inner ring is handed to `pi`, it uses `pi`'s own read, edit, and watch-the-terminal.

Search has only one path for writing a kernel. The two committees, the budget, reading Metal out of files, `tcenv` grading, changing the seed, and confirmation all live in `taic`. `taic/llm.py` is still left to experiment scripts.

## The two paths side by side

Path A is production search: `taic` prepares an isolated directory and calls `hmz exec -f kernel_once`, and `hmz` starts `pi`. Path B is an experiment script: the process itself calls `taic/llm.py`, and when one HTTP stream ends it returns to the script. Search does not write kernels through path B.

```mermaid
flowchart LR
  subgraph A["路径 A · 生产搜索"]
    T["taic<br/>轮次、预算、换种子"] --> H["hmz exec -f kernel_once"]
    H --> P["pi"]
    P --> W["agent_work<br/>read 与 bash quick"]
    H --> F["Seatbelt 或 Landlock"]
    H --> R["JSON 回执"]
    W --> E["taic 读交卷文件<br/>tcenv 判卷"]
    R --> E
    E --> T
  end
  subgraph B["路径 B · 实验脚本"]
    S["实验脚本"] --> L["taic/llm.py"]
    L --> HTTP["一次 HTTP 流<br/>没有工作区循环"]
    HTTP --> N["工具最多 6 轮"]
    HTTP --> Retry["断流则重发同一份消息"]
  end
```

| | Path A: production search | Path B: experiment-script direct call |
| --- | --- | --- |
| Call chain | `taic` → `hmz exec -f kernel_once` → `pi` | script → `chat` / `chat_with_tools` in `taic/llm.py` → one HTTP |
| Who writes the kernel | Local `hmz` starts `pi`, and the model is inside `pi` | The script that calls `taic/llm.py` |
| Workspace | One `agent_work/` per session. `pi` edits files only here, and the repository is read-only for this session. At start, `device.md`, `experience.md`, and `msl_reference.md` are also frozen into `agent_guidance/` | There is no session directory, and no "edit a version, run again, edit again" loop |
| Tools the model can use | `pi` brings its own `read`, `write`, and `bash`. The quick self-check is `--quick` in `TASK.md`, executed through `bash`. Search does not register `quick_check`, and `max_quick_checks` defaults to 0 | If the script registers `lookup_msl` and `quick_check`, the tool-turn cap is `MAX_TOOL_TURNS = 6`. When they are used up, the body must be submitted |
| Fence | Provided by `hmz`. Linux is Landlock, macOS is Seatbelt. If the fence cannot be raised, start is refused. The declaration of a new kernel-writing session is `online=NONE` | Tools execute in the calling process. There is no operating-system fence, and no `hmz` epic |
| What search gets back | The submission file, plus spend, end reason, and tool counts in the `--json` receipt. `pi`'s full conversation stays in the `hmz` epic and is not copied into `runs/`. `transcript.jsonl` records ledger events. When nothing is submitted, at most another 240-character redacted preview is kept | The body returns to the script. Earlier direct-call runs wrote the chat into `transcript.jsonl`; that is the old path |
| Inner loop | `pi`'s own read, edit, and watch-the-terminal; it decides when to stop | At most 6 turns in the same conversation. Tool results return to this conversation |
| Boundary of one task | `kernel_once`: open a new session, run one task sentence, exit. The next kernel opens another session | One chat round |
| Who catches exceptions | `hmz` and `pi`. Search looks only at the submission file after exit, not at the seed `kernel.metal` | That one HTTP. If the idle gap between two chunks on the stream exceeds 900 seconds, the connection drops, 5xx, rate limit, or an empty reply: resend the same message, at most 6 times by default. Over-window is trimmed only once |
| Dependencies | The machine also needs `hmz` and `pi` | An OpenAI-compatible interface |
| Acceptance | `tcenv` outside the loop. An agent self-check is not a score | The script decides for itself |

The fence row is `hmz`'s contract: if it cannot be raised, the session does not start. [security.md](security.md) states that this repository asserts this declaration. On 2026-11-25 this repository already ran Seatbelt 18/18 and Landlock 16/16 probes on a real macOS and an Ubuntu VM (`docs/可信harness/hmz-fence-2026-11-25/`), but the production `online=NONE` full chain, a real provider, and reaping of subprocesses that leave the session are still unproved and remain on the unproved list. The table therefore writes it only as a path difference, not as a production-sandbox score that has already been checked.

`kernel_agent` is fixed as `pi`. `--kernel-agent off` is refused at start. `branches` not equal to 1, and `init_samples` outside 1 to 3, are also refused (default 1).

Every attempt calls `hmz exec` again. The previous round's failure feedback is pasted into the next session's `TASK.md`. Search no longer patches inside the same conversation, and no longer sends a planning request.

## What the direct call held onto

The exam room stays in our hands. The prompt, the definitions of the two tools (`lookup_msl`, `quick_check`), kernel extraction, the repair conversation, the budget, and the stop conditions are all code in the repository. The model cannot see GPU timing and cannot decide whether to keep the seed.

Exception handling was changed to match how this search actually behaves. kimi-k3 can think for a long time before the first chunk appears, so 900 seconds no longer covers the whole reply; it only counts idle time between two chunks on the stream. A dropped stream, 5xx, rate limit, or an empty reply resends the same message, and a partial is not written into the next one. Insufficient balance and authentication failure are not retried. Over-window context is trimmed only once. When the output hits the cap and still carries tool calls, those calls are not executed. These rules are written below in "Experiment-script direct call (not search)."

One fewer runtime. There is no `pi` on Node, and no `hmz` fence or epic; the board reads the end of `transcript.jsonl` directly.

## Experiment-script direct call (not search)

Search does not write kernels through this section. `search.kernel_agent` is `pi`; `--kernel-agent off` refuses to start; a paper preset changes only budget, rounds, and patience. The rules below wrap only `llm.chat` inside experiment scripts.

Before 2026-10-20, the same completion waited for the whole body to come back, and `request_timeout_s` (900 seconds) covered the whole wait. kimi-k3's thinking often exceeded those 900 seconds before the first chunk, and the request was treated as a timeout. From that day, the direct call receives by stream. 900 seconds became the idle time allowed between two chunks: while thinking is still flowing, the whole reply can be longer than 900 seconds; only when the stream is silent for more than 900 seconds is it retried as a timeout. Connection failure, server 5xx, and rate limit are retried the same way; the count is `max_retries` (default 6), and `Retry-After` is the lower bound of that wait.

| What happened | What happens next |
| --- | --- |
| Stream silent for more than 900 seconds, connection dropped, 5xx, rate limit | Send the same message again, at most 6 times. A partial is not written into the next request |
| Ended normally, and both the body and the tool calls are empty | Send the same message again. When the count is used up, if the thinking already contains `kernel void`, hand the thinking to the caller; otherwise hand out the empty body |
| The stream ended cleanly but there is no end reason | Drop the partial and send the same message again. After the count is used up this request fails, and the partial is not returned |
| The 429 body is insufficient balance, or another 4xx that cannot be fixed by resending | Stop this request and do not retry. A 400 that rejects `stream_options` drops that field and sends again, and is not counted in `max_retries`. A 400 that refuses to return thinking is trimmed only once, the same as over-window |
| Context over window | Drop the returned thinking, shorten an over-long tool result, and send once more. If it is still over window, stop |
| Output hits the length cap and carries tool calls | Do not execute those calls. This row is in `chat_with_tools`. `llm.chat` only keeps the body when the length is full and records a warning |
| Output hits the length cap and the body has no kernel | `truncation_retry` is only a record field; the repository has no code that asks again; current search goes through `hmz` and does not pass through here either. `truncation_retry_effort` still defaults to `low` |

These rules wrap only this one HTTP direct call inside an experiment script. Search writes kernels through `hmz` and `pi`, and search does not change that path. What was not moved into the direct call is automatic model switching, turning the whole history into a summary, and the coding agent's permissions and sub-agents.

## Extra capability when it is handed to hmz

`pi` is a ready-made coding agent. It can browse the repository, edit `kernel.metal`, run commands itself, and keep editing from the terminal output until it stops by itself. The direct call cannot: it has no working directory, it cannot open `opspec.json` or `reference.py` (the v1-era filename was the retired `task.py`), and it cannot edit a version on disk and then edit it again. When `MAX_TOOL_TURNS = 6` is used up, the body must be submitted.

`pi`'s session summarizes when the context is too long, and if the stream breaks halfway the model can continue writing. The direct call only resends the same request, or shortens a tool result when over window; it does not compress the whole history into a summary.

That session also has a permission fence and an epic. Direct-call tools execute inside the search process. The board can see the text sent and received, and cannot see which files an agent session edited by itself.

The cost of these capabilities is: the inner loop is not in this repository. `pi` can finish a plan and then write the old kernel back. Before evaluation, search compares the source; if it is character-for-character identical to the current seed it is recorded as `unchanged`, that branch is not qualified, the previous score is not reused, and it is not patched again. The direct call uses the same rule for this check. The prompt requires a failed kernel to stay in the file. The details are in [架构/搜索.md](架构/搜索.md).

## Why this tradeoff

What kernel writing needs is "submit one Metal kernel against the contract," and acceptance is local compile, ABI, numerics, and timing. That acceptance is already the verification step of the outer loop; the coding agent does not need to judge it again.

The kernel-writing path is `hmz`. `taic/llm.py` handles only the direct call inside experiment scripts, and does not handle this search. Trouble with models such as kimi on the direct call is concentrated in transport (thinking for a long time, empty replies, truncation), and those rules do not cover the `pi` that `hmz` starts.

Search depends on local `hmz` and `pi`. Without them it cannot start. The two committees still take turns, but the current `TASK.md` does not write a handoff sentence: `orchestrator._handoff` is still there and has no caller. The plan-ledger switch defaults on; the task sheet currently attaches only the latest 5 lines of ordinary history, and trims them again to 400 bytes before they enter `TASK.md`.

`hmz`'s `flame_chase` was not connected to schedule a whole search. That is two coding agents taking turns editing the same workspace, opening a new session each round, and stopping when the budget is spent; it has no kernel extraction and no grading. This repository's outer loop already does the rotation and the acceptance.

Reviewed against the latest source on 2026-10-24: `-f` in `taic/kernel_agent.py` still points at `taic/flows/kernel_once`, and `taic/` does not call `flame_chase`. `loop_protocol: flame_chase_1` in `run_config.json` is only this project's resume-protocol label, not an adoption of the other side's flow. The source check record is in [KDA框架与本工程对比.md](KDA框架与本工程对比.md).

## Does this count as loop engineering

What was called loop engineering in mid-2026 is a person designing a loop specification and handing it to a ready-made coding agent: trigger, goal, verification, stop, and memory; the agent does the work itself, and the person no longer writes a prompt at every step. Macedo's preprint [2607.00038](https://arxiv.org/html/2607.00038) separates this from two other things: an ordinary program loop, and the perceive–act–observe loop that a harness already has. The latter is a pipe; the former is the specification to be designed.

By that split, this repository has two layers:

| Layer | Direct call inside an experiment script | Search |
| --- | --- | --- |
| Outer: one search round | The script's own call; it is not this search | This is the loop specification we wrote. The trigger is a new session, the goal is a kernel that is both correct and faster, verification is `tcenv`, stop is budget, rounds, patience, an upper bound, the `max_hangs` fuse, and two `agent_failed` sessions in a row, and memory is the seed, the score, and the next session's task sheet |
| Inner: writing this one kernel | `chat_with_tools` is still there, at most 6 turns. Search does not use it | `pi`'s ready-made perceive–act loop. `kernel_once` only spawns once, runs one task sentence, and ends when a new session is opened. We did not write another inner specification of "if it is not green, keep urging `pi`" |

So: calling `hmz` uses the ready-made coding agent's inner loop, and the outer search is our loop engineering. It is not turning the whole search into one loop specification handed to `hmz`, and it is not `flame_chase`, where the harness schedules two roles until the budget is exhausted. If inner acceptance were handed to `pi` to watch the terminal itself, it would come loose from the exam room; leaving acceptance in `tcenv` is the step this outer specification deliberately does not hand over.
