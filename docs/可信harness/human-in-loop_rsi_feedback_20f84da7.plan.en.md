[English](human-in-loop_rsi_feedback_20f84da7.plan.en.md) | [简体中文](human-in-loop_rsi_feedback_20f84da7.plan.md)

---
name: Human-in-loop RSI feedback
overview: The main line is still a correct and fast operator. The feedback channel only serves that main line. Agent feedback is split into two kinds. One is "an improvement suggestion for the system" (prompt / skill / tool / rule). It only enters the dashboard, for a human to review item by item and then change the repository out of band. The other is "a short-lived pitfall tip for the next teammate on this task". It is computed on the spot from this run's feedback.jsonl at the start of each session. An unverified premise lives for 2 sessions counted from its first appearance, is passed to the next round with a warning header, and is strictly forbidden from crossing runs or tasks.
todos:
  - id: feedback-contract
    content: "1a: the contract adds a minimal system explanation (the kernel is the main product), the two-channel FEEDBACK convention, and the peer_tips injection point; wrap finishes in the order kernel → NOTES → FEEDBACK; the orchestrator clears old NOTES/FEEDBACK before dispatch; AgentResult reads FEEDBACK.md with a length limit; taic/agent_feedback.py parses and fingerprints"
    status: in_progress
  - id: feedback-capture
    content: "1a: parse once and share it after the session returns; _one_session has a single finally recording point (the exit field distinguishes five exit paths); feedback.jsonl is append-only with one writer (in-memory seq); peer_tips is computed on the spot by sequence distance (including the search.peer_tips switch and injection on the initial session); resume restores _notes_summary/_failure_feedback (an independent test, and it may be split out so it does not block)"
    status: pending
  - id: dashboard-show
    content: "1b (after the 1a offline tests and golden pass the gate): observe/index.py rises to v3 and creates feedback_items and feedback_claims (review state lives on the item; delete and reset clean them together), observe/feedback.py merges display and aggregation (pending count, unverified premises, newly raised after a fix), and every page renders through esc()"
    status: pending
  - id: dashboard-review
    content: "1b: the dashboard writes a per-item review interface (protected by _lock_for(run_id), status-combination checks, done requires change_ref, review keeps history), then refreshes that run's index and replaces in place"
    status: pending
  - id: docs-tests
    content: "docs fill in the feedback channel; unit tests cover the two channels, fingerprints and restatement expiry, the five exit-path fields, stale files, long text not cutting the teammate channel, bad rows and seq, item-level review and count cleanup, deletion cleanup, HTML escaping, and resume consistency; re-record golden and run the full offline suite green"
    status: pending
  - id: batch2-tutorial-charter
    content: "Second batch (after real items have accumulated): write docs/给写核代理的教程.md from the actual sticking points (including the system_tutorial.md snapshot mechanism) and docs/代理反馈.md (charter and reading guide in one volume), and register them in AGENTS.md Where to look and docs/agent-skills.md. Do not create docs/README.md"
    status: pending
isProject: false
---

# Human in the loop RSI: two channels for agent feedback and same-task teammate handoff

> Implementation status (checked 2026-11-26): `taic/agent_feedback.py`, `observe/feedback.py`, `run_dir/feedback.jsonl`, `SessionBrief.peer_tips`, the two feedback tables in `observe/index.py`, and the route `POST /api/runs/<run>/feedback/<seq>/claims/<digest>/review` all exist. `INDEX_SCHEMA_VERSION` is now **13** (the v3 written in this page was the planned value at the time). The `pending` / `in_progress` values in the frontmatter above are the status when the plan was written. `docs/给写核代理的教程.md` still has not been created, so the tutorial part of the second batch is still unfinished.

## What this page is

This is an implementation plan (Human in the loop RSI: put a person's review into the self-improvement loop). The core is one sentence: **the main line is to produce a correct and fast kernel (operator). The feedback channel only serves that main line.**

The plan splits the `FEEDBACK.md` written by the agent into two channels whose audiences and lifetimes both differ:

| Channel | Who reads it | How long it lives | Where it lives | Who can change it |
| --- | --- | --- | --- | --- |
| System level | A person (reviews it, then changes the repository out of band) | Long term | `run_dir/feedback.jsonl` plus the dashboard pending list | Only a person. The next-round LLM does not read it, and has no right to change the system |
| Teammate level | The next agent on this task | Short term, only inside the current `run_dir` | Computed on the spot at the start of each session, written into `TASK.md` | Computed on the spot by the orchestrator. Crossing runs and crossing tasks are strictly forbidden |

## Background and goal

The last stretch left two lessons:

1. **Search getting stuck is not the model being unable to write a kernel.** An unmeasured premise lived in the notes for four rounds, and the data that could overturn it never appeared in front of the agent.
2. **A real engineering pitfall gets overwritten.** A pitfall found in one round (for example `float8` is a reserved word, or `simd_any` deadlocks inside a branch) was overwritten by a new `NOTES.md` two rounds later.

This plan therefore splits `FEEDBACK.md` explicitly into **two channels with different audiences and lifetimes**:

1. **System-level channel (long term, for a human to review, never passed to the next-round LLM)**: requests for help and change suggestions aimed at the prompt, `SKILL.md`, a tool, or an evaluation/process rule. The next-round LLM has no permission to change the system. If it reads the suggestion it may wrongly believe the rule has already changed, so the suggestion only enters `feedback.jsonl` and the dashboard pending-review list. A person rechecks it with tools and then changes the repository out of band.
2. **Teammate-level channel (short term, limited to the current `run_dir`, strictly no cross-run and no cross-task)**: the concrete pitfalls hit on this task this round, and the premises this round relied on when it gave up a direction. At the start of each session the orchestrator **computes them on the spot** from this run's `feedback.jsonl` and writes them into `TASK.md` with a hard warning header.

So that an unverified premise is not frozen for longer than before, the teammate channel has three hard rules:

- an unverified premise lives for only 2 sessions from its **first appearance** (the next teammate restating the same sentence does not renew it; only an upgrade to measured starts the clock again);
- a claim that calls itself "measured" while the probe file does not exist is automatically downgraded to unverified;
- an empty string is not a fingerprint (a session with no non-empty item produces no fingerprint), so that pure pitfall items do not knock each other out because of an empty fingerprint.

```mermaid
flowchart LR
    subgraph agent [kernel-writing agent hmz/pi]
        TASK["TASK.md system explanation<br/>+ this run's teammate pitfalls"]
        FB["FEEDBACK.md<br/>system suggestions + teammate pitfalls"]
    end
    subgraph search [search process orchestrator]
        PARSE["taic/agent_feedback.py<br/>parse once, fingerprint per item, probe check"]
        JSONL["run_dir/feedback.jsonl<br/>one writer appends, a single finally records"]
        PEER["peer_tips computed on the spot<br/>age by sequence distance, unverified lives 2 sessions from first appearance"]
    end
    subgraph board [dashboard observe]
        IDX["SQLite feedback_items + feedback_claims<br/>review state lives on the item"]
        REVIEW["a human reviews item by item + history<br/>feedback_review.json"]
    end
    HUMAN["person: change prompt / skill / code / config out of band"]
    TASK --> agent
    agent --> FB --> PARSE --> JSONL
    JSONL -->|"same run_dir, switch search.peer_tips"| PEER --> TASK
    JSONL --> IDX --> REVIEW --> HUMAN
    HUMAN -->|"repository after the change (takes effect on a new run)"| TASK
```

## Primary and secondary

- **Primary and secondary do not change**: the system's main line is to produce a correct and fast operator. The feedback channel only clears obstacles for that main line.
- **A self-report is not evidence**: what the agent writes in `FEEDBACK.md` is at the same level as the numbers it self-tests. Both are self-reports. They do not change seed replacement, the `agent_failed` count, the budget, or the stop rules.
- **Review before setting a direction**: before a direction is set, each system suggestion is rechecked by a person with a probe, an evaluation, or the code, and the evidence is left behind.
- **Do not swap the system in the middle**: a search that is already running does not swap its system prompt in the middle. A system-level change takes effect only for a newly started search.

## Landing in batches

Landing is in batches. The first batch has one more gate inside it:

| Batch | Content | Gate |
| --- | --- | --- |
| **1a (goes first)** | The contract and `peer_tips` injection, `taic/agent_feedback.py`, collection onto disk | The dashboard is touched only after the offline unit tests and golden pass the gate |
| **1b** | The SQLite thin tables, dashboard display, and the per-item review interface | 1a has passed the gate |
| **Second batch** | Write `docs/给写核代理的教程.md` (and the `system_tutorial.md` snapshot) and `docs/代理反馈.md` (the management charter and the reading guide in one volume) | After real items have accumulated |

## Step 1: tell the agent how the system works, and inject same-task teammate pitfall tips (contract and skill)

### Contract: add a section "how this system works"

In `render_contract` of [taic/kernel_agent.py](../../taic/kernel_agent.py), after "# 晋升标准" and before "# 当前现场", add a section "# 这个系统怎么工作" (a minimal invariant explanation):

- You are in a relay: two committees take turns, one new session per round, and the conversation does not carry the past. What is passed down is `kernel.metal`, `NOTES.md`, the outer scorecard, and the "teammate pitfall tips" inside this run.
- Outer grading is mechanical: a full evaluation, a three-level paste-kernel check, and confirmation timing bound to the source fingerprint. The numbers you report yourself do not enter the seed and do not enter the published speedup.
- What is fixed is the contract signature, the tolerances, the fence, and the budget. What may be questioned is the notes, the documents, the prompt, and the premises left by a teammate (this echoes the existing section "premises must be measured by yourself").
- You may read the whole repository (`docs/`, the evaluation source). You may write only this directory.
- The wording must hold the main line (it must not encourage giving up early): **the main product of this session is always `kernel.metal`**. Write `FEEDBACK.md` short, and write it last. A suggestion for the system is only for a person to read. Someone reviews it on the dashboard and then changes the repository. A pitfall tip for the next teammate is passed down only inside this run, and it does not cross tasks. An assertion that a direction was given up on must be written in the "rejected premises" section. Do not tuck it into the pitfalls.

### Injection point: `SessionBrief.peer_tips`

Add `peer_tips: str = ""` to `SessionBrief`. Inside "# 当前现场" (after `上一轮 NOTES`), when `brief.peer_tips` is non-empty, render:

- a fixed warning header: `本任务前序避坑提示（队友交接，仅限本运行参考；凡未附探针文件名与实测数字的硬件/算法上限断言，一律按未验证处理，鼓励你写探针翻案）：`
- then the items computed on the spot (each item carries the source session, the committee/model, and the outcome at the time, for example `[r5 first/deepseek-flash, evaluated 0.818x]`).
- the previous session is not excluded: when the previous session's NOTES is passed down it is truncated at 4000 characters (`_notes_for_next` in [taic/orchestrator.py](../../taic/orchestrator.py), lines 292–297). Excluding it would drop the over-long part at both ends. Each item is only 250 characters, so the cost of a repeat is far smaller than the cost of losing it.

The fixed warning header, read in English, is: "Prior pitfall tips for this task (teammate handoff, for reference inside this run only; any hardware or algorithm upper-bound assertion that does not attach a probe filename and a measured number is treated as unverified, and you are encouraged to write a probe and overturn it):"

### Reading `FEEDBACK.md` back

Change `run_kernel_agent` in the same file:

- add `feedback: str = ""` to `AgentResult`. At the same place `NOTES.md` is read (around line 409; the timeout branch also goes through here), read `FEEDBACK.md` with a length limit: `open().read(16385)` takes only the first 16384 characters (one extra character is read to decide over-length). When the file does not exist the result is an empty string, and that is not a failure.
- **clearing old files is not done here**: when hmz is not on PATH this function throws before it deletes files (lines 359–362), and a script-injected runner does not go through this function either. Clearing is placed uniformly in the orchestrator (step 3).

### The wrap hint states the wrap-up order

In the `_WRAP` hint of [taic/flows/kernel_once/__init__.py](../../taic/flows/kernel_once/__init__.py), state the wrap-up order: first save the best `kernel.metal`, then write `NOTES.md`, and last write `FEEDBACK.md` in a few lines.

## Step 2: the two-channel format convention for FEEDBACK, and the parser

One `FEEDBACK.md` at the root of the working directory (recorded as `format: "agent_feedback"`, `v: 1`). The first line is a triage label, followed by five fixed sections (the headings are written into the contract verbatim. Parsing splits on the heading lines. A missing section or free writing keeps the original text):

| Section heading | Audience | What to write | Length cap |
| --- | --- | --- | ---: |
| `# 需要帮助` | `system` | The missing tool, permission, or information, or a decision that needs a person to call. State what the next step is once it is available | 1200 characters |
| `# 对系统的建议` | `system` | Which prompt, `SKILL.md` entry, evaluation feedback, or process rule sent you the long way around. Give a change if you can | 1200 characters |
| `# 卡住的原因` | `diagnostic` | Required when no better kernel was left: whether the stick was numerical, speed, a tool, or time | 800 characters |
| `# 给下一棒的避坑提示` | `peer` | Write only concrete pitfalls already nailed on this task (an MSL compile trap, a threadgroup stride/alignment overrun, a local cost a probe has already measured) | 500 characters (500 per write) |
| `# 被否决的前提` | `peer` and a person | The assertions this round relied on when it gave up a direction. Each item must be marked `[已实测: ...]` or `[未验证]` | 1000 characters |

`# 卡住的原因` is only for diagnostic display. It does not by itself trigger pending review (otherwise every rough session would enter the badge, and people would soon stop looking).

**First-line label:** `kind: prompt|skill|tool|rule|decision|none`, and **it may have several values** (for example `kind: tool, prompt`).

- `tool` covers a missing tool and a missing permission. `decision` is something a person has to call. When only pitfalls are left and there is no system suggestion, write `none`.
- An illegal value is dropped. When every value is illegal, the label becomes `none`. When the record is written it is normalized to a comma string with no spaces (for example `tool,prompt`), for the dashboard to filter by token.

**The two marks of `# 被否决的前提`:**

- `[已实测: 探针文件 | 测的命题 | 数字]`, for example `[已实测: probe_fmma.py | fp32 操作数 simdgroup 8x8 乘加速率 | 15.09 TFLOP/s]`. The "proposition that was measured" must be written, because what the probe measured may not be the same thing as the assertion (r1's `wino_precision_sim.py` measured fp16-path error, and it did not measure "the matrix unit only accepts fp16").
- `[未验证]`.

Read in English, the measured mark is `[measured: probe file | proposition measured | number]`.

**The parser lives in `taic/agent_feedback.py` (a new file)**, not in `observe/`:

- today `taic` does not import `observe`, while `observe` imports `taic` in many places (already checked). Parsing, fingerprints, the probe check, and on-the-spot computation all belong on the search side;
- `observe/feedback.py` only merges display and aggregation, and it imports pure functions from `taic.agent_feedback`;
- avoid the existing name `taic/feedback_extra.py`.

### Parse rules (parse first, then cap; the order is fixed)

- First split sections and items inside the 16384-character cap, then store them in the record capped per section: 1200 characters for each of the two system sections, 800 for the stuck reason, 500 for pitfalls, 1000 for premises. `raw` separately stores a 4096-character truncated copy, for display only.
- If any place is cut (the file exceeds 16384, a section exceeds its cap, or `raw` is truncated), set `truncated: True`. A long system section therefore cannot cut off the two teammate sections at the end.
- Item splitting: each section splits items on lines that start with `- `. A section with no list item counts as one item as a whole.
- Audience mark: each item carries `audience`: `system` (need help / suggestion to the system), `diagnostic` (stuck reason), `peer` (pitfall / premise). Only `system` items and premise items enter the review stream. A `diagnostic` item's status is always `info`, and it does not occupy the pending-audit count.

### Fingerprint per item (`digest`)

- The hash input is the section name plus the item body (first strip a leading `[已实测: ...]` / `[未验证]` mark, then normalize). So when the same assertion is later upgraded by a measurement, the fingerprint does not change, and the upgrade of the same item can be recognized instead of a new item.
- Normalization: lowercase; remove numeric literals with `(?<![A-Za-z])\d+(?:\.\d+)?`, so identifiers such as `fp16` / `fp32` are kept, and a number after Chinese characters (such as "约790µs") is also removed; then remove punctuation and extra whitespace, and take the first 16 digits of sha1.
- When a whole session has no non-empty item, no fingerprint is produced. **An empty string is not a fingerprint**, so that pure pitfall items do not knock each other out because of an empty fingerprint.
- A fingerprint can only recognize a repeat that is almost the same text. Synonymous wording from different models is merged by the reviewer with a `topic` label (see step 5).

## Step 3: the orchestrator collects, writes to disk, and computes `peer_tips` on the spot

In [taic/orchestrator.py](../../taic/orchestrator.py):

### 1. Clear stale files before dispatch

Where `work` is known (line 1264), delete leftover `NOTES.md` and `FEEDBACK.md` before calling the runner. Both the real hmz path and the script-runner path are covered. Also record this session's start time. If a startup-failure path still has to read a file, it only accepts a file whose modification time is not earlier than this session's start (clearing has already deleted the old files; this is only a backstop).

### 2. Parse once, and share it for the whole session

As soon as the session returns (or the hmz exception branch reads the file), call `taic.agent_feedback.parse_feedback` once. The result is kept in a local variable of this session. The transcript's thin fields and the disk write share this one parse. It is not parsed again:

- the parse point is before the accounting and `StopRun("cost_incomplete")` (lines 1288–1290), so the transcript event on that path (line 1289) also carries the fields.
- `self._agent_event` adds thin fields: `feedback_kinds`, `feedback_sections` (the list of non-empty section names), `feedback_chars`. The transcript event hand-built by the hmz exception branch (line 1282) carries them too (empty when the file cannot be read). The transcript does not copy the full text.

### 3. A single recording point, so no exit path is missed

- The session part of `_one_session` is wrapped in `try/finally`. `finally` calls `self._record_feedback(...)` once. The arguments include the already-parsed result, `outcome_or_none`, `cand_or_none`, and `exit`.
- The values of `exit` are fixed:

| `exit` | Meaning | Code location |
| --- | --- | --- |
| `normal` | Ended normally | — |
| `cost_incomplete` | The spend ledger is incomplete | lines 1288–1290 |
| `hang_circuit_breaker` | The hang circuit breaker fired | lines 1304–1306 |
| `eval_error` | `_eval` itself threw | — |
| `agent_exception` | hmz failed to start, and similar | lines 1278–1287 |

- On an interrupt-like path, if `outcome` has not been decided yet it is left empty, and the candidate fields are left empty. `exit` states the reason separately. A session that was not evaluated must not be written as `evaluated`.
- Any OSError inside `finally` is swallowed. It does not interrupt the search, and it must not cover an exception that is already propagating.
- At the same place as `_file_session_notes` (line 1339), if there is feedback, write a copy of `FEEDBACK.md` into the candidate directory (an interrupt path with no candidate directory writes only `feedback.jsonl`).

### 4. `run_dir/feedback.jsonl`: one writer, append directly

- The writer is only the one orchestrator process. Follow `Transcript.log` (lines 443–447 of [taic/llm.py](../../taic/llm.py)): open and append one line. No lock, and no rewrite of the whole file.
- `seq` (1-based; together with `run_id` it forms the trace key `run_id#seq`) is kept in memory by the orchestrator: on start or resume, scan the existing file once and take the maximum `seq`, then increment for each record. Every piece of code that reads this file (on-the-spot computation, index sync) **skips any line that fails to parse**. It does not only tolerate a half line at the end. A half line left when the process was killed mid-way becomes a bad line in the middle after resume appends.
- Append only when the feedback text is non-empty. Fields: `format: "agent_feedback"`, `v: 1`, `seq`, `t`, `task`, `dtype`, `size`, `label`, `round` (parsed from the label; an `init`-class label records `null`), `committee`, `provider`, `model`, `effort`, `outcome`, `exit`, `candidate_status`, `candidate_us`, `seed_label`, `best_speedup`, `kinds`, `truncated`, `work_dir`, `sections`, `items`, `unverified_premises`, `raw`.
  - `work_dir`: the relative path `agent_work/<tag>`, which contains the original `TASK.md` the agent saw at the time.
  - `items`: `[{section, audience, text, digest, premise}]`. `premise` is one of `verified`, `unverified`, `downgraded`. An item that is not a premise is empty.
- **Probe-file existence check**: the path in `[已实测: 文件 | ...]` is resolved first against that session's `work_dir`, then against the repository root. After resolution it must land inside the working directory or the repository (an absolute path is checked the same way). Otherwise, or when the file does not exist, `premise = "downgraded"`, the handoff text is rewritten as `[未验证: 探针文件不存在]` ("unverified: the probe file does not exist"), and `raw` keeps the original text.
- The system version is not recorded again: `run_config.json` already has `git_commit`, `git_dirty`, and `system_prompt_sha1` (lines 517–524), joined by `run_id`.

### 5. `peer_tips` is computed on the spot from the file. No in-memory state is stored

**Crossing runs is strictly forbidden. Crossing tasks is strictly forbidden.**

- The pure function `peer_tips_for(run_dir)` reads only this `run_dir/feedback.jsonl`. It never scans another run directory. The signature does not take a round (the initial-session labels are `init` / `init2`, lines 1384–1387, and there is no round to speak of).
- `_session_brief` (line 1357) calls it at the start: both an ordinary session and the initial session (`seedless`) are injected. On the first initial attempt the file is empty, so there is naturally no content. Resume is consistent by nature. `resume.py` does not need to rebuild it separately.

**Aging and lifetime:**

- Aging uses sequence distance: the difference between the `seq` of the record that holds the item and the current maximum `seq` in the file.
- The same fingerprint keeps only the latest text, but it keeps the **seq of the first appearance**.
- Lifetime: if a premise item's latest state is still `unverified` / `downgraded`, it appears only inside the 2 sessions after its first appearance (sequence difference < 2). The next teammate restating it as-is does not renew it. Once some occurrence upgrades the same fingerprint to `verified`, it is treated as an ordinary item. Measured premises and pure pitfall items keep at most the most recent **8 items**.
- Length: 250 characters per item, 2000 characters in total. When they do not fit, drop from the oldest.

```mermaid
flowchart TD
    A["submit a premise<br/>[unverified], or downgraded because the probe is missing"] --> B["record the seq of the first appearance; aging starts from it"]
    B --> C{"still inside the 2 sessions after first appearance?"}
    C -->|"yes"| D["still in peer_tips<br/>the next teammate restating it does not renew it"]
    C -->|"no"| E["it disappears"]
    D --> F{"same fingerprint upgraded to [measured]?"}
    F -->|"yes"| G["treat it as an ordinary item<br/>together with pure pitfalls, keep at most the latest 8"]
    F -->|"no"| E
```

- Switch: add `peer_tips: bool = True` to `SearchConfig` in [taic/llm.py](../../taic/llm.py) (the same dataclass as `max_hangs` and `relay_budget_usd`, lines 152–173). It is written into `run_config.json` automatically with `asdict(self.search)` (line 516), and `search_ab` can compare on and off. When it is off, `SessionBrief.peer_tips` is always the empty string.

### 6. Also restore the handoff that resume was losing

`_notes_summary` and `_failure_feedback` (lines 436–437) are not restored on resume today, so the first session after resume cannot see the previous round's NOTES. On resume, rebuild those two items from the last session's `agent_work/<tag>/NOTES.md` of this run and from the last candidate's report, with the same rules as inside `_one_session`. If they are absent, keep the empty string. This item has its own test. If it conflicts with the feedback channel it may be split out on its own. It does not block 1a.

## Step 4: the index thin tables and the dashboard display (1b)

To keep the hot-path discipline of [docs/架构/可观测.md](../../docs/架构/可观测.md) (an idle frame looks only at the mtime of `runs/` itself, and never scans directories one by one), feedback metadata goes into the SQLite index.

### 1. Upgrade [observe/index.py](../../observe/index.py) (`INDEX_SCHEMA_VERSION = 3`, delete the database and rebuild automatically)

- Add `feedback.jsonl` and `feedback_review.json` to `extra` of `_fingerprints` (line 459). This also changes `detail_stamp` ([observe/query.py](../../observe/query.py) lines 79–87 include `fp_extra`, already checked), so a detail page that is already open also refreshes after a review.
- New table `feedback_items` (one row per session): `run_id, seq, t, task, dtype, size, label, committee, provider, model, outcome, exit, kinds, has_system, pending_claims, unverified_premises, PRIMARY KEY (run_id, seq)`, plus indexes on `task` and `model`. `pending_claims` and `unverified_premises` are summarized from item-level state at sync time.
  - `has_system`: `kinds` contains a value other than `none`, or either "need help" or "suggestion to the system" is non-empty (the stuck reason does not count; see step 2).
- New table `feedback_claims` (one row per item; review state lives here): `run_id, seq, digest, section, audience, premise, status, verification, topic, change_ref, reviewed_at, PRIMARY KEY (run_id, seq, digest)`, plus indexes on `digest`, `topic`, and `status`. Default `status`: `pending` for `system` and premise items, `info` for a `diagnostic` item.
- When that run's fingerprint changes, `_ingest(directory)` calls `observe.feedback.sync_run_index(conn, run_id, directory)`: read that run's `feedback.jsonl` and `feedback_review.json`, **delete the old rows of both tables by `run_id` and then rewrite them**. Large text is not stored.
- Expose `get_index().refresh_feedback(run_id, directory)`: after the review write interface lands on disk, sync immediately and `_bump()` the revision, because a finished run will not be rescanned in an idle `tick()` frame.
- **Delete and reset clean them together**: `drop_archived` (lines 958–960; the only call path for deletion is [observe/deletions.py](../../observe/deletions.py)) and the reset when switching `runs_root` (line 368) must both clear the corresponding rows of the two new tables. Otherwise a deleted run would keep occupying the counts.

### 2. Add [observe/feedback.py](../../observe/feedback.py) (merge, aggregate, and display only; parsing is in `taic/agent_feedback.py`)

- `entries(run_dir)`: when a single-session detail is opened, merge `feedback.jsonl` and `feedback_review.json`. Each item attaches the numbers used to prefill evidence: the microseconds, cv, and roofline of that session's candidate directory (locate `candidates/*_<label>/report.json` by the item's `label`). When the candidate report cannot be found, fall back to the seed report, and carry a source-path field for the UI to label. Also attach the peaks from `targets/apple-m4-max/calibration.json`.
- `summary_from_index(conn, *, task=None, model=None, kind=None, status=None)` returns with SQL (`kind` filtering uses a token match of the form `(',' || kinds || ',') LIKE '%,tool,%'`, not a substring):
  - `pending_total`: the total of `system` items and premise items with `status = 'pending'` (counted per item; an unreviewed premise inside a pure handoff also counts, because the fp32 case was exactly this kind of premise; a person can turn it off per item, and the badge can be cleared);
  - high-frequency claims: aggregate by `topic`; an item with no label is aggregated by `digest` (join `feedback_items` for the model and the task), and list how many runs it appeared in and which models raised it;
  - newly raised after a fix (a heuristic hint, not a verdict): after some `topic` / `digest` already has an item marked `done`, **another** run (started later than that review's `reviewed_at`, and the item's own `t` is later) raises the same claim, and it is marked. The wording is "newly raised after the fix, waiting for a person to confirm";
  - the filtered item index.

### 3. Wiring

Wire [observe/detail.py](../../observe/detail.py), [observe/query.py](../../observe/query.py), [observe/app.py](../../observe/app.py), and [observe/static/index.html](../../observe/static/index.html):

- `overview` adds `feedback_pending` (read from the index, O(1)) and the high-frequency / newly-raised-after-fix summary. The top bar shows a badge "N agent-feedback items pending review", and it can filter by `task`, `model`, and `kind` to locate a run.
- `run_detail` adds a `feedback` key (the full items, the calibration peaks, the on-the-spot report summary, and the source).
- The run detail adds a block "agent feedback and teammate handoff": grouped by session, rendered per item. Source labels (task, round/label, committee, `provider/model:effort`, outcome and `exit`, the best speedup at the time, `work_dir`). System suggestions, diagnostics, and teammate pitfalls are shown separately. Premise items carry a `verified` / `unverified` / `downgraded` chip. Each item carries its own review state and review form.
- **Every piece of feedback text goes through `esc()` (`index.html` line 238) before it enters `innerHTML`**. `raw` is written by the model, and the page also holds a token that can call the write interface. Without escaping, that is an injection entry.

## Step 5: the human per-item review interface, and tool-recheck prefilling (1b)

### Write interface

Add a write interface in [observe/actions.py](../../observe/actions.py) (reuse the loopback Host, `X-Observe-Token`, the same-origin check, and the `resolve_run` path check):

- `POST /api/runs/<run>/feedback/<seq>/claims/<digest>/review`
- Request body: `{status, verification, evidence_source, evidence, note, topic, change_ref}`
  - `status`: `pending` | `adopted` | `rejected` | `done`
  - `verification`: `unchecked` | `confirmed` | `refuted`
  - `evidence_source`: `report` | `calibration` | `probe` | `code` | `other`
  - `topic` (optional): a short label the reviewer coins, merging the same claim under different wording.
  - `change_ref`: a commit id, or the path of the file that changed.

### Status-combination checks (illegal combinations return 400 directly)

| `status` | Allowed `verification` | What else is required |
| --- | --- | --- |
| `pending` | only with `unchecked` | — |
| `adopted` | must be paired with `confirmed` | `evidence_source` and `evidence` are non-empty |
| `rejected` | may be paired with `refuted`, or with `confirmed` (true, but not worth changing) | `note` must be written |
| `done` | must be paired with `confirmed` | `change_ref` is non-empty, so the trace chain "suggestion, recheck, change" is closed |

### Landing on disk and an immediate refresh

- Under the protection of `_lock_for(run_id)` (`actions.py` line 196), read, modify, and write `run_dir/feedback_review.json`. The structure is `{"v": 1, "claims": {"<seq>:<digest>": {...current state, "history": [...]}}}`, replaced atomically with `control.write_json_atomic`. Two tabs reviewing different items of the same run at the same time do not lose updates.
- Each review appends one `{t, status, verification, evidence_source, note, topic, change_ref}` to that item's `history`. The top-level fields take the latest entry. The trace the charter requires cannot be overwritten.
- As soon as the write finishes, `get_index().refresh_feedback(run_id, run_dir)` (at sync time the review state is merged into `feedback_claims`, and the counts are summarized back into `feedback_items`). It returns the updated single-claim JSON. The front end replaces it in place and refreshes the badge.

### One-click evidence prefill

When `calibration` is selected, fill in this machine's measured fp16/bf16/fp32 TFLOP/s and bandwidth. When `report` is selected, fill in the microseconds, cv, and roofline of that session's candidate report (the source path is shown at the same time; a seed report must be labeled as such).

## Step 6: the tool-recheck rule before a direction is set (the human-in-the-loop operating rule)

Review is not reading once and clicking a button. Each kind of feedback has a fixed recheck tool:

| Feedback kind | How to recheck | How to mark the conclusion |
| --- | --- | --- |
| Premises and hardware assertions (for example "a type is slow once it enters the matrix unit", "an instruction does not exist") | First look at the prefilled `calibration` peaks. If that is not fine enough, write a few dozen lines of small probe from the Probes recipe in `SKILL.md` and measure. Also check whether the proposition measured by the probe the agent cited is the proposition it asserted | If the numbers do not match, mark `refuted` (the note writes the measured value). Mark `confirmed` only when they match |
| Missing tool or permission | Use `rg` against the repository's existing skills, the fence, and the `tcenv` subcommands | If an entry already exists and the agent did not find it, mark `rejected` and note the location. Only a real gap is changed by a person out of band |
| Prompt and process suggestions | After adoption, a person changes the code or the prompt out of band, and must have run the offline unit tests and golden. A change that affects search policy is checked with `search_ab` / `contract_menu`. The default is not changed bare | When the change is done, mark the item `done` and fill `change_ref` |

**Recheck boundary:**

- Do not start a new paid search (`taic run` / `resume`) in order to verify one suggestion. A few dozen lines of probe and an offline recomputation spend no API money and finish in seconds. They are the standard means of recheck.
- A suggestion that cannot be checked without leaving paid search stays `unchecked` and is set aside.

## Step 7: documents and tests

### Document updates (land together with the code)

- [docs/架构/搜索.md](../../docs/架构/搜索.md): add the two-channel feedback (`taic/agent_feedback.py`, `feedback.jsonl` on disk, `peer_tips` computed on the spot by sequence and the `search.peer_tips` switch, no change to the seed-replacement and failure-count rules, resume restoring the NOTES handoff).
- [docs/架构/可观测.md](../../docs/架构/可观测.md): add the two tables (`INDEX_SCHEMA_VERSION = 3`), the pending-audit count (per item), the per-item review interface and the status combinations, and add `observe/feedback.py` to the file table.

### Automated tests (1b is done only after 1a passes the gate)

- [tests/shared/test_kernel_agent.py](../../tests/shared/test_kernel_agent.py): `FEEDBACK.md` is read into `AgentResult.feedback` and length-limited; the contract contains the system explanation, "the kernel is the main product", the five section names, and "write the assertion into the rejected-premises section"; when `peer_tips` is passed it carries the warning header; with no `FEEDBACK.md` it stays fully compatible.
- `tests/shared/test_agent_feedback.py` (new): a pure pitfall item does not produce an empty fingerprint and items do not knock each other out; a Chinese number ("约790µs") is stripped, and `fp16` / `fp32` are kept; an upgrade mark does not change the fingerprint; the same text in different sections does not collide; multi-value `kind` is normalized and illegal values fall back; a missing probe file or a path escape is downgraded; after the system section of an over-long file is capped, the pitfall and premise sections are still complete; an unknown version `v: 99` only displays the original text and does not error.
- [tests/shared/test_orchestrator.py](../../tests/shared/test_orchestrator.py) and [tests/shared/test_relay.py](../../tests/shared/test_relay.py):
  - stale `NOTES.md` / `FEEDBACK.md` are deleted before dispatch, and a startup failure does not read the previous session's file;
  - after `FEEDBACK.md` is left, the `feedback.jsonl` fields are complete, the candidate directory has a copy, and the transcript carries the thin fields;
  - **each of the five exit paths is recorded only once, and the fields are correct**: normal, `cost_incomplete` (`outcome` left empty, candidate empty), `gpu_hang_circuit_breaker`, `agent_exception`, and `_eval` throwing (`exit = eval_error`);
  - bad-line tolerance: when `feedback.jsonl` has a truncated JSON line in the middle, later records can still be parsed and `seq` keeps incrementing;
  - **on-the-spot computation and isolation**: a pitfall left by a failed `init` appears in `init2`'s `peer_tips`; session 1's pitfall appears in session 3; the same fingerprint replaces old with new, but unverified ages from the first appearance (written at r1, restated at r2/r3, gone at r4, and kept after an upgrade to measured); more than 8 items drops the oldest; another `run_dir` is empty; `search.peer_tips = false` is empty.
- [tests/shared/test_resume.py](../../tests/shared/test_resume.py): `peer_tips` after resume matches the uninterrupted case; `_notes_summary` / `_failure_feedback` are restored; `seq` continues from the existing maximum.
- `tests/shared/test_observe*.py`:
  - both tables are ingested, and a resync leaves no duplicate rows; `feedback_pending` counts only `pending` items among `system` and premise items, and `diagnostic` is not counted; after an item is marked reviewed the count drops immediately, and an unverified premise in a pure handoff can also be turned off; a hot-frame `tick()` does not scan directories;
  - after `drop_archived` and after switching `runs_root`, the corresponding rows of both tables are cleared and the counts return to zero;
  - after `POST .../claims/<digest>/review` on a finished run, the count changes and the updated item is returned; reviewing two items of the same run concurrently both land on disk; reviewing twice in a row leaves two `history` entries;
  - an illegal status combination returns 400 (`adopted` missing evidence, `done` missing `change_ref`, `rejected` missing `note`, `pending` paired with `confirmed`);
  - newly raised after a fix: after marking `done`, another run that started later and raises the same `topic` is marked, and the same run does not count;
  - evidence prefill takes the candidate-directory report and carries the source, and falls back to the seed report with a label when it is missing;
  - feedback that contains `<img onerror=...>` is escaped when the page renders it.
- Update golden with `--record` of `tests/support/hw_golden.py` (that file has already been deleted with the v1 retirement, so this step has no corresponding script today; do not follow it as written). Run the full offline test suite except `test_orchestrator_gpu.py`.

## Step 8: the second batch (executed after real items have accumulated) — the agent tutorial and the management charter in one volume

After the first-batch channel is running and real items have arrived, fill in two documents according to the kinds of sticking points that actually appeared, and register them in `AGENTS.md` Where to look and `docs/agent-skills.md`. Do not create `docs/README.md`:

- Add `docs/给写核代理的教程.md` (frozen as a `run_dir/system_tutorial.md` snapshot when a run starts, copied into the workspace each session for the agent to consult; resume reads the snapshot).
- Add `docs/代理反馈.md` (the first half is the management charter: the trace key `run_id#seq` and the item key `run_id#seq#digest`, the version join of `work_dir` and `run_config.json`, the status combinations and the `change_ref` closed loop, review `history`, `topic` merging, the criterion for newly raised after a fix, and the version-compatibility rules; the second half is a reading guide for AI and for a person, with a `conv2d` fp32 probe worked example).

## Not done

- Do not automatically inject a system-level suggestion (`# 需要帮助` / `# 对系统的建议`) or a human review reply into the next session. After a person changes the repository, a new run takes effect naturally.
- Do not pass `peer_tips` across runs or across tasks (strictly prevent one task's shape-specific assumption from contaminating another task).
- Do not give the agent a new permission, a new tool, or a looser fence because of feedback. Do not use an hmz hook to force the agent to write feedback.
- Do not let feedback affect seed replacement, the failure count, the budget, stopping, or the published speedup.
- Do not change a system default or reopen a rejected direction on the strength of an unreviewed (`unchecked`) item. Do not swap the system prompt in the middle of a search that is already running.

**Known residual risk:** a directional assertion tucked into the pitfall section can bypass the premise mark (it cannot be recognized mechanically). It is constrained only by the contract requirement and the warning header. "Newly raised after a fix" is a heuristic hint. A person confirms it in the end.
