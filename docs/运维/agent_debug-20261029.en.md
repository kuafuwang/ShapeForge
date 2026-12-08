[English](agent_debug-20261029.en.md) | [简体中文](agent_debug-20261029.md)

# Agent debug note: the RLAR actor repeatedly reported context exhaustion

Date: 2026-10-29

> **Snapshot note**: this is the incident and response record of 2026-10-29. The guide added below explains terms and event order without changing the token counts, phase state, or configuration values recorded then. See `AGENTS.md` for current project status.

## Guide: separate session reuse from automatic compaction

| Term | One-sentence meaning |
| --- | --- |
| RLAR | A loop in which one actor writes code and a new reviewer performs a read-only review each round |
| Actor / reviewer | The side that writes the implementation / the side that reviews read-only; no reviewer answer is not a passed review |
| Turn | One complete response in a session; the 133 turns here include both actor and reviewer |
| Automatic compaction | Summarize older history within the same session, without creating a new session or clearing the worktree |
| Fresh actor | Start a new run with an actor session that has no old conversation history, not a new actor every round |
| reserveTokens | Context reserved for output and related needs; a larger value triggers automatic compaction earlier |

```mermaid
flowchart LR
  A["Start one RLAR run with a fresh actor"] --> B["Reuse the actor session across rounds"]
  B --> C["Create a new reviewer each round"]
  B --> D{"Compaction threshold reached?"}
  D -->|No| E["History keeps growing"]
  D -->|Yes| F["Old history becomes a summary; the actor session stays the same"]
  E --> G["Persist state in the worktree and phase documents instead of session memory alone"]
  F --> G
```

| Event order | Observation at the time | What it supports |
| --- | --- | --- |
| During the long task | The actor repeatedly self-reported exhaustion from about 446K tokens | Model behavior appeared before pi's default compaction point of about 983K |
| Later in the session | Automatic-compaction records were 0 and final usage was about 519K | Compaction did not trigger in this run; it does not prove the provider's actual window |
| At the end | 133 turns and 1710 tool calls ended with exit 143 after 337 minutes 32 seconds | The long session produced no final answer; this stop is not phase acceptance |
| Later response | A new RLAR run used new actor/reviewer sessions while state outside the sessions was kept | Continue from a checkpoint, not rotate the actor each round or rewrite the worktree |

## 1. What happened

While continuously running the RLAR for the plan that upgrades build execution and evidence semantics, the actor reported several times:

> My context window is exhausted.

Some later rounds then only restated the remaining tasks and produced no actual code increment. The last RLAR report:

- exit 143, stopped by `/flow stop`;
- total time 337 minutes 32 seconds;
- 133 turns, 1710 tool calls;
- the actor was actually 67 rounds; the rest were the reviewer;
- `no turn produced an answer`.

Related log:

`/Users/kuafu/.pi/agent/hmz-flow/2026-10-28T18-14-45-667Z-rlar-53163518.log`

Phase status at the time:

- R0 and R1 were done;
- R2 was in progress; part of the implementation and focused CPU tests were already landed;
- R3–R6 had not started;
- R7 real-device work was still unauthorized and stayed blocked.

## 2. The actual cause that was found

### 2.1 The RLAR actor reuses the same session across rounds by default

The structure of `hmz/flows/builtin/rlar/__init__.py` is:

```python
working = await actor.spawn()
while True:
    await actor.run(..., session=working)
    reading = await reviewer.spawn()
```

So the actor keeps all history, and the reviewer is created new every round. A long task keeps accumulating:

- each round's long reviewer comments;
- the remaining-task list, which appears again and again;
- large file reads, diffs, and test output;
- R2's large amount of migration and acceptance work.

The initial task prompt was on the long side, but it was not the only or the main cause. The main problem was putting the long R1–R6 engineering effort inside one actor session that kept growing.

### 2.2 pi supports automatic compaction, but this run never reached the trigger threshold

pi's default automatic-compaction condition is:

```text
contextTokens > contextWindow - reserveTokens
```

This run's configuration and records:

- `deepseek-flash` has `contextWindow = 1,000,000`;
- the default `reserveTokens = 16384`, so compaction triggers only around 983K tokens;
- compaction records in the actor session were 0;
- the last usage was about 519K tokens;
- the actor had already started self-reporting exhaustion at about 446K tokens;
- the return was a normal `stopReason=stop`, not a provider context-overflow or `length` error.

So: **pi supports automatic compaction, and it was not turned off; it judged by a threshold of about 983K that compaction was not yet needed, while the model started self-reporting exhaustion earlier.**

Whether the provider side has a smaller actual window cannot be proved from the current log. The model writing "context exhausted" itself also does not directly trigger pi's automatic compaction.

The actual actor session:

`/Users/kuafu/.hmz/epics/-Users-kuafu-CLionProjects-ai-lowerling/20261028T181445.868Z-7d8ca8/sessions/pi/sessions/--Users-kuafu-CLionProjects-ai_lowerling--/2026-10-28T18-14-46-086Z_2fba4b50-9f20-4b26-b2d8-3e425d0b3ee1.jsonl`

## 3. The suggestion and configuration that were adopted

Added to `/Users/kuafu/.pi/agent/settings.json`:

```json
{
  "compaction": {
    "enabled": true,
    "modelOverrides": {
      "deepseek/deepseek-flash": {
        "reserveTokens": 500000,
        "keepRecentTokens": 40000
      }
    }
  }
}
```

Effect: DeepSeek Flash automatically compacts earlier, at about 500K tokens, and keeps the most recent 40K tokens. Other models and the previous settings are unchanged.

But by the formula in §2.2, this configuration only moves the trigger from about 983K up to about 500K, which is still above the about-446K self-reported exhaustion start recorded this time: it will not compact before the model starts complaining, and the same kind of self-reported exhaustion will still appear. To get below the symptom, `reserveTokens` needs to be greater than about 554K (the `~/.pi/agent/settings.json` of 2026-11-26 has already been changed to 600000, with a trigger around 400K).

Note: this configuration only affects later compaction judgments. It does not retroactively clean the old 519K session.

### 3.1 What "use a fresh actor from a checkpoint" actually means

**A fresh actor = open a new model session (a new session), without the old conversation history. It is not a new actor every round, and it is not a model swap, a code wipe, or a process restart on every tool call.**

The concrete step this time was: switch from the old RLAR to a new RLAR run (`#0318fbdd`). The actor still uses DeepSeek Flash,
but a new actor session is enabled. The old session's conversation of about 519K tokens is no longer an input. The worktree, the existing code changes, and the phase acceptance documents
are kept as they are, and they, rather than the old session's memory, carry the progress. So this is **a new RLAR run continuing from a checkpoint**, not the old session continuing the chat as it was.

The lifetime of each part inside the current run is:

| Object | Current behavior |
| --- | --- |
| Actor | Fresh only once, when this run starts. Later RLAR rounds reuse the same actor session by default. They do not create a new one every round |
| Reviewer | Under RLAR's default behavior, a new reviewer session is created every round |
| Automatic compaction | Summarizes earlier history into a summary inside the same actor session. It is not an actor swap, and it does not create a new run |
| Fresh actor again | Happens only when a later explicit decision rotates the session. It does not happen automatically because the next phase or the next round starts |

So the current strategy, stated accurately, is: **fresh once at start → afterward, continue inside the same RLAR by small increments, state written to disk, and automatic compaction.**

## 4. Later execution advice

1. **Use a fresh actor from a checkpoint**: here this means opening a new session when this new run starts, not a new one every round. R1–R6 are already done. The current identity rules are in `docs/架构/构建与评测身份.md`.
2. **Each round does only one small, complete increment**: the actual implementation, a focused CPU test, record the result, then move to the next item. Do not plan an entire phase's work inside one round.
3. **Put state outside the session**: write the current phase, the next point, decisions, and test evidence into the current documents in the repository. Do not rely on session memory. Do not rebuild the R1–R6 phase-acceptance directories that have already been deleted.
4. **Reviewer notes write only the increment**: report only substantial problems newly found this round, the next point, and the verification result. Do not repeat the whole old blocker list.
5. **Execute continuously inside one RLAR, and do not stop at a phase boundary**: after a phase passes, enter the next phase automatically. Allow the reviewer `done=true` only after R2–R6 have all passed. Do not make the user send "continue" again at every phase.
6. **Keep the permission boundary**: do not run GPU/NPU/real devices, do not run tests marked gpu/llm/slow, and do not run `taic run` or a real `taic resume`. Simulated evidence must not be passed off as real evidence.
7. **Do not use "context exhausted" as a completion condition**: a self-reported exhaustion is not a phase pass, and the whole RLAR cannot be ended because of it. Solve it by compaction, a fresh actor, and continuing from a checkpoint.

## 5. Current status

- The compaction configuration has been written and checked.
- A new background RLAR `#0318fbdd` has been started, continuing from the current R2 worktree. Both the actor and the reviewer are new sessions. The old conversation history is not restored.
- This start's log: `/Users/kuafu/.pi/agent/hmz-flow/2026-10-29T00-04-29-495Z-rlar-0318fbdd.log`.
- The current actor is fresh only once, when this run starts. Afterward it continues inside the same RLAR by small increments and automatic compaction. It does not rotate the actor every round.
- R2 is still the current execution phase. "A new run has been started" must not be treated as R2 or a later phase already being done. R7 stays unauthorized and blocked.
