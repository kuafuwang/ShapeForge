[English](README.en.md) | [简体中文](README.md)

# Operations and incident records

This directory holds **runtime facts**: why a long job stalled, why a configuration changed, and which numbers were seen at the time.
It is not a design document, and it is not acceptance evidence. Design lives in `docs/架构/`. Acceptance evidence lives in `docs/可信harness/` and `tests/support/golden/shared/acceptance-epochs/`. Phase packages that have left the working tree are retrieved with the restore command in `tests/support/golden/shared/retired.json`.

The reason these records stay here is that they say what actually happened then. After they are deleted, the next person who hits the same symptom has to step through it again. They also should not sit at the repository root and pretend to be an entry file.

## How to read an incident record

```mermaid
flowchart LR
  A["Record symptoms and clock anchors on the spot"] --> B["Preserve original logs and read-only evidence"]
  B --> C["Separate observations, inferences, and unknowns"]
  C --> D["Write the response and constraints that prevent recurrence"]
  D --> E{"Was a factual contradiction found later?"}
  E -->|No| F["Keep the historical snapshot"]
  E -->|Yes| G["Write a linked recheck instead of changing old numbers"]
```

| Term | One-sentence meaning |
| --- | --- |
| Runtime fact | An observation from one actual run, not necessarily the current design or code state |
| Clock anchor | An independently checkable time reading, such as boot time, file modification time, or a reboot record |
| Watchdog | A system mechanism that intervenes when a service remains unresponsive for too long |
| Historical snapshot | What was seen on the document date; later code or configuration changes do not rewrite it |

See `AGENTS.md` for current project boundaries. This directory preserves incidents and investigations rather than describing current status.

## Conventions

1. One incident per article. The filename is `<slug>-YYYYMMDD.md` (`<slug>` names the fault in one phrase; existing ones are `agent_debug`, `gpu_bif0_freeze`, and `cursor-agent-http2-ping-timeout`). The date is the day of the incident.
2. Archive the body as written: do not polish it, and do not fill in conclusions that were unknown at the time. To update, write a new article and cross-link the two.
3. Each article must have one line on this page, stating **the symptom in one sentence** and **the conclusion in one sentence**. Otherwise it is another file nobody will open.
4. Redact credentials, tokens, and internal addresses before placing the text here.
5. A timeline needs **clock anchors that can be rechecked**: paste `date`, `sysctl -n kern.boottime`, and `last reboot` on the spot, and `stat` the last file that was written. A later recollection such as "waited about N minutes" cannot stand alone as an observation. [gpu_bif0_freeze-timeline-20261126.md](gpu_bif0_freeze-timeline-20261126.md) is an instance where a recollection does not match three anchors.
6. The body is frozen under item 2. When a factual error is found, write a new review article and cross-link it. Do not edit the old body in place.

## Index

(Terminology: RLAR in the table is a loop in which one agent writes and each round a new reviewer does a read-only review. The actor is the session in that loop that writes code. A turn is one complete reply inside that session.)

| Date | File | Symptom | Conclusion |
| --- | --- | --- | --- |
| 2026-10-29 | [agent_debug-20261029.md](agent_debug-20261029.md) | The RLAR actor repeatedly self-reported "context window is exhausted". After 133 turns, `no turn produced an answer` | pi's automatic compaction decides at a threshold of about 983K (`contextWindow 1M - reserveTokens 16K`), while the actor started self-reporting exhaustion at about 446K. The change was to set `reserveTokens: 500000` for `deepseek-flash`, and to state that "fresh actor = a new session for a new run, not a new session every round". Progress lives in the working tree and the phase documents |
| 2026-11-22 | [cursor-agent-http2-ping-timeout-20261122.md](cursor-agent-http2-ping-timeout-20261122.md) | A long Grok-actor RLAR failed repeatedly, with only `[unavailable] PING timed out` | Ordinary HTTPS, login, and the model catalog were fine. The failure was on the persistent HTTP/2 Agent/worker bridge. Prefer upgrading and restarting. When needed, try HTTP/1.1, shorten the turn, and lower parallelism. An answer that never arrives cannot be treated as a completed review |
| 2026-11-17 | [gpu_bif0_freeze-20261117.md](gpu_bif0_freeze-20261117.md) | The whole-machine GUI froze completely and the only recovery was a forced shutdown. Afterwards it was found that the GPU had been crashed 5 times that day by a `conv2d --dtype fp16` kernel, 8 times in total | A read of address `0x0` during GPU execution triggered a `BIF0 page fault` (signature 563) → GPU hardware reset → the WindowServer main thread blocked for 80 seconds on the `IOGPU/AGXG16X` submit path → the watchdog killed WindowServer → the desktop froze. The hardware is not broken. Before this machine runs a new candidate, `MTL_DEBUG_LAYER=1` must be on, concurrency must be held to 1–2, and `budget.duration` must be held to 1–2 minutes |
| 2026-11-26 | [gpu_bif0_freeze-timeline-20261126.md](gpu_bif0_freeze-timeline-20261126.md) | A review of the 11-17 freeze timeline: the original "waited about 10 minutes" and "rebooted at 14:48" cannot both be true | Using `last reboot`, the uptime before the freeze (→14:45:48), and the last disk write (14:45:51): the system was still alive at 14:45:51 and had already rebooted by 14:48, so the wait was at most a little over two minutes. The original causal chain and the response stay as written. What was missing is an on-the-spot record, which is separate from reproducing the incident |
