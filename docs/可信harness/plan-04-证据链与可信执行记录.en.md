[English](plan-04-证据链与可信执行记录.en.md) | [简体中文](plan-04-证据链与可信执行记录.md)

# plan-04: Evidence Chains and Trusted Execution Records

Status: **Frozen; the restart condition has already appeared (see “Current state” below).** Current work is read-only maintenance of the existing fail-closed rules. Do not build a new evidence framework.

## Flow at a glance

A **premise** is a hardware proposition that a probe can check. **Fail closed** means that missing or unmatchable evidence refuses release by default instead of guessing an answer.

```mermaid
flowchart LR
  P["Premise + this session's probe"] --> M{"Does a host-authoritative record match?"}
  M -->|"No or unknown"| C["Fail closed<br/>keep only a trusted_record=false proposal"]
  M -->|"Yes"| A["trusted_record=true<br/>first audit this chain read-only"]
  A --> S{"At least two evidence chains<br/>from different sources?"}
  S -->|"No"| W["Stay frozen"]
  S -->|"Yes"| R["Reassess tiering and binding<br/>do not switch to active automatically"]
```

## Current decision

- **Input**: the current run’s proposal, probe, self-check, and `trusted_record`.
- **Current state**: `runs/apple-m4-max/p1-premise-20261120/` on 2026-11-20 already contains the first premise with `trusted_record=true` (proposal key `f142f237a50ab0ef`, `evidence_level=host_process`; see “A premise verified by the official report can be activated and delivered accurately” in `架构与理论.md` and the “P1 premise activation and paired smoke” section of `代理反馈.md`). The restart condition is satisfied as far as “first do a read-only audit of that chain.” Tiering and binding design still wait for two or more evidence chains from different sources.
- **Not in this batch**: building a read-only audit platform, evidence levels, host dual-write, `legacy_exception`, signatures, or any active change. The full design is in the [archive](archive/plan-04-证据链与可信执行记录.md).
- **Keep the current state**: an existing premise must carry this run’s probe and a matching host record. A missing record continues to fail closed. Do not rerun kernels, and do not call a model or a GPU.

## Restart conditions

After the first real premise proposal or a `trusted_record=true` record appears, first do only a read-only audit of that chain: who wrote it, what it binds, whether it replays, and which bytes are missing. Reassess whether to enable the archived tiering and binding design only after the sample is large enough to form two or more evidence chains from different sources. An active downgrade goes through a named decision in plan-03 and does not use a second approval format.
