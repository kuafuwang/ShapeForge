[English](plan-07-经验知识生命周期.en.md) | [简体中文](plan-07-经验知识生命周期.md)

# plan-07: Experience-knowledge lifecycle

Status: **staging filter implemented (2026-11-03), human deduplication inventory finished; the full lifecycle is archived.** Do not call a model or a GPU. Implementation and acceptance are in [经验盘点-2026-11-03.md](经验盘点-2026-11-03.md).

## Flow at a glance

**Staging** is the preparation step that copies a long-term experience file into a session. Filtering happens here. The run-level snapshot still keeps the original for audit; “not in the prompt” does not mean “the source was deleted.”

```mermaid
flowchart TD
  E["Original experience.md"] --> F["filter_experience_for_prompt"]
  F --> V{"Confidence: verified<br/>and not a bare harness bullet?"}
  V -->|"No"| X["Not in staging / SkillIndex / TASK"]
  V -->|"Yes"| S["Write the session experience copy"]
  E --> A["Run-level snapshot keeps the original"]
  P["On-the-spot reported proposal"] -. "plan-06's separate channel" .-> I["inherit_prompt review<br/>no write-back and no upgrade to verified"]
```

## Implementation record (2026-11-03)

- Added `taic/experience_prompt.py`: `filter_experience_for_prompt` keeps only the preface and `Confidence: verified` sections, excludes `reported`/`stale`/`retired`/unlabeled sections, and deletes bare `[harness …]` bullets.
- `stage_guidance` (`taic/kernel_agent.py`) now writes a filtered `experience.md` into the session directory. `SkillIndex` (`taic/tools.py`) filters `experience` before building the outline/lookup. The run-level snapshot still saves the original file.
- Added `tests/shared/test_experience_staging.py`. Local offline results: new + wiki 11 passed, `test_kernel_agent.py` 32 passed, `test_trust.py`+`test_taic_llm.py` 48 passed.
- **Not done**: the b413 source entry was not deleted (left for the one-time re-sign). The grant fingerprint did not change because of this filter. Putting the filter policy into the fingerprint is still plan-03's `control_plane_change`. device/experience stay as they are after the inventory; they do not need to be merged. `inherit_prompt` was later implemented by plan-06 as teammate review inside TASK. It does not write the experience store.

## Current decision

- **Input**: `targets/<id>/experience.md`, device/skills, staging, and the TASK render result.
- **This batch only**:
  - Keep `reported`/stale/retired entries in the experience store out of staging, the outline, and TASK. A person merges near-duplicates between device and experience, keeping the source and the narrower boundary.
  - This does not forbid plan-06's `inherit_prompt` from citing, inside the current task prompt, one on-the-spot suggestion whose state is still `reported`.
  - That prompt must not be taken from a `reported`/`stale`/`retired` entry that the experience store is supposed to exclude, and it must not be written back into the experience store.
  - The exclusion above is already in effect in `stage_guidance`: the session's `experience.md` writes only the filtered verified sections. The run-level snapshot still saves the original file.
- **Not in this batch**: opaque `entry_id`, revision/CAS, artifact/composition, cross-target migration, single-key revocation, or automatic writes. ForgeKernel's measurement-certification recipe is only a future review field in the table below. Do not build a knowledge base, and do not write automatically. The full design is in the [archive](archive/plan-07-经验知识生命周期.md).
- **Known misrouted entry**: the `[harness b4131…]` at `experience.md:99` is a developer tool request, not kernel-usable experience. Human review decided to **delete** this bullet. The fact stays in the [case](案例-开发者提案误入overlay.md) and in the developer queue. Do not do "keep it and add a note." Deletion changes `experience.md` and therefore changes the grant fingerprint. Merge it with the fingerprint expansion and the overlay-title wording fix into one re-sign. Do not make a hash alias. This document does not itself edit the experience-store file.
- **Teammate prompts stay separate from the experience store**: the current task's `inherit_prompt` is specified by [plan-06 §3.3](plan-06-注入面与运行时安全.md). This batch does not implement that channel, and it does not treat it as experience intake. Agreement does not turn `reported` into `verified`, does not restore `stale`/`retired`, and does not expand authority.
- **Fingerprint**: `experience.md` / `device.md` / skill documents stay inside the grant fingerprint. The copy/filter policy of `stage_guidance` enters the grant fingerprint. The bytes actually copied into this run enter `prompt_surface_digest`, not the grant. Whether to move the knowledge base out of the fingerprint is still an independent expansion of authority. This batch does not touch it.
- **Completion artifacts**: a short inventory and a staging-filter regression. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

## Current code check (facts of 2026-11-02, rechecked 2026-11-03, for review, not implemented)

- `stage_guidance` (`taic/kernel_agent.py:862-881`) does `shutil.copyfile` for `device.md`, the reference skill, and `experience.md`. It does not filter by entry. The run-level freeze likewise writes the whole file into `agent_guidance/` (`taic/orchestrator.py:1132-1136`). `taic/` has no experience staging directory.
- `targets/apple-m4-max/experience.md` is 8326 bytes. The header `:6-7` says `reported` does not enter the prompt. The code has no corresponding implementation. The body has 9 sections and 9 `Confidence: verified` lines (`:12,23,33,43,53,63,73,83,93`). There are no `reported` / `stale` / `retired` instances. `:99` is the bare b413 bullet, with no `Confidence`. The filter gap is currently potential. It is not that these three states have already been sent into TASK.
- The grant fingerprint still includes `experience.md` / `device.md` / backend skills (`taic/trust.py:128-147`). The filter policy itself is not yet in the fingerprint. Under the decision already made, the policy enters the grant fingerprint and the per-run copied content does not. Do not move `experience.md` out of the fingerprint.
- b413's historical promotion is already commit `178de7c`. The overlay line is still on disk. What gets deleted is the experience-store bullet. The new routing decision has zero overlay and zero `inherit_prompt`; see case §1.1. Do not keep rendering this bullet just because there was once a review.

## Why it shrank to filtering and deduplication

Separate two kinds of suggestion first, so that "a tip for a teammate" and "a request to the system" are not mixed into one piece of experience:

| Who the suggestion is for | Typical content | How it is inherited inside the current task | Long-term / cross-task adoption |
| --- | --- | --- | --- |
| A later teammate LLM | Pitfalls, paths, probes, measurement methods, small facts, and boundaries that are inside the current scope and executable under existing permissions. Evidence state is kept as it is | The host field passes first. After a later teammate agrees, it automatically becomes `inherit_prompt`. It is not human-reviewed item by item. Rules, working assumptions, and plan fixtures are in [plan-06 §3.3](plan-06-注入面与运行时安全.md) | Agreement stays only in the current task prompt. Writing the experience store, or becoming system behavior, still requires human review and verification |
| The system / a developer | A new tool, a change to the harness/permissions/scoring, routing, report fields, or the structure of the cross-task experience store | It does not enter the overlay, and it is not `inherit_prompt`. A later LLM's agreement does not implement it and does not approve it | It enters the developer queue. After human review and any necessary offline verification, a decision is made |

**A suggestion for a teammate must be inside existing permissions, doable on the spot, and useful to the current task.** "Use a probe this run allows to look at this shape" and "this shape triggers a known tail bug" may be inherited by the current task after the host field passes. "Please add a subcommand to `tcenv`" and any request that changes the harness, permissions, or scoring go to a developer. A small command or path that is executable must still not be inherited if it would read credentials, read the wrong target's materials, or change scoring inputs. Executable is not the same as allowed to expand authority.

At the check, `experience.md` was 8326 bytes, 9 sections, 9 verified entries, plus the bare b413 bullet at `:99`. `reported` / `stale` / `retired` have no instances. They still live mainly in the file-header explanation. Filtering is now implemented: those states and bare `[harness …]` bullets do not enter the session prompt.
The filter rule is cheap and can prevent a future mis-injection. Giving a small number of entries an ID/revision/CAS mostly repeats Git history. It does not solve the current main problem.

Real duplication is closer to the same device fact being written down more than once, and to `device.md` duplicating `experience.md`. Deduplicate when a person reviews an entry into the store.
There is no need to build a knowledge graph or a cross-target migration framework first.

## The trust fingerprint is a prior decision

`current_prompt_sha1` currently includes `experience.md`, `device.md`, backend skills, and `taic-tools/SKILL.md`. So one experience promotion, deleting the b413 bullet, or an ID migration can turn an existing grant into a stale prompt.

Deleting b413 does not move the file out of the fingerprint. It is merged with the fingerprint expansion and the render-wording fix into one re-sign. Whether to move the knowledge base out of the prompt fingerprint is an expansion of authority. It must be a named decision in plan-03. It cannot be changed in passing inside plan-07.

A dynamic per-run copy does not enter the grant fingerprint.

## Later candidate criteria from new literature (2026-10-27)

These are only references for reviewing experience entries later. **This batch still only filters `reported`/stale/retired and deduplicates by hand. It does not add entry_id, revision/CAS, automatic writes, or cross-target migration.**

| Criterion that can be discussed later | Reference | Current boundary of use |
| --- | --- | --- |
| Promoting knowledge needs real-device verification and human review; after `skill_version` changes, old observations are down-weighted | [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) | Supports staging that records source, scope, version, and verification state. It does not automatically enter the store |
| After removing one optimization, admit its experience value only if the result is semantically equivalent, correct, and the measured regression exceeds noise | [AscendOptimizer](papers/2603.23566_ascendoptimizer.pdf) | "What happens if it is removed" can be written as a later falsifiable prediction. Its conductive evaluation and code placeholders cannot be general evidence |
| During training, compare Δk with and without a skill on a matched validation subtask, then filter, rank, and constrain by a budget that decays step by step | [SKILL0](papers/2604.02268_skill0.pdf) | Borrow only the filter/rank idea. Its RL, weight changes, and final zero-skill inference do not belong to this repository. Do not start an automatic staging/TASK A/B from it |
| A new skill enters the store only after replay validation on the original task, and snapshots are saved by version | [daVinci-kernel](../paper/2606.16497_davinci-kernel-co-evolving-skill-selection-summarization-and-utilization.pdf) | Borrow only "validate before intake." Do not adopt its RL training or its direct injection of free text |
| Write a prediction before an edit, and check it next round. Keep components, experience, and decisions in separate books | [AHE](papers/2604.25850_agentic-harness-engineering.pdf) | Supports keeping decision/provenance during human deduplication. The attribution of a single edit cannot be treated as solved |
| After three verification gates fail, roll back by diff, rather than keep stacking experience that did not pass a gate | [ModularRSI](papers/2609.14857_modularrsi.pdf) | The paper has no `quarantine` mechanism. Here it is only a human-handling reference for stale/retired. It does not automatically trigger a new overlay |
| A future review field may include mechanism, trigger symptom, a minimal example, pitfalls, provenance, and no-go. Certify by measurement on the target architecture before intake | [ForgeKernel](papers/59558_ForgeKernel_Self_Evolvin.pdf) | **Paper wording / not reproduced in this repository.** Only a field checklist for a later human review of an entry. The current work is still only `reported`/stale/retired filtering and human deduplication. Do not build a knowledge base, do not write automatically, do not promote automatically, and do not treat the authors' self-reported 71 entries or 553 (entry, run) pairs as a causal effect or as this repository's entry count. The coding agent writes CuTe DSL. The platforms are H100/B200/910C. That cannot be treated as Metal experience already certified |

The shared premise of these criteria is that **experience does not become a fact just because it was remembered or restated by a reviewer**. The current main work is still to stop unverified, expired, and wrong-recipient entries from entering staging/TASK. The `experience.md` that `stage_guidance` writes into the session is already filtered by `filter_experience_for_prompt`. It is no longer a whole-file copy.

**Teammate review is prompt adoption for the current task. It is not long-term certification, and it is not a fact upgrade.** A later LLM may reject a prompt that does not apply. After the host field passes, its agreement makes that prompt enter later prompts of the current task automatically, with no item-by-item human review. The render keeps the host prefix, the scope, and the evidence state. It is not written as a verified instruction or a system message. A `reported`/`stale`/`retired` entry that the experience store is supposed to exclude cannot enter the prompt by means of this agreement. The review record reuses plan-06's lightweight fields: scope, an evidence pointer and evidence state, a same-source mark, and a task/run validity period. This is not a knowledge base. Agreement does not turn `reported` into `verified`, does not restore `stale`/`retired`, does not grant extra permission, and does not extend the current task's adoption into cross-task experience or system behavior. When a later teammate rephrases and submits again, record a new item. The original state and validity period are not upgraded. Long-term adoption, writing the experience store, and a change of system behavior are still reviewed by a person, with offline verification when needed. The four working assumptions and the failures that can still happen (misread scope, staleness, half true, not executable, executable but out of bounds, injection, same source, cascade) follow plan-06 §3.3. They are not rewritten here as proved safety properties.

## Restart conditions

Restart the entry_id, single-key revocation, and migration design only after the entry count has grown clearly, P1 actually has traffic, and "whether to move `experience.md` out of the fingerprint" plus the revocation semantics have been decided in a separate batch. What this batch already decided is: the file stays inside the grant fingerprint, and per-run dynamic content does not enter.
`reported`/stale/retired filtering, the b413 deletion, and human deduplication do not depend on those later mechanisms.
