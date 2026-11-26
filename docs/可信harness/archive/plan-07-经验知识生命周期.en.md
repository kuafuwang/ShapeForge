[English](plan-07-经验知识生命周期.en.md) | [简体中文](plan-07-经验知识生命周期.md)

# plan-07: the lifecycle of experience knowledge

Status: a design plan, not yet implemented. By default only a read-only inventory, offline tests, and a dry-run. It does not change the existing search, trust, prompt, or publication gate. Any real model review, search, or device recheck is "needs human authorization", and it is not a default step.

## Current decision

- **This batch only**: first count entries/bytes and sources. The first batch of behavior is only an opaque `entry_id`, a single-key retraction, and `reported`/retired not entering staging/TASK.
- **Input**: `targets/<id>/experience.md`, run feedback/overlay/peer, and the rendered results of staging and TASK.
- **This batch does not**: artifact/composition, cross-target migration, automatic write/delete, a complex recheck, or a GPU/paid review. If the entries really grow, open a separate item later.
- **Finished artifacts**: a read-only inventory, an id map of old entries, and offline tests of retraction and of leaving retrieval. The original feedback and the audit history are not rewritten.
- **Where failures go**: read `logs/pytest/triage/triage_summary.md` and the handoff first. Before `experience audit` is implemented it must not be treated as an existing command.

## ① Angle and question

This page traces the full life of one claim: **enter the library, label, expire, correct, delete, migrate, reduce**. The core is not stuffing more feedback into the wiki. It is keeping the active corpus always traceable, refutable, and able to leave. The original feedback and the audit history are kept complete somewhere else.

The current break is: an in-run prompt ages, the claim index has a retirement tombstone, but the repository experience's P2 generator only appends one line. There is no unified identity, reverse dependency, recheck, or exit protocol for an experience entry (`taic/harness.py:1172-1207`). Therefore "already refuted on the dashboard" is not "the next session no longer reads it", and it is not "experience already in the library has been corrected".

The design follows three principles the repository already has: unverified feedback cannot automatically become knowledge (`docs/KDA框架与本工程对比.md:173`); scope is part of the proposition, not an optional filter at retrieval time; deleting active content is not deleting history. KDA²'s "delete the wrong one, tighten the label, improve search" is a direction (`docs/外部框架经验.md:186-193`), not a license to write automatically.

The state transitions below can be read from this figure first. Every restore or revision still needs new evidence and a named P2. A historical event is not erased.

```mermaid
flowchart TD
  A["original claim / legacy entry"] --> B["draft<br/>does not enter active injection"]
  B -->|"named P2 human review"| C["active<br/>only the declared scope matches"]
  C -->|"dependency or version change"| D["stale<br/>stop active injection"]
  C -->|"a supporting evidence is lost"| E["support_degraded<br/>waiting for recheck"]
  C -->|"falsified inside the scope"| F["retired<br/>only history and the counterexample remain"]
  C -->|"only a sub-scope fails"| G["narrowed active<br/>use only the narrowed scope"]
  D -->|"new evidence + P2"| C
  E -->|"new evidence + P2"| C
  F -->|"restore event + P2"| C
```

## ② Goals / non-goals

### Goals

- Give experience a stable `entry_id`, a source and evidence citation, an exact applicable range, a verification time, a counterexample, a replacement relation, and a lifecycle state, while still reading the existing Markdown and `[harness <key>]`.
- From a falsified parent claim or a sub-proposition, find every derived experience in reverse. Inside a run, later injection can be stopped. At repository level, a person can correct, narrow, replace, or retire after review.
- State the migration rules for the same target across runs, and across task/dtype/protocol/target/model/effort. By default the original proposition's range is not widened.
- Separate active, candidate, and archive. Establish an entry-count / UTF-8 byte budget, deterministic queueing, and a complete frozen manifest, so that knowledge does not crowd out the current score and the failure feedback.
- First deliver a strictly read-only quality report, then deliver human-reviewed labeling and exit, and only then evaluate any automatic write.

### Non-goals

- Do not redo evidence signatures and evidence grading (plan-04), the review rubric and proposition-semantics judging (plan-05), the trust lifecycle (plan-03), effect experiments (plan-02), injection and the sandbox (plan-06), or the evaluation correctness gate (plan-01).
- Do not treat `Confidence`, `useful`, a repeat count, or quorum as an eternal truth. Do not promise that the experience library will speed search up. An effect judgment goes only through the plan-02 interface.
- Do not rewrite `feedback.jsonl`. Do not apply/commit/push automatically. Do not automatically delete shared experience, a skill, an audit, or an original run. Do not do a GPU/paid recheck by default.

## ③ Evidence of the current state

### 3.1 Channels, write permission, and the ability to exit

| Channel | Who can write, who can change | Who can delete / how it expires | Current range and the gap |
| --- | --- | --- | --- |
| `peer_tips` | The kernel-writing agent writes `FEEDBACK.md`. The host parses it into this run's log | The original log is append-only. An unverified/downgraded premise leaves injection after two sessions | Reads only this run (`taic/agent_feedback.py:281-374`). But after the same digest was once verified, a later downgraded copy does not retract it, and this place does not consume a review verdict |
| P1 overlay | A structured proposal is written as an event by the host settle/review. A person can disable it | It expires when the run ends. `harness_control.json` can only turn the whole run off (`taic/harness.py:1006-1019`) | The read checks target/task/protocol (`taic/harness.py:1090-1149`). `active_until` is currently written `None`. There is no single-key retract (`taic/harness.py:924,981`) |
| target `experience.md` | The model can only propose. A person generates/applies a P2 patch, then local/commit | A person can edit it through Git, but the existing generator has no exit action | `candidate_patch` only appends `- [harness key] action`. The key implicitly binds a scope, but the body has no explicit scope, counterexample, or recheck metadata (`taic/harness.py:1172-1207`; `targets/apple-m4-max/experience.md:99`) |
| `device.md`, backend skills, `taic-tools` | Changed by a person/P2. A shared prompt/skill is not inside the default experience patch (`taic/harness.py:1182-1185`) | Only a person can make the repository change. There is no per-item lifecycle | `device.md` stores current device facts. Skills store the language, the diagnosis, and the measurement procedure. `backends/metal/skills/profiler_evidence.md:3` has only a prose supersedes. There is no machine relation |
| observe claims/review | The agent provides the original text. Review appends `feedback_review.json` history | A parser rebuild or a run retirement can delete a derived claim and leave a tombstone (`observe/feedback.py:224-260,555-650`) | `feedback_claim_removed` is not an experience tombstone. The original feedback is archived with the run. It is not deleted on its own (`docs/代理反馈.md:224-228`) |
| Optional measured-pair index | An offline program generates JSON from candidate reports. It is read only when explicitly configured | Rebuilding the index is not a human knowledge exit | A candidate `ok/speedup` co-occurring with a static feature is not confirmation or causation. It aggregates only by `(bound, feature)`. It lacks a complete scope and a source edge (`taic/experience.py:59-105,130-178`). After it is enabled it also explicitly excludes same-task samples (`taic/orchestrator.py:2877`) |

### 3.2 Entry quality and overlapping duties

- A handwritten experience section already has `Keywords/Confidence/来源/本机实测/边界/反例`. It is a good base for migration (`targets/apple-m4-max/experience.md:6-18`). But the `[harness]` bullet at the end does not have these fields, and the existing tests also do not require protocol/model/effort, first/latest verification, or a replacement relation (`tests/shared/test_wiki_experience.py:33-60`).
- The file header says `reported` does not enter the prompt (`targets/apple-m4-max/experience.md:6-7`). The test comment admits there is no retrieval enforcement. It only checks that the body carries the unverified wording (`tests/shared/test_wiki_experience.py:62-71`). Staging copies the whole `experience.md` (`taic/kernel_agent.py:856-873`). This is a structural gap. A specific contamination event is not claimed to have happened.
- `targets/apple-m4-max/device.md:13-14` and `targets/apple-m4-max/experience.md:70-88` repeat the threadgroup cap/residency conclusion. Peer tips, the overlay, and experience may all talk about the same pitfall. Duties should be fixed as: peer is this run's tactical handoff, overlay is a trial already released in this run, experience is on-machine experience with a scope, device is the current device-fact projection, and skills are reusable procedure/language references.
- The truth standard of the two pipelines stays split by the existing architecture (`docs/可信harness/架构与理论.md:87-128`). A premise's `verified/unverified/downgraded`, a review's `adopted/done/refuted`, and the experience lifecycle are three different axes. They cannot cover one another (`docs/代理反馈.md:80-118`).
- A tool or middleware change should land as a code P2 with host acceptance, rather than another long-term piece of prose. One-off wording stays in the run by default. AHE attributes the main gain to tools/middleware/long-term memory rather than system-prompt prose. That is only an external motive for this route (`docs/可信harness/papers/导读.md`).
- `prior` is an exact digest query of the same task/target. `similar` only gives a pending human-review hint (`docs/代理反馈.md:139-141`). `query suggestions` groups by digest, and a link represents only one representative record (`observe/suggestions.py:173-183,240-278`). None of the three can be taken directly as proof of a merge or a migration.

## ④ Suggested model of a knowledge entry

The entry path is fixed: the original text first keeps the complete claim key. Free text only lists candidates through `free_text_suggestions`. `convert_feedback` becomes structured only after a person `confirm=True`, and it keeps the original author and the conversion chain (`taic/harness.py:1433-1645`). Only then does a draft/P2 patch form from the evidence and review conclusion of plan-04/05. It becomes active experience only after a person applies it. An active run overlay is not an active repository experience. Free text cannot enter the library directly.

`experience.md` remains the human-readable current projection. Lifecycle events are only appended to a separate ledger. A SQLite/retrieval index is always a rebuildable derivative, continuing the principle that original facts and the index are separate (`docs/架构/数据层.md:9,29`). Each entry contains at least:

| Field | Meaning and constraint |
| --- | --- |
| `entry_id`, `revision`, `content_sha256` | The id is assigned once by the host and does not change with the body (not reused, not rewritten). A body correction increments revision. The hash is for checking. A similar text must not claim the identity. `proposal_key` is only a recomputable derived index. It is not the identity |
| `kind`, `statement/action`, `delivery` | Distinguish device fact, measured heuristic, workflow, and reference. This decides whether it is delivered to experience/device/skill/archive. It cannot be mixed into a tip |
| `artifact/composition` (later; this batch does not implement it) | A reusable tool/skill/memory/workflow is identified by an immutable `artifact_id@version`, a content SHA, an entrypoint/interface, a config schema, dependencies, and a compatibility range. A composition separately fixes the workflow SHA, the exact version, and the alias/config. Pure prose is `not_applicable` |
| `source_refs` | Keep the complete `run_id#seq#digest`, the parent key of a sub-proposition plus `text_sha256`, `proposal_key`, the report/patch/`change_ref`, and the author. A digest or a proposal key alone is not enough |
| `derivation` | A new entry distilled from a trace keeps the location, the content SHA, and the analyzer version of `raw_trace → normalized_trace → analysis_report → statement`. An aggregate report does not count as extra independent support. When the original text cannot be traced back, it may only be a draft |
| `evidence_refs` | Cite plan-04's `evidence_level/binding_status/freshness`. This plan only consumes them. It does not invent another rank or signature |
| `scope` | Explicit target/task/dtype/size/protocol/model/effort. Also record the backend/task fingerprint and the necessary compiler/runtime/library/calibration version or an execution-manifest citation. `unknown`, `not_applicable`, and a human-declared general range are three ways. An empty value is never equal to `*` |
| `environment_dependencies` | Record, item by item, the environment constants, the implicit assumptions, and the source of the runtime/destination config. A `general` label cannot replace that list or turn unknown into general |
| `first_verified_at`, `last_verified_at` | Take the actual verification time of the supporting evidence. Reading, copying, review, or changing a label does not refresh it. `last_reviewed_at` is stored separately |
| `counterexamples` | Each one carries a scope, an evidence citation, and an observation time. Distinguish "falsified inside the scope", "a boundary outside the scope", and "only one support is weakened" |
| `relations` | `supersedes/superseded_by/narrows/derived_from/contradicts`. A cross-target migration uses `derived_from`. The new entry does not erase a valid conclusion of the old target |
| `lifecycle` | `draft/active/stale/support_degraded/retired` plus reason/actor/time. Evidence strength and the active state must not be inferred from each other |
| `render` | A short body, Keywords, a priority, and the actual rendered bytes. Long evidence stays behind a link. It is not crowded into TASK together with the body |

Compatibility: an existing `##` section is read as `legacy`. A missing field is written `legacy_unknown`. A time or a scope is not invented. An old `Confidence=verified` cannot be mapped automatically to a high rank of plan-04. A legacy entry that has been human-reviewed may stay active under a transition policy, but it is marked `LEGACY_UNVERIFIED` and queued for recheck. `reported` maps to draft. Retired content does not enter active retrieval.

An existing `- [harness <key>] <action>` must still be a legal v0 entry. On migration, this kind of entry is assigned an opaque `entry_id`, and the key is recorded as its alias. **Do not let `entry_id` be derived from the key.** The reason: `proposal_key` hashes the normalized action (`taic/harness.py:219-233`). Any revision that rewrites the action changes the key. If the id followed the key, the two meanings "the id is stable" and "a rewrite is a new entry" would hold at the same time and contradict each other. When the action is rewritten, the source entry keeps the original id and increments revision. The new key is recorded as an alias. `supersedes` connects the old key. Proposal/patch links of an old run do not break. Migration only generates a human-review patch and an id map. It does not silently rewrite history in bulk.

The following artifact/composition, reuse library, and cross-domain composition are a later separate paper. They are not this batch's fields or acceptance:

A reusable library distinguishes "a retrievable version" from "this session's composition": a mutation only creates a new artifact candidate, and a recomposition only creates a new composition candidate. It can become active only after the offline interface, dependency, and configuration acceptance plus a named P2. A minibatch improvement or library reuse in a paper is not this repository's admission gate. **Do not turn the argument around and treat the lifecycle mechanism as a source of benefit**: in PluginRSI §4.4 Table 4, giving the baseline only a plugin library, the held-out on three solvers is +1 / −2 / −3 (Kimi 63.00→64.00, GPT 60.00→58.00, GLM 59.00→56.00). **In that ablation the benefit is limited and inconsistent across solvers.** Plugin mutation and harness recomposition each contribute clearly (after removal, 69.00→57.00 / 59.00). The reuse speedup of §4.5 is not overturned by this table, but its later optimization runs on the held-out 100 tasks (App. E p.16). It is not clean held-out evidence. This page's `entry_id`/revision/exit/budget is a fixed cost paid so that knowledge can be audited, corrected, and reduced. The expected return is "wrong knowledge can be found and retracted", not search getting faster.

A composition must enumerate the artifacts actually selected. available/active is not selected. Every active artifact in the library must not be stacked automatically. Changing the selection, the alias/config, or the workflow produces a new composition revision. The original version and the original composition remain auditable.

## ⑤ Correction and deletion

1. **Discovery.** A human-reviewed `refuted`, a new counterexample, an evidence hash/product becoming invalid, a protocol or dependency version change, a repeat audit, and an empty-placeholder tombstone all only generate an impact report first. A model's self-report of "already overturned" is not itself a deletion authorization.
2. **Reverse location.** Use the complete claim key in `source_refs`, the sub-proposition text hash, and `evidence_refs`, plus the exact version edge from artifact to composition, to look up dependencies. `proposal_key` is only a secondary index. A multi-proposition premise connects only the affected sub-proposition to the corresponding experience. The parent digest must not be used to judge all of them false (`observe/feedback.py:337-365`; `docs/代理反馈.md:137`).
3. **Judge the impact.** The same proposition, with the counterexample inside the declared scope, is listed as a retire candidate. Losing only one piece of supporting evidence is marked `support_degraded`. A counterexample that covers only a sub-scope proposes a narrowed revision. A counterexample outside the scope only adds a boundary. It does not delete the original conclusion by mistake.
4. **A placeholder tombstone is not the same as falsification.** fbv4 excludes an empty placeholder and writes an `fbv4 empty placeholder` tombstone on the old record (`observe/feedback.py:514-552,623-640`). If an experience source points at such a claim, mark provenance suspect and send it to human review. When a tombstone has only status/reason, the original proposition cannot be inferred to be false (`docs/可信harness/架构与理论.md:418`).
5. **Expiry / recheck triggers.** A change of protocol, task fingerprint, dtype/size, target/backend/calibration, or compiler or library version makes the corresponding entry stale/out-of-scope. A model/effort/prompt change affects only the workflow tips that depend on them. A missing evidence file or a SHA that does not match is downgraded to unverifiable. If a time threshold is needed, a person must configure it per class. This page does not invent a uniform number of days.
6. **In-run retraction.** Save the retraction evidence under the complete claim key, then retract the corresponding peer group by the same run's digest plus scope, correcting "once verified, stuck forever". Original text from which the affected sub-proposition cannot be split out may stop injection of the whole item, but other sub-propositions are not judged false because of that. An overlay appends a `retract` by proposal key and fills `active_until`. Other keys are unaffected. The original JSONL is not changed. Disabling the whole run remains the emergency means.
7. **A repository deletion must be P2 plus a named human review.** A code agent may draft a correction/retirement patch. It cannot approve it. First preview, an offline test that covers the lifecycle, and the diff, then a person applies locally, and later the commit backfills `change_ref`. Stopping retrieval/injection can be a deterministic narrowing. Physically deleting the active body and a shared skill must not be executed automatically. Trust handling after a prompt-fingerprint change is handed to plan-03. Wrong text must not be kept in order to avoid a re-sign.
8. **An in-flight run does not write back frozen guidance.** A repository retirement only guarantees that a new run uses the new active view. A person appends a `guidance_tainted` audit mark to an old run. The frozen body is not changed. If the error must stop being consumed immediately, a person stops that run. Opening another run after the correction is "needs human authorization". A corrective overlay must not impersonate a deletion, and `agent_guidance` must not be changed quietly.
9. **Tombstones and history.** Add an append-only `targets/<id>/experience_events.jsonl`, recording entry/revision/content SHA, retire/narrow/supersede/restore, the reason, the source and the counterexample, the operator, and the patch SHA/change_ref. The retired full text moves to `targets/<id>/experience-archive.md`, which is not injected. The active file does not pile up tombstones. Do not reuse `feedback_claim_removed`, whose meaning is different.
10. **Recheck.** By default only an offline citation/hash check. A real Metal probe, a search, or a paid review is "needs human authorization". A new recheck only appends evidence and updates `last_verified_at` through a P2. A restore also adds an event. An old counterexample is never erased.

A revision patch must carry `base_entry_id`, `base_revision`, and `base_content_sha256`. If the base version does not match before apply, it fails. The result adds another revision and appends an event, so that concurrent narrow/restore/retire do not overwrite one another. Adding or deleting an already registered key takes a separate `rekey` event (old key → new key, the same entry plus revision, with the reason and the approver required). Two entries claiming the same key are a conflict. They must be human-reviewed. A later write must not overwrite. A pairwise preference of adjacent revisions is kept only as an evidence citation with a scope. It cannot be the sole basis of retire/restore. "A regression was not predicted" also does not clear a counterexample.

The impact of retiring an artifact propagates along the exact version edge: a new run must not select a composition that cites it. The impact report lists the dependent ids. Retire/re-pin of a repository composition still goes through a named P2. The old manifest, the package body, and the events are all kept.

## ⑥ Migration rules

The default rule is: **run-level content is not migrated; repository active content is reused only inside the declared scope; a human migration creates a destination-scoped new entry and does not widen the source entry.** Source evidence covers only the original hardware, task, and execution conditions. Writing relevance as a general fact without a destination recheck amplifies distribution drift and shared bias. A same-named task, the same roofline bound, a similar sentence, or an `@variant` base name is not applicability evidence. The existing measured-pair `exclude_task` is only cross-task recall. It is not a migration allowlist.

| Migration | Default | Material a human migration needs |
| --- | --- | --- |
| Same target, same task/dtype/protocol, across runs | Active repository experience may be read by scope. peer/overlay is not copied | The source entry, evidence that is not stale, and a match to the current scope. An old P1 event is not promoted into knowledge on the side |
| Same target, across task or size | A task-specialized conclusion is not migrated | Source evidence, the destination task fingerprint, an applicability analysis, and a counterexample check. A performance proposition also needs a host-bound measurement of the destination scene (if a GPU is needed, "needs human authorization"), then a named P2 |
| Across dtype or protocol | Not migrated | Compatibility of the new scope, and a measurement/reproduction record (if a GPU is needed, "needs human authorization"). A different protocol means they cannot be compared directly. It does not mean the original conclusion is automatically false |
| Same task, across target/backend | Not migrated, and peaks and fixed ratios in particular are not copied | The source entry, the destination device/backend attributes, destination evidence of the same task/dtype/protocol, and the boundary. A device remeasurement is "needs human authorization" |
| Across model/effort | A model-related workflow tip is not migrated. A hardware fact does not expire automatically because the author changed | Separate the author from the proposition's scope. A hardware proposition must be independent of the original model. A model-related suggestion must have a reproduction on the destination model/effort. An effect claim is handed to plan-02 |
| Tool/middleware/frozen document, across model families | It may only be a candidate. It is not marked general automatically | A versioned artifact, host offline acceptance, and a destination-environment compatibility record. AHE's cross-family result is not a pass for this repository |

`general/environment` is only a retrieval and placement label. A re-scope patch must list `environment_dependencies`: generalize may create a destination-scoped new entry only after the environment dependencies have been removed or parameterized, the source-scope offline regression passes, and the destination-scope evidence and the named P2 are both in place. Localize proposes a narrowed revision / environment override. Both only produce a human-review patch. They never apply/promote automatically, and they do not change the source scope or the history.

An artifact migration must also accept the destination composition's interface, configuration, and dependencies. One artifact having been active does not mean its composition can be reused. Cross-model / cross-benchmark reports of PluginRSI, Harmony, and AHE may be only an external `source_ref`. They must never replace destination evidence.

An `unknown` scope cannot cross a boundary at all. `reported` can enter only the destination's draft/human queue. A migration event saves `source_entry_id`, the old and new scope, the destination evidence, and the approver. The source entry is not deleted and is not rewritten as global. Restating the same old note many times from different runs also does not constitute independent destination evidence.

## ⑦ Reduction and readability

- **Split the library before retrieval.** active holds only the short entries that are usable now. draft/stale enter only the human-review queue. retired and long evidence enter the archive. staging, `SkillIndex`, and the outline read only active. The machine enforces that `reported` does not enter the prompt, rather than relying on the body to declare it.
- **Dedup has three levels.** The same entry/revision may be folded deterministically in a derived view. The same normalized statement/action plus the complete scope only generates a merge candidate. A topic, a keyword, or an embedding similarity can only be queued. A human-reviewed merge must keep every source, every counterexample, and the narrower boundary. An unfavorable measurement cannot be picked out (`docs/可信harness/架构与理论.md:402`).
- **A contradiction is not merged into an average truth.** Express the disagreement with sub-propositions, scope, and `contradicts/narrows`. An LLM must not automatically summarize several numbers, and a higher repeat count must not override a newer counterexample.
- **Three budget levels.** Each entry's `max_entry_bytes`, each target's active `max_entries/max_active_bytes`, and each session's `task_knowledge_bytes` must all be finite configuration, counted in actual UTF-8 rendered bytes. The concrete numbers are proposed by Phase 0's current distribution and the TASK golden, and frozen by human review in Phase 3. This page does not prewrite a number with no basis. A new selector that is not configured must not inject new experience automatically.
- **The candidate library cannot accept without a limit either.** Each target adds a finite `max_candidate_entries/max_candidate_bytes`, queued deterministically by `(entry_id, revision, content_sha256)`. Over the limit, an item only enters a backlog that is not injected, and a human-review report is emitted. It is not promoted to active automatically, and the original proposal, candidate, archive, or event is not deleted. The numbers are frozen together with the three budget levels. A historical snapshot continues to dedup by content address.
- **Budgets are not borrowed from each other.** The existing TASK cap is implemented as 12,000 bytes (`taic/kernel_agent.py:55,608-621`). The overlay is first limited to 1800 characters, and inside TASK it is cut again at 1800 bytes (`taic/harness.py:86,1124-1149`; `taic/kernel_agent.py:621`). The peer section is cut separately at 1500 bytes. Background experience cannot crowd out the required contract, the current seed/score, and the failure feedback.
- **Do not look only at TASK.** `WIKI_DOCS` merges experience into `SkillIndex`. When tools are off, `full_text()` also enters the system prompt directly (`taic/prompts.py:17,132-138`). The budget report must cover the system prompt, the frozen workspace reading, and TASK separately. The same knowledge must not dodge the cap by changing channels.
- **Queue inside the knowledge.** A current counterexample / safety boundary of an exact scope comes first, then this run's active overlay and unexpired peer, then active experience of an exact scope, and last the general background. Filter by scope/lifecycle first, then sort deterministically by evidence checkability, latest verification, and byte count. A repeat count is not a truth weight.
- **Take or drop a whole entry.** Over the limit, drop a whole low-priority entry. Do not truncate in the middle of a sentence. The manifest and the TASK omission note record the omitted entry id and the reason. The current overlay already stops by whole line, but it does not list the cut entries one by one (`docs/代理反馈.md:216`). The new report has to add that auditability.
- **Retrieval also reduces.** `SkillIndex` currently retrieves by second-level sections and the Keyword surface (`taic/tools.py:43-57,99-129`). Build the index only for active, and take scope/counterexamples into the labels. The archive does not take part in the default Top-K, so that "delete the wrong one" is not retrieved back.
- **A freeze must be able to restore the body.** An existing run copies device/experience/reference and records the hash, but `SKILL.md` stays at the load location and only the hash is recorded (`taic/orchestrator.py:965-989`). A hash can discover drift. It cannot restore the content by itself. The new manifest should record the source path, content SHA, byte count, entry/revision, selector version, omitted items, and git status of every file actually delivered, and it should save a content-addressed snapshot of each body, including backend skills and `taic-tools`.
- **A golden proves the freeze.** The same frozen input must yield a byte-identical active document, skill copy, and TASK knowledge section. Changing the repository after launch does not affect an old run. Only a new run produces a new manifest. Follow the existing direction of `system_prompt.txt` and of resume reading the old system (`taic/orchestrator.py:960-961,1167-1168`). The golden is committed together with the generating code, and the reason for re-recording is written down (`tests/README.md:132-154`).

## ⑧ Phased steps

1. **Phase 0 (this batch): a read-only inventory.** Count the entries, UTF-8 bytes, source/scope/evidence gaps, bare harness bullets, and the actual staging/TASK render of each channel. Write only to stdout. Do not change the run/repo/SQLite.
2. **Phase 1 (this batch): three minimal behaviors.** Assign an opaque `entry_id` to an old entry and keep the key alias. Implement a single-key retract. Keep `reported`/stale/retired out of staging, the outline, or TASK. First shadow-compare the old and new delivery, then a person enables it.
3. **A later separate paper. This phase does not implement it.** artifact/composition, cross-target migration, full wiring of the candidate/three-level budget, automatic write/delete, and a real recheck. Open them separately after the inventory proves the entries have grown.

## ⑨ Acceptance criteria

This batch accepts only the inventory and the three minimal behaviors:

- A rich legacy entry and a bare `[harness]` round-trip as readable. `entry_id` is not rewritten when the action/proposal key changes. Both the old and the new key can return to the same revision chain. A conflict enters human review.
- After a single-key retract of peer/overlay, it is no longer injected, and other keys are unaffected. The original JSONL is unchanged. It is not visible across run/target/task/protocol.
- `reported`/stale/retired do not enter staging, the outline, or TASK. A missing field stays unknown. The original audit is not deleted.
- The audit leaves the file hash unchanged before and after on a temporary copy. It does not send a model, does not occupy a GPU, and does not refresh the index.

```bash
# existing regression and the tests added by this batch (runnable only after the new files are implemented)
uv run pytest -q -n 0 tests/shared/test_experience_lifecycle.py tests/shared/test_experience_guidance.py
uv run pytest -q -n 0 tests/shared/test_agent_feedback.py tests/shared/test_harness.py tests/shared/test_wiki_experience.py
# after this batch is implemented: uv run python -m taic.cli experience audit --repo . --json --no-index-refresh
```

artifact/composition, a complex migration, the candidate budget, a real Metal staging/golden, and automatic writing are later acceptance. They are not listed in this batch's commands. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

## ⑩ Risks, rollback, boundaries, and references

| Risk | Defense and rollback |
| --- | --- |
| A wrong counterexample causes a mistaken deletion, or a scope that is too narrow makes the knowledge unusable | Impact report first, a human-reviewed P2, archive plus the event ledger. Restoring an old revision uses a new restore event. The counterexample is not rewritten |
| A legacy migration invents evidence, or double-written metadata drifts | A missing field is marked unknown. The Markdown current projection and the event ledger are checked for consistency. SQLite can be rebuilt. What has not entered the library only turns the new renderer off. What has entered uses a reverse P2 patch to restore the previous revision. Events are not deleted |
| The budget hides a key counterexample, or the snapshot volume swells | An exact-scope counterexample comes first, and an omitted id is auditable. Body snapshots are deduped. The archive does not enter the prompt. An old run is not rewritten |
| Old experience keeps confirming itself, or a migration creates a shared bias | A restatement does not increase independence. The source and the counterexample are shown together. Effect and cross-domain conclusions are handed separately to plan-05/02. They are not solved by automatic down-weighting |

Boundaries: plan-01 owns evaluation semantics; plan-02 owns effect and migration experiments; plan-03 owns who can authorize; plan-04 owns evidence source, binding, freshness, and signatures; plan-05 owns whether a review and a refuted hold; plan-06 owns untrusted content and execution safety. This plan owns only experience identity, dependencies, scope, exit, migration, reduction, and frozen reproduction.

## Appendix: literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers have been reproduced in this repository.

| Date | Where it lands | Evidence file |
| --- | --- | --- |
| 2026-10-25 | The body rules and boundaries that correspond to the literature | `2609.32423_pluginrsi.pdf`, `2610.15150_harmony-harness-multiobjective.pdf`, `2607.15524_recursive-harness-self-improvement.pdf`, `2604.25850_agentic-harness-engineering.pdf` |
| 2026-10-26 | The current decision, the phases, acceptance, and which plan owns what | `审核意见-plan-01至09.md` |
