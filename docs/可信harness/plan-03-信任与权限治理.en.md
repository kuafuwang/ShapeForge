[English](plan-03-信任与权限治理.en.md) | [简体中文](plan-03-信任与权限治理.md)

# Plan 03: trust and permission governance — identity, monotonic convergence, and the authorization lifecycle

This article only plans trust identity, permission decisions, and authorization operations. It does not change the current switches, does not call a paid model, and does not run a GPU. The core principle is: **permission can only be narrowed automatically. Any widening, or any change that cannot be compared, must be approved by a named person. unknown is never let through automatically.**

## Flow at a glance

The **trust register** answers only “who may automatically do what, in which scope”; it is not a model score and does not replace a proposal's evidence gates. A **grant** is a person's record of one concrete authorization.

```mermaid
flowchart TD
  P["Proposal or permission change"] --> I["Pin the raw identity, target/task, and scope"]
  I --> C{"trust.check<br/>status, identity, scope, protocol, fingerprint, expiry"}
  C -->|"Any mismatch"| D["Refuse automatic release<br/>keep the per-dimension reason"]
  C -->|"Pass"| Q{"Which capability is requested?"}
  Q -->|"P1 active"| E["Proposal evidence, two sources, and other gates still apply"]
  Q -->|"P2 repository change"| H["A person reviews diff and tests<br/>a grant does not include apply/commit/push"]
  Q -->|"Widening or incomparable"| N["A separate named approval is required"]
```

## Current decision

- **This batch only does**: a read-only `--explain`, listing the actual rejection reason dimension by dimension for status/target/task/provider/model/effort/scope/expiry/protocol/prompt, and covering the four identity strings and the three conv2d-only grants.
- **Inputs**: `taic.toml`, `targets/<id>/trust.toml` and the audit, `AGENTS.md`, and the current trust/committee implementation.
- **This batch does not do**: an alias table, a v2 generation/policy digest, wiring `control_plane_change`, automatic recovery, or any widening of permission. Until approved, the current identity continues to reject. Whether to move the knowledge base out of the prompt fingerprint, and whether to widen authorization from task to target, are both widenings that need a separate named decision. They cannot be done in passing.
- **Completion product**: a diagnostic report and an offline fixture that do not refresh the index and do not change the registry. §⑥ is the only body text for trust state transitions.
- **Where failure goes**: read `logs/pytest/triage/triage_summary.md` and the handoff first. Before `--explain` and the new tests are implemented, they must not be written as existing commands.

## Current code check (2026-10-27; the path list and the fingerprint sentence were corrected on 2026-11-03 according to a decision already made. The other sentences were not reread this round. They are for review and are not implemented)

- `--explain` is still a read-only command in the plan. It must not be written as already existing. First do the per-dimension rejection reasons for status/target/task/provider/model/effort/scope/expiry/protocol/prompt. Do not repair identity automatically.
- The four identity strings and the three conv2d-only grants are for diagnosis only. Whether `kimi-code` and `moonshot`, and the two model strings, are the same deployment is still unverified. Name similarity must not be used to authorize.
- `tasks/` is already forbidden by `code_agent.forbidden_path` (`taic/code_agent.py:161`), so a P2 scoring-material patch does not add it again. `SECURITY_CRITICAL` already contains `tcenv/taskcontract/`, `tcenv/opspec/`, `tcenv/task.py`, and `tcenv/distributions.py` (the patch is in plan-06). `report.py` / `taic/parse.py` / `taic/evidence.py` are reviewed by role. They are not cut with one stroke. This plan still does not change these paths, and it does not implement `--explain`.
- Humanize, CANNBot-CAKE, AKG, and the like can only help explain a boundary. They cannot replace `trust.check`, and they cannot make `skill_version`, a reviewer, or a model grade into a new automatic authorization basis.

## ① Angle and questions

Trust is not model reputation. It is a capability delegation that can expire, be paused, be revoked, and be audited (`docs/可信harness/架构与理论.md:228-256`). This plan answers three questions:

- **Identity**: when the provider/model name in the configuration changes, how to avoid both a silent failure of P1 and a mistaken authorization from a fuzzy alias.
- **Policy**: how to write P0/P1/P2, never-auto, and run control as monotonic permission rules that a machine can decide, rather than depending only on convention.
- **Lifecycle**: what evidence grant, re-sign, expiry, automatic pause, and human recovery each need, and how to reduce the operational burden of repeated re-signing and mistaken pauses.

The invariant is: trust is only a necessary condition for taking effect automatically. It does not replace proposal structure, evidence, dual source, or independent review. P2's propose also does not include apply/commit/push.

## ② Goals / non-goals

### Goals

- Build an identity model that keeps the original string, resolves to a canonical identity, and carries a policy version, and make grant, check, statistics, and quorum use the same resolution result.
- Use allow-set inclusion to decide "narrow / widen / incomparable," and emit a stable rejection reason and a policy digest for every automatic decision.
- Separate the registry's persistent state from the effective eligibility at a moment, and fill in the evidence, expiry, recovery, and audit fields.
- Do the read-only diagnosis and the migration dry-run first, then pure policy tests, and wire any behavior change only at the end.

### Non-goals

- It does not prove that two remote models actually have the same weights, the same route, or the same behavior. It does not discover aliases automatically, and it does not authorize from name similarity.
- It does not design evidence signatures, review quality, injection/sandbox, or a harness effect experiment. Those belong to plan-04, 05, 06, and 02 respectively.
- It does not by default adjust the pause thresholds of 8 claims / 2 runs / 25%. It does not by default turn on `harness_auto`. It does not add automatic apply, commit, or push.

## ③ Current evidence

- The current configuration is `harness_auto=false`, `harness_shadow=true`, and `harness_review=false` (`[search]` in `taic.toml`). So the default has not turned on automatic settle, and it does not call a reviewer automatically. The identity problem below is a real gap before enabling P1. It does not claim an existing online loss.
- **Authorization granularity is also an independent decision.** All three grants cover only `conv2d`, so on other tasks P1 stays off forever under the current state. It should be written explicitly as "P1 is currently only a conv2d experiment." Widening task to target cannot be treated as a side effect of fixing a name. Widening is an expansion and must open a separate named approval.
- **The configuration and the grants are still different literals**: second in `taic.toml` and the Search section of `AGENTS.md` are both `kimi-code` / `k3.1-pro`. The grants are another set: `moonshot/kimi-k3.1-pro` and `moonshot/kimi-k3`, plus `deepseek/deepseek-flash`. The task of all three grants is `conv2d` (`targets/apple-m4-max/trust.toml`). `trust.is_trusted('apple-m4-max', task='conv2d', provider='kimi-code', model='k3.1-pro', effort='high', scope='overlay:tip')` matches no active grant. Whether `kimi-code` and `moonshot`, and the two model strings, are the same deployment is still **unverified**. No alias is made before approval.
- **There is more than one rejection dimension, and the order has priority.** `check` compares in order status → target → **task** → provider/model/effort → scope → expiry → protocol → prompt (`taic/trust.py:569-592`). Reproducing it on conv2d yields `trust is for another provider/model/effort`, while on any non-conv2d task (for example the paper preset's `flash_attention`) the first mismatch is `trust is for another task`, even if the provider has already been changed to `moonshot`. The reason is that the `task` of all three grants is `conv2d` (`targets/apple-m4-max/trust.toml:6,23,40`). So "renaming fixes it" holds only for conv2d. Other tasks need a new grant on the task dimension. That is a widening. An alias cannot stand in for it.
- This is not an over-grant. It is a fail-closed silent unavailability produced by literal comparison. `check` compares provider/model/effort exactly (`taic/trust.py:576-577`). `is_trusted` then drops the per-grant reason and returns only `no active grant` (`taic/trust.py:595-625`). **Unverified**: whether `kimi-code` and `moonshot`, and the two model strings, represent the same deployment cannot be inferred from the names.
- Committee configuration only checks non-empty and `strip`, then puts the original string into `Member` and `run_config` (`taic/committees.py:73-86,198-202,237`). There is no canonical identity or alias layer.
- The scopes of the three existing grants are all `overlay:tip + overlay:premise`, protocol 3, and `prompt_sha1=aa71abd3…`, and at review time that aggregate fingerprint still equals `trust.current_prompt_sha1()`. At the same time `evidence_run=""` and `expires_at=0.0` (`targets/apple-m4-max/trust.toml:4-52`). So `status=active` in the file is not the same as already having evidence, not being expired, and being valid for the current identity.
- The field name `prompt_sha1` is historically misleading: the implementation actually hashes, with SHA-256 and section by section, the labels, the prompt-function source, the template constants, and the global/target/backend documents (`taic/trust.py:77-99,172-199`). Non-prompt code in the same module no longer triggers a re-sign. **That includes `experience.md`, `device.md`, the backend skills, and `taic-tools/SKILL.md`**, so one experience promotion or ID migration also makes an existing grant a stale prompt. An old grant saves only the aggregate value. It cannot be reliably decomposed afterwards into which section changed. Whether to move the knowledge base out of the fingerprint is a widening of permission and needs a separate named decision.
- scope is a closed set, but `propose:skill/propose:task_wording` may only be registered. There is no path for them to take effect automatically (`taic/trust.py:30`; `taic/harness.py:303-305`). Any mismatch of scope, status, expiry, protocol, or prompt is a rejection (`taic/trust.py:569-592`).
- The API of `harness_control.json` rejects `disabled=false` and allows only closing (`taic/harness.py:1006-1027`). But the generic JSON reader turns both missing and corrupt into `None` (`taic/control.py:93-105`), and `_overlay_disabled` treats that as not disabled (`taic/harness.py:996-1003`). Later work should distinguish "there was no control file" from "the file exists but cannot be parsed."
- `sync_trust_status` automatically suspends when there are at least 8 reviewed claims, at least 2 runs, and a confirmed-refuted rate of at least 25% (`taic/harness.py:1030-1043,1054-1085`). Among the current 201 human claims, both `status=rejected` and `verification=refuted` are 0, so the input of automatic pause is currently zero. That valve cannot be treated as a safety net already in effect, and the threshold is not tuned first. SQL aggregates only by target/task/provider/model. It does not slice by effort, prompt, protocol, or grant generation. The `prompt_sha1` parameter does not participate either. An index that has not caught up lags (`docs/可信harness/实现交接.md:138`).
- The CLI grant allows a default `--by=cli`, an empty reason, and an empty evidence-run. status only prints the registry. metrics refreshes the derived index first (`taic/cli.py:858-899,1363-1389`). A strictly read-only report cannot directly reuse the metrics path that writes the index.
- Existing tests already cover scope/prompt/protocol/expiry, exact revocation, and fingerprint composition (`tests/shared/test_trust.py:13-278`), but they do not cover alias migration, a policy difference set, grant generation, and the recovery flow.

## ③.1 Graded delegation and the review fingerprint (discussion conclusion of 2026-10-26)

- **Model ability is not authorization.** If roles are graded in the future, it can only be a restricted delegation of `role + provider/model/version/effort + target/task + scope + expiry`. Adding a role scope or a deployment-version dimension is a named widening. The current `SCOPES` has no reviewer role. A grant has no deployment version. `overlay:tip` cannot be renamed into a classification/review authorization.
- **The review control plane also has to be bound to a version.** Neither `overlay_text` nor `build_review_prompt` is currently in `current_prompt_sha1` (the composition is in `taic/trust.py:77-95`). On 2026-11-02 it was decided to include the `overlay_text` function and its fixed title in the grant fingerprint. The overlay lines of each session are not included. `build_review_prompt` is not in that expansion table. It is not added this time. Inclusion is still a `control_plane_change`. It needs P2 human review and an allow-set diff. It is not implemented in this batch, and no old→new hash alias is made. After an approved deployment, old grants becoming stale is the narrowing effect. A later re-sign still needs a separate human review. The concrete boundary follows §③.1.1.

### ③.1.1 The fingerprint-expansion decision (2026-11-02, at the plan level, not implemented)

Human review has decided: **the fingerprint expands to "the code and templates that decide the delivered text," which is separate from the actual content of each session.** Include the selection/filter logic of `peer_tips_for` and `_PEER_HEADER`, `overlay_text` and its fixed title text, `workspace_prompt.render_remote_contract`, the IMPLEMENT prompt template of `code_agent`, the copy/filter policy of `stage_guidance`, `TASK_MAX_BYTES`, each block cap, and the injection order.

**Content that changes every session does not enter the grant fingerprint**: the peer_tips actually selected, the overlay lines in effect, the remote TASK bytes, the IMPLEMENT.md body, the actual bytes of each block, and `omitted` all enter each session's `prompt_surface_digest` and plan-08's delivery receipt. Hashing dynamic content into the grant would make trust stale every session. That is not a security strengthening. It is a system that cannot be used.

`experience.md`/`device.md`/skill documents **stay inside the fingerprint**. Whether to move them out is still an independent widening decision. This time does not touch it. For chat prompt surfaces that are no longer sent by kernel_once, first check one by one which `prompts.*` functions are still used before deciding to drop them. Do not delete by mistake.

A fingerprint change, the deletion of experience entry b413, and a rendering-wording correction **are merged into the same prompt-surface change and re-signed once** (the current baseline is `aa71abd3…`). The before/after allow-set diff is still given by the `control_plane_change` flow above. No old→new hash alias is made. An LLM is not used to judge that "the semantics did not change." The full boundary table is in [代码现状-2026-11-02.md](代码现状-2026-11-02.md) §9.1.
- **The knowledge-base boundary is unchanged.** Moving `experience.md`/`device.md` out of the fingerprint would widen the effective authorization and needs named approval. If review memory is allowed onto the path that takes effect, it must also be bound to a content snapshot. "The model remembers" cannot replace evidence. The implementation discussion of grading and a resident review belongs to plan-05.

Status on 2026-11-26: `_GLOBAL_TEXT_FILES` in `taic/trust.py` already includes the whole module `taic/situation_block.py` in the fingerprint, so the fixed title and the injection order already move `current_prompt_sha1`. What is still not included is the function body of `overlay_text`, `peer_tips_for`, and `stage_guidance`.

## ④ Identity-model scheme: canonicalization, aliases, and migration (v2 frozen)

Define the raw identity `R=(raw_provider, raw_model, raw_effort, raw_route)` and the canonical identity `C=(provider_id, model_id, effort_id, route_id)`. `raw_route` stores only a non-secret route/deployment/profile identifier from the host configuration. `unspecified` is not a wildcard. The suggested v2 authorization primary key is `K=(target_id, task, C)`. prompt, protocol, scopes, and expiry remain constraints on K. They cannot be dissolved by an alias. Each re-sign has its own monotonically increasing `grant_generation`, so statistics from different authorization periods are not mixed.

- **The original text stays traceable**: run, proposal, grant, and audit all keep R. C and the identity policy version/digest are host resolution results. A canonical id self-reported by the model is not adopted.
- **Identity resolution touches only identity. It does not touch task.** An alias table, effort/route normalization, and case handling can affect only the `provider/model/effort/route` 4-tuple. `target_id` and `task` always match exactly. An alias, a prefix, a synonymous task, or "the same kernel name" is not allowed to widen them. Adding a grant on the task dimension for an existing subject, or renaming a grant's task to match the current run, are both widenings and need an independent named approval.
- **Minimal canonicalization**: keep the existing trim of leading and trailing whitespace. Reject an empty string, a control character, and an illegal structure. Do not by default do case, Unicode, punctuation, version-suffix, or fuzzy normalization. An empty effort/route means only unspecified. It is not equal to high/off or any default route. An unknown effort/route is not a wildcard.
- **Exact aliases**: a human-maintained versioned mapping. A rule maps a complete R to a unique C. `*`, prefix/regex, an automatic transitive closure, and free combination of independent provider/model aliases are forbidden, so that an unapproved cross combination is not created.
- **Alias evidence**: each rule records `approved_by`, reason, evidence_run, the applicable context, and a policy digest. It declares only that authorization identities are equivalent inside this repository. It does not prove that the remote implementations are the same. The current Kimi case must be verified by a person first, then explicitly approved. The migrator cannot fill it in automatically.
- **The whole chain agrees**: trust check, metrics, pause statistics, and `distinct_models` all use the same C and policy version. Historical rows do not rewrite R. Merging aliases may reduce the number of independent authors and at the same time widen the match range of some grant. The whole settle allow-set must be evaluated, rather than looking only at `trust.check`.
- **v2 registry**: save K, an R example, `identity_policy`, generation, and a prompt manifest with an algorithm label. A stable id may be derived from K. generation distinguishes a re-grant. The lineage of the old id and the new id is written into an append-only audit.
- **Migration defaults to dry-run**: show, item by item, the old/new identity, the alias that hit, the effective allow-set difference, and missing evidence. When there is no alias, keep exact match. An old v1 row is read only by the old literal semantics. It does not become active automatically because an alias table was installed.
- **Human migration**: any new match is a widening. It needs a named approval per grant and an appended audit. A historical empty `evidence_run` must not be forged. `expires_at` must not be extended in passing. A conflict, a duplicate target, an unknown version, or an incomparable mapping is rejected outright.

This turns "a rename" into a visible item waiting for approval, and it does not let "looks similar" become an implicit authorization. When there is no alias, or resolution fails, it falls back to P0/the human queue, rather than an untrusted active.

## ⑤ Formalizing the permission policy: narrowing is automatic, widening needs a named approval

Following Progent, treat a host action as a finite capability set, and record a request as `x=(target,task,run,C,effort,prompt,protocol,scope,capability)`. The allow-set of policy P is `A(P)={x | allow(P,x)}`. P0/P1/P2 are not titles that must inherit in a total order. They are different capability sets. The never-auto set N constantly has `A(P)∩N=∅` for every automatic policy.

| Surface | Automatic capability ceiling | Explicitly not included |
| --- | --- | --- |
| P0 observe | Write this session's FEEDBACK, enter the human queue | An overlay, a repo patch taking effect |
| P1 shadow | Record a candidate that meets the existing threshold | Gaining injection rights because of shadow itself |
| P1 active | When the effective scope/grant and the other evidence gates all pass, inject only into later sessions of this run | Cross run/target/task, a repository write |
| P2 propose | Generate a skill/task_wording patch candidate | apply, commit, push, self-approval |
| Human P2 | apply/commit after a named person reviews the diff/tests | Transferring a person's approval to the model |
| never-auto | No automatic capability | The contract, ABI, tolerances, budget, price, acceptance, deleting the audit, git push, and automatically modifying provider/model/effort/route or the identity/approval rules are never unlocked by a grant |

`harness_shadow=true` also cannot be simplified into "it will never inject": the activation path of a single-source `reviewed_active` was removed by plan-05 on 2026-11-03 (only a comment remains at the end of `settle` in `taic/harness.py`. Historical rows are read only as evidence). What is still outside shadow now is the active bookkeeping of quorum/premise and the independent shadow bookkeeping of Route M (`taic/overlay_route_m.py`). Policy tests must model the three switches `harness_auto/harness_shadow/harness_review` and these paths together.

- For an update `P→P'`, it is an automatically acceptable narrowing only when it can be proved that `A(P')⊆A(P)` and the never-auto invariant still holds. A widening, an incomparable change, and a resolution failure all enter "needs a named approval or a rejection."
- Narrowing examples: active→suspended/revoked, shortening expiry, deleting a scope, disabling overlay, auto/review turning from on to off, quorum turning from active to shadow. revoke may still require a person to trigger it, but it will never widen permission because the trigger is an automatic system.
- Widening examples: a new grant (including a new grant that adds `task`, `target`, or scope for an existing subject), restoring active, adding a scope, extending expiry, restoring eligibility after rebinding a new prompt/protocol, adding an alias match, auto/review turning from off to on, shadow turning to active, re-enabling a run that was disabled. **`revoked→suspended` is not inside any allow-set** (unlike the widenings above that "need a named approval"). If it appears inside a run it is rejected. Rebuilding eligibility can only open a new grant/new generation.
- **The decider cannot prove its own narrowing**: automatic narrowing applies only to authorization data under the same version of the decider. An update of identity resolution, grant generation, pause/recovery, or the approval rules must be marked `control_plane_change=true`, automatically classified as incomparable, and handed to a named person for approval. It cannot take effect automatically on the strength of `A(P')⊆A(P)`.
- review's useful is only an evidence gate. It is not the approver. The code agent is an implementer and is also not the approver. A policy/checker change submitted by a model or a code agent still goes through P2 even if it looks like a narrowing. It cannot apply itself.
- **Approval is independent and bound to a snapshot**: the audit records `proposer_principal`, `reviewer_refs`, `approved_by`, and `approval_channel` separately. The approver must be a named host operator independent of the proposer and of the LLM review panel. A model/quorum can only be `reviewer_refs`. `proposer_principal=approved_by`, or an unverifiable principal/channel, both reject a widening.
- **The following generation/policy fields belong to v2 (not implemented)**: approval binds `base_generation`, before/after `policy_digest`, `proposal_digest`, and `policy_test_ref`. They are recomputed before write. Any mismatch is stale, and grant/renew/recover/alias migration is rejected (v1 does not require these fields; see plan-06 §5.10). The offline permission difference set and the fail-closed tests that `policy_test_ref` points at must exist and pass. A behavior score can only supplement. It cannot replace them.
- SMT is not needed here: scope, capability, status, and alias rules are finite, identity is an exact tuple, and the rest is hash/version equality and time comparison. A structural rule and an inclusion check of finite fixtures are enough. If wildcards, regex, or compound symbolic conditions are added in the future, a solver proof should be done separately. This decider must not be quietly relaxed.
- Every decision keeps `allow/deny + reason + grant_id/generation + policy_digest`. A diagnosis may add an explanation, but it cannot change the boolean result under the same input.

## ⑥ Authorization lifecycle and operations

**This section is the only body text for trust/control state transitions.** plan-06 and [评分可信计算基-另纸.md](评分可信计算基-另纸.md) only cite this section and record the disposition when they deviate. They do not copy the `suspend`/`suspended` mapping, the field table, or the recovery rules again.

Persistent state expresses only `active/suspended/revoked`. `expired/stale_prompt/stale_protocol/identity_unknown` are effective eligibility computed on each check. The registry is not rewritten in the background to pretend a state transition.

The legal migrations of persistent state and the recovery entries are as follows. Recovery and rebuilding must both create a new generation. An old authorization cannot be revived directly.

```mermaid
flowchart TD
  grant["具名 grant<br/>创建新 generation"] --> active["active<br/>持久状态"]
  active -->|"自动或人工暂停"| suspended["suspended<br/>持久状态"]
  active -->|"人工撤销"| revoked["revoked<br/>持久状态"]
  suspended -->|"人工撤销"| revoked
  active -->|"重签或续期申请"| review["人工复核<br/>差异与新证据"]
  suspended -->|"恢复申请<br/>不得自动复活"| review
  revoked -->|"重建资格申请"| review
  review -->|"批准后显式新 grant"| grant
  revoked -->|"试图转为 suspended"| invalid["invalid<br/>拒绝这次迁移"]
```

### grant

- **Trigger and evidence requirement**: a named `--by`, a non-empty reason, a non-empty evidence_run. Check the local run's target/task/raw or canonical identity. Bind the current prompt/protocol, the minimal scopes, and an explicit expiry.
- **Permission result**: a new generation approved by a person. It does not inherit another subject's scope by default.

### Re-sign / renewal

- **Trigger and evidence requirement**: before expiry, and after a prompt/protocol/identity-policy change, show the difference and the new evidence item by item. Do not overwrite an old row by passing only a new hash.
- **Permission result**: it is a widening. It becomes active only after a person approves. The audit saves previous.

### Expiry

- **Trigger and evidence requirement**: `now>=expires_at`. A new grant requires a finite future time. An old `0.0` is marked legacy_no_expiry.
- **Permission result**: automatic rejection. It is not deleted, not renewed automatically, and not forged into revoked.

### Automatic pause

- **Trigger and evidence requirement**:
  - Keep the current threshold first. The decision record binds only **the index as-of/snapshot digest that this decision actually used**. n/runs/bad/rate **are recomputed by the host on that snapshot**. They are not required to be written into the decision line (v1).
  - **The current implementation's** decision line has 9 keys: `schema_version`/`event="suspend"`/`t`/`target_id`/`task`/`provider`/`model`/`grant_id`/`reason` (`taic/harness.py:1086-1090`). It does not record a snapshot, and it has no call receipt.
  - **Cross-record mapping**: that `event="suspend"` corresponds to the audit line's `event="suspended"` (`set_status` writes `event=status`, `taic/trust.py:506-510`). The two are the same logical event. Literal equality must not be required. A future unified rename must carry a schema migration and a compatible read of old records.
  - effort/prompt_sha1/protocol_version are not on the decision line, but they can be exported from the audit `grant` object that `grant_id` corresponds to (that object is frozen at write time, and the prefix cannot be rewritten). When that audit line is unavailable, only `host_unverified` can be recorded.
  - The only thing v1 still has to add is the snapshot field. generation/policy_digest is added only in v2 (see the generation notes in §⑤ and §⑥). An external document must not treat a not-yet-implemented item as the current state.
- **Permission result**: only `active→suspended`. It must not recover or revoke automatically (`taic/harness.py:1052-1076` filters active and then calls `trust.suspend`).

### Human pause / revoke

- **Trigger and evidence requirement**: a named person + reason + a call receipt observed by the host, or a named approval record (`--by` is a self-reported string and cannot stand alone as identity. The CLI has no run_dir and does not write a decision line). A false alias, going beyond scope, and invalidated evidence may revoke early.
- **Permission result**: it takes effect on every approved alias of C. A rename cannot escape it. `active→suspended/revoked`, `suspended→revoked`, and a repeated suspend/revoke are all legal narrowings (`set_status` does not check the original status, `taic/trust.py:469-536`). **`revoked→suspended` is not inside any allow-set**: if it appears inside a run it is `invalid`. An ordinary named approval cannot cover it. Rebuilding eligibility can only open a new grant (a new generation) and freeze again.

### Human recovery

- **Trigger and evidence requirement**: look at the pause evidence and associate the pause event. Provide new evidence after it, or a named explanation of why the old evidence still applies.
- **Permission result**: the new generation must be an explicit grant. It must not be revived automatically because the rate fell back or the prompt changed.

**A generation write must compare the current value (a v2 plan, not implemented; v1 has no generation and must not be required to).** An automatic pause carries `expected_generation`. A widening approval carries `base_generation`. A mismatch only appends `stale_event`. It does not change the current grant. A delayed automatic pause of an old generation must not pause a new grant. A human revoke is not covered by this exemption. It still takes effect on every generation of C.

**Recovery is separated from stop-loss failure.** An unavailable index, statistic, or model service may block recover/renew, but it must not block a registry-based suspend/revoke. A global disable must also remain available. These narrowing operations do not call a paid model or a GPU. Recovery first outputs a dry-run difference, then creates a new generation through an independent approval. It cannot become active directly because of an old approval or a fallen rate.

**Prompt noise reduction is not the same as relaxing the binding.** A new grant saves a sorted `label→sha256` parts manifest and an aggregate algorithm label. The report lists only the prompt functions, templates, or documents that actually changed. When an old aggregate value cannot be decomposed, mark `attribution=unavailable`. Do not normalize whitespace, do not use an LLM to judge that "the semantics did not change," and do not automatically build an old→new hash alias. After a person has read the diff, it is still handled as a re-sign. The existing "exclude non-prompt code" continues to be kept (`taic/trust.py:172-199`).

**Evaluate the threshold before talking about adjusting it.** A read-only replay should report, side by side under the legacy full-history register and the grant-generation register, the entries that would pause, whether a re-sign immediately triggers again, index coverage, and missing fields. Without these data, the suitability of the threshold is **unverified**. There is no automatic tuning. Shrinking the historical statistics window may reduce pauses and widen effective permission. It cannot be presented as a fail-closed change.

Operationally, `trust status --explain` should list in one place the stored/effective difference, the per-grant rejection reason, the evidence gap, and the expiry items sorted by time. `renew` may prefill only the current fingerprint and the old scopes. It cannot revive every target/task/model in one click.

## ⑦ Phased steps

1. **This batch: read-only diagnosis.** Implement `--explain` and the per-dimension rejection-reason report, covering the four identity strings, the three conv2d-only grants, and the order of a task mismatch versus an identity mismatch. Do not write the registry, do not refresh the index, and do not enable aliases.
2. **This batch: offline fixture.** Pin the current deny, the rejection reason of each dimension, and the unchanged boolean result. `--explain` and the new tests may be run only after they are implemented.
3. **A later separate paper. Not implemented in this phase.** Aliases, the v2 registry/generation/policy digest, the wiring of pause/recovery, and any widening are applied for separately. The state table of §⑥ is the only basis for later wiring.

## ⑧ Acceptance criteria (offline tests / commands)

This batch accepts only the read-only diagnosis: the rejection reasons of status/target/task/identity/scope/expiry/protocol/prompt for each grant can be listed in one pass, rather than reporting only `no active grant`. The rejection-reason order of conv2d and flash_attention is correct. The four strings are still all handled as literals without approval. The boolean `is_trusted` result is unchanged. The report does not change the registry, the run, or the index. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

Commands that exist now are separated from later commands:

```bash
# 当前可运行（只读，不刷索引）
uv run python -m taic.cli trust audit apple-m4-max
uv run pytest -q -n 0 tests/shared/test_trust.py
uv run pytest -q -n 0 tests/shared/test_harness.py tests/shared/test_harness_workflow.py

# 本批实现后才可运行：--explain 与新增诊断测试
uv run python -m taic.cli trust status apple-m4-max --explain
uv run pytest -q -n 0 tests/shared/test_trust_explain.py
```

Aliases, v2 `grant_generation`/`policy_digest`/`base_generation`, the wiring of automatic pause/recovery, and `test_trust_policy.py` all belong to later work. **They are not acceptance items of this batch.**

## ⑨ Risk and rollback

- **fail-open is absolutely forbidden.** Every batch of behavior change attaches the difference set of the old/new policy on the same full fixture set. Any unnamed `after_allow && !before_allow` is a failure, which is separate from showing only a few deny examples.
- An intentional widening by an alias cannot be claimed as fail-closed: it can exist only as a separate, named, auditable widening change, and even if approved it cannot break never-auto. When an alias that is too narrow causes a drop in usability, go through P0/human review. Do not stop the loss by widening automatically.
- A narrower automatic-pause register, old-schema compatibility, and a code rollback can all restore permission. A rollback also does the policy difference set first. It cannot be assumed safe by default. An operational rollback prefers disabling P1 / suspending the related grants, then handles the code or the registry by name.
- Do not delete or truncate the audit. Do not automatically restore an old trust.toml snapshot. Do not let old and new writers mix writes. Before deploying v2 there must be a version rejection and a rollback read. An old reader that cannot interpret a new field must not keep letting it through.
- The main residual risks are that remote identity equivalence cannot be proved by a string, that historical evidence attribution is incomplete, and that fail-closed brings a re-sign burden. Handle them with explicit approval, marking unknown, and a read-only todo report. Do not solve them with an implicit exemption.

## ⑩ Boundaries with the other plans, and reference papers

- **plan-02**: responsible for the control-group experiment of whether permission/overlay improves search. This plan only decides who may do what. It does not treat an authorization metric as an effect conclusion.
- **plan-04**: responsible for signatures and cryptographic provenance of evidence/run/prompt/audit. This plan only consumes those bindings and specifies the authorization-event fields. A parts manifest is also not a signature.
- **plan-05**: responsible for the decision quality of claim/review/quorum. This plan only specifies how reviewed statistics trigger a pause and a human recovery. It does not re-judge a claim.
- **plan-06**: responsible for the runtime, tool execution, and the injection defense. This plan's never-auto is an authorization ceiling. A failed classification of a host action must still deny. plan-06 and [评分可信计算基-另纸.md](评分可信计算基-另纸.md) only cite the state-transition table of §⑥. They do not copy the suspend/suspended mapping, the field table, or the recovery rules again. They record only the disposition on a deviation, and the different effects of a legal narrowing and an illegal widening on kernel publication and harness evidence.
- **Progent (arXiv:2504.11703)**: symbolic permission on tool names/parameters, a deterministic check, and SMT distinguishing narrowing from expansion, that is monotonic confinement. The local PDF is `docs/可信harness/papers/2504.11703_progent.pdf`. The summary is in `docs/可信harness/papers/导读.md`. This plan borrows its decision principle, but replaces the solver with a finite closed policy.
- **Toward Secure LLM Agents (arXiv:2606.10749)**: a survey of 247 papers proposes an explicit trust boundary, principled privilege control, and provenance-aware state. The local PDF is `docs/可信harness/papers/2606.10749_secure-llm-agents.pdf`. The index is in `docs/可信harness/papers/导读.md`. It supports this plan's identity, version, and audit boundary, but it does not replace the offline proof inside the repository.

### A supplement from new literature for the read-only diagnosis (2026-10-27)

The following only helps enrich the rejection-reason explanation of `--explain` and the clues for human review. **It does not add a grant field, does not widen scope, and does not authorize automatically.**

| Boundary that can be explained | Reference | How it is used, and the limit |
| --- | --- | --- |
| recipient, routing, and fresh review | [Humanize](papers/2610.08900_humanize-judgement-engineering.pdf) | Separate deterministic routing from content review. A useful review cannot change the recipient or the permission. Only a side witness for plan-06's routing layers. plan-05 has already downgraded a single-source review to advisory. A reviewer is not called automatically by default |
| device, compiler, `skill_version`, and the validity period of an observation | [CANNBot-CAKE](papers/2610.31034_cannbot-cake.pdf) | Downgrading or remeasuring an old observation after a version change is only a hint for human review. It does not enter this batch's `--explain` fields, does not automatically downgrade or re-sign inside trust check, and does not stuff `skill_version` into the trust schema |
| Scoring material and profile paths are read-only | [CUDA Agent](papers/2602.24286_cuda-agent.pdf) | Only an external analogy for "evaluation and profile paths should be read-only to the optimizer." `tasks/` is already forbidden by `forbidden_path`. This batch does not write it into `SECURITY_CRITICAL` again. These four paths are already listed in `SECURITY_CRITICAL`. That is not the same as this repository having finished isolation |
| Backend filtering and error reassignment | [AKG](../paper/2512.23424_akg-kernel-agent-a-multi-agent-framework-for-cross.pdf) | The paper supports exact DSL/backend filtering, and sending an implementation error back to the Coder and a structural error back to the Designer. Its Conductor diagnoses with an LLM. It cannot replace deterministic host routing or serve as an authorization basis. Only a recipient reference. No new role scope |

## Appendix: literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers were reproduced in this repository.

| Date | Where it affects | Evidence file |
| --- | --- | --- |
| 2026-10-25 | The body rules and boundaries that correspond to the literature | `2504.11703_progent.pdf`, `2606.10749_secure-llm-agents.pdf`, `2608.08311_ouroboros-reviewed-core-evolution.pdf`, `2607.07663_rsi-survey-bounded-to-autonomous.pdf`, `2606.09498_self-harness.pdf` |
| 2026-10-26 | The current decision, phases, acceptance, and cross-plan ownership | `审核意见-plan-01至09.md` |
| 2026-10-27 | A supplement from new literature for the read-only diagnosis | Humanize, CANNBot-CAKE, CUDA Agent, AKG. Used only to explain a boundary. No authorization field is added |
