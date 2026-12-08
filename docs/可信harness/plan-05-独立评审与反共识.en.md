[English](plan-05-独立评审与反共识.en.md) | [简体中文](plan-05-独立评审与反共识.md)

# plan-05: independent review and anti-consensus

Status: **automatic review has been downgraded to advisory and is off by default (2026-11-03); no reference set and no standing approver.** By default, do not add a paid reviewer and do not call a GPU.

## Flow at a glance

A **quorum** requires a different model from the other committee to propose the same normalized suggestion independently. **Advisory** is only a review record for a person to read. The two cannot replace each other.

```mermaid
flowchart LR
  T["Single-source tip"] --> R["Independent review<br/>only if separately authorized"]
  R --> A["Advisory<br/>writes only harness_reviews.jsonl"]
  A --> H["A person reads it; no overlay activation"]
  T --> Q{"Another committee and model<br/>independently propose the same proposal_key?"}
  Q -->|"No"| W["No quorum"]
  Q -->|"Yes"| G["scope / probe / trust gates"]
  G --> S["Record shadow first<br/>active depends on configuration and authorization"]
```

## Implementation record (2026-11-03)

- **Decision:** choose "downgrade to advisory and do not call the reviewer automatically by default," rather than only changing a config flag to hide a mechanism problem. `settle` has removed the **new activation path** for a single-source `reviewed_active`. A useful review is still written to `harness_reviews.jsonl` for a person to read, but it no longer generates an overlay. A historical `reviewed_active` row can still be read under its original evidence. Whether it enters TASK still has to pass the recipient re-route of `overlay_text`. A repository request such as b413 is no longer rendered (see plan-06).
- `SearchConfig.harness_review` and `taic.toml` are both `false`: until plan-05's four restart conditions are met, a default search does not automatically spend review money. An explicit human review is still available.
- `build_review_prompt` tells the reviewer explicitly that its conclusion is only for a person to consult. It will not activate an overlay or change permissions by itself. The existing scope, probe, and trust gates of a two-source quorum are unchanged. plan-06's recipient routing still comes before quorum.
- **Offline acceptance:** 104 related harness, conversion, injection, review, llm, and report_schema items passed; workflow, CLI, kernel_agent, and trust had another 50 passes. The only failure at the time was the already recorded historical fixture in `test_harness_workflow.py`, which wrote `task='relu'` while `V1_TASK='rope'`. That symbol has been deleted and no longer describes the current code. It is unrelated to this mechanism change.
- **Not done:** model ranking, a standing reviewer, a reference set, Brier, a semantic quorum, automatic rotation, more debate, automatic re-signing, and implementing a wider fingerprint. `inherit_prompt` has been implemented by plan-06 as in-TASK peer review. A review summary is only advisory. It does not restore automatic activation.

## Current decision

- **Inputs:** 5 historical reviews, 201 human claims, proposal content, and the actual overlay route.
- **Current state:** human rejected/refuted is 0, so the reference set has no negative examples, and quorum has never been established. In the historical pilot, automatic review once pushed a developer request to `reviewed_active`. The current default is `harness_auto=false`, so settle and review do not run. The mechanism is still there. Once it is turned on, it will inject the wrong object again. The example and the `useful=true` record are in [case: a developer proposal entered the overlay by mistake](案例-开发者提案误入overlay.md).
- **This batch only:** together with plan-06, fix routing by recipient and executability, not by a single cut on `kind`. The new decision for `b4131be13c4750c8` goes to the developer queue, with zero overlay and zero `inherit_prompt`. Do not rewrite an overlay row that is already on disk as if it had disappeared. `28c247a285f8a1e3` passes only through the new routing gate. It does not activate automatically. A person then decides whether to turn `harness_review` off, or to keep review only as advice a person reads. Until that decision, do not change the configuration automatically, and do not treat `useful=true` or a model rank as authorization.
- **Rendering wording:** the fixed title of `overlay_text` now admits that there may be only a single source. It is no longer written as if two models each proposed it. Widening the fingerprint, and deleting b413 from `experience.md`, remains a one-time re-sign. Do not make an old→new hash alias.
- **Review fingerprint:** what the grant fingerprint adds is the code and templates that decide the delivered text, including the `overlay_text` function and the fixed title. Per-session overlay rows and peer_tips bodies do not enter the grant fingerprint. They enter each session's `prompt_surface_digest` and plan-08's delivery receipt. `experience.md`, `device.md`, and skill documents stay inside the fingerprint.
- **This batch does not:** layered metrics, Brier, automatic rotation, a semantic quorum, more debate, a reference set, or a standing approver. Do not hash dynamic content into the grant. ForgeKernel's architecture/coding dual agents cannot be used as a fresh reviewer, as automatic activation, or as a basis for model ranking. The full older design is in the [archive](archive/plan-05-独立评审与反共识.md).

## Current code check (facts as of 2026-11-02, rechecked 2026-11-03, for review, not implemented as a new change here)

- A quorum requires two committees and different models to produce the same `proposal_key`. `settle` no longer writes a new `reviewed_active` for a single-source review, and no longer hard-writes `"shadow": false`. A single-source review is advisory only. A historical row can still be read as evidence. Quorum has never been established, so an old overlay row on disk may still be single-source.
- The fixed title of `overlay_text` now says "there may be only a single source plus an independent review; this does not mean two models each proposed it." It no longer claims that two models each proposed it. The per-session overlay body still does not enter the grant fingerprint.
- The current grant fingerprint is composed in `taic/trust.py:77-95`: several `prompts.*`, `kernel_agent.render_contract`, `kernel_agent._cap_task`, `harness.write_template`, several constants, `taic-tools/SKILL.md`, and `experience.md` / `device.md` / backend skills at `:128-147`. The policies of `overlay_text`, `peer_tips_for`, and `stage_guidance` are not in it. `build_review_prompt` is not in that table either. This widening decision did not add it. Do not add it in passing.
- `kernel_agent.py` does not call `prompts.system_prompt`. `taic/orchestrator.py:679` still computes it, and `:1111` writes `system_prompt.txt`. This round cannot confirm whether hmz still sends it. Chat surfaces that are no longer sent should be checked one by one before they are removed from the fingerprint. This round does not delete them.
- `--explain` does not exist. `inherit_prompt_text` is already in `taic/harness.py`. It places at most two host-screened candidates into the current task's TASK. It does not activate an overlay. A single-source review can only be a human suggestion. It cannot activate an overlay automatically. That sentence governs only the overlay. Agreement is not independent evidence.

## Why the automatic channel stops first

A quorum currently requires two committees and different models to produce the same `proposal_key`, and the key is computed from the normalized whole-sentence action.
A slight wording difference already produces a different key. second has produced no structured proposal so far. Continuing to optimize the "independence of evidence" on this path has no real traffic. If a single-source review is kept, it can only be a human suggestion. It cannot activate an overlay automatically. That sentence governs only the overlay and `reviewed_active`. The `inherit_prompt` in [plan-06 §3.3](plan-06-注入面与运行时安全.md) is a different disposition: after the host fields pass, agreement from a later task's LLM may let the current task prompt cite that suggestion, and it is not reviewed by a person item by item. That agreement does not activate an overlay, and it is not independent evidence.

Human adopted mainly records `valid_measured` or a batch restore. It does not mean the suggestion was adopted, and it does not support using a reasonable/reviewed rate near 100% to prove that review works. When there is no human negative example, do not compute a false-positive rate or a model ranking.

## Model ranking and a standing reviewer (conclusions of the 2026-10-26 rlar discussion)

### Ranking can only be a restricted delegation, not an intellectual privilege

Do not rank models by vendor reputation, one leaderboard, review confidence, or a confident tone. If evidence really exists in the future, writing kernels, classifying suggestions, and reviewing must be assessed separately by `role + provider/model/version/effort + target/task + scope + expiry`. A kernel-writing score cannot be transferred into review ability. The current `SCOPES` in `trust.py` has no reviewer role, and a grant has no deployed-version dimension. Adding a role scope or an identity dimension must be a named expansion by plan-03. Renaming `overlay:tip` must not be passed off as classification authority.

Even when a real difference exists, a high-capability model may affect only **non-permission matters**: ranking labels on the developer queue, priority inside an already approved queue, and what a review emphasizes. It must not change the recipient, workdir executability, trust/scope, the fence, scoring materials, tolerance/budget/protocol, whether a new code-agent is started, the visible context surface, or P2 execution. `tcenv.cli ab`, no matter who proposes it, enters the developer queue because it needs to change the repository. Model strength does not change the recipient.

"A smarter model proposes fewer foolish suggestions and is not led astray by a foolish suggestion" can only be a hypothesis to be tested. Recipient and actionability, evidence discipline, and resistance to suggestion must be tested separately with normal suggestions, bait suggestions, and adversarial suggestions. A kernel-writing score or a confident tone cannot stand in for that.

The working assumptions used by peer-tip inheritance follow the four items in [plan-06 §3.3](plan-06-注入面与运行时安全.md). Together with the previous sentence, they are hypotheses to be tested, not a tested safety guarantee. That section also lists failures that can still happen and the planned fixtures. Same-origin agreement (the same model or the same context) is recorded in the review record and may still be a correlated error. It may be adopted by the current task prompt, but it is not an independent certification, and it cannot rewrite host fields. A standing reviewer, a single approver, and the automatic overlay channel are not opened because of `inherit_prompt`. Even if `b4131be13c4750c8` obtains agreement, it only enters the developer queue.

### A standing reviewer can only be a shadow classifier or advisor

A standing context may bring classification consistency, a list of overturned items, and follow-up tracking on the developer queue. It does not mean smarter or more independent. It also brings stale precedent, memory injection, anchoring and conformity, ongoing token and latency cost, and a single-point bias. As long as review can still activate, standing memory must not be introduced. A standing model must not become a single approver or an automatic overlay channel.

If a standing classifier is tried in the future, classify blind first, then look up precedent. The precedent store keeps only **decision records that a person approved and that are versioned**. Each record carries the original-text digest, verification status, scope, provenance, and expiry. Unverified FEEDBACK, old experience, and model memory remain untrusted candidates forever. Being remembered does not make them facts. Expired, conflicting, suspected-injection, first-seen types, b413-class boundaries, and a reviewer who shares a model or a context with the proposer must be fresh or human-reviewed. The function and fixed title of `overlay_text` enter the grant fingerprint under the decision already made. Per-session overlay rows do not. `build_review_prompt` is not in this widening table. It stays outside the fingerprint. Do not add it in passing. Neither is in `current_prompt_sha1` today. Putting a static template into the fingerprint is a `control_plane_change`. It follows plan-03's named approval. It cannot be described as an automatic narrowing, and there is no hash alias.

### Do not do automatic review now; verify offline first

The current 12 proposals, 5 reviews, and 0 human rejected/refuted are too small a sample and have no model factor. They do not support turning on any model ranking or standing review. This batch does only offline work: the routing specification, two-way fixtures for `b4131be13c4750c8` and `28c247a285f8a1e3`, and a replay of existing data. Positive and negative labels by a named person, and a comparison of deterministic routing, a fresh reviewer, and a standing classifier before and after it looks up precedent, all wait for a separate authorization. Without that authorization, do not build a reference set. When that comparison happens, the proposer's identity must be hidden, the item under test and the overturning conclusion must be isolated, and order anchoring must be controlled. Do not show the standing side the answer first.

After a separate authorization, the comparison metrics are recipient/actionability accuracy, counterfactual false overlays, missed useful tips, the human overturn rate, human minutes, and cost per useful P2, with a small-sample interval. Actual shadow injection stays 0. Do not treat "actually 0" as a benefit. Restarting automatic review still has to meet the four conditions in the next section. Model ranking and a standing reviewer need their own authorization. This paragraph does not turn them on.

Discussion log: `/Users/kuafu/.pi/agent/hmz-flow/2026-10-26T15-07-20-741Z-rlar-5fc78b56.log` (actor=deepseek-flash, reviewer=kimi-code/k3.1-pro).

## What the new literature adds to the review boundary (2026-10-27)

These papers only help explain why fresh review or a human review is still required. **They do not add a paid reviewer, do not build a reference set, and do not restart automatic activation.**

- [Humanize](papers/2610.08900_humanize-judgement-engineering.pdf): mechanical routing separated from semantic review, a fresh reviewer, and a public postmortem corpus can be borrowed. Its reviewer has the authority to decide completion. That cannot be used to prove that advisory review or automatic activation works, and it does not support a standing approver.
- [Humanize Olympiad Agents](../paper/2610.13632_humanize-olympiad-agents-a-multi-session-workflow-for-olympiad.pdf): semantic review and an objective verifier are two independent gates, and the candidate is read-only during review. The domain is olympiad and Lean. It cannot be kernel-effect evidence.
- [ModularRSI](papers/2609.14857_modularrsi.pdf): module-limited edits and per-diff rollback after three verification gates fail are only a reference for human isolation and rollback. The paper has no `quarantine` mechanism, and it is not a basis for continuing the debate or for automatic activation.
- [Meta-Harness](../paper/2603.28052_meta-harness-end-to-end-optimization-of-model-harnesses.pdf): searching and reviewing on the same set can amplify overfitting together. That is a warning about automatic review, not a basis for a new model quota.
- [ForgeKernel](papers/59558_ForgeKernel_Self_Evolvin.pdf) (ICLR 2027 double-blind submission, anonymous authors, no official code or artifact; **paper's own accounting / not reproduced in this repository**): the architecture agent and the coding agent are a kernel-writing division of labor inside one optimization. The former only reverse-engineers reference behavior and splits milestones. It does not edit code directly. The latter implements milestone by milestone. That is a division of labor, not an independent review. It cannot be used as a fresh reviewer, as automatic activation, as model ranking, or as a third committee. The paper gives no statistical evidence that the two are independent. This repository also does not have the Claude Code execution surface described in the paper. The performance numbers have at least three denominators, and they must be written separately: the abstract is 18 of 22 expert-library units matching or beating the baseline; the body has another 25 of 29 cells; all 7 generated system kernels match or beat the baseline, with a geometric mean of +39.4% and a maximum of +170.6%. The three sets must not be mixed, must not be moved onto Metal, and must not be treated as review quality. The numbers follow [reader's guide §2J](papers/导读.md).

The new literature therefore strengthens the judgment that "a model's self-evaluation, or a dual-agent division of labor, is not independent evidence." It does not relax the restart conditions in this section. The current `taic.toml` is already `harness_auto=false` and `harness_review=false`. Restarting automatic review still has to meet the conditions below. This literature does not turn it on.

## Restart conditions

Reassess automatic review only when all of the following hold at once: the developer route has been corrected, there really is a tip that a kernel-writing working directory can use directly, the proposal volume exceeds what a person can handle, and there is already human labeling that covers positive and negative examples. If it fails or the sample is too small, read the counts first. Do not call more models. `logs/pytest/triage/triage_summary.md` is still the first entry for a test failure.
