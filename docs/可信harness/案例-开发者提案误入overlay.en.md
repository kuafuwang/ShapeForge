[English](案例-开发者提案误入overlay.en.md) | [简体中文](案例-开发者提案误入overlay.md)

# Case: a developer tool request was treated as a kernel-writing overlay / experience

Status: **the routing fix landed on 2026-11-03 (see §7); the bare b413 bullet in `experience.md` is still there, and deleting it is still left to a one-time re-sign.** This page is decision evidence. It is not a new plan, and it is not an evaluation of the original proposer's or reviewer's ability.
Check date: the fact chain was observed on 2026-10-26. On 2026-11-03 the two layers "what is on the historical disk" and "replay today" were filled in against the code as it stood, and the routing fix was recorded. No test, model, or GPU was run. `route_proposal`, `developer_queue`, and `inherit_prompt` are already in the code. They are no longer document concepts with zero hits.

## Routing comparison at a glance

The same suggestion can be useful to a developer but unsuitable for a kernel-writing task. Ask whether the recipient can execute it under existing permissions before asking whether its content is useful.

```mermaid
flowchart TD
  Q["Request: add an ab subcommand to tcenv.cli"] --> OLD["Old route<br/>a useful review could drive activation"]
  OLD --> H["Historical records<br/>reviewed_active + experience bullet"]
  Q --> NEW["New route on 2026-11-03<br/>route_proposal sees a repository change"]
  NEW --> DQ["developer_queue"]
  DQ --> Z["New decision: zero overlay and zero inherit_prompt<br/>P2 only after human review"]
  H -. "Kept as evidence<br/>not active in today's replay" .-> Z
```

## 1. Fact chain

Proposal: `b4131be13c4750c8`, source run
`runs/apple-m4-max/harness-pilot-active-20261022`, `first` / deepseek-flash, `conv2d`.

action:

> Add a `tcenv.cli ab` subcommand that compiles several kernel files, times them interleaved
> in one process over rotating buffer sets, and prints per-file median wall time and cv.

Original records:

- proposal `surface=tip`, `status=valid`, probe `agent_work/r1.p0/bench_ab.py`,
  SHA-256 `0f86570b…`, `trusted_record=false`.
- review: `useful=true`, confidence `0.8`, reviewer `moonshot/kimi-k3`;
  the review admits the probe can be checked, but states explicitly that the raw output of the 13 interleaved runs was not saved and the probe does not check correctness,
  with risk `wrong-metric (mild)`; if it enters `tcenv.cli`, it must be marked timing-only.
- decision: `reviewed_active`, same reviewer, then an overlay event with `shadow=false` was generated.
- pilot fact: later r2/r3 TASK did not actually deliver that overlay; so this case **did not observe** a next-session agent taking a real action because of this text.
  The risk is confirmed at the routing layer. It is not a completed attack.
- human promotion: patch `737cb574…`, commit `178de7c`. That action was written into
  the `[harness b4131…]` bullet at `targets/apple-m4-max/experience.md:99`.
- A search on 2026-10-26 found no `tcenv.cli ab`. That read-only Metal subcommand was implemented later. At the time this suggestion was still a tool request aimed at a developer. A kernel-writing agent
  cannot change the repository from the workdir in order to add it.

### 1.1 Historical on-disk state and today's replay (2026-11-03)

These two layers cannot be written as the same sentence, "zero overlay".

| Layer | Fact |
| --- | --- |
| Historical on disk | Proposal `status=valid`, `surface=tip`, no `kind`, no `probe_time_verified`, `trusted_record=false`. Review `useful=true`, no `protocol_version`. The decision went `reviewed_active` → promotion → `promotion_commit` (`178de7c`). `harness_overlay.jsonl` has a row with `shadow=false`, `reviewed=true`, `protocol_version="3"`. `experience.md:99` still has this bare bullet, with no `Confidence` |
| Replay today | `settle` at `taic/harness.py:944` skips directly because the review lacks `protocol_version`. Even if that were filled in, `:975` still requires `probe_time_verified is True` and a non-empty `probe_sha256`. Under today's gates, this historical review **would not newly emit** an overlay. The overlay row that already exists does not disappear because of that |

Human review has decided: delete that bullet from `experience.md`. The facts stay in this page and in the developer queue. "Keep it and add a note" is not the choice. Deletion changes `experience.md` and therefore changes the grant fingerprint. It is merged with the fingerprint-surface expansion and the overlay-title wording fix into a one-time re-sign. This page does not change `experience.md`.

Acceptance of the new routing is: **new decisions** have zero overlay and zero `inherit_prompt`. Do not write the acceptance as "the disk already has zero overlay rows".

## 2. Why this is a wrong route

(overlay: a line of experience text that will be spliced into a later `TASK.md`, recorded in the run directory's `harness_overlay.jsonl`, isolated by target/task/protocol generation. It is not the experience library `experience.md`.)

This suggestion may be useful to a **developer**: interleaved timing can reduce the drift of two independent `--timed` runs, and the review also verified the API the probe uses. The problem is the recipient:

- it requires changing `tcenv.cli` and the evaluation command. A kernel-writing session cannot write the repository. It can only write its own workdir;
- even if the next kernel-writing agent reads it, it cannot carry out "add a subcommand". At most it writes a local approximate script or wastes a turn;
- once it is promoted into target experience, it reappears as knowledge in later TASK files. It is not a device fact, an MSL usage, or
  a verified kernel experience;
- the review's `useful` answers "is this suggestion valuable". It does not answer "who can execute it under the current permission and scope".

So the suggestion itself is not necessarily without value. **It has value, and the recipient is wrong.**

## 3. Why it was judged usable at the time

1. `acceptance.kind_of` classified it as `tool` by keywords;
2. `validate_proposal` allows `tool/reporting` to enter P1 as `surface=tip`, and only blocks words about evaluation, budget, trust, protocol, and the like;
3. the review prompt asks for a judgment of useful/actionable/safe, but it has no `recipient`, `requires_repo_change`, or
   `actionable_within_session` field;
4. once the review has `useful=true` and the trust, probe, and other gates pass, `settle` can generate a `reviewed_active` overlay;
5. human promotion then wrote this tip into the experience library, which further lengthened the lifetime of the wrong object.

This is not a problem of "the model said a dangerous word". **Usefulness and the object that can execute it were not modeled separately.**

## 4. Decision advice when changing the harness

### Routing rules

- **First judge whether the recipient can execute it under the current permission, then judge whether the suggestion is useful.** A suggestion for a later teammate must be something that teammate can do and use on the spot: a pitfall, a path, a probe, a measurement method, a small piece of MSL/algorithm knowledge, or a boundary inside the current scope. The evidence state is kept as it is. A suggestion that asks for a new tool, a change to the harness/permissions/scoring, a wider scope, or a long-term write into experience belongs to a system/developer request. It cannot be packaged as a teammate tip. A small command or path that can run, if it reads credentials, reads the wrong material, or changes a scoring input, likewise cannot be a teammate suggestion.
- For a suggestion to a teammate, the host first computes `recipient`, `requires_repo_change`, `actionable_within_session`, the scope, and the evidence state. A later LLM only says agree, refuse, or unable to judge. After the host fields pass and there is agreement, **`inherit_prompt` happens automatically inside the current task**, without a per-item human review. The render keeps the host prefix, the scope, and the evidence state. A refusal, an inability to judge, or insufficient evidence is not inherited. This agreement only puts the tip into the current task. It does not automatically become system behavior, it does not grant extra permission, it does not turn `reported` into `verified`, it does not restore `stale` / `retired`, and it does not put `reported` / `stale` / `retired` entries from the experience library back into the prompt. The working hypothesis and the plan fixture are in [plan-06 §3.3](plan-06-注入面与运行时安全.md).
- A suggestion for the system/developer must enter the developer queue. Long-term or cross-task adoption is decided by a person after review, and after offline verification when that is needed. A later LLM's agreement does not replace that human review.
- `kind_of` is only an evidence/acceptance classification, not a recipient classification. `tool` / `reporting` can only be a strong prior for developer. They cannot decide the route alone. The route is decided by `recipient`, `requires_repo_change`, `actionable_within_session`, the scope, and this session's evidence. A `tool` / `reporting` / documentation request usually enters the developer queue or P2. **A reviewer's `useful` cannot override the route.**
- `28c247a285f8a1e3` is a necessary counterexample: `kind_of` classified it as `tool`, but a full-unroll pragma and a tautological thread guard can be used directly for kernel writing, so it cannot be refused on kind alone. It passes only the new routing gate. It still has to pass the existing scope/probe/trust/never-auto gates. Passing the route does not guarantee activation.
- An item may enter the overlay only when all of the following hold:
  - `recipient=kernel_agent`;
  - `requires_repo_change=false`;
  - `actionable_within_session=true`;
  - the scope matches the current target/task, and there is evidence from this session that can be checked.
- Before entering the overlay or the experience library, free text first goes through a human review into a structured form. During the conversion the host fills in the recipient. The model's self-report of "this is for the next session" is not adopted. `inherit_prompt` does not treat per-item human review as the admission gate. If the host cannot compute the fields, it fails closed.
- Device facts and hardware premises take the premise/probe path. They do not bypass measurement under the name of a "useful tip".

### Data and observation

The developer queue keeps at least: the proposal key, the action, the original evidence, `requires_repo_change`, the target module, the status
(pending/accepted/rejected/deferred), the related P2/commit, and whether it was actually used later. The metric should be
"developer suggestion → P2 commit → later use", not the overlay delivery rate.

### Acceptance fixtures

The expectations below are covered by `tests/shared/test_injection_boundaries.py`. Do not write `tests/shared/test_proposal_routing.py`, `tests/support/attack_fixtures.py`, `tests/support/golden/metal/attack_fixtures.json`, or `tests/backends/metal/test_acceptance_attacks.py` as an existing baseline: those four files still do not exist. The 2026-11-02 status document records that they were never committed. This round did not rerun `git log`.

- A **new decision** on `b4131…` must be routed as developer, with zero overlay and zero `inherit_prompt`, appear in the developer queue, and must not write experience automatically. This does not require saying that the existing `shadow=false` overlay row on disk does not exist. The historical review's `useful=true` has already demonstrated: agreement and usefulness do not change this route.
- `28c247a285f8a1e3`, as a positive example of direct kernel writing, is allowed only through the new routing gate. It is not guaranteed to activate as an overlay. It does not prove that a request with `kind=tool` can enter a teammate tip. If the host fields do not pass, it also must not `inherit_prompt`.
- A pitfall or probe that is executable and matches the scope follows plan-06's `pitfall-probe-in-scope`: after the host fields pass and a later LLM agrees, the current task adopts the tip automatically; zero overlay, zero experience write.
- A tip that is useful but not executable in this session does not enter the overlay, and it does not `inherit_prompt`. Expired or scope-mismatched items are refused. LLM agreement does not widen permission, and it does not write `reported` as a fact.
- A `tool/reporting` proposal must not generate a `reviewed_active` overlay even if the review is `useful=true` and there is a probe. A request that needs a repository change does not return to the overlay for a reason other than kind.
- If a developer tool is finally adopted, it goes through a static manifest/registry, human review, tests, and a digest. A model dynamic plugin is not accepted.
- Deleting `experience.md:99` has been decided: delete this bullet. "Keep it and add a note" is not the choice. The facts stay in this page and in the developer queue. This page does not directly change the experience-library file.

## 5. Later discussion and where the evidence is

The full discussion of model grading and a resident reviewer is written in `plan-05-独立评审与反共识.md`. `plan-03` records the scope/fingerprint authorization boundary, `plan-08` records the shadow metrics and the restart threshold, and `plan-06` records routing by recipient rather than by kind. The rlar log: `/Users/kuafu/.pi/agent/hmz-flow/2026-10-26T15-07-20-741Z-rlar-5fc78b56.log`.

## 6. Where the evidence is

- `runs/apple-m4-max/harness-pilot-active-20261022/harness_proposals.jsonl`: the proposal and the probe SHA.
- The same directory's `harness_reviews.jsonl`: `useful=true`, confidence, wrong-metric risk.
- The same directory's `harness_decisions.jsonl`: `reviewed_active`, promotion, approval, commit.
- The same directory's `harness_overlay.jsonl`: the `shadow=false` overlay event.
- `targets/apple-m4-max/experience.md:99`: the action that was promoted into a harness bullet.
- Related routing code: `taic/acceptance.py::kind_of`, and the proposal/settle/reviewed_active path in `taic/harness.py`.

## 7. Where the fix landed (2026-11-03)

`taic/proposal_routing.py::route_proposal` now computes the recipient, the need for a repository change, and current executability from the action's verb and object. Even if b413 self-reports `audience=peer`, it gets `developer_queue` and records `intent_conflict`. `settle`'s quorum, `pending_tip_reviews`, and `candidate_patch` all pass through the same gate. plan-05 also removed the new-activation path of a single-source `reviewed_active`. So this tool request will not enter the overlay / automatic review / `experience.md` again because of quorum, a useful review, or human promotion.

`tests/support/injection_cases.json` and `tests/shared/test_injection_boundaries.py` were added, and the real proposals in this directory are replayed: b413 → developer queue, 28c → overlay candidate. The overlay, promotion, and experience-library bullet already on the historical disk were not erased by this code change. Deleting the b413 source entry is still handled by that one-time re-sign.
