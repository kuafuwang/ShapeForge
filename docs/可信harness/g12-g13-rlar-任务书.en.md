[English](g12-g13-rlar-任务书.en.md) | [简体中文](g12-g13-rlar-任务书.md)

# G12 / G13 staged implementation task (2026-11-20)

User authorization: implement one piece at a time with rlar, and finish the parts that can land safely while the user is away.

## Overall rules

1. Execute in order: G13 read-only model health → G12 experience-scope audit → documentation and status sync.
2. Do not run a GPU, do not call a paid model, and do not run `taic run` / `taic resume` / `taic track-explore --config`.
3. Do not push unless the user explicitly asks otherwise.
4. Do not pause grants automatically, do not change committees, do not change search, and do not do automatic cross-chip/cross-backend experience promotion.
5. Do not treat a simulated NPU as real hardware. Do not treat a historically missing field as 0. Do not present the G13 prototype as the formal P1 trust system.
6. Follow `AGENTS.md`, `tests/README.md`, the layer READMEs, and `tests/shared/test_structure.py`. Shared tests must not import a backend.
7. Do not hand-limit pytest `-n`. The default is `-n auto`. Each stage runs the necessary full suite only once. Failures are classified against this task's baseline. Tests are not deleted and assertions are not weakened to get green.
8. A reviewer may block only on a code defect, a violation of this task, or a missing acceptance item. "The full suite can be run only once" must not be turned into an irreversible done=false. After the same objection is repeated for two rounds, record it, end this round, and report the actual state.
9. Each round is at most 30 minutes. Stop when time is up. Keep a reviewable commit and a real report. Do not loop without limit.
10. If a boundary requires a user decision, stop that item, record the reason, and continue work that does not depend on it.

## Stage 1: G13 read-only model-health prototype

### Goal

Provide read-only health statistics and a display by provider/model on existing observation data, so a person can judge model behavior. It does not affect grants.

### Required

- Aggregate session count, evaluated/ok session count, and the no-kernel fraction. The no-kernel definition must come from an existing explicit outcome (at least `agent_no_submission`). It must not be guessed from candidate status. A row with no outcome displays unknown.
- Aggregate feedback premises: `downgraded`, `unverified`, `verified`, and compute the downgrade fraction among premises that can be judged. When there is no feedback or the field does not apply, return null/unknown, not 0.
- Aggregate human-feedback status: adopted/done, rejected/refuted, pending. Reuse the existing definitions in `observe/trust.py`. Do not create a second definition.
- Display cost, tokens, and other information `observe/query.py::model_stats` already has. Reuse it. Do not recompute it.
- never-auto: count only G1-M gate traces that really exist. A historical run with no gate trace displays `coverage=unavailable` / null. It must not be written as 0%. If a reliable full-coverage rate cannot be obtained, the first version of this field may show only the gate-trace count and a coverage note, and must not compute a ratio.
- Provide a read-only entry. Prefer adding model health to the existing `observe` API/page. A health field on `taic query models` is also allowed. Do not add a duplicate data layer.
- The page/output must state clearly: `descriptive statistics of historical runs; P1 is not yet active; does not participate in grants`.
- Performance follows the existing panel budget. Do not rescan the full table or do N+1 file reads per model.

### Tests

- Synthetic index/session data covering two models: one that always submits a kernel, one that includes no-submission.
- No feedback, no gate trace, and no cost data must be null/unknown. They must not be disguised as 0.
- Verify the adopted/done and rejected/refuted definitions.
- Verify that the output is read-only and does not change trust/run configuration.
- Verify that incomplete/coverage fields are visible in the UI/JSON.

### Not done

- Do not pause automatically, do not adjust model weights, and do not recommend "permanently retiring a model".
- Do not fill missing never-auto as a historical 0.
- Do not claim G13 is formally complete. After this stage, mark it "read-only prototype complete; formal P1 health still waits for active".

## Stage 2: G12 experience-scope audit (read-only)

### Goal

Implement an offline/read-only audit of the experience library. Identify mismatches of target, backend, task, evidence, and simulation claims, as input for a future cross-chip promotion. Do not perform promotion.

### Required

- For each section of `targets/<id>/experience.md`, emit: title, target, Confidence, task, source, host-rerun pointer, whether the boundary declares task/dtype/size, whether it contains a simulation claim, and whether it contains Metal-specific or NPU-specific words.
- Check that every `runs/` pointer exists. The format follows `taic/experience_draft.py::valid_host_pointer`. Forbid `.`, `..`, URLs, and whitespace.
- Check that target and `落点` agree. An old entry missing a target landing point is marked legacy/incomplete. Do not fill in a target on your own.
- Identify scope mismatches: when the body names one task/chip and the evidence path clearly belongs to another task/target, emit a warning. Do not call it wrong merely because the path cannot be guessed.
- Identify simulation claims: `simulated`, NPU simulation, and similar wording must be marked. Simulated evidence must not be listed as experience that can be promoted to real hardware.
- Emit machine-readable JSON and a human-readable summary. Count verified/reported, valid/missing pointers, legacy, warning, and simulation.
- Read-only. Do not edit `experience.md`, do not write a promotion result, and do not change the prompt fingerprint.

### Tests

- A valid chip-level entry.
- Missing pointer, pointer that escapes, pointer that does not exist.
- target/`落点` mismatch.
- The difference between a clear task mismatch and a task that cannot be decided.
- Metal-specific wording and an NPU simulation claim.
- Legacy when an old entry lacks a new field, without a false report of forgery.
- An audit of the current real experience.md should run stably. Do not pin today's entry count, so an experience update does not cause a meaningless drift.

### Not done

- Do not create a backend-level or general-level experience library.
- Do not copy across targets, change Confidence, or generate verified, automatically or semi-automatically.
- Do not use Qingwei simulation data to satisfy a G12 trigger.

## Stage 3: documentation sync

- Update `docs/代理反馈.md`: G13 is a read-only prototype, G12 is a scope audit, and the formal trigger conditions remain.
- In the related implementation docs, write the command/API, field definitions, coverage, and non-goals.
- Walk a prompt epoch only if the system prompt, the task text, or experience.md changed. A read-only observation feature should usually not change `current_prompt_sha1`.
- Do not rewrite a closed epoch, a retired package, or a historical manifest.

## Full-suite baseline (2026-11-20 HEAD 6164960)

The most recent complete non-GPU test was **7 failed / 5609 passed / 18 skipped**. After that, only experience docs, prompt anchors, and related tests changed. Environment/parallel differences are allowed, but they must be classified.

Known substantive failures:

- `tests/backends/metal/test_track_mt1b_build_seam.py`: missing staged TileLang frontend.
- `tests/shared/test_acceptance_governance.py::test_status_is_clean_and_d3_is_an_approved_document_update`: G0 worktree_head is not registered. Left for a user decision.
- `tests/shared/test_experience_search_prep.py` and `test_experience_overlay_injection.py`: pinned to the prompt boundary of a paid-experiment history. They cannot be reused after G9, and a refresh must not be forged.

Possibly parallel-sensitive: remote_npu_bundle_cleanup, remote_job_worker_bridge, observe_scale, and similar. Reproduce and classify with `-n 0` first. Do not change thresholds.

## Delivery

Each stage is its own commit. The commit message states the implementation, the tests, and what was not verified. Keep one progress report at the end, listing each stage's commit, test numbers, and unfinished items. Do not push.

## Completion report (2026-11-20)

### Stage 1: G13 read-only model-health prototype

Complete. Commits: `7558b1a`, `5aa9f71`, `c46e229`.

Implemented `observe/health.py` and the model-health column on the observation desk, reusing existing sessions, feedback, and route-M gate traces. Candidate ok counts only explicit ok / explicit non-ok. Undecidable states such as `old_format`, `unchanged`, and `duplicate` leave the denominator. When the only premises are blank, everything returns null. In the real index, kimi-k3's 36 `old_format` rows now display unknown, not 0/36. Focused tests: **98 passed**.

### Stage 2: G12 experience-scope audit

Complete. Commits: `261dc3d`, `834b482`, `a1845b0`.

Implemented `taic/experience_scope.py` and `taic harness audit-experience [--json]`. Real audit: 15 sections, 14 verified / 1 reported, 16/16 pointers valid and present, 0 warnings, 0 simulated sections. Focused tests: **48 passed**.

### Stage 3: documentation sync and full-suite close

Complete. Commit: `fc35afd`.

`docs/代理反馈.md` now records the read-only implementations of G12/G13 and the formal semantics that are still not triggered. E1 status is synced as closed. Historical counterfactual tests for P2-T/P2-U/P2-V now explicitly read that P2-U run's guidance, so later live experience evolution is not misread as drift inside the experiment. Historical paid evidence and prompt records were not rewritten.

Final complete non-GPU suite: **5644 passed / 4 failed / 18 skipped**.

The remaining four are not regressions from this round:

1. `test_track_mt1b_build_seam`: missing staged TileLang frontend, an environment issue.
2. `test_acceptance_governance`: G0's historical worktree_head anchor, which needs a human governance decision.
3. `test_remote_job_engine` and `test_observe_scale`: sensitive to parallel load. Serial reruns total **59 passed**. No threshold was loosened.

Formal cross-target promotion for G12 still waits for a second real chip or a real NPU run. Formal P1 trust semantics for G13 still wait for P1 active. This round had no GPU, paid model, search, or automatic grant/promotion action.
