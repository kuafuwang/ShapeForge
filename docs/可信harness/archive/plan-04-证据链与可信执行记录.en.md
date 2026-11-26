[English](plan-04-证据链与可信执行记录.en.md) | [简体中文](plan-04-证据链与可信执行记录.md)

# plan-04: the evidence chain and trusted execution records

Status: a design plan, not yet implemented. This article is offline design only. The default steps do not call a model, do not use a GPU, and do not change the existing publication gate.

## Current decision

- **This batch only does**: a read-only evidence inventory and audit, separating who wrote the record, what it is bound to, whether it was replayed, and which bytes were not verified. Anything missing is uniformly `unknown/downgraded`.
- **Inputs**: in-run proposal/probe, self-check, outer report, outbox/receipt, and overlay/P2 references. The GPU is not replayed.
- **This batch does not do**: a product switch that downgrades old host records to shadow, a second `legacy_exception` approval format, a signature change, or any active change. Those need another batch and a trust authorization.
- **Completion product**: a read-only chain from proposal → probe → self-check/outer result → overlay/P2, plus an orphan/missing list. Kernels are not rerun.
- **Where failure goes**: read `logs/pytest/triage/triage_summary.md` and the handoff first. Before `evidence audit` and the new tests are implemented, they must not be written as already passing.

## 1. Angle and questions

This article discusses only the chain of one measurement or probe evidence from **production, binding, and consumption through to a later audit**. Two questions must be kept apart:

1. **Who wrote this record?** An agent, a workspace mirror, a host process, an outer orchestrator, or a remote trusted evaluation service. That sets the ceiling on source and integrity.
2. **What does this record prove?** One kernel timing can prove only that the specified bytes, configuration, and execution end produced some report. It cannot automatically prove that an arbitrary probe was executed, and it cannot prove a generalized hardware proposition.

Therefore `trusted_record=true` should no longer be the whole conclusion. The machine also has to be able to answer the source, the binding, freshness, whether it was replayed, which bytes were verified, and what could not be verified. Known gaps are already written in `docs/可信harness/架构与理论.md:407-421` and `docs/可信harness/架构与理论.md:411-419`: a local self-check is not a signature. The next step is binding the outer report and an evaluator signature.

The target evidence chain can be summarized by the figure below. All of it is later design. It does not mean it is implemented now, or that active/P2 permission is obtained automatically.

```mermaid
flowchart LR
  A["Proposal / probe"] --> B["Host 冻结字节<br/>request 与 SHA"]
  B --> C["Self-check / 外层评测"]
  C --> D["证据信封<br/>来源、绑定、freshness"]
  D --> E{"绑定完整且 fresh？"}
  D --> F["只读审计<br/>hash、receipt、签名"]
  E -->|"是"| G["本 run active 候选<br/>仍受授权与语义评审"]
  E -->|"replay / stale / unknown"| H["shadow 或人工队列"]
  G --> I["P2 另走人审<br/>不自动落地"]
```

External material is only motivation: KDA's strong external judge, the elementwise plus relative-L2 double gate, a forced final-state output, a real workload, and a secret-seed probe illustrate the value of "the judgment is outside the proposer." Those details come from an existing team review. This article did not re-verify them. The provenance-aware state of 2606.10749 also only provides a direction. It does not replace this repository's binding tests (`docs/可信harness/papers/导读.md`).

## 2. Goals / non-goals

### Goals

- Build a machine-readable evidence envelope, evidence strength, binding status, and freshness status. The grade is derived after the host verifies it. It cannot be self-reported by the agent.
- Keep the full `EvaluationResult`/receipt/provenance from the execution entry, so that only a few report fields are not all that remains in front of the `premise` gate.
- Bind active evidence to the same run/session/target/protocol/kernel/probe/evaluator epoch, and explicitly separate real execution, cache, and replay.
- Provide a strictly read-only offline audit: recompute hashes, check references, and verify signatures. Do not rerun the kernel. Do not rewrite a historical run.
- Only at the end reuse and fill in remote signatures, rotation, and the leak-downgrade path. When there is no cryptography, there is still a usable host-bound middle grade.

### Non-goals

- It does not decide who can obtain a grant, when shadow/active applies, or how to revoke permission. That is plan-03.
- It does not judge whether a proposal is well written, whether a reviewer is independent, or whether a hardware proposition is over-generalized. That is plan-05.
- It does not redesign differentials, tolerances, correctness, anti-cheat, or the confirmation publication gate (plan-01), and it does not design the sandbox, injection, and process isolation (plan-06).
- It does not treat a signature as a proof of numeric truth, does not automatically P2, and does not by default do real remote, GPU, or paid verification.

## 3. Current evidence and gaps

### 3.1 What is already bound and already pinned

- `_fresh_probe` requires a relative path, that the resolved path still stays inside this session's work, and that the file exists, and it records SHA-256. When `session_started` is present it requires the mtime to be no earlier than 1 second before the start. If the start time is missing it is marked unverified (`taic/harness.py:236-275`). `settle` also requires `probe_time_verified` and the probe SHA (`taic/harness.py:864-895`).
- The host authority path does not read an agent-controllable `HOME`. It is derived from the OS account database and named by a canonical directory hash (`tcenv/selfcheck.py:27-46`). On write it tries to set the directory to 0700 and the file to 0600 (`tcenv/selfcheck.py:113-125`). `premise` reads only the authority log and does not read the workspace mirror (`taic/harness.py:469-490`). A forged mirror and a simulated line already have regression tests (`tests/shared/test_harness.py:404-427`).
- The split-control bridge has task/target/run/session and the rest of the configuration fixed by the host (`taic/selfcheck_bridge.py:49-83`). Self-check disables the cache (`taic/selfcheck_bridge.py:111-141`). When the host writes a timed line it already carries target/protocol/kernel SHA, `request_id`, `request_digest`, `receipt_id`, and the measurement kind (`taic/selfcheck_bridge.py:255-292`).
- `trusted_premise_record` already filters non-`ok`, simulated, and a different target/protocol/kernel, and reconciles a textual number against `candidate_us` or `speedup` (`taic/harness.py:518-569`). When the outer `status=ok`, the orchestrator builds report evidence and recomputes the submitted kernel SHA (`taic/orchestrator.py:2471-2482`). The outer-report path with no self-check already has a test (`tests/shared/test_harness.py:430-450`).
- The remote side is not "completely without signatures": `EvaluationResult` already has a report/provenance/evidence/receipt/signature envelope (`tcenv/evaluation.py:263-297`). The service can sign HMAC (`tcenv/remote/service.py:690-692`). Both the client and the outbox verify the signature on check/replay, or reject a signature whose key was not configured (`tcenv/remote/client.py:462-473`, `taic/evaluation_outbox.py:111-120`).
- The general tool broker already records request/result, the request digest, the manifest, and the handler source hash (`tcenv/tools/broker.py:100-127`). That is not the same as `premise` already having a trusted `tool_probe` receipt bound to the probe/session. The latter is still explicitly listed as unimplemented (`docs/架构/执行运行时与设备扩展.md:395`).

### 3.2 Explicit forgery surfaces, replay surfaces, and semantic breaks

- The authority log is still local JSONL. It is not signed. Permission bits and "append-only" only prevent part of accidental writes. They cannot resist a whole-file rewrite after the same account or the host is controlled. A failed host write also falls back to leaving only the mirror (`tcenv/selfcheck.py:162-171`), so a missing record must be downgraded rather than filled in with trust.
- The probe SHA is currently only on the proposal side. A self-check line has no probe SHA. mtime is also modifiable file metadata. So a "new probe file + the same kernel timing line" cannot prove that the probe was executed, and it cannot prove that it measured that premise.
- `_measurement_has` takes any non-zero number from the whole text. The unit does not participate in the comparison. The tolerance is `max(0.01, |number| * 1%)` (`taic/harness.py:493-515`). The same absolute value is used for microseconds and for a dimensionless speedup, and another number in the text may also mismatch.
- A formal evaluation is restored in the orchestrator as an `EvalReport` return (`taic/orchestrator.py:1357-1451`). By the premise gate the full provenance/receipt/signature, the request, and the cache source have been dropped. Search also has a copy-report and cache-reuse path (`taic/orchestrator.py:1492-1505`). An outer report is not necessarily "a new measurement of this session."
- An outbox replay of the same request/digest/epoch is an idempotence property. It is not a new measurement (`taic/evaluation_outbox.py:122-182`). There is currently no separation of `executed_at`, `observed_at`, and replay origin, so an audit cannot honestly distinguish the two.
- The run directory is the raw fact and SQLite is a derived index (`docs/架构/数据层.md:27-36`). After an evidence file is archived or trimmed, a path and a SHA alone cannot guarantee that the content can still be replayed (`docs/架构/数据层.md:125-133`). Without an external anchor, a local ledger also cannot claim resistance to malicious tampering.

## 4. An evidence-strength grading scheme (later design; this batch only audits and does not switch active)

Add `evidence_level`, and use independent `binding_status`, `freshness`, and `verification` fields at the same time. The grade means only **source and verifiable integrity**. It does not mean the proposition is true. The table below is the ceiling of behavior the evidence may drive. It still has to satisfy plan-03's grant and plan-05's human review. It is not an automatic permission.

| level | Source and minimum verification | The furthest behavior it may drive |
| --- | --- | --- |
| `E0_AGENT_CLAIM` | FEEDBACK/self-reported numbers, no independent artifact | Archive only. It does not drive shadow, active, or P2 |
| `E1_WORKSPACE_ARTIFACT` | A workspace probe/mirror. Only the path, content SHA, and mtime can be checked | It enters only the human queue. It cannot be a measured premise |
| `E2_HOST_RECORD` | A host authority or host tool record. Local, unsigned, a basic target/protocol/kernel binding | Shadow only. Whether the old format continues to drive active is a separate product decision. It must reuse plan-03's named authorization and scope of application. **A second approval format must not be invented with `legacy_exception`.** Before that decision is made, everything is read-only or downgraded to shadow. It cannot be kept alive automatically by the fact of being "in service" |
| `E2H_HOST_BOUND_EXECUTION` | **A pragmatic middle grade with no cryptography**: at execution time the host writes the request/digest/receipt (if any), epoch, time, and the SHA of the probe that was actually executed, and they can be cross-checked | Same-run active. It can form P2 human-review material. It cannot automatically P2 |
| `E3_OUTER_EVALUATION` | An outer report/full envelope kept directly by the orchestrator. The request, candidate, epoch, source, and freshness can all be checked | Same-run active. P2 still needs a named human review and independent verification |
| `E4_REMOTE_SIGNED` | A remote service signature under the expected site/epoch/key. The signature is verified on receipt and on every replay | Integrity is higher than E3, but the behavior ceiling does not rise. It still does not automatically publish or P2 |

When an old record is missing fields, mark `LEGACY_UNVERIFIED`. It must not be upgraded on the strength of a filename, a path, or a `trusted_source` string. Cache/replay may rate the source as E3/E4, but `freshness=replay` separately stops it from serving as "a new measurement of this session."

`evidence_level` is orthogonal to verification semantics: `verification={kind:formal|execution|model_judgment|intrinsic|none,statement_digest,checker_or_config_digest,coverage}` separately records the verification object and the coverage. `formal` must also bind the proposition to be proved, the proof artifact, and the checker. An execution pass is not the same as correctness. model/intrinsic must not impersonate execution/formal. E4 only raises the guarantee of "who signed which bytes." It does not raise the verification semantics.
Every consumable record must also be marked `evidence_role=result|process|contrast`. process/contrast cannot by itself satisfy a measured premise. A longer trace, more same-model probes, or another model's judge/probe do not raise the level, and they cannot rewrite `supports` as correctness/premise_verified.

## 5. Binding and freshness design

### 5.1 What one evidence envelope has to bind

A versioned sidecar is recommended, rather than breaking the old JSONL first. It contains at least the following fields generated or frozen by the host:

- Identity: `schema_version`, `evidence_id`, `kind=selfcheck|formal|tool_probe`, `source_class`, `evidence_role`, and the derived `evidence_level`.
- Session: `run_id`, `session_id`, the session label. `feedback_seq`/`proposal_key` are bound later when `_record_feedback` reconciles. They cannot be filled in by the model. Also store `claim_id`, `claim_digest`, and `revision_of_claim_digest`.
- Execution: `request_id`, `request_digest`, `receipt_id`, `site_id`, `evaluator_epoch`, `measurement_kind`, `cache_policy`, `origin=executed|cache|outbox_replay`, `execution_attempt_id`, `reproduction_of`, `executor_config_digest`. The configuration digest covers the actual harness/model/environment, the stage list, and the detector version.
- Object: `task_fingerprint`, task/dtype/size, `target_id`, `protocol_version`, and `kernel_sha256` of the actual candidate bytes. A probe must also have `probe_sha256` and `probe_request_digest`.
- Process: result holds only the final state/measurements. process separately stores the host-visible `stage_records[{stage,status,reason,request_digest,artifact_sha256}]`, `stage_manifest_digest`, `trace_digest`, `trace_completeness`, and `termination_reason`. Stage status distinguishes `passed|failed|skipped|not_run|blocked`. contrast stores the baseline/candidate evidence ids and the matched-config digest.
- Failure signals: a deterministic `observation={signal,detector_id,detector_version,source_artifact_sha256,coverage}` and a model `attribution` column. The latter is fixed as `hypothesis`. When `coverage=partial|unknown`, "not detected" must not be written as "did not happen."
- Audit: the host's `executed_at`/`observed_at`, the session start and end, structured measurements, the artifact's relative path/byte count/SHA, and an optional signature/key id. Keys and tokens never enter the envelope.

The binding rules are:

1. run/session/target come from the host configuration of `SelfCheckConfig` or `EvaluationRequest`. seq is used only to reconcile feedback/proposal. The request id is the execution idempotence key. The request digest continues to bind the on-wire request and the candidate bytes (`tcenv/evaluation.py:153-178`, `tcenv/evaluation.py:356-360`). The candidate SHA must be recomputed. At the same time keep a canonical request/execution descriptor and the candidate artifact whose digest can be recomputed. Storing only the digest cannot later prove the run/session.
2. Before every use, recheck the receipt/request/candidate. The epoch must match the current evaluator and the run's `execution.json.observed` (`taic/orchestrator.py:1414-1426`). A formal remote result is then reconciled with the outbox. The same receipt with a different digest is a conflict. It is not a second piece of evidence.
3. Before execution the host reads and freezes the probe bytes, records that "the SHA that was read is the SHA that was executed," and saves a host-owned snapshot or a bounded content descriptor. A path replaced afterwards only makes the audit fail. It cannot pass silently.
4. A kernel timing line of `kind=selfcheck` cannot impersonate `tool_probe`. Without a probe-execution binding, only `supports=kernel_measurement` may be written. It must not be written as "the probe verified the premise." Whether the proposition's semantics exceed the measurement is still left to human review.
5. An overlay saves more than `evidence_sha256`. It also saves the evidence id, the record digest, the level, and the binding-policy version. On consumption it is verified again. The boolean from the first settle is not trusted forever.
6. result and process are reconciled by the same `execution_attempt_id`. When a required stage is missing, failed, or `not_run`, it must not be inferred to have passed from a successful final state. `trace_completeness` means only coverage relative to the host stage manifest. It does not mean the agent's self-report is complete or that the proposition's semantics are complete.
7. When a probe verifies the effect of a revision, the host freezes `contract_digest` before execution (`change_digest`, the target object, `should_fix`/`at_risk`, and each expected observation). Afterwards it links `expected_observation_id → evidence_id → confirmed|missed|regressed|untested|inconclusive` item by item. An aggregate verdict must not swallow a miss/regression. The contract only adds an auditable binding. It does not raise the level, and old evidence cannot be used to fill a new prediction.
8. A revision/contrast link cannot be rewritten. A local pairwise comparison supports only that comparison range. It cannot claim a global or monotonic improvement. A cached baseline is still a replay. Reading the same output again is not an independent measurement. A later judge/score can only generate a derived record with `observed_at` and link the original evidence id. It must not write back the original execution's `verification`, `supports`, or `freshness`.

### 5.2 Probe time, numbers, units, and tolerance

- mtime is kept only as a diagnostic. `freshness=fresh|replay|stale|unknown`: `fresh` requires `origin=executed`, an independent `execution_attempt_id` (also independent when there is a receipt), execution inside the current run/session window, and the claim/contract/probe/kernel/epoch/executor configuration all at the current digest. After any object is revised, the old evidence is marked `stale` and the concrete binding mismatch is kept. If the host time is missing, it is `unknown`. The time the feedback was written to disk cannot stand in for it.
- The new format uses `measurements:[{metric,value,unit,evidence_id}]` in place of "finding a number in a sentence." `candidate_us` is uniformly normalized to `us`. speedup is uniformly a dimensionless `ratio`. A missing unit, a unit conflict, a non-finite value, an illegal value range, or an ambiguous match against several different records at once all fail closed.
- Old-text compatibility still uses the current `max(0.01, |number| * 1%)`, and it is explicit that 0.01 is microseconds on a candidate_us line and a ratio on a speedup line. It is not quietly relaxed for the new format. The new format saves the tolerance-policy version and the actual delta. The tolerance is used only to reconcile displayed values. It does not merge two executions into one.
- A number match proves only that a report field agrees with the proposal's citation. It does not prove that the probe command, the measurement object, or the premise text have the same semantics.

### 5.3 Cache, reuse, and replayability

- The original `executed_at`, origin, and evidence id are never rewritten because of a cache hit. A new read only adds `observed_at` and a reference. Copying evidence does not raise the grade and does not produce a second independent measurement.
- Self-check already forbids the cache. New fields have to cover the local formal cache, copied reports, and outbox replay. Active "new measurement of this session" accepts only `freshness=fresh`. A replay may enter the human queue or a shadow that is explicitly named.
- "Replayable" has two layers: an offline audit can recompute the digest and check the artifact, receipt, and signature. That is the default acceptance. Re-executing the same request is computational reproduction. It may use a GPU or a paid service, **requires human authorization**, and is never the default. Computational reproduction must produce a new evidence id/attempt/receipt (if any)/`executed_at` and point at the original record with `reproduction_of`. It must not rewrite the original record, and it must not count several reads as several executions merely because the request digest is the same.
- When an artifact is lost, a snapshot SHA does not match, or the epoch is missing, keep the record and downgrade it to non-driving. The original evidence cannot be inferred to exist from a SQLite summary.

## 6. Optional signature and hash-chain path

1. **Reuse the existing envelope first.** Do not invent a signature format that exists only for premise. Take the canonical bytes of report/provenance/evidence/receipt as the base (`tcenv/evaluation.py:325-348`), and add a versioned key id, issued_at, and the evidence/probe descriptor. run/session enter the signature indirectly through the request digest. They must still be independently checkable inside the signature.
2. **Who signs, and where the key is.** Only a trusted evaluator/RemoteService signs after the worker's final-state check. The agent, the workspace, and the bridge do not sign. The HMAC private key lives only in a 0600 file on the evaluator host or in a controlled key service. The verification copy uses the existing `signature_key_file` configuration. Neither may enter the repo, the run, the logs, or the model environment.
3. **How to verify.** Receipt, outbox completion/replay, premise settle, and the offline audit all verify the canonical bytes, the key id, the site/epoch, and the request/receipt/candidate/probe binding. An unknown key, a missing key, a bad signature, or a cross-session reference fails closed. It must not silently continue as active on an unsigned record.
4. **The boundary of HMAC.** The verifier holds the same key, so it is not a non-repudiation proof toward a third party. If public audit is needed, evaluate an asymmetric signature separately. Do not list it as a prerequisite.
5. **A hash chain is only auxiliary.** The host log may write `prev_record_digest` and this line's digest, and periodically anchor the chain head to controlled external storage or a signed record. Without an independent anchor, an attacker can recompute the whole chain. A hash chain can only help discover truncation or a local edit. It cannot prove source, time, or numbers.
6. **Leak downgrade.** Revoke and rotate by key id. Freeze that key's eligibility for new E4 evidence. Old evidence enters isolation/human review and is downgraded by the remaining independent binding. Keep the original record and the revocation event. Any remeasurement or remote recovery **requires human authorization**. It cannot rerun automatically.
7. **A signature cannot prove "the number is true."** It proves only that the holder of some key signed these bytes. A wrong evaluator, a wrong input, a compromised trusted end, a stale cached value, a legal replay, and "the report cannot support the proposition" can all happen under a valid signature. A trusted clock is not obtained as a side effect.

## 7. Phased steps

- **Phase 0 (this batch): read-only audit and an evidence inventory.** Output the source, binding, freshness, orphan references, SHA/epoch/receipt/signature, and unknown of proposal → probe → self-check/outer result → overlay/P2. Write only stdout or an explicit report. Do not rerun the kernel. Do not change the run.
- **Later phases (not implemented in this phase).** Host dual-write, structured measurement, a change to the active rules, and signed/remote trusted records are proposed separately. Whether old host records are downgraded to shadow is a separate product decision. It must go through plan-03's authorization. A second `legacy_exception` approval format is not added. Signatures still come last.

## 8. Acceptance criteria

This batch accepts only the read-only audit: every piece of evidence can answer "who wrote it, what was signed/written, which request and object it is bound to, whether it is a new measurement of this session, and which items were not verified." A missing artifact, epoch, or probe-execution relationship must be explicit `unknown/downgraded`. A forged mirror, a cross of run/session/target/protocol/kernel/probe/epoch, an old mtime, a cache/outbox replay, a unit confusion, and a bad signature are replayed only as a **read-only attack matrix**. They do not change active. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

```bash
# 当前已有回归
uv run pytest -q -n 0 tests/shared/test_harness.py
uv run pytest -q -n 0 tests/shared/test_selfcheck.py tests/shared/test_selfcheck_bridge.py
uv run pytest -q -n 0 tests/shared/test_evaluation.py tests/shared/test_evaluation_outbox.py tests/shared/test_remote_client.py

# 本批实现后才可运行：只读证据审计与新测试
uv run python -m taic.cli evidence audit RUN_DIR --json
uv run pytest -q -n 0 tests/shared/test_evidence_chain.py
```

Downgrading old records, the E2H/active rules, `legacy_exception`, signatures, and real-device/remote rechecks are later work. They are not completion conditions of this batch.

## 9. Risk, rollback, boundary, and references

- **Migration risk:** many fields, and old records are incomplete. A sidecar and a versioned policy lower the coupling. Old records are marked unknown rather than forged to completeness. Rollback only stops the new consumer/new active rules. Evidence and audit results are kept. Revoking an overlay that was already issued uses plan-03's existing control.
- **Too strict or too wide:** too strict discards all historical evidence. Too wide treats a replay as a new measurement. Calibrate with a shadow difference report, but do not automatically relax the binding because of a pass rate. A change to the tolerance policy must be versioned and human-reviewed. `legacy_exception` must not be a second approval format or a permanent exemption. If old evidence needs to keep active, it must be another batch and must reuse plan-03's authorization scope and expiry constraint.
- **Host/key risk:** when the host is controlled, both E2 and E2H can be forged. A leak at the HMAC verification end can also forge. `local` cannot be treated as a security boundary (`docs/架构/执行运行时与设备扩展.md:513`). After a leak, downgrade according to section 6. Do not delete the evidence.
- **Semantic risk:** even the strongest execution record may be unable to support the broad wording of a premise. plan-04 delivers only a traceable evidence package. It does not conclude in place of plan-05.
- **Boundary:** plan-01 owns numerics/correctness/the publication gate, plan-03 owns authorization and revocation, plan-05 owns review quality and proposition semantics, and plan-06 owns runtime isolation of untrusted code. This article defines only the evidence source, integrity, binding, freshness, and audit that those decisions depend on.

## Appendix: literature and change index

For lookup only. The body is not restated round by round. None of the paper numbers were reproduced in this repository.

| Date | Where it affects | Evidence file |
| --- | --- | --- |
| 2026-10-25 | The body rules and boundaries that correspond to the literature | `2607.15524_recursive-harness-self-improvement.pdf`, `2608.10178_one-recipe-many-harnesses.pdf`, `2607.07663_rsi-survey-bounded-to-autonomous.pdf`, `2610.14224_harness-squared-recursive.pdf`, `2606.10749_secure-llm-agents.pdf` |
| 2026-10-26 | The current decision, phases, acceptance, and cross-plan ownership | `审核意见-plan-01至09.md` |
