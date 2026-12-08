[English](msl-bundle接入计划.en.md) | [简体中文](msl-bundle接入计划.md)

# msl-bundle integration plan (search supports a multi-file candidate bundle)

Status: **B0–B6 are implemented (see §7 implementation record and deviations at the end)**, edition 24. Edition 23 is the original plan text and is kept in principle. A fact sentence later overturned by code has been corrected in place. The rest follows the original. The body of this edition is still the implementation record at the end. The intended reader is someone who will actually change `taic/`, `experiments/common.py`,
`taic/kernel_catalog.py`, and `tcenv/backends/metal/search_candidate.py`.
Each gap carries a `file:line` anchor. Each phase carries an acceptance node and a negative case, and requires the acceptance assertion to run against the **real runtime object** rather than an intermediate variable
(edition 4 failed on exactly this point: resume's track only changed a local binding).

## What is in the envelope

`msl-bundle` collects one multi-file submission into one text. The magic is `taic-envelope 1`. It is only transport. After decoding it is still an ordinary `CandidateArtifact`. The entry bytes are the same as before encoding.

The candidate directory contributes three kinds of entries. There can be only one Host Tiling file (`host/tiling.c` and `host/tiling.json` are alternatives. The geometry file is counted separately):

| Path | role | Content |
| --- | --- | --- |
| `host/tiling.c` | `host_tiling` | A restricted C99 Host Program. Compiled to a `.dylib` inside the worker |
| `host/tiling.json` | `host_tiling` | The existing linear JSON plan. It cannot appear together with `tiling.c` |
| `host/execution_geometry.json` | `schedule` | Static geometry. Dispatch follows it. `taic-launch` is a cross-audit |
| `device/*.metal` | `device_kernel` | At least one. Multiple device sources are legal |

The manifest, paths, and media types are base64 in the envelope. The file bodies are plaintext. A body is cut by the declared byte count, so a marker line inside the body is not treated as a new segment. The cap on the whole text is **1,000,000** bytes. There are at most 64 entries. `candidate_sha256` is the digest of the candidate manifest. The whole envelope text has a separate transport hash. Changing one byte of any file changes the manifest digest.

The Harness generates the parent-pack manifest. The candidate provides the entries and the geometry entry. It does not write the parent pack itself. Preflight (`preflight_submission`) checks, before the build, that the merged launch is unique, that the workspace bytes equal the ABI span, and that a span written by the Host falls inside capacity. Only after it passes does evaluation and confirmation begin.

`scripts/msl_bundle_pack.py` packs `host/tiling.json` in the B0 layout of this plan. `host/tiling.c` uses the same `encode_envelope`. The suffix decides the parser. A missing geometry, an empty `device/`, or an unmapped path makes the pack script exit nonzero.

```mermaid
flowchart LR
  subgraph src["Candidate directory"]
    host["host/tiling.c or host/tiling.json<br/>exactly one of the two"]
    geo["host/execution_geometry.json"]
    dev["device/*.metal<br/>at least one"]
  end
  env["taic-envelope 1<br/>manifest and paths in base64, bodies in plaintext<br/>at most 1000000 bytes and 64 entries"]
  parent["Harness parent pack<br/>the harness generates the manifest"]
  pre["Preflight<br/>unique launch, workspace bytes, spans"]
  eval["Evaluation and confirmation<br/>dispatch reads ExecutionGeometry"]
  src --> env --> parent --> pre --> eval
```

```text
taic-envelope 1
taic-track msl-bundle
taic-track-version <positive integer>   (optional; written only for a versioned Track delivery)
taic-manifest <base64 of the candidate manifest_bytes>
taic-file <base64 path> <role> <base64 media type> <byte count> <sha256>
<exactly that many bytes of plaintext body>
taic-end-file
... repeat taic-file ... taic-end-file for every entry ...
taic-end-envelope
```

## Geometry relationships among bundle, worker, and scratch

Separate three levels first: the **envelope** only transports multiple files; **ExecutionGeometry** is the candidate's static execution declaration; **ResolvedGeometry** is the geometry document evaluated and frozen by the harness for this instance. The worker must rebuild the latter field by field from the frozen document, including scratch `numel` and `nbytes`. It cannot infer another copy from candidate source.

| Object | Plain-language meaning | Identity and boundary |
| --- | --- | --- |
| OpSpec `workspace` | A named writable intermediate tensor in the task contract, shared by Host and device under that contract | Capacity enters the ABI. The Host submits only a valid `offset/count` span rather than writing arbitrarily up to maximum capacity |
| Candidate `scratch` | Candidate-declared device intermediate storage used by one or more stages | It is neither an OpSpec workspace nor a reference input. Capacity and `init_policy` enter geometry identity |
| Bounded worker | A separate execution process with time, resource, and permission limits | It parses or executes Host Tiling, rebuilds geometry, and runs device work. The control process never loads the candidate `.dylib` |
| `ExecutionGeometry` → `ResolvedGeometry` | From “what the candidate declared” to “how this instance actually launches” | The frozen document enters bundle/artifact/native identity. A worker rebuild mismatch is refused rather than silently repaired |

```mermaid
flowchart TB
  subgraph candidate["Candidate bundle"]
    entries["device/*.metal<br/>host/tiling.c or host/tiling.json"]
    geometry["host/execution_geometry.json<br/>stages, grid, threads, workspace<br/>optional scratch"]
  end
  resolve["The Harness evaluates for this instance<br/>producing ResolvedGeometry and lifecycle"]
  frozen["The control machine freezes the geometry document<br/>non-empty scratch includes numel and nbytes"]
  rebuild["The bounded worker rebuilds field by field<br/>without guessing scratch byte counts again"]
  same{"Are the worker and frozen documents<br/>exactly equal?"}
  reject["TaskContractError<br/>no real execution"]
  host["Execute Host Tiling<br/>the C version is first compiled to a .dylib in the worker"]
  spans["Commit valid workspace spans only after all checks<br/>initialize scratch by init_policy"]
  dispatch["Dispatch each stage from frozen geometry<br/>taic-launch is only a cross-audit"]
  metal["Metal execution and evidence collection"]
  geometry --> resolve --> frozen --> rebuild --> same
  same -->|"No"| reject
  same -->|"Yes"| host --> spans --> dispatch --> metal
  entries --> dispatch
```

See [中间结果复用与Scratch Workspace.md](<中间结果复用与Scratch Workspace.md>) for the complete scratch fields and lifecycle, and [bundle-scratch-worker-geometry.md](bundle-scratch-worker-geometry.md) for the fix where the worker omitted scratch and drifted the identity.

## B0–B6 at a glance

All eight phases are implemented. The numbers are not the construction order. The actual order recorded in §7 at the end is **B0 → B1 → B2 → B4b → B4 → B3 → B5 → B6**. B4b must be finished before the part of B5 that needs a publication identity. The “result” below only summarizes §7. Item-by-item acceptance still follows that section and each phase's body.

| Phase | Delivery | Result |
| --- | --- | --- |
| B0 | Envelope packing, a single wrapper / preflight, a delivery refusal written to disk, the `SessionBrief.track_id` field, multi-device sources sorted by path (fixing the crash of sorting `CandidateEntry` directly) | Implemented. B0's orchestrator acceptance is unit-level. The end-to-end through the real `_one_session_attempt` is in B2 |
| B1 | No production-code change. Prove the projected track, the Host plan, the lifecycle, and “when geometry and source disagree, execution still follows the geometry” | Implemented |
| B2 | `Orchestrator(track_id=)` writes the binding, the evaluator, `SessionBrief`, run/resume, and the retest command | Implemented. The acceptance asserts these three runtime objects, not a local variable |
| B4b | Publication and archive bind the transport hash and the manifest hash at the same time, and check the track. The reason code gains `track_mismatch` | Implemented. No GPU is needed |
| B4 | The confirmation gate freezes the bundle subject and replays the same dispatch: 1 search, at most 3 confirmations | Implemented, including a real GPU node |
| B3 | Sentences that replace the bundle statement and conflict with the single-file statement. The signature skeleton keeps workspace. The trusted surface is registered and re-signed | Implemented. The replacement sentences land inside an already-hashed function body |
| B5 | The new problem `tasks/affine_ramp`, plus a real Host run, multi-stage, and a real Metal self-check | The mechanism and the self-check are implemented. The published speedup of a paid search plus confirmation was not run. `stage_3_search.status = not_run` |
| B6 | Reason codes and five documents aligned with the code closed set (term: only the values or types listed item by item are allowed. Anything outside the list is refused. There is no guess and no downgrade): `v2协议参考.md`, `搜索-v2接线.md`, this note, `experience.md`, `数据层.md` | Implemented |

**Do not confuse B4's counts with timing repetitions.** “One search plus at most three confirmations” describes the `confirm_subject` call/retry limit; it does not mean `reps=3`. The current v2 confirmation first rechecks with the search seed at `reps=3`, then remeasures with a fresh seed at `reps=15`. `confirm_batches` and `confirm_top` are legacy fields that v2 does not read. See [搜索.md](搜索.md) for the confirmation contract.

One run has only one delivery. The track priority of a new run is the CLI `--track`, then `[search].track` in `taic.toml`, then `msl-single`. The current registry also has `tilelang-pipeline`. That Track's delivery shape is in `docs/架构/多DSL-Track实施计划.md`. It is not in this plan's B0 pack script.

From the next section on is the revision record of the edition-23 plan and the implementation deviations of edition 24. The original wording is kept.

To look only at the current integration design, start at §0. To look only at implemented results and deviations, go straight to §7.

## Revision record through edition 23

**Changes in this edition (v23) relative to v22**

1. **Delete the last self-contradictory wording in the body**: v22 had already settled in §2.5/§4/B3 that “no new module-level constant is added, and the replacement text is a local quantity inside the function bodies of `_rules_for`/`system_prompt_v2`,” but the “how to implement” paragraph of §B3 still said
   “`HARNESS_RULES` is split into addressable fragments (each of the four conflicting sentences is a named constant).” It is changed to the only plan:
   **`HARNESS_RULES` keeps its whole original text (only the zero-fill sentence is corrected)**. On the bundle branch, `_rules_for` replaces the rendered text
   “old sentence → a new sentence local to the function body.” That is a runtime string operation, not splitting a constant.
2. **Correct the numbering and the count of the trusted-surface acceptance**: there used to be two “3.”s, and the ending said “these three steps” when there were actually four. Now 1/2/3/4 are in order
   with no repeat, “all four steps are in the same test,” and “a misspelled label → an explicit error” is its own step 4 (no longer stuffed at the end of step 2).

**Changes in v22 relative to v21 (all checked against code)**

1. **Newly added prompt text must land in source that is already hashed**: `trust.py:154-172` hashes only the symbols registered in `_PROMPT_FUNCTIONS`/
   `_PROMPT_CONSTANTS`. v21 required `HARNESS_RULES` to be split into “named fragments” and replaced at bundle render time,
   while registering only the existing symbols — if those replacement sentences were put in an **unregistered** module-level constant, changing them would not change
   `current_prompt_sha1()`, and an old authorization would silently stay valid. The decision: **the four replacement sentences and the geometry/workspace guidance are all named locals inside the body of `_rules_for`**. The whole bundle paragraph is written inside the body of `system_prompt_v2` (both are already / will be registered,
   and `inspect.getsource` hashes the function body together). **It is not allowed** to mention a new module-level constant unless it is also added to `_PROMPT_CONSTANTS`.
   The §2.5 allowlist and the §4 fingerprint list are updated together.
2. **B3's discriminative acceptance covers the new fragments**: two new executable judgments — (a) concatenate the bytes of `prompt_fingerprint_parts()` into a
   blob, and assert that **every** newly added or modified model-visible text can be found in it (if it cannot, it ran off into an unregistered constant);
   (b) do one `inspect.getsource` monkeypatch discriminative assertion **each** for `_rules_for` and `system_prompt_v2`
   (not only `signature_stub`). If the implementation chooses to lift a fragment to module level, each constant is covered once and registered first.

**Changes in v21 relative to v20 (all checked against code)**

1. **The trusted-surface “discriminative power” acceptance is changed to an executable mechanism**: `_symbol_bytes` (`trust.py:154-172`) takes text with
   `inspect.getsource(value)`, so “monkeypatch the source / replace the function object” does not change the file on disk and does not prove
   the fingerprint changes. Change it to monkeypatch `inspect.getsource`: only when the object is
   `TaskBinding.signature_stub` return the original text with one character changed, and delegate the rest to the real implementation → assert
   `current_prompt_sha1()` changes. After `monkeypatch.undo()` it returns to the original value. Then change only the returned text of an unrelated symbol
   (`task_binding.bind_task`) → the fingerprint **does not change**. A misspelled label → an explicit error.
2. **B3 acceptance ⑦ really asserts the second call site**: take the brief from the **real `Orchestrator._session_brief(...)`**
   (`orchestrator.py:3178`; internally `:3234` fills `abi_stub` with `self.binding.signature_stub()`),
   assert `brief.track_id` and `brief.abi_stub`, then hand **this real brief** to `render_contract`.
   A hand-written `dataclasses.replace` is kept only as a pure renderer unit test. The single control must also **regenerate** the brief/`abi_stub`.
   It cannot only change `binding.track_id` and reuse the old bundle stub.
3. **Fill the closed set for an unknown track id**: what `TrackRegistry.get` (`tcenv/track/registry.py:229-246`) raises for an unknown id /
   a version mismatch is `UnsupportedContractCapability` (`contract_errors.py:29`, a subclass of `TaskContractError`),
   **not** `KeyError`. The §2.6 decision table adds that row and states “narrow catch → `(unconfirmed, track_mismatch)`, do not raise.”
   B4b adds a read-from-disk negative case of `track_id="no-such-track"` (`conclusion_of_run` and `publication_reason` both do not raise;
   the resume preparation stage → `ResumeRefused`).
4. **Count correction**: B6 actually lists five documents (`v2协议参考.md`, `搜索-v2接线.md`, this note, `experience.md`,
   `数据层.md`). The “four documents” of §5 becomes five, and the names are listed.

**Changes in v20 relative to v19 (all checked against code)**

1. **`signature_stub` no longer adds a parameter**: `TaskBinding` itself already has `track_id` (`task_binding.py:38`).
   `signature_stub()` (`:123`) is a method with no extra parameter. `presentation()` already selects the track by `self.track_id`
   (`:110`). Neither existing call site (`prompts.py:176`, `orchestrator.py:3234`) passes an argument. Change it to **read
   `self.track_id` inside the method, signature unchanged**, so there is not an extra argument that might split from the binding. The B3 acceptance asserts the output of **both real call sites**
   + `inspect.signature` has only one `self` + after `binding.track_id` changes, both sites return to the single shape together.
2. **Correct the schema anchor of `baselines.json`**: the real path is
   `tcenv/taskcontract/schema/baselines.v1.schema.json` (referenced by `BASELINES_SCHEMA_PATH` at `baselines.py:32`).
   The `schema/baselines.v1.schema.json` written in v19 would make an implementer unable to find the closed set.
3. **B6 adds reason-code document sync**: B4b adds `track_mismatch`. B6 must sync
   the reason closed-set table at `docs/架构/v2协议参考.md:480-499` and the
   `publication_reason` enumeration at `docs/架构/数据层.md:519` (in the code order of `taic/policy.py`), and add an assertion that “the two documents and the code closed set are equal item by item.”

**Changes in v19 relative to v18 (all checked against code)**

1. **Settle how a delivery refusal is written to disk**: `Candidate` has no `kernel_path` field (`orchestrator.py:227-270`).
   `_save` (`:1469-1482`) unconditionally writes `candidates/NNN_<label>/<kernel_name>`. And
   `resume._read_candidates` (`resume.py:553-590`) skips a directory with no kernel file. `resume.py:867-870`
   also refuses a resume with `no candidates/ were stored`. So delete “do not write a kernel file / `kernel_path` is unset,”
   and change it to **keep `_save` + an explicit empty-string placeholder file**. Add one hard requirement: **an empty source never enters the cache** (the new path does not write it;
   the restore path `orchestrator.py:1405-1413` uses `_cache_this("")`, which returns `True` today, and a guard must be added).
   Inside `_one_session_attempt`, state `cand = self._record_delivery_rejection(...)` explicitly,
   or the `finally` `_record_feedback(..., cand, ...)` cannot get the candidate. B2 adds a “resume after a rejection is written to disk”
   acceptance.
2. **Move the new `SessionBrief.track_id` field to B0**: `collect_session(brief, ...)` does not receive the binding
   (`kernel_agent.py:1313`). `SessionBrief` also has no `track_id` today, so “replace the binding” cannot drive B0's
   collect branch. Change: **the field is added in B0** (default `"msl-single"`). The B0 test uses
   `dataclasses.replace(brief, track_id="msl-bundle")`. **B2 is only responsible for filling the value** (by the real `Orchestrator`).
3. **B2 no longer accepts B3's prompt content**: assertions such as `orch.system` containing the bundle paragraph and the conflicting sentences disappearing all stay in B3.
   B2 asserts only the three objects (`orch.binding`/`orch.evaluator.binding`/`SessionBrief.track_id`) and
   “the render function really received this track” (spy the argument, do not assert the text).
4. **Change the publication legacy rule into a decision table**: the old “missing `track` or malformed → `track_mismatch`” contradicted the legacy
   exception that followed it. Now take the unique conclusion by row: missing `track` + a non-envelope best → legacy; missing `track` + an envelope best
   → `track_mismatch`; present but malformed/self-contradictory/not matching the best shape → `track_mismatch`. The compatibility promise covers only
   the two rows “an old single-file record missing track” and “a well-formed current single-track record.”

**Changes in v18 relative to v17 (all checked against code)**

1. **Correct cost completeness**: v17 made `collect_session` hardcode `cost_incomplete=False`, while today's writing is
   `not invocation.saw_tokens` (`kernel_agent.py:1377`), and `_one_session_attempt` looks at this field before booking
   (`orchestrator.py:2677-2688`) — hardcoding would book an unknown cost as 0, exactly the loss to avoid. Change it to keep
   `cost_usd`/`spent`/`not invocation.saw_tokens` as they are. Split the acceptance into “known cost → booked + rejected + no StopRun”
   and “unknown cost → still `StopRun("cost_incomplete")`, and a zero cost must not be forged.”
2. **Correct status semantics**: v17 hardcoding `status="ok"` would rewrite a timeout/process failure as a normal completion. Change it to keep
   `invocation.status`/`error` and the existing diagnostics. `candidate_delivery` is set **only when `status == "ok"` and a
   submission file was written but the bytes are illegal**. It does not swallow a timeout/process/turn failure.
3. **Turn “the same rejected constructor” into an object that can be followed**: add the pure function `tcenv/evaluate.py::rejected_report(...)`
   (`V2LocalEvaluator._rejected` is changed to call it), and the no-GPU disk path of `Orchestrator._record_delivery_rejection(...)`
   — write clearly how `Candidate.source=""`, **the empty-string placeholder file (`_save` writes as usual)**,
   `trace`/`origin`/`cost_usd`/`_failure_feedback` are each recorded. Explicitly do not enter `cache`, do not touch
   `best`/`hangs`/`crashes`, and do not build an outbox. The allowlist adds `tcenv/evaluate.py` and `taic/session_supervisor.py`.
4. **Correct the dependency order**: B0's G21 acceptance originally required going through the real `_one_session_attempt`, and that needs
   `SessionBrief.track_id` (B2) — a circular dependency. Change: **B0 is unit-level only** (construct the bundle binding/brief directly with `bind_task` +
   `replace(track_id=)`). **The real orchestrator end-to-end moves to B2**.

**Changes in v17 relative to v16 (all checked against code)**

1. **Correct G21's closing mechanism**: `collect_session` runs in the session-execution stage (`kernel_agent.py:1428`,
   `session_runtime.py:484`). Raising `CandidateDeliveryError` inside it is recorded by `_one_session_attempt`'s
   `except Exception` (`orchestrator.py:2661-2676`) as `agent_failed` + `cost_usd=None` +
   `cost_incomplete=True` — it never reaches the rejected conversion at request construction, and it drops an already billed cost (`kernel_agent.py:1314-1315`
   already says so). Change: **`collect_session` does not raise**. It finishes computing the cost first, then returns an `AgentResult` with `source=None` + the billed cost +
   `diagnostics={"failure_class": "candidate_delivery", ...}`.
   `classify_result` adds `candidate_delivery → delivery_rejected` (before the `agent_failed` fallback).
   After `ledger.charge(...)`, `_one_session_attempt` uses the same rejected constructor of §2.3 to generate
   a refusal with `stage="delivery"` (it does not call `_eval`, does not occupy a GPU, and does not write an outbox). G21, §2.5, B0, and B2 are synced.
   The negative case is changed to **go through `_one_session_attempt`**, asserting rejected + the cost is booked + it is not `agent_failed`.
2. **Correct the trusted-surface wording**: `system_prompt_v2` and `_check_command` are **not** in `_PROMPT_FUNCTIONS`
   (`trust.py:77-88`), so they, like `signature_stub`, are **new registrations**. The body's claim that they “were already in the fingerprint”
   has been removed.

**Changes in v16 relative to v15 (all checked against code)**

1. **Change the trusted-surface registration of `signature_stub` into an executable mechanism**: it is a **method** of `TaskBinding`
   (`task_binding.py:123`). The module has no symbol of the same name. `_symbol_bytes` at `trust.py:155-172` does
   `getattr(module, symbol)` directly. Registering it the v15 way would make `prompt_fingerprint_parts()`/`current_prompt_sha1()`
   raise `AttributeError`. Change: `_symbol_bytes` supports a **dotted attribute path**, hashes only
   the method source of `TaskBinding.signature_stub`, and reports an explicit error on a parse failure. This helper change in `taic/trust.py` enters
   the §2.5 allowlist. The acceptance first calls the real `prompt_fingerprint_parts()`/`current_prompt_sha1()` to prove it does not crash,
   then proves “changing only that method's source → the fingerprint changes; changing an unrelated function → the fingerprint does not change.”
2. **The confirmation call count of B4 was written wrong**: `confirm_subject` is **1 search + at most 3 confirmations**
   (`for attempt in range(1, BENCH_ATTEMPTS+1)` at `portfolio_confirmation.py:260-296`,
   `BENCH_ATTEMPTS == 3`, `tcenv/bench.py:157`), not “call each once / return twice.” Change it to capture 1 search +
   **every** confirmation run. Each run asserts its own `dispatch/_stages == expected_*`. Each confirmation
   is compared with the search for the sequence and `variant_id`, and the count is checked against the sidecar's `confirmation_attempts`.
3. **Add byte damage on the real submission path**: `collect_session` (`kernel_agent.py:1313-1316`) uses
   `read_text(errors="replace")` + `kernel_text()` to extract a block. It does CRLF→LF normalization and U+FFFD replacement, so a legal envelope whose
   device entry contains CRLF explodes at decode into `a taic-file body is not followed by its end
   marker`. Add gap G21. The §2.5 allowlist adds the bundle branch of `collect_session` (`read_bytes()` + decode without normalization +
   skip `kernel_text()`. Illegal UTF-8 → typed rejected. single is unchanged). The B0 acceptance adds “a CRLF envelope keeps its bytes from collect
   through decode/preflight, a positive case + an illegal-UTF-8 negative case + a single regression.”

**Changes in v15 relative to v14 (all checked against code)**

1. **Add TASK.md's own old launch guidance into B3**: the v2 branch of `render_contract` at `kernel_agent.py:672-674` says
   “the outer layer will not choose grid/threads for you. Write `launch NAME grid=... threads=...`.” This conflicts directly with the bundle's “dispatch follows
   geometry,” and it is in the **same TASK.md**. The conflict table adds that row. The §2.5 allowlist adds
   the bundle branch of `render_contract`. Acceptance ⑧ is changed to **assert on the actual return value of `render_contract` that this old Chinese sentence
   is absent** (checking only the English sentence would let this render surface pass empty), and to assert that the replacement sentence is present and that single still keeps that Chinese sentence.
2. **Add a readable object for B4's “the dispatch stage sequence is consistent”**: the sidecar of `confirm_subject`
   (`portfolio_confirmation.py:267-296`) stores only two reports/identity/seed/`confirmation_attempts`/
   `credits_variant`. It stores no `PortfolioRunResult.evaluation`. A schema-4 report also has no `dispatch_stages`
   → the acceptance is changed to **replace `portfolio_confirmation._evaluate`** (`:122`) and capture **1 search + every confirmation**
   (`v15` once miswrote this as “twice.” The real loop is `for attempt in range(1, BENCH_ATTEMPTS+1)` at `:260-296`,
   `BENCH_ATTEMPTS == 3`, see `tcenv/bench.py:157`). Each run asserts its own `dispatch/_stages` against `expected_*`.
   Each confirmation is compared with the search for the sequence and `variant_id`, and the captured count is checked against the sidecar's `confirmation_attempts`. Or do one more explicit fresh replay. Reading these fields from the sidecar/report is explicitly forbidden.

**Changes in v14 relative to v13 (all checked against code)**

1. **B3's “do not change the constant, only append a cover” plan contradicted itself, and has been replaced by the only implementable plan**: `system_prompt_v2` begins with
   `_rules_for(backend)` (`prompts.py:157`). Metal returns the full `HARNESS_RULES`, so after “only append ignore earlier”
   the old sentences **are necessarily still in the final prompt**, while acceptance ⑧ forbids them from appearing — no implementation can satisfy both. Change:
   `_rules_for(backend, delivery)`, when `candidate_bundle`, **deletes and replaces** the four conflicting sentences (launch decides
   grid/threads ×2, optional dynamic threadgroup bytes, exactly one code block). `single_source` outputs today's body
   (the concrete landing is in v22: the replacement text is a named local inside the body of `_rules_for`. No new module-level constant is added).
2. **Settle the nature of the zero-fill sentence**: it belongs to **constant content that may be modified** (unrelated to track. Both the v1 and v2 engines are wrong),
   so `HARNESS_RULES` will be changed. single's “byte-for-byte unchanged” promise is **narrowed** to
   “byte-for-byte equal to today except for this one correction.” Acceptance ⑧ gives an executable judgment
   (`single_text.replace(NEW, OLD) == TODAY_TEXT`).
3. **Sync the acceptance and the fingerprint note**: acceptance ⑧ asserts separately on the actual return values of `system_prompt_v2` and `render_contract`
   (bundle: each of the four conflicting sentences is absent + the four replacement sentences are present; single: after restoring the correction sentence, byte-for-byte equal to today).
   The fingerprint entry of §4 is changed to list `HARNESS_RULES`/`_rules_for`/`system_prompt_v2`/`render_contract`/
   `signature_stub`/`_check_command`/SKILL.md and “all tracks are re-signed together.”

**Changes in v13 relative to v12 (all checked against code)**

1. **The shape of `baselines.json` was written wrong, and the load entry does not exist**: `baselines.v1.schema.json` is
   `additionalProperties: false` and has no `schema_id` (actually calling `validate` with the document in the plan yields
   `SchemaFailure: $: unknown field 'schema_id'`) → delete that key, and keep only `schema_version + baselines`.
   The repository has no `load_baseline_package`. The real entry is `load_baselines(task_dir, op_name=...)`
   (`baselines.py:145`) → the test is changed to really call it (so a manifest error is caught by the test).
2. **The zero-count positive case contradicted the runtime semantics**: `v2_runtime.py:199-201` refuses `stride < 1` whether or not count is zero
   → the positive case is limited to `count=0, stride>=1`, and the `stride=0` negative case is kept. And `offset >= 0` is stated as a **restriction newly added this phase**
   (today `offset=-1, count=2, stride=2` is let through), so “aligned item by item” cannot be claimed, and the allowlist must explicitly allow replacing
   `HostTilingPlan.execute()` with the shared helper.
3. **The function that really generates the “signature skeleton” was missed**: `TaskBinding.signature_stub()` (`task_binding.py:123-149`)
   explicitly skips workspace, and it enters both the system prompt (`prompts.py:176`) and TASK.md (`orchestrator.py:3234`) →
   bring it into B3: the bundle branch keeps the workspace parameter and writability. single is byte-for-byte unchanged. `taic/task_binding.py` enters the allowlist.
   That **method** is registered on the trusted surface (v16 adds the dotted-path mechanism; see below). The acceptance asserts that both skeletons contain the workspace parameter.
4. **A contradiction in the old prompt was not covered**: `HARNESS_RULES` still says the launch block decides each stage's grid/threads, allows
   optional dynamic threadgroup bytes, and requires exactly one Metal code block (`prompts.py:57-74`).
   `system_prompt_v2:167-171` also still gives grid/threads entirely to the launch block → give a sentence-by-sentence table and a **render-time replacement** plan
   (v14 changed this from “append a cover” to “delete/replace at render time by delivery”; see v14 item 1).

**Changes in v12 relative to v11 (kept)**

1. **Close the baseline landing of B5-b**: add `BASELINES = {"torch_mps": run}` and a closed `baselines.json`
   (`baselines.py:194-207` requires `BASELINES` to be name→callable and the key set to be **exactly** the manifest's set).
   The problem test covers this closure and that the `SEG/BASE/STEP` constants agree.
2. **Change the load-bearing acceptance to fields that really exist**: `report["dispatch"]` does not exist → change to `run.evaluation["dispatch"]` /
   `["expected_dispatch"]` / `["dispatch_stages"]` (`portfolio_runner.py:1066-1077`).
   `workspace_fills` is only in `run.result.execution` (`track_adapter.py:456-459`).
   `median_us` is taken from `report["benchmark"]["candidate"]["median_us"]`.
   `base_runners` is a local variable → the timed self-check is changed to look at `report["benchmark"]["baselines"]` and `report["baseline_us"]`.
   And split **the eval-v2 timed self-check** and **the real search's `confirmed_values`/`conclusion_of_run`** into two segments.
3. **Align the Host Tiling span formula with the execution semantics**: `count == 0 → span = 0` (the naive formula misjudges an empty write as -1).
   Add a negative-start-address check of `offset >= 0`. Extract a pure helper **shared** by preflight and `execute()`, and add a zero-count positive case.
4. **Three sources of deeply nested JSON**: envelope → `EnvelopeError`, geometry (`delivery.py`/shared `schema.py`) →
   `GeometryError`, Host Tiling (`v2_runtime.py:132-136`) → `TaskContractError`. The allowlist and the B0 negative cases are synced.
5. **Unify the dynamic-threadgroup statement**: this phase **does not support** a `[[threadgroup(k)]]` parameter. A static
   `threadgroup T name[N]` is usable. `threadgroup_bytes` is written 0. A nonzero number is not evidence. B3's prompt acceptance is synced.
6. **Clean two leftovers**: the leftover `contract.known_good_sha256` in §6 is changed to
   `fingerprint_document()["known_good_sha256"]`. `cmd_eval_v2` is moved from a `taic/cli.py` allowlist item to
   `tcenv/cli.py` (it is actually at `tcenv/cli.py:87`).

**Changes in v11 relative to v10 (kept)**

1. **Both the oracle and the rounding discrimination of B5-b were written wrong**: on the real path `x` is already fp32 (`round_to` rounds to the declared dtype
   first and then widens, `tensors.py:25-36`; `v2_runtime.py:261-266` does this before calling reference), so
   `.to(x.dtype)` does not output T. Change to an **independent fp64 oracle** (both the ramp and the product are in fp64). The discrimination test is changed to
   a **bitwise comparison on a deterministic input** (good/bad do the same final fp16 cast). Delete the hint that “the test fixed
   `single_round_at_output`” (`rounding` does not enter `SemanticInstanceV2`. The judgment is only
   `tolerances + scaled_error`).
2. **Write the baseline contract and the performance acceptance as they really are**: the baseline receives only `contract.inputs` (`baselines.py:89-100`).
   workspace is also excluded by `track_adapter.py:82-106` → change to a one-argument runner that constructs the fp32 ramp itself, and add
   a **GPU-requiring baseline numeric test**. `--quick` returns before bench (`evaluate.py:623-632`) → B5-b adds
   full/timed evidence and five assertions (the baseline name exists, the time is finite and positive, the speedup is finite, `confirmed_values` is nonempty,
   the published speedup is not `None`). The evidence wording is changed to **steady-state table-reuse**.
3. **Load-bearing evidence no longer induces a preferred algorithm, and does not pretend there is a disk object**: the negative case is fixed as `start=0, step=0` (an all-zero table → a fixed seed
   must be incorrect), so “changing it a little still falls inside the tolerance” is avoided. The search winner is no longer required to read the table. `execution` does not enter the schema-4
   document (`runner.py:404-415`). `V2LocalEvaluator` keeps only the report (`v2_evaluation.py:106-124`),
   so it is changed to a **fresh GPU replay** of the winner/known-good envelope, asserted from `run.evaluation`.
4. **B5-a's dynamic-threadgroup positive case is empty evidence**: a real `[[threadgroup(n)]]` parameter is
   refused by `stage_binding.py:200-204`. PyObjC allocates only when there is a binding (`runtime.py:638-640`). The native path is at
   `native_batch.py:180-185,263-275` → this phase explicitly **does not support it**. Change it to a negative case. Do not call a nonzero number a dynamic-memory positive case.
5. **B3 adds the real MSL ABI of workspace**: “workspace tensors are not function
   parameters” at `prompts.py:170` is wrong in a bundle. Give binding by name, writability must match `access` (`stage_binding.py:181-197,
   248-255`), a full signature/launch block/geometry comparison, and state that bf16 needs a `bfloat` variant.
6. **Keep filling holes in the identity and exception closed sets**: `retest_command` (not `record["command"]`). Both resume and publication require
   `delivery == registry.get(track_id, version=track_version).delivery`. A missing/malformed `result.track`
   fails closed, and the legacy rule is defined. The seed judgment reuses preflight rather than `startswith`.
7. **Preflight adds the span check and four classes of leaked exceptions**: the count/stride/offset span of Host Tiling is moved forward to preflight.
   `RecursionError`, an over-long integer from `json.loads`, an over-long decimal in launch, and `UnicodeEncodeError` of plain source
   are normalized at the source. `cmd_eval_v2`'s `read_text()` is changed to `read_bytes()+decode` inside a narrow boundary.
8. **Small items**: `fingerprint_document()["known_good_sha256"]` + a byte-for-byte `read_bytes()` comparison.
   §5 dependencies add B5-a←B4 and B4b←B2. The reason `min_bytes` excludes `scale_tab` is changed to “the algorithm may recompute it itself.”

**Changes in v10 relative to v9 (kept)**

1. **The `reference.py` example was missing `import torch`**: `load_reference` (`taskcontract/reference.py:471-501`) executes the module as an
   ordinary module and injects no names. Copying it as written would `NameError`. `import torch` has been added.
2. **The example rounded once too often**: `tab[idx].to(x.dtype) * x.float()` first lowers scale to fp16, which contradicts
   the design of `acc_dtype=fp32` / `single_round_at_output` and the fp32 workspace. Change it to
   `(tab[idx] * x.to(torch.float32)).to(x.dtype)`. And set `BASE` to 2049 (>2048, the fp16 spacing is 2, and odd terms are not
   exactly representable), so “pre-rounded scale” and “round only at the output” are distinguishable on this problem's instance. The baseline and `known_good.metal`
   require the same semantics. The new-problem test adds a rounding-semantics discrimination case.
3. **`_failure_record` entered only §2.1, not G15/B2** (v9's summary said it entered; the body did not land it): the G15 row, the B2 change sentence,
   and the B2 acceptance now all cover the second command (the field name is corrected in v11: it is `retest_command`. v10 miswrote it as `record["command"]`).

**Changes in v9 relative to v8 (kept)**

1. **Change the B5-b contract to a shape the oracle can implement**: reference has only `reference(inputs, attrs)`
   (`taskcontract/reference.py:5,133-159`). It cannot get `instance.symbols`, and it cannot get workspace, so
   `SEG/BASE/STEP` change from symbols to **fixed integer attrs** (a v2 attr comes only from `default`, and naturally does not change with size).
   Only `N/NS` remain symbols, `spec_params=["N","NS"]`. And fill in `numerics`/`work_accounting`/`discovery`,
   `formula`/`type_vars`/`cases`, and content of reference and baselines that can be landed directly.
2. **Add a second place for track command propagation**: the differential-recheck
   manual retest command assembled by `_failure_record` (`orchestrator.py:2069`) must also carry `--track msl-bundle`. It enters the change surface and acceptance of G15 and B2.
3. **Count correction**: the B5-b acceptance wrote “the three load-bearing pieces of evidence above.” There are actually four.

**Changes in v8 relative to v7 (kept)**

1. **The change-surface allowlist adds `taic/cli.py`**, and the way TOML's `track` is read is pinned (use only the raw section of the existing `load_raw_config()`,
   do not change `taic/llm.py`, and do not enter `SearchConfig`).
2. **B3 adds the geometry closed-set contract**: the three top-level keys, the required/optional fields of a stage, multi-stage is ordered, the semantics of `threadgroup_bytes`,
   and the real division of labor “dispatch follows geometry, and `taic-launch` is responsible only for the math and workspace cross-check.”
3. **Track wiring adds two entries**: only v2 rebuilds a binding that carries the track (v1 + `--track msl-bundle` → start is refused).
   An injected `V2LocalEvaluator` must check the binding. `tcenv eval-v2` adds `--track`, rebuilds the binding, and passes it through.
4. **The over-limit path before request construction enters the closed set**: a source over the limit of `EvaluationRequest` (`evaluation.py:168-170`) is changed to
   `CandidateDeliveryError`, and two end-to-end negative cases are added.
5. **Write the full exception closed set of the publication disk read**: exceptions of `raw.decode("utf-8")`/envelope decode/entry construction are unified → `sha_mismatch`,
   and a negative case “envelope shape but illegal UTF-8” is added.

**Changes in v7 relative to v6 (kept)**

1. **The pack closure is not recursive**: `V2_STANDARD_FILES` (`loader.py:48-56`) and `STANDARD_TASK_FILES` (`pack.py:37-45`)
   are both **fixed top-level lists**. `task_pack_files()` (`pack.py:246-258`) collects only the top-level files among them that exist. v6's claim that
   `selfcheck/` enters the pack together with `known_good.metal` is wrong. Change to “self-check material does not enter the pack” + an explicit evidence binding (§B5-b).
2. **The symbols of the B5-b contract were undefined**: `base/step` in v6 were neither symbols nor attrs. Name evaluation of `HostTilingPlan`
   (`v2_runtime.py:69-80,169-174`) would get an undefined name. Change the constants to be declared as **symbols** (`BASE/STEP`) and write out
   the role/space/dtype/shape/access of `x/y` in full (§B5-b).
3. **Track wiring missed two local consumers**: `system_prompt_v2(binding)` at `orchestrator.py:693` and
   `V2LocalEvaluator(binding)` at `:743` use the original local variable. Change to “first rebuild the single local `binding`, then assign it to `self.binding`,”
   and assert the actual system prompt and the evaluator's binding in the B2/B3 acceptance (§2.1/B2).

**Changes in v6 relative to v5 (kept)**

1. **The envelope has no `track_version`**: v5's §2.6/B4b required decoding it, but `envelope.py:101-109,265-271`
   passes only `track_id`, and `CandidateArtifact` at `plane.py:368-374` also has no such field. Change the envelope to check only `track_id`.
   `track_version`/`delivery` are cross-checked by `result["track"]` × the registry (§2.6/B4b).
2. **The `@catalog` fix missed a `None` path operation**: after the gate is widened, `self.from_run` is still `None`. `self.from_run / self.best_name` at `orchestrator.py:2368,2373`
   would `TypeError`. B4b requires introducing a unified prior-source display name/path first.
3. **Delete “judge unqualified if the table is not read”**: `workspace_probe` (`v2_runtime.py:945`) looks only at the final bytes. It cannot prove whether the device
   read them. And the device recomputing the formula is a legal algorithm. Load-bearing evidence keeps only “the specified positive case must read the table” + “correctness must be wrong after the same device / a broken host plan,”
   and does not add a task-level refusal semantics.
4. **Settle the shape of `known_good.metal`**: it is a pack file (`taskcontract/loader.py:55,64,418-432`),
   and it stays **raw MSL**. The bundle self-check hands in a separate envelope generated by the packer plus a command. The host material is a test fixture and its sha is recorded in the evidence
   (§B5-b; the pack closure is a fixed top-level list and is not recursive).
5. **Old-configuration compatibility of resume**: `artifacts.py:386-392` explicitly lets schema<3 through. An old v2 run missing `track` is restored as
   `msl-single`. v1 remains `track=None`. Only a track that **explicitly exists but is illegal** / version-mismatched is `ResumeRefused`.

**Fixed in v5, and still kept (unchanged)**:

1. Track propagation of resume is changed to “add a parameter to `Orchestrator`,” and the new-run priority and the omission sentinel are defined (§2.1/B2).
2. The status judgment of `_prior_kernel_text`/`@catalog` was written backwards: the envelope's device body is **plaintext**,
   `_KERNEL_DECL` matches, so the real risk is “accept without decoding.” And the whole seed path of `@catalog` is dead (§1.7/B4b).
3. The selfcheck acceptance contradicted the typed preflight: unify them as `ok=true` + `report.status="rejected"` (§2.4).
4. The exception closed set adds `UnicodeDecodeError`, `LaunchRejected`, `TaskContractError`, and `None` from `parse_launch_spec`,
   and normalizes the two classes of leaks at the source (§2.3/§2.5).
5. B4b includes catalog persistence, `read_bytes()` byte identity, and the binding that looks up delivery from `result.track` (§1.3/§2.6).
6. The trusted surface adds `system_prompt_v2` and `_check_command`. A remote workspace's bundle is refused at start (§B3).
7. B5's acceptance is made executable: the new problem's own discovery/instantiation/reference tests, the MSL and command of `eval-v2`,
   and a negative case that Host Tiling carries the load. `workspace_bytes` asserts the ABI span. The packer's negative cases are corrected. The `1,000,000` byte cap.

---

## 0. Conclusion first

**The main line is unchanged**: the four layers of evaluation/geometry/lifecycle/confirmation already support a bundle and have real-device cases. This time only the search side connects delivery,
wrapping, preflight, the problem statement, and the self-check. It does not newly design an evaluation or confirmation mechanism, and it does not introduce the host-derived geometry mode of KDA/CAKE2.

**Seven premises must be filled first, or “only connect search” cannot produce the first bundle candidate that is truly published successfully:**

1. **The problem**: bundle availability is decided by the OpSpec — the projection requires
   `_require_bundle_shape(..., workspace_declared=authority.workspace_declared)`
   (`tcenv/portfolio/candidate.py:1290-1311`), that is, the authoritative OpSpec must declare `space: workspace`, or the candidate geometry
   must declare a nonempty `scratch` (`bundle_delivery_allowed` judges the union of the two, `tcenv/scratch/spec.py:27-37`. There is no
   candidate yet at start, so a new run still uses the workspace hard gate; see §4).
   And `tasks/*/opspec.json` at that time had **not a single workspace tensor** (including `flash_attention`. Now `tasks/affine_ramp`,
   `tasks/kda`, and `tasks/varlen_kda` all declare `space: workspace`, of which `affine_ramp` is the one B5 added). → B5 must create a problem,
   and it can only **add a problem** (changing an existing problem would change the `opspec/pack` digest and move already closed evidence).
2. **Publication identity**: under a bundle, `sha256(submission text)` and `candidate_sha256` (the manifest) necessarily differ, while the unique publication predicate
   requires the sidecar's candidate digest to equal `result.confirmation_source_sha256`, the hash of `best.metal`, and the hash of the winner's
   `kernel.metal` at the same time (`experiments/common.py:730-760`). Without a change it is forever `sha_mismatch` (§1.3/§2.6/B4b).
3. **The CPU preflight misses two items**: launch uniqueness across devices is checked only after the sources are merged. `workspace_size_problems`
   is called only at runtime bind (§1.4).
4. **The agent loop**: the envelope parse path is already open, but there is no tool that generates a legal envelope. `tcenv eval-v2` also evaluates only a single file,
   and `_check_command` does not inject the track (§2.1/B0/B2).
5. **One crash defect**: concatenating multiple device sources uses `sorted(CandidateEntry)` → `TypeError` (§1.5).
6. **The boundary of an illegal delivery**: `EvaluationRequest.__post_init__` is before the evaluator. And `decode_envelope` raises
   three classes, `EnvelopeError` / a bare `TaskContractError` / `UnicodeDecodeError` (§1.6).
7. **The seed path of the previous kernel**: `@catalog` cannot get a seed at all today, and the dup exemption is set only for `--from` (§1.7).

Five design constraints:

- **One run, one delivery**. `track_id` is decided uniformly by an `Orchestrator` parameter and propagated downward (§2.1).
- **One wrapper + one preflight**: the four consumption paths share `portfolio_for_submission()` / `preflight_submission()`.
- **The parent-pack bytes of a single file are unchanged**. **The publication judgment of a non-envelope text document is byte-for-byte unchanged** (§2.6, including the CRLF regression).
- **Harness authority does not move**: the parent-pack manifest is generated by the harness. The candidate contributes only `entries` and `geometry_entry`.
- **Do not change the R5 fields or `verify_subject_document`**: publication identity is bound by a disk-read decode + a track reverse lookup.

---

## 1. Status recheck

### 1.1 Already verified usable

| Layer | Fact | Anchor |
|---|---|---|
| Track | `msl-single` (`device_kernel`) and `msl-bundle` (`device_kernel`/`host_tiling`/`schedule`, capabilities `workspace`+`multi_stage`) | `backends/metal/tracks.json` |
| Delivery shape | Sub-pack: exactly one `host_tiling`, ≥1 device, the geometry entry fixed at `host/execution_geometry.json` (role `schedule`), and a device source must keep the `taic-launch` block | `track_adapter.py:398-420`, `candidate.py:1351-1388` |
| Parent-pack→sub-pack projection | The parent-pack geometry entry role is `host_tiling` (`candidate.py:83`). After projection it is changed to `schedule` at a fixed path (the media type is also rewritten; see the §2.2 negative case) | `candidate.py:83-96,1466-1495` |
| Host work | Two mutually exclusive paths: `HostTilingPlan` (a closed-set JSON, only `kind: linear` is supported; `start/step/count/stride/offset` are all evaluated as **integers** from instance symbols) and `host/tiling.c` (a restricted C99 Host Program, loops and input-driven scheduling are allowed). Both really execute on the host | `v2_runtime.py:113-260` (`_integer` is at `:169-174`); `search_candidate.py:549-558`, `hostprogram/delivery.py` |
| Workspace tensor shape | `space: workspace` needs `role: output` + explicit `dtype/layout/strides/access`. fp32 makes the span a multiple of 4 (required by the launch syntax) | `tests/support/shape_portfolio_metal.py:175-188` |
| Timing ownership | `inside_timing` is derived by the harness (any active stage that declares `{name, zero}` → enters the timing window). The runtime hard-refuses “write a zero workspace but be outside timing” | `portfolio_runner.py:_lifecycle_factory`, `v2_runtime.py:604-614` |
| `inside_timing=true` on a real device | There is already a direct `evaluate_task` positive case | `tests/backends/metal/test_track_a4.py:1149-1176` |
| Clear semantics | Both v1 and v2 clear only a workspace that **declares `zero`** | `backend.py:633`, `v2_runtime.py:641`, `evaluate.py:660` |
| Correctness workspace | The three correctness trials fill every workspace: `out2` zero, `out1/out3` poison | `tcenv/track/protocol.py:107-140` |
| Envelope | `taic-envelope 1`. Only manifest/path/media_type are base64. The body is plaintext. The cap is **exactly 1,000,000 bytes**, ≤64 entries | `tcenv/track/envelope.py:30-40,87-215` |
| The unique launch block | `unique_launch_block` refuses a second block / a fake marker. `parse_launch_spec` returns `None` when there is no block, and raises `LaunchRejected(ValueError)` when it is illegal | `launch.py:68-143`, `backend/base.py:27` |
| Workspace byte check | `workspace_size_problems(abi, geometry, spec)`. The only call site today is runtime bind | `v2_runtime.py:522-547,586` |
| Combined evidence | Each phase forces geometry identity, per-stage dispatch, and that a bundle must have really run the host plan | `portfolio_runner.py:575-612,900-1032` |
| Confirmation | `confirm_subject` uses the freeze parent pack + reruns `run_portfolio_task` each phase | `portfolio_confirmation.py:130-145` |
| Publication predicate (v2) | The sidecar's candidate digest must == `result.confirmation_source_sha256` == the hash of `best.metal` == the hash of the winner's `kernel.metal`. The reason codes are a **closed set** | `experiments/common.py:664-683,730-760`, `taic/policy.py:791-798` |
| catalog | `archive_confirmed` records only `source_sha256` (the submission text). The blob is addressed by it. `best.*` and `meta.json` are each written atomically | `taic/kernel_catalog.py:149-180` |
| Trusted prompt surface | `_PROMPT_FUNCTIONS` contains `system_prompt`/`render_contract`/`_cap_task` and so on, and **does not contain** `system_prompt_v2`/`_check_command` (the state at the v23 recheck. B3 has registered these two and `TaskBinding.signature_stub`; see §7.1) | `taic/trust.py:77-88` |
| Single-file real device | Host tiling really executes, workspace is read back, a single dispatch, and the lifecycle is not timed | `tests/backends/metal/test_shape_portfolio_gpu.py:269-351` |

### 1.2 Places earlier editions wrote wrong (corrected in this edition)

| Claim (v5 and earlier) | The code fact | Consequence |
|---|---|---|
| “envelope decode produces `track_id`/`track_version` and compares them with `result["track"]`” | The envelope transports only `track_id` (`envelope.py:101-109,265-271`). `CandidateArtifact` has no `track_version` (`plane.py:368-374`). And it also contradicts “do not change the envelope format” | Cannot be implemented. Changed to check only `track_id` + the registry cross-checks the version |
| “Widening the gate of `_search` is enough” | `orchestrator.py:2368,2373` executes `self.from_run / self.best_name` inside the gate. When `@catalog`, `from_run is None` → `TypeError` | End-to-end acceptance crashes before the prior evaluation |
| “Another bundle that does not read the table is judged unqualified” | `workspace_probe` (`v2_runtime.py:945`) records only the final workspace bytes. It cannot observe whether the device read them. And recomputing is a legal algorithm | Infringes candidate freedom, and the evidence does not support it |
| “`known_good.metal` is used directly as the submission of `eval-v2 --track msl-bundle`” | `known_good.metal` is a pack file, pure MSL text (`loader.py:55,64,418-432`). A bundle that receives a non-envelope must refuse | Self-contradictory |
| “resume always takes the value from `track.track_id`” | `artifacts.py:386-392` lets schema<3 through. An old v2 configuration may have no `track` | An old directory cannot resume |
| “resume rebuilds the binding at `cli.py:426` with `replace(track_id=)`” | That local `binding` is used only for `load_snapshot`. The `Orchestrator` that really runs is constructed again at `cli.py:539-550`, and `bind_task` once more at `orchestrator.py:640`. `cmd_run` (`cli.py:185-199`) also does not pass the track | The wiring is ineffective. It still falls back to `msl-single` |
| G13 “an envelope necessarily does not match `_KERNEL_DECL`, so it is treated as having no kernel” | `_KERNEL_DECL = r"\bkernel\s+void\b"` (`orchestrator.py:433`), and the envelope's device body is plaintext, so it **does match** | The direction was written backwards: the real risk is “accept without decoding,” including a truncated/modified envelope |
| “`--from`/`from_catalog` is only a silent skip” | `_search` calls `_prior_kernel_text` only when `self.from_run is not None` (`orchestrator.py:2362-2365`), while `@catalog` is turned into `from_run=None` (`cli.py:177-179`). `_from_text` and the dup exemption are also set only for `from_run` (`orchestrator.py:2410,2435-2437`). The catalog's `best.*` also enters `_external_kernel_texts` (`:2452-2460`) | `@catalog` cannot get a seed at all. Even if it could, it would be judged `external_duplicate` |
| “a bundle session submitting a single file → the bridge returns `invalid_request`” | A single file can construct a legal request. By §2.3 it becomes a rejected `EvaluationResult` at preflight, so the bridge returns `ok=true, result=...` (`selfcheck_bridge.py:411-414`) | Conflicts with this plan's own typed-preflight design |
| The exception closed set has only `EnvelopeError`/`TaskContractError`/`GeometryError`/`LaunchRejected` | `line(b"taic-manifest ").decode("ascii")` at `envelope.py:180` raises `UnicodeDecodeError` directly on non-ASCII. `HostTilingPlan.from_candidate` (`v2_runtime.py:145`) raises `TypeError` for `schema_version=null` and `ValueError` for a string | Both classes can blow up the search at preflight/request construction |
| B4b “change only `experiments/common.py` and `_prior_kernel_text`” | The catalog persists only `source_sha256` (`kernel_catalog.py:167-174`). `_archive_if_confirmed` (`orchestrator.py:4042-4054`) also does not pass the manifest/track | “Keep both digests at the same time” of §2.6 has nowhere to be stored in the implementation |
| “The transport hash uses `read_text()`” | `read_text()` normalizes newlines (`\r\n`→`\n`), which differs from the original bytes | “The judgment is unchanged” for an old CRLF single file does not hold |
| “The trusted surface is only `HARNESS_RULES`/`render_contract`/SKILL.md” | Neither `system_prompt_v2` nor `_check_command` is in `_PROMPT_FUNCTIONS`. This plan changes both | A later independent change of these two model-visible functions would bypass the fingerprint |
| “GPU permission is only in B5” | B4 already has a `confirm_subject` GPU acceptance | Permission is in the general rule of §4 |
| “The cap is 1 MiB” | Exactly `MAX_ENVELOPE_BYTES = 1_000_000` bytes (`envelope.py:35`) | The budget definition must be written accurately |
| Packer negative case “duplicate role” | Multiple `device_kernel` are **legal** (the B5-a positive case is exactly multiple sources) | The negative case contradicts itself and must be deleted |
| “`test_structure.py`/`test_opspec_v2.py`/`test_v2_g0_reference_outputs.py` cover the new problem” | `test_opspec_v2.py` uses a fixed fixture. `test_v2_g0_reference_outputs.py:96-102` parameterizes only RMSNorm/sigmoid | They cannot be treated as evidence for the new problem |

### 1.3 Code gap A: publication identity and catalog persistence

- `orchestrator.py:4093`: `confirmation_source_sha256 = sha256(self._confirm_winner.source)` — the hash of the submission text;
- the sidecar's `candidate_sha256` comes from `verify_subject_document`. It is the candidate **manifest** digest;
- `experiments/common.py:747-755` requires the two to be equal, and also equal to the hashes of `best.metal` and the winner's `kernel.metal`.

Under a bundle the first two necessarily differ → `sha_mismatch` → never published, never archived. Also:
`_confirmation_files` (`common.py:664-683`) hardcodes reading `best.metal`/`candidates/*/kernel.metal` (keeping the existing suffix is enough).
The catalog stores only `source_sha256`. There is no manifest and no track, so “a reader can tell a packed submission” lacks a field on disk.
And `orchestrator._prior_kernel_text` reads the old kernel with `read_text()`. After newline normalization it disagrees with the transport hash of the original bytes.

### 1.4 Code gap B: the CPU preflight lacks launch uniqueness and the launch↔ABI workspace check

`_require_launch_retained(single=False)` (`candidate.py:1384-1388`) requires only “at least one carrier.” Each device
is checked separately. Two devices each carrying one block → the projection passes, until `MetalV2Executor.__init__` merges them and `parse_launch_spec`
explodes. The only call site of `workspace_size_problems` today is `v2_runtime.py:586` (runtime bind). `resolve_geometry`
checks only that the workspace name is in the ABI. Both are pure CPU functions. “Do not build” holds only after they are added to preflight.

### 1.5 A crash defect to fix along the way

`sorted(CandidateEntry)` at `track_adapter.py:198-199` lacks `key=` → `TypeError` (compare `plane.py:409`, which already writes
`key=lambda entry: entry.path`). The fix: add `key` in both places. The regression goes in `tests/backends/metal/`: deterministic concatenation of two devices in reverse order,
and changing the order does not change `candidate_sha256`.

### 1.6 Three classes of delivery-error leaks (corrected in this edition)

1. When `decode_envelope` constructs `CandidateEntry`/`CandidateArtifact`, an unknown role / empty body / illegal path /
   case collision is raised by `plane.py:334-340,383-397` as a **bare `TaskContractError`** (probe: a manifest and a header that are both an
   unknown role reproduces it);
2. `envelope.py:180` raises `UnicodeDecodeError` directly on a **non-ASCII** `taic-manifest` line;
3. `HostTilingPlan.from_candidate` (`v2_runtime.py:145`) gives `schema_version: null` → `TypeError`,
   a string → `ValueError` (leaked through the projection).

4. **Over the size limit**: what `EvaluationRequest._validate` raises for `len(source_bytes) > MAX_SOURCE_BYTES` (**exactly
   1,000,000**, `evaluation.py:168-170`) is an **ordinary `EvaluationError`**. It distinguishes neither “the envelope is bad” nor
   “the single file is too large.” In a bundle session, an over-limit single file or an incomplete over-limit envelope both go here.

`tcenv/evaluation.py:73-80` catches only `EnvelopeError`. The orchestrator does not catch `ValueError` at request construction → the four classes above
(`TaskContractError`/`UnicodeDecodeError`/an oversize `EvaluationError`) all terminate the whole run (the CLI catches only
`TaskBindingError` → a traceback). The bridge happens to be safe today (they are all `ValueError`, caught by
`selfcheck_bridge.py:415-420` as `invalid_request`), but that is a coincidence, not a design.

### 1.7 Code gap C: the path that uses the previous kernel as a seed

- The gate of `_search` is `if self.from_run is not None` (`orchestrator.py:2362`), while `@catalog` is turned into
  `from_run=None` + `from_catalog=True` (`cli.py:177-179`) → the catalog branch of `_prior_kernel_text()`
  never executes. **And inside the gate, `:2368,2373` compute `self.from_run / self.best_name` directly**, so only widening the gate immediately
  `TypeError` — a unified prior-source display name/path must be introduced first (the run directory, or the catalog's `best.*`);
- even if the gate is fixed, `_from_text` and the dup exemption are set only for `from_run` (`orchestrator.py:2410,2435-2437`),
  while the catalog's `best.*` enters `_external_kernel_texts()` (`:2452-2460`) → the seed is judged `external_duplicate`;
- `_prior_kernel_text` uses `_KERNEL_DECL` to judge “is this a kernel.” An envelope **passes** because the body is plaintext,
  so a truncated/modified envelope is also handed to evaluation as a seed (no decode, no manifest check, no track check);
- the disk read uses `read_text()` (`:2437`). After newline normalization it disagrees with the original byte identity.

### 1.8 Gap list

| # | Gap | Anchor | What to add |
|---|---|---|---|
| G1 | No envelope generation tool | — | `scripts/msl_bundle_pack.py` (the only producer is `encode_envelope`, atomic replace) |
| G2 | Parent-pack wrapping is single-file only | `search_candidate.py:94-133` | `portfolio_for_submission()` (returns the already parsed object) |
| G3 | The evaluation entry is fixed to single | `search_candidate.py:164-199` | Share the preflight. Decide whether to inject the launch parser by the provider shape |
| G4 | The preflight chain does not exist | `taic/v2_evaluation.py:79-116` | `preflight_submission()` (including the two items of §1.4) |
| G5 | A delivery error becomes an infrastructure failure at request construction | `evaluation.py:73-80,140-145`, `orchestrator.py:1664-1682` | `CandidateDeliveryError` + a narrow conversion at the call site (§1.6) |
| G6 | The CLI has no error classification | `tcenv/cli.py:120-134` | A shared classification entry |
| G7 | Multi-device source TypeError | `track_adapter.py:198-199` | Add `key=` + a regression |
| G8 | Cross-device launch uniqueness / launch↔ABI workspace are checked only at build time | `candidate.py:1384-1388`, `v2_runtime.py:586` | Call them explicitly in preflight |
| G9 | freeze is single-file only | `search_candidate.py:220-306` | A shared wrapper function |
| G10 | `confirmation_expected` still goes through the single-only `portfolio_for` | `taic/v2_evaluation.py:151-160` | Switch it to the same wrapper function |
| G11 | The track propagation chain does not exist (including resume and Orchestrator) | `cli.py:185-199,426,539-550`, `orchestrator.py:640,1104,3249-3267,4119` | `Orchestrator(track_id=)` + priority + record/restore (§2.1) |
| G12 | **Publication identity conflict** | `orchestrator.py:4093`, `common.py:664-683,730-760` | Disk-read decode binding (§2.6) |
| G13 | The catalog/seed path (including the dead `@catalog` path, a truncated envelope being accepted, `read_text` normalization) | `orchestrator.py:2362,2410,2435-2437,2452-2460`, `kernel_catalog.py:149-180` | §1.7 / B4b |
| G14 | The workspace zero-fill wording is wrong (v1/v2 both clear only a declared `zero`) | `prompts.py:73-74`, `kernel_agent.py:662` | A global correction + a required re-sign |
| G15 | The problem statement has no bundle paragraph. **Two** command generations do not carry the track: `_check_command` (self-check) and `_failure_record` (the differential-recheck manual retest) | `prompts.py:142-200`, `kernel_agent.py:524-585`, `orchestrator.py:2069` | A v2 conditional paragraph + `--track` injection in both places |
| G16 | Two model-visible functions are not on the trusted surface | `taic/trust.py:77-88` | Register `system_prompt_v2` and `_check_command` |
| G17 | No “search-derived lifecycle” positive case, and no multi-stage/multi-source combination | tests | B5-a |
| G18 | The problem library has no workspace problem | `tasks/*/opspec.json` | Add a problem (B5-b, including its own tests and `eval-v2` material) |
| G19 | No evidence support for a new bundle problem (the existing three tests do not cover the new problem) | `test_opspec_v2.py`, `test_v2_g0_reference_outputs.py:96-102` | The new problem's own discovery/instantiation/reference full-size tests |
| G20 | The reason-code closed set does not contain a track mismatch | `taic/policy.py:791-798` | Add `track_mismatch` (append. Do not change existing codes) |
| G21 | **The submission read damages envelope bytes**: `collect_session` uses `read_text(..., errors="replace")` (CRLF→LF, illegal UTF-8→U+FFFD), then extracts a code block through `kernel_text()`. **And it cannot raise**: it runs in the session-execution stage (`kernel_agent.py:1428`, `session_runtime.py:484`). `_one_session_attempt`'s `except Exception` (`orchestrator.py:2661-2676`) records it as `agent_failed` + `cost_usd=None` + `cost_incomplete=True`. It never reaches the rejected conversion at request construction, and it drops an already billed cost (`kernel_agent.py:1314-1315` already says so) | `taic/kernel_agent.py:1313-1316`, `taic/session_supervisor.py:38-58`, `orchestrator.py:2661-2695` | Bundle submission: `read_bytes()` + decode without normalization + skip `kernel_text()`. **Illegal UTF-8 does not raise**. Return an `AgentResult` that **keeps `cost_usd`/`spent`/`cost_incomplete(=not saw_tokens)`/`status`/`error`** and appends `diagnostics.delivery` (`failure_class="candidate_delivery"` **only when `status=="ok"`**). `classify_result` adds `candidate_delivery → delivery_rejected` (it does not swallow timeout/process/turn). **After the existing cost branch**, `_one_session_attempt` calls `_record_delivery_rejection(...)` to generate a typed rejected (no GPU/outbox. An unknown cost is still `StopRun("cost_incomplete")`). single's old behavior is unchanged |

---

## 2. Integration design

### 2.0 Geometry-derivation strategy (a floor + overridable + optionally forced)

**Deviation:** the code has no `search.geometry_mode`. The table in this section is the original text of the edition-23 plan. It was not landed. The current rule is item 8 of §7.3: msl-single must carry its own `/* taic-launch */`. The harness does not derive grid or threads.

From here to the end of this section is original text that was not landed. It is not the current rule. The original intended to hand mechanically derivable geometry to the harness as a floor, and to allow the LLM to override. It locks only when the configuration says forced.

| Mode | Behavior | Configuration |
|---|---|---|
| **Default (auto, not specially marked)** | The harness-derived geometry is written into the problem statement as a **floor** (the default implementation of `grid/threads/workspace`), and **tells the LLM explicitly “this was computed by the harness. You may use it or not”**: the LLM may adopt it directly (and not write `taic-launch`), or write its own `taic-launch` to override (and choose the launch configuration itself when it wants to optimize). | `search.geometry_mode = "auto"` (the default) |
| **Forced (forced, specially marked by the user)** | Execution must follow the harness-derived geometry. The LLM **cannot override** (a written `taic-launch` is also ignored/refused). | `search.geometry_mode = "forced"` |

The points:

- **A floor is not a restriction**: what the harness derives is a **correct default geometry** (`grid = shape/tile`, `threads = warp*32`, workspace summed as declared), guaranteeing “it can run correctly without writing a launch configuration.”
- **Overridable is not indulgence**: when the LLM wants to write a nonstandard but faster launch configuration, it is **allowed and encouraged** to write its own `taic-launch` to override the default — this is exactly “do not restrict the LLM's later ability to internalize”: what can be derived is mechanized (the floor), and what needs creativity is left to the LLM (the override).
- **Forced is the user's choice**: only when the user specially marks forced through configuration is it locked to the harness derivation (for example a comparison experiment, or fixing the geometry to exclude the launch-configuration variable). It is not forced ordinarily.
- **The problem statement must say it clearly**: `TASK.md`/the system prompt explicitly write “the harness has already computed a default geometry `grid=…, threads=…` for you. You may adopt it directly, or write your own `taic-launch` to override, unless the task is configured as forced,” so the LLM does not mistakenly think “it can only be copied.”

This principle absorbs the KDA/CAKE2 experience of “mechanize what can be derived,” and does not lock the space in which the LLM discovers a nonstandard good configuration (for example that init version's 16 TG cannot be derived by the `M/BM` rule).

**Why this design is reasonable (measured on this machine, Apple M4 Max, `gemm` small tier M=256,N=256,K=128, fp16)**:

- **The floor lowers the threshold**: when no launch configuration is written, the harness derives `grid=(N/BN,M/BM)=(4,4,1)` and `threads=(32,2,1)`. The kernel is correct and close to the MLX level — it can run correctly without a configuration, but it is not locked.
- **Overridable keeps creativity**: in the search the LLM chose **16 threadgroups × 256 threads** itself (not something the `M/BM` rule can derive). Measured, it was faster than the default 4×4. If the harness owned all of the geometry, this better solution would never appear.
- **Forced is for comparison**: when comparing the pure algorithm difference of two algorithms under the same grid/threads, `geometry_mode=forced` locks it to the harness derivation. The LLM cannot override, and the comparison is fair.
- **Mechanization saves repeated learning cost**: making the LLM learn to choose a launch configuration takes “read the document + write a probe + measure + correct,” and every candidate and every shape starts over. Harness derivation is a zero-cost mechanical computation, written correctly once, and every candidate benefits. This is the gain of “mechanize what can be derived,” not “the LLM cannot do it.”

Taken together, these four: the floor lowers the threshold, overridable keeps creativity, forced guarantees the comparison, and mechanization saves repeated labor — a tradeoff repeatedly verified by measurement, not invented behind closed doors.

### 2.1 track: the value, the priority, and the propagation (said once)

Two names must not be mixed: **`track_id`** = `"msl-single"` / `"msl-bundle"`. **`delivery`** = the registry's
`"single_source"` / `"candidate_bundle"` (used only for checking. It is not transported separately).

**Priority of a new run**: CLI `--track` > the same-named item in `taic.toml` > `msl-single`. The parser's `--track` must
`default=None` as an **omission sentinel** (so “unspecified” and “explicit `msl-single`” can be distinguished, and resume has something to check).

**The only entry is an Orchestrator parameter** (v4's local `replace` is ineffective wiring):

| Step | Change |
|---|---|
| `Orchestrator.__init__` | Add `track_id: str = "msl-single"`. Inside: `track = load_track_registry().get(track_id)` + `require_available()`. `track_id=="msl-bundle"` and the problem has no `space: workspace` → `RunStartError`. Then **first rebuild the single local variable** `binding = replace(binding, track_id=track_id)`, **then** `self.binding = binding` (`bind_task` itself adds no parameter, `task_binding.py:178-187`). The order cannot be reversed: `system_prompt_v2(binding)` (`orchestrator.py:693`) and `V2LocalEvaluator(binding)` (`:743`) read the **local variable**. If only `self.binding` is changed, the problem statement and the evaluator still fall back to `msl-single` |
| `cmd_run` (`cli.py:185-199`) | Pass the parsed track to `Orchestrator(...)`. **If it is not passed, it does not take effect** |
| `prepare_resume` (`cli.py:426,539-550`) | Take the recorded value from the `track` block of `run_config.json` and pass it to `Orchestrator(track_id=recorded)`. **Old-configuration compatibility**: `artifacts.py:386-392` lets schema<3 through, so (a) a v2 `run_config` missing `track` (an old directory) → restore as `msl-single`; (b) v1 keeps `track=None` (do not pass it); (c) only a `track` that **explicitly exists but is illegal** is `ResumeRefused`. The criterion includes **internal consistency**: `delivery` must equal `registry.get(track_id, version=track_version).delivery`, otherwise (for example `track_id=msl-bundle` + `delivery=single_source`) → `ResumeRefused`. A malformed `track` block (not a dict, a missing field, a wrong type) → `ResumeRefused` (do not raise a bare exception). The `taic resume` parser adds `--track` (`default=None`): if it is given and differs from the record → `ResumeRefused` |
| run_config/result | The `track` block is derived from `load_track_registry().get(self.binding.track_id).document()` (including `track_version`/`delivery`), replacing the hardcoded `"single_source"` (`orchestrator.py:1104,4119`) |
| Evaluation | `V2LocalEvaluator(binding)` uses `self.binding.track_id`. `evaluate_candidate(..., track_id=...)` passes the argument explicitly |
| Confirmation | `_confirm_v2` → `confirm_candidate(..., track_id=self.binding.track_id)` → `confirmation_input` selects the wrapper branch |
| Session | `SessionBrief.track_id`: **adding the field belongs to B0** (`kernel_agent.py:84-143` does not have it today. `collect_session` can get only the brief, not the binding). **Filling the value belongs to B2** (`orchestrator.py:3249-3267` passes `self.binding.track_id` when it constructs the brief) → `_check_command` appends `--track`. The conditional paragraph of `render_contract` uses it |
| The manual retest command | The **`retest_command`** written by `_failure_record` (`orchestrator.py:2069`) (the key name is in `_RECHECK_KEYS`, `orchestrator.py:144`; the assignment is at `:2086`) must also append `--track msl-bundle` in a bundle run (otherwise the command in the differential-recheck record treats an envelope file as single and refuses it). In a single run that field is character-for-character unchanged |
| Self-check bridge | **No new parameter**: the binding of the `V2LocalEvaluator` the bridge uses already carries the track. It only requires `preflight_submission()` to take effect on the bridge path |

- **Only v2 rebuilds a binding that carries the track**: v1's `--track` allows only `msl-single` (equivalent to not passing it).
  Explicitly giving `--track msl-bundle` on v1 → **`RunStartError` at start**. It must not silently run as v1 single.
- **An injected executor is also checked**: when the caller injects a `V2LocalEvaluator` (a test or a remote), `Orchestrator` must check
  `evaluator.binding.track_id == self.binding.track_id`. A mismatch → `RunStartError`
  (otherwise a bundle problem statement and a single evaluation would split silently).
- **One run, one delivery**: a real submission that does not match → typed rejected (a bundle run submits a single file / a single run submits an envelope).

**Acceptance must assert the runtime objects** (the lesson of v4): ① `orch.binding.track_id`; ② the real evaluator's
`orch.evaluator.binding.track_id` (the v2 local executor); ③ the `SessionBrief.track_id` generated at `orchestrator.py:3249-3267`. Also: when resume has no `--track`, the three above are still bundle. A different value → `ResumeRefused`.

**The suffix is not changed**: `file_ext` is decided by the backend. It pulls `SessionBrief.file_ext`, `kernel_name`/`best_name`,
`resume._kernel_name`, and `kernel_catalog`/`from_catalog`. A bundle's submission file is still `<...>.metal`. It identifies itself by magic.

**seed (settled)**: `seed_name` is a read-only property (`kernel_agent.py:144-149`). `prepare_session` (`:1118-1123`)
uses `work / brief.seed_name` directly. So the name is not changed and `None` is not passed: the first bundle session (no legal envelope seed)
uses `seedless=True`. A later session / a resume puts the **envelope original text** into `seed_source` (the file is still called `kernel.metal`).
In no case is the envelope split into single files.

### 2.2 The single wrapper function (returns the already parsed object)

```python
portfolio_for_submission(submission: str, plan, *, authority, track_id: str)
    -> tuple[CandidateArtifact, PortfolioCandidate]
```

- **single branch**: do a shape check first — `is_candidate_envelope(text)` or “contains a `taic-envelope 1` line but is incomplete”
  → `CandidateDeliveryError`. Then reuse the product of `envelope_entries()` (`device/candidate.metal` +
  `coverage_plan/portfolio.json`, `geometry_entry=None`, planner `{"id":"taic.search.single","version":1}`,
  `PROTOCOL_EPOCH=1`) and `parse_portfolio()` once, so the single-file parent pack is byte-for-byte unchanged.
- **bundle branch**: `is_candidate_envelope()` is false or `decode_envelope()` fails → `CandidateDeliveryError`.
  Assert `candidate.track_id == "msl-bundle"` (do not silently reattach the track), then map mechanically:

| Sub-pack entry (role) | Parent-pack entry (role) | Extra check |
|---|---|---|
| `device_kernel` (≥1, path unchanged) | `device_kernel`, same path, same bytes | Multiple sources need the §1.5 fix first. **≥2 are allowed** |
| `host_tiling` (exactly 1 = the Host Tiling plan) | `host_tiling`, same path, same bytes | Must not land on `host/execution_geometry.json` |
| `schedule` (`host/execution_geometry.json`) | **`host_tiling`**, same path, same bytes | The path is fixed **and `media_type == "application/json"`** |
| (none) | `coverage_plan/portfolio.json` (role `launch`) | Generated by the harness: a single variant, an always-true guard, `fallback=None` |

Manifest differences (bundle only): `variants[0].entries` = every non-geometry entry. `variants[0].geometry_entry` = the geometry path.
planner `{"id":"taic.search.bundle","version":1}`. `freeze.protocol_epoch = 2` (`validation.py:130` checks only `>=1`).
The function returns the **already parsed** `PortfolioCandidate` + the decoded `CandidateArtifact`. The caller does not parse a second time.

Refusal list (actionable diagnostics, all CPU): ① a bundle run receives a non-envelope/truncated envelope; ② a single run receives an envelope;
③ after decoding, `track_id != "msl-bundle"`; ④ the `schedule` count/path/media_type does not match; ⑤ the Host Tiling plan and the geometry share a path;
⑥ the geometry entry is also listed in `variants[0].entries`; ⑦ a role outside `{device_kernel, host_tiling, schedule}`;
⑧ the problem has no workspace tensor; ⑨ a device source has no `taic-launch`, or contains a quoted `#include`. The order may align with
`evaluate_task` (`runner.py:614-625`).

### 2.3 Preflight layers and the exception closed set

`preflight_submission(binding, submission, *, target) -> PreflightOutcome` (`.candidate`/`.portfolio`/
`.rejection(stage, message)`), all CPU, **no build**:

1. shape and decode (§2.2, including track_id and the schedule path/media_type);
2. parent-pack construction + `parse_portfolio()` (once);
3. `project_provider()` (including role/workspace/`HostTilingPlan`);
4. **cross-file launch uniqueness**: `unique_launch_block(combined_candidate_source(projection.candidate))`;
5. `resolve_geometry(candidate geometry, instance, abi, limits)`;
6. **launch↔ABI workspace**: `parse_launch_spec(combined, launch_constants(instance))` being `None` → a defect.
   `workspace_size_problems(abi, resolved, spec)` nonempty → a defect;
7. **span check of the Host Tiling plan (pure CPU, extracted as a shared helper, and it must be in preflight)**: extract
   the rules of `v2_runtime.py:198-206` into a **pure function** (for example `host_write_span(write, abi_nbytes) ->
   problems: list[str]`). Preflight and `execute()` **share the same copy**, so the two rules do not drift. The rules must align item by item with today's execution
   semantics:
   - `stride >= 1` holds **unconditionally** (`count == 0` also does not let `stride < 1` through — this is exactly today's
     behavior at `v2_runtime.py:199-201`);
   - when `count == 0`, `span = 0` (**not** `offset + (count-1)*stride + 1`. For example
     `count=0, stride=2, offset=0` computes to `-1` under the naive formula, misjudging an empty write the runtime accepts as illegal);
   - when `count > 0`, `span = offset + (count-1)*stride + 1`, and `offset >= 0` is required;
   - `count >= 0`, and `span * nbytes <= abi_workspace_bytes(workspace)`.
   **`offset >= 0` is a restriction newly added this phase. It is not “aligned item by item with today”**: today checks only `count < 0 or stride < 1 or
   span < 0` (`v2_runtime.py:199-201`), so the span of `offset=-1, count=2, stride=2` is 3 and is let through,
   but the first write lands at a negative address. To deliver “preflight stops an out-of-range host write,” this must be added explicitly. Therefore it also requires
   **allowing `HostTilingPlan.execute()` to be changed** (replace the same rule on the execution side with the shared helper). This is not pure normalization.
   The §2.5 allowlist must write it explicitly (see below).

**Exception closed set (missing one turns a new negative case into a search crash)**

| Source | Type | Handling |
|---|---|---|
| decode (`envelope.py`) | `EnvelopeError`, a candidate-caused `TaskContractError`, `UnicodeDecodeError` | Convert to `CandidateDeliveryError` at the **call site**. Prefer normalizing `UnicodeDecodeError` to `EnvelopeError` at `envelope.py:180` (the minimal hardening §2.5 allows) |
| parent-pack parse | `TaskContractError` | Belongs to `stage="delivery"`. “The manifest we generated is itself illegal” is a harness bug, first dug out by a B0 self-check case |
| projection / geometry | `GeometryError`, `TaskContractError`, `TypeError/ValueError` of `HostTilingPlan` | The first stays as `geometry`. The latter two are normalized to `TaskContractError` **at the source** (§2.5). Preflight recognizes only `TaskContractError` |
| launch | `LaunchRejected` (`backend/base.py:27`) | `stage="launch"`. `None` from `parse_launch_spec` also counts as a defect |
| a harness invariant | —— | An assertion inside `run_portfolio_task` stays fatal |
| size | source over the limit of `EvaluationRequest` (`evaluation.py:168-170`) | This is a property of **the submission text itself** (the model wrote an oversized file/oversized envelope), not a scaffolding failure → raise `CandidateDeliveryError` there (the internal 1,000,000 byte cap stays unchanged), so it and a decode error take the same rejected path |
| deeply nested JSON (**three sources**) | `RecursionError`: `loads_strict` at `envelope.py:181-184`, the geometry `loads_strict` at `delivery.py:180-186`, and the bare `json.loads` of `HostTilingPlan` at `v2_runtime.py:132-136` — all three catch only `UnicodeDecodeError`/`SchemaError`/`JSONDecodeError`. A deeply nested input leaks a bare `RecursionError` | Normalize each at the source: envelope → `EnvelopeError`; geometry → `GeometryError` (`delivery.py`, or unify both `loads_strict` calls into one shared wrapper that catches `RecursionError`, and `schema.py` is also put on the allowlist); Host Tiling → `TaskContractError`. The call site still recognizes only these three types. Do not use a broad `except` |
| an over-long integer JSON | a bare `ValueError` from `json.loads` (Python's 4300-digit limit; `v2_runtime.py:132-136` catches only `UnicodeDecodeError/JSONDecodeError`) | Add `ValueError` (the class outside `JSONDecodeError`) inside `HostTilingPlan.from_candidate` → `TaskContractError`. Handle the same path of the geometry entry together |
| a launch decimal | a bare `ValueError` of `int(tok)` (`launch.py:536-541`, an over-long digit string) | Convert to `LaunchRejected` at the source in `launch.py` (it inherits only `ValueError`. Preflight recognizes only it) |
| plain-source encoding | `UnicodeEncodeError` of `self.source.encode("utf-8")` (`__post_init__` at `evaluation.py:130-145` and `_validate` at `:166-170`; a lone surrogate) | Convert to `CandidateDeliveryError` at the source in `evaluation.py` (the same path as over the limit) |
| identity | `candidate_sha256` does not match | **Always fail-closed**. Do not downgrade |

**Do not** catch with one `except ValueError` — that would also swallow a caller error outside `TaskContractError`.

Three use sites: `V2LocalEvaluator._evaluate`, `tcenv/cli.py:cmd_eval_v2`, and `evaluate_candidate`.
The orchestrator request-construction boundary does one thing: `except CandidateDeliveryError` → an `EvaluatedReport` with `status="rejected"`,
`stage="delivery"` (no outbox is built, no GPU is occupied, and it can be reproduced deterministically).

**This path covers only after “the submission text has already been obtained and has entered the evaluation request.”** A delivery error at the submission-read stage (G21: illegal UTF-8)
happens inside **session execution**. It cannot rely on raising `CandidateDeliveryError` — the wide `except` of `_one_session_attempt`
would turn it into `agent_failed` + `cost_incomplete=True`. It takes another closing path:
`collect_session` returns an already billed `AgentResult(diagnostics.failure_class="candidate_delivery")` →
`classify_result` → `delivery_rejected` → `_one_session_attempt` calls the **same** rejected
constructor **after booking** (`status="rejected"`, `stage="delivery"`). The two paths must produce the same record shape. Only the entry differs.

### 2.4 The consumption paths share one source (including the bridge's behavior)

| Path | Today | Changed to |
|---|---|---|
| Formal evaluation during search | `V2LocalEvaluator._evaluate` → `evaluate_candidate` | `preflight_submission` + the wrapper branch |
| Agent self-check | `tcenv/cli.py:cmd_eval_v2` (`:121-134` uses the default binding and does not pass the track) → `evaluate_candidate` | The parser adds `--track` (`default=None`) → `replace(bind_task(...), track_id=...)` → `evaluate_candidate(..., track_id=...)`. **File reading also enters the same narrow boundary**: today `src = Path(a.kernel).read_text()` (`tcenv/cli.py:111`) is **before** the classification `try` (`:120`), so illegal UTF-8 is a traceback directly → change to `read_bytes()` + `decode("utf-8")` inside the `try` (`UnicodeDecodeError` → exit code 2). Error classification is shared (exit code 2 = an illegal argument/delivery, 1 = the candidate is judged negative) |
| selfcheck bridge | `evaluator.selfcheck(request)` | The same as above. **The acceptance of a delivery mismatch is `ok=true` + `report.status="rejected"` + `stage="delivery"` + no GPU** (`selfcheck_bridge.py:411-414` returns a rejected result as-is. It does not become `invalid_request`) |
| Confirmation freeze | `confirmation_input` → `envelope_entries` | `portfolio_for_submission(..., track_id=...)` |
| Confirmation expected | `V2LocalEvaluator.confirmation_expected` → the single-only `portfolio_for` | The same wrapper function takes `variants[0]` |

`evaluate_candidate`'s `geometry_resolver_factory`: inject it only when the parent pack's provider has **no** `geometry_entry`.

### 2.5 The allowed change surface (changed to an allowlist, so “do not change” does not conflict with the implementation)

Allowed (and only these semantic changes):

- `tcenv/backends/metal/track_adapter.py:198-199`: `key=`;
- `tcenv/track/envelope.py:180`: a non-ASCII manifest line → `EnvelopeError` (**the format is not changed**);
- `tcenv/backends/metal/v2_runtime.py::HostTilingPlan.from_candidate:145`: `TypeError/ValueError` of `int(...)` → `TaskContractError` (the parse semantics are not changed);
- `tcenv/backends/metal/v2_runtime.py::HostTilingPlan.execute:198-206`: extract the span rule into a **pure helper shared by preflight and
  `execute()`** (the preflight side belongs to `stage="delivery"`), and add the `offset >= 0` restriction.
  This is a behavior change (today a negative offset is let through). It must be covered by the positive and negative cases of §B0;
- `tcenv/evaluation.py`: `CandidateDeliveryError` + a narrow conversion at the decode call site + source classification of an over-limit source and `UnicodeEncodeError`;
- `tcenv/track/envelope.py`, `tcenv/track/delivery.py` (or the shared `tcenv/schema.py::loads_strict`):
  `RecursionError` → `EnvelopeError` / `GeometryError` (together with the existing non-ASCII manifest);
- `tcenv/backends/metal/launch.py`: `ValueError` of `int(tok)` → `LaunchRejected`;
- `tcenv/cli.py`: **`cmd_eval_v2` is here** (`tcenv/cli.py:87`, not in `taic/cli.py`) — the parser adds `--track`,
  rebuilds the binding, passes through `evaluate_candidate(..., track_id=...)`, and changes the preceding
  `Path(a.kernel).read_text()` (`:111`) to `read_bytes()` + `decode` inside a narrow boundary (§2.4);
- `tcenv/backends/metal/search_candidate.py`: wrapping/preflight/`evaluate_candidate`/`confirmation_input`;
- `taic/cli.py`: `cmd_run`/`prepare_resume` pass the track, and both the run and resume parsers add `--track` (the omission sentinel).
  **TOML's `track` is read only in the CLI**: use the existing `load_raw_config()` (`taic/llm.py:350-361`, which returns the merged raw
  section dictionary) to take `raw.get("search", {}).get("track")`. **Do not change `taic/llm.py`, and do not add `track` to
  `SearchConfig`** (it is a task-binding fact, not a search knob);
- `tcenv/evaluate.py`: add the pure function `rejected_report(...)` (a shared rejected `EvalReport` factory);
- `taic/v2_evaluation.py`, `tcenv/cli.py`, `taic/orchestrator.py`, `taic/kernel_agent.py`,
  `taic/session_supervisor.py`, `taic/selfcheck_bridge.py` (change only wording/classification/a new no-GPU disk helper,
  not the protocol);
- `taic/prompts.py`: correct the zero-fill sentence of `HARNESS_RULES` (the constant body may be changed; **do not create a new module-level constant in order to split**),
  `_rules_for(backend, delivery)` adds a `delivery` parameter and **replaces** the four conflicting sentences on the bundle branch,
  and the conditional paragraph of `system_prompt_v2` and `prompts.py:170` are corrected. **Replacement text and the bundle paragraph are written entirely inside
  the function bodies of `_rules_for`/`system_prompt_v2` (named locals)**. Do not add an unregistered module-level prompt constant.
  If one is added, `_PROMPT_CONSTANTS` (`trust.py:90-95`) must be appended at the same time, and it enters B3's discriminative coverage;
- `taic/kernel_agent.py::SessionBrief`: **add the field `track_id: str = "msl-single"`** (`kernel_agent.py:84-143`
  does not have it today, and `collect_session(brief, work, invocation)` (`:1313`) can get only `brief` — it **cannot get
  the binding**, so “replace the binding” cannot tell the collect branch that it is a bundle). The field lands in **B0**.
  The B0 test uses `dataclasses.replace(brief, track_id="msl-bundle")`. **B2 is only responsible for the real `Orchestrator`
  filling it** (the brief-construction site in `orchestrator.py` passes `self.binding.track_id`).
- `taic/kernel_agent.py::collect_session:1313-1316`: **the bundle submission read** is changed to
  `submit_path.read_bytes()` and then a strict `decode("utf-8")` **with no newline normalization**, and **skips** the `kernel_text()`
  block extraction (the envelope must enter preflight/decode byte for byte). single still takes today's `read_text(errors="replace")`
  + `kernel_text()`, byte for byte unchanged.
  **`collect_session` never raises because a delivery is illegal** (it runs in the session-execution stage; see G21), and **it must not rewrite the cost/
  status semantics**:
  1. **Keep the cost fields as they are**: `cost_usd=invocation.cost_usd`, `spent=<today's statistic>`,
     `cost_incomplete=not invocation.saw_tokens` (the existing writing at `kernel_agent.py:1377`).
     **Do not hardcode `cost_incomplete=False`**: `_one_session_attempt` at `orchestrator.py:2677-2688`
     looks at this field before booking. Hardcoding would book an unknown cost that “has no token count” as 0 — exactly the cost loss to avoid.
  2. **Keep the status/error fields as they are**: `status=invocation.status`, `error=invocation.error`, and keep the `diagnostics` computed today
     (the existing branch of `failure_class` is not moved). **Do not hardcode `status="ok"`**, or a
     `timeout`/`process_failed` would be rewritten as “completed normally” and then classified as `delivery_rejected` by the new branch, covering
     the existing agent/provider failure semantics of `classify_result`.
  3. **`candidate_delivery` is used for only one situation**: the session **completed normally** (`status == "ok"`), a submission file was really written,
     but the bytes are not legal UTF-8. Then **append** to the existing diagnostics
     `diagnostics["delivery"] = {"stage": "delivery", "reason": "invalid_utf8", "path": ...,
     "message": ...}`, and set `failure_class` to `"candidate_delivery"`. `source=None`.
     If `status != "ok"`, **do not add** `delivery` and do not change `failure_class`. Today's timeout/process/turn semantics apply.
- `taic/session_supervisor.py::classify_result:38-58`: add a branch
  `failure_class == "candidate_delivery"` → the new outcome `"delivery_rejected"`. It is reachable only when
  `status == "ok"` and `source is None` (see the previous item), so it does not swallow a timeout/process/turn failure;
- `taic/orchestrator.py::_one_session_attempt:2677-2700`: the cost branch **is not moved**
  (`cost_incomplete` still `StopRun` first. A known cost is still booked by `ledger.charge(...)`).
  When `outcome == "delivery_rejected"`, **after** `ledger.charge(...)` call the **no-GPU disk**
  helper below (it is not `_eval`), then enter the next round as usual:
  - **The shared rejected `EvalReport` factory**: add a pure function in `tcenv/evaluate.py`
    `rejected_report(task, dtype, size, mode, *, stage, message, seed, target_id) -> EvalReport`
    (`status="rejected"`, no `build`, covered by `BUILD_FREE_STATUSES`). `V2LocalEvaluator._rejected`
    (`taic/v2_evaluation.py:62-76`) is changed to call it (it still needs a legal `EvaluationRequest`, so it **cannot** be used for
    the illegal-UTF-8 path — that is the point this plan has to write clearly);
  - **`Orchestrator._record_delivery_rejection(label, *, stage, message, plan, origin, diagnostics_path)
    -> Candidate`**: follow the record shape of `_eval` and do these things by hand (**do not copy half of `_eval`**, and do not leave only an event with no candidate):
    `cand = Candidate(idx=len(self.candidates), label=label, source="", plan=plan,
    correctness_only=self.search.correctness_only, origin=dict(origin or {}))`
    → `cand.report = rejected_report(...)` (`stage="delivery"`, and `message` carries the diagnostics path and
    the actionable hint “repack and submit by bytes”) → `cand.cost_usd = self.ledger.total_usd`,
    `cand.t_s = self._elapsed()` → `self.candidates.append(cand)` → `self._save(cand)` →
    `self.trace.append({"idx": cand.idx, "label": label, "status": "rejected", "speedup": None,
    "cost_usd": cand.cost_usd, "t_s": cand.t_s, "improved": False, "within_noise": False,
    "delivery": {"stage": "delivery", "reason": ..., "diagnostics_path": ...}, ...})` →
    `self._publish_state(inflight=None)` → put `cand.report.message` into `self._failure_feedback`,
    so the next session sees “the last submission was not legal UTF-8.”
    Explicitly **not done**: changing `self.best`, touching `hangs`/`crashes`, building an outbox, calling `_eval`/`_evaluate_report`.
    Also `_one_session_attempt` must catch the return value: `cand = self._record_delivery_rejection(...)`,
    or the `finally` `_record_feedback(..., cand, ...)` cannot get the candidate that was just written (it would become an event only, with no candidate).
  - **`Candidate.source` is recorded as the empty string** (not the text after U+FFFD replacement). **`_save` is called as usual**, so the disk will have
    `candidates/NNN_<label>/<kernel_name>`, this **empty-string placeholder file** — this is deliberate, not “there is no kernel file”:
    `Candidate` has no `kernel_path` field at all (`orchestrator.py:227-270`). `_save`
    (`:1469-1482`) unconditionally writes `d / self.kernel_name`. And `resume._read_candidates`
    (`taic/resume.py:553-590`) **skips a directory with no kernel file**. `resume.py:867-870` also refuses a resume with
    `no candidates/ were stored` when “the directory is nonempty but not a single candidate can be read.” So the placeholder file must exist.
    The plan no longer says “do not write a kernel file” or “`kernel_path` is unset.”
  - **An empty source never enters the cache** (both paths must be guarded): the new path does not put it in `self.cache`. The restore path
    (`orchestrator.py:1405-1413`) uses `self._cache_this(cand.source) and ...`
    to stuff every candidate into the cache by `_sha(source)`, and `_cache_this("")` returns `True` today
    (`:1182-1192` looks only at `"taic-launch" in source`) — a guard `if not cand.source: do not enter the cache`
    must be added (or `_cache_this` returns `False` for the empty string). Otherwise after a resume `_sha("")` becomes a “trusted cache,”
    which directly contradicts “this candidate has no trusted source.”
- `taic/kernel_agent.py::render_contract:672-674`: the v2 Chinese launch guidance of TASK.md is, when
  `brief.track_id == "msl-bundle"`, replaced by “dispatch is decided by geometry; `taic-launch` carries only the math and
  the workspace↔ABI cross-check” (the single/v1 branch keeps the original text except for the zero-fill sentence);
- `taic/task_binding.py`: `signature_stub()` **adds no parameter** — the method reads the existing `self.track_id`
  (`task_binding.py:38`; `presentation()` already does this, `:110`). When `delivery == "candidate_bundle"`
  it keeps the workspace parameter and writability. The single output is byte-for-byte unchanged. **Neither existing call site changes its signature**:
  `prompts.py:176` (the system prompt) and `orchestrator.py:3234` (`SessionBrief.abi_stub`) continue to be called with no argument —
  adding a `track_id=` parameter would only create the possibility that “the binding's track and the method argument's track split”;
- `taic/trust.py`: register `system_prompt_v2`, `_check_command`, **and
  `task_binding.TaskBinding.signature_stub`** into `_PROMPT_FUNCTIONS`. And let `_symbol_bytes`
  (`:155-172`) support a **dotted attribute path** (hash only the method source of `TaskBinding.signature_stub`. A parse failure is an explicit error);
- `taic/kernel_catalog.py` + `orchestrator._archive_if_confirmed`: persist transport/manifest/track;
- `experiments/common.py` (the v2 disk read), `taic/policy.py` (append a reason code);
- add `scripts/msl_bundle_pack.py`, the new problem `tasks/<op>/`, and new tests.

Not allowed: the R5 comparison field set, `CONFIRMATION_KEYS`, `verify_subject_document`, the envelope format,
the six-party RPC/field numbers, the portfolio/track plane semantics, and any per-task tiling/registry.

### 2.6 Identity binding of publication and archive (implementation phase = B4b)

```python
raw = path.read_bytes()                       # 必须用原始字节，不能用 read_text()
transport_sha = sha256(raw)
manifest_sha  = decode_envelope(raw.decode("utf-8")).candidate_sha256 if 完整 envelope else transport_sha
```

0. **The decision table for reading `result["track"]` (done on the CPU first, no GPU is touched. Unambiguous. Take the unique conclusion by row)**:

   | State of `result["track"]` | Shape of best/winner | Conclusion |
   |---|---|---|
   | **Missing** | Non-envelope text (an old v2 single-file record) | **legacy**: handle as `msl-single`/`single_source`, field-for-field the same as today (today `_v2_conclusion_verdict` does not read `track` at all) |
   | **Missing** | envelope | `track_mismatch` (it cannot be proved that this was a bundle run) |
   | **Present and well-formed, but `registry.get(track_id, version=track_version)` fails** (unknown id / version mismatch) | any | `track_mismatch` — `TrackRegistry.get` (`tcenv/track/registry.py:229-246`) raises `UnsupportedContractCapability` for these two cases (`tcenv/contract_errors.py:29`, a subclass of `TaskContractError`), **not** `KeyError`. It must be caught with a narrow `except UnsupportedContractCapability` and return `(unconfirmed, track_mismatch)`. `conclusion_of_run` must not raise |
   | **Present and well-formed, `registry.get` succeeds** | Consistent with `delivery` (`single_source`↔non-envelope, `candidate_bundle`↔envelope), and `delivery == spec.delivery`, `track_version == spec.track_version` | Judge by that track |
   | **Present but malformed** (not a dict, missing `track_id`/`track_version`/`delivery`, a wrong type) | any | `track_mismatch` |
   | **Present but self-contradictory** (`track_id=msl-bundle` + `delivery=single_source`, and so on) | any | `track_mismatch` |
   | **Present but not matching the best/winner shape** (`single_source` + an envelope best, or the reverse) | — | `track_mismatch` |

   Every `track_mismatch` is `(unconfirmed, track_mismatch)`, and **no exception is raised**. The compatibility promise **covers only two rows** —
   “missing + a non-envelope best” (an old single-file record) and “present and well-formed, `registry.get` succeeds, the shape is consistent”
   (the current single-track record), not the universal claim “every existing single-file judgment is unchanged.”
   **The table order is top to bottom**: first see whether `track` exists, then do the registry lookup (narrow catch of
   `UnsupportedContractCapability`), and only then compare `delivery` with the best/winner shape.

1. The binding of `_v2_conclusion_verdict`:
   - `sidecar["candidate_sha256"] == manifest_sha(the original bytes of best)`;
   - `result["confirmation_source_sha256"] == transport_sha(best) == transport_sha(winner)`;
   - **track binding (use only a field that really exists in the envelope)**: get the expected
     `delivery` and that registry's current `track_version` from `result["track"]` through the registry (a lookup failure follows the table above: a narrow catch →
     `(unconfirmed, track_mismatch)`). When `candidate_bundle`, require best/winner both to be a **complete
     envelope** and `decode_envelope(...).track_id == result["track"]["track_id"]`. When `single_source`, require
     it is **not** an envelope. `track_version` is only the cross-check “`result["track"]["track_version"]` == the registry's current version”
     (the envelope carries the optional `taic-track-version` only for a versioned delivery. When it is absent, use the registry's current version. The old format is not upgraded). A mismatch → `track_mismatch`;
   - **the exception closed set of the disk read**: `UnicodeDecodeError` of `raw.decode("utf-8")`, `EnvelopeError` of `decode_envelope`,
     and `TaskContractError` leaked from entry construction (a non-ASCII manifest, an unknown role, an empty body,
     an illegal path) are all caught in the **same narrow `try`** → `sha_mismatch`. Together with “the two transports are unequal” and
     “the sidecar and the decode are unequal,” this guarantees `conclusion_of_run` **does not raise** when it reads a bad file, and only gives
     `unconfirmed / sha_mismatch`;
   - for non-envelope text, `manifest_sha == transport_sha`, and the three degenerate to today's three-way equality →
     **the judgment of an existing run is byte-for-byte unchanged** (including an old CRLF file; see the B4b regression).
2. `PUBLICATION_REASONS` at `taic/policy.py:791-798` appends `"track_mismatch"` (append only. Existing codes and the reason codes of existing runs
   are unchanged). If the implementation finds a closed-set mapping on the observe side, add it in the same commit.
3. catalog (`kernel_catalog.archive_confirmed` + `_archive_if_confirmed`): `meta.json`/`history.jsonl` add
   `transport_sha256`, `candidate_sha256` (the manifest, which may be empty), and `track` (id/version/delivery).
   **The blob is still addressed by transport** (the index key is not changed. An old blob can be reused).

4. `_prior_kernel_text`/`_search`/`_from_text` (§1.7):
   - **first introduce a unified prior-source display name/path**: add a helper (for example `self._prior_source_label` /
     `self._prior_source_path`) that returns `from_run / best_name` (--from) or `catalog_dir(...) / best_name` (@catalog),
     and replace **both** `self.from_run / self.best_name` at `orchestrator.py:2368,2373` — otherwise after the gate is widened
     `from_run is None` is a `TypeError` directly. The semantics of `self.from_run` itself are unchanged (it is still “the user gave a run directory”);
   - the gate of `_search` is changed to `self.from_run is not None or self.from_catalog`;
   - the text that is obtained always passes the **same** delivery-shape/preflight judgment as the submission path (`preflight_submission()`) first.
     **Do not** write another `startswith("taic-envelope 1")`: when there is whitespace/multiple lines/a truncated header before the magic, that prefix judgment misses
     a damaged envelope. The judgment has only two results — a legal bundle envelope (and `candidate.track_id ==
     self.binding.track_id`) or legal single-file text. Everything else is a typed `RunStartError` (it is not silently treated as “there is no kernel,”
     and a truncated envelope is not handed to evaluation);
   - `_from_text` and the dup exemption are set for **both** `from_run` and `from_catalog` (`:2410,2435-2437`),
     or a catalog seed is judged `external_duplicate` by its own `_external_kernel_texts()`;
   - the disk read uses `read_bytes()` + `decode("utf-8")` (failure → a typed error), so the transport identity agrees with the file bytes.

---

## 3. Phases

### B0 Delivery shape, wrapping, preflight (including the §1.4/§1.5 fix and source normalization)

Changes:

1. `track_adapter.py:198-199` adds `key=lambda entry: entry.path`.
2. `envelope.py:180` non-ASCII → `EnvelopeError`. `int(...)` of `HostTilingPlan.from_candidate` →
   `TaskContractError` (§1.2/§1.6). Each gets one negative case.
3. **Pack script**: `scripts/msl_bundle_pack.py`
   - command: `uv run --directory <repo> python scripts/msl_bundle_pack.py --src <dir> --out <submission>`;
   - `--src` has a fixed layout and role/media_type mapping: `device/**/*.metal` → `device_kernel`/`text/plain`
     (**≥1 is allowed. Multiple are a legal multi-source**); `host/tiling.json` → `host_tiling`/`application/json`;
     `host/execution_geometry.json` → `schedule`/`application/json`;
   - missing `host/tiling.json`, missing geometry, an empty `device/`, or an unmapped path (for example `host/notes.md`) → a nonzero exit +
     one line of reason (an author error, not a candidate judged negative). **There is no “duplicate role” check** (multiple devices are legal);
   - the only producer is `encode_envelope`. The script must not assemble the manifest/base64 itself;
   - the output **atomically replaces** `--out` (a temporary file in the same directory + `os.replace`), because `--out` is the submission file `SessionBrief` names.
     The total size is limited by `MAX_ENVELOPE_BYTES = 1_000_000`. Over the limit, `encode_envelope` reports the error and it is passed through as-is.
4. `search_candidate.portfolio_for_submission()` / `preflight_submission()`. `CandidateDeliveryError`
   and a narrow conversion at the two decode call sites (§2.3). `orchestrator._evaluate_report` catches narrowly. `cmd_eval_v2` classifies.
   `v2_evaluation._evaluate` goes through preflight.
5. The bundle read branch of `collect_session` + the `candidate_delivery` branch of `classify_result` +
   the pure factory `tcenv/evaluate.py::rejected_report(...)` + the no-GPU disk path of `Orchestrator._record_delivery_rejection(...)`
   (§2.5). This code lands in B0, but **the end-to-end acceptance of the real `_one_session_attempt` is in B2**
   (it needs `SessionBrief.track_id` / `Orchestrator(track_id=)`). B0 does only unit-level acceptance.

Acceptance (CPU, no build. **Everything Metal-related goes in `tests/backends/metal/`**):

- `tests/backends/metal/test_search_v2_portfolio.py`: a bundle envelope → `track_id=="msl-bundle"`, the parent-pack geometry
  role/media_type, the planner, and the parent-pack manifest (**not including `protocol_epoch`**, which is on `PortfolioFreeze` and belongs to B4).
  A single file → the parent pack is byte-for-byte unchanged (assert `portfolio_digest` against the existing constant).
- `tests/backends/metal/test_search_v2_bundle_preflight.py` (new): the nine negative cases of §2.2 +
  the two items of §1.4 (two devices each with one launch block; launch workspace bytes ≠ the ABI span) +
  the four classes of §1.6 (unknown role, empty body, a non-ASCII manifest, a host plan with `schema_version: null`),
  all asserting a typed rejection (`stage` is explicit), and none raising.
- `tests/backends/metal/test_track_bundle_compose.py` (new or merged into a4): the §1.5 reverse-order dual-device concatenation regression.
- `tests/backends/metal/test_msl_bundle_pack.py` (new): one positive case each for a single device and a **dual device** (role/media_type
  asserted item by item). One nonzero exit each for missing `host/tiling.json`, missing geometry, an empty `device/`, and an unmapped path. When `--out` already exists it is
  atomically replaced. The product is byte-for-byte the same as `encode_envelope`. The output contains a plaintext body.
- `tests/shared/test_search_v2_orchestrator.py`: an illegal envelope candidate → the run continues, the report is readable, **no outbox line,
  no GPU call**, and `result.json` has a rejected record. Among them there must be four **end-to-end negative cases through the orchestrator**:
  an unknown role, an empty body, **a bundle session submitting a single file over 1,000,000 bytes**, **a truncated envelope over 1,000,000 bytes**
  (the latter two take the over-limit path of `EvaluationRequest`, and must likewise be rejected rather than an infrastructure failure);
- **exception-source negative cases (all CPU, no GPU, no build)**: a deeply nested envelope (the `RecursionError` source),
  **a deeply nested Host Tiling `tiling.json`** (→ `TaskContractError`), **a deeply nested geometry entry**
  (→ `GeometryError`),
  an over-long integer host tiling (the `ValueError` source of `json.loads`), an over-long decimal string in `launch`,
  a plain source containing a lone surrogate (the `UnicodeEncodeError` source), and `cmd_eval_v2` reading an illegal UTF-8 file
  — each must give a typed rejected / exit code 2, and **must not** traceback;
- **byte fidelity of the submission path (B0 is unit-level only. The real `Orchestrator` end-to-end is in B2)**:
  B0 (both objects are constructed by the test itself. It **does not need** `Orchestrator(track_id=)` — that is B2's wiring):
  - **binding**: `replace(bind_task(...), track_id="msl-bundle")` (preflight/`portfolio_for_submission`
    need it);
  - **brief**: `dataclasses.replace(brief, track_id="msl-bundle")` (`collect_session` can get only the brief.
    The field is added in B0; see §2.5);
  - positive case — `encode_envelope()` builds an envelope whose **device entry contains CRLF**, writes it to disk, then goes through
    `collect_session` → `portfolio_for_submission`/`preflight_submission` → `decode_envelope`: it must pass,
    and the **bytes** of every entry decoded, `transport_sha256` (the file's original bytes), and `candidate_sha256` (the manifest)
    **are exactly the same as before the write** (today, after `read_text`'s CRLF normalization, it explodes into
    `a taic-file body is not followed by its end marker`);
  - the return semantics of `collect_session` (**two cost cases. Do not test only one**):
    a known cost (there is a token count) + illegal UTF-8 → `status=invocation.status`, `cost_incomplete is False`,
    `diagnostics.failure_class == "candidate_delivery"`. An **unknown cost** (`invocation.saw_tokens is False`)
    + illegal UTF-8 → `cost_incomplete is True` and `cost_usd is None`/the original value. It **must not** be rewritten as 0 or False;
    also: a session with `status="timeout"`/"failed", even if the bytes are illegal, **must not** show `failure_class ==
    "candidate_delivery"` (timeout/process_failed is kept);
  - single regression — a single-file submission (including CRLF and illegal UTF-8) still takes today's `read_text(errors="replace")` +
    `kernel_text()`. The behavior is byte-for-byte unchanged;
  - **dependency order**: B0 can satisfy the premise by itself — the **field addition of `SessionBrief.track_id`** (default `"msl-single"`) is in
    **B0** (see §2.5). The test can drive the collect branch with `dataclasses.replace(brief, track_id="msl-bundle")`.
    `Orchestrator(track_id=)` and “the real orchestrator fills this field” are still in B2, so **the end-to-end negative case through
    `Orchestrator._one_session_attempt` is placed in B2** (see the B2 acceptance). B0 does not create a circular dependency.
- **Host Tiling span negative cases (the preflight stage, no build)**: four plans, `count < 0`, `stride = 0`,
  `offset = -1` (a negative start address), and `offset` past the ABI span → preflight gives a defect with `stage="delivery"`,
  **not** a `GeometryError` waited for until execution. Keep `stride = 0` as its own case (`count = 0` also **does not** let it through,
  consistent with `v2_runtime.py:199-201`). **Positive case**: `count = 0, stride = 1, offset = 0` (equivalently
  `count = 0, stride = 2, offset = 0`) must be accepted (span is treated as 0), proving the extracted helper does not mis-refuse an empty write.
  The negative cases explicitly do not include “`count=0` + `stride=0`.”

### B1 Proof that projection and lifecycle are reused (tests only)

Acceptance (CPU): `projection.track_id=="msl-bundle"`, `HostTilingPlan.from_candidate` can parse,
`_lifecycle_factory` steps `("host_tiling","schedule")`. Two `inside_timing` cases (no `zero` → `False`;
`{"name":"scratch","zero":true}` → `True`). Three consistency negative cases (`stage_binding.py:203`, `geometry.py:519-523`,
`v2_runtime.py:150-160`). An authority case (grid/threads in the source disagree with the geometry, and execution still follows the geometry).

### B2 Track wiring and recording (acceptance asserts the runtime objects)

Finish `Orchestrator(track_id=)`, `cmd_run`, `prepare_resume`, run_config/result, and the seed strategy by §2.1.
**Filling** `SessionBrief.track_id` (the field itself is added in B0) + the `--track`
injection of `kernel_agent._check_command()`, **and the `--track` injection of the differential-recheck manual retest command of `_failure_record`
(`orchestrator.py:2069`)** (the last two rows of §2.1 and the
“manual retest command” row).

Acceptance:

- three-object assertion: `orch.binding.track_id`, `orch.evaluator.binding.track_id`, `SessionBrief.track_id`
  (all three are rebuilt on the local `binding` at `orchestrator.py:693`/`:743`/`:3249-3267`. Changing only `self.binding`
  silently falls back to `msl-single`);
  **prompt-content assertions are not here** (the bundle paragraph, conflicting-sentence replacement, workspace ABI, and the signature skeleton are all in B3):
  B2 asserts only “the render function really received this track” — that is, when `prompts.system_prompt_v2` /
  `kernel_agent.render_contract` is called, the `binding.track_id`/`brief.track_id` it receives is `msl-bundle`
  (assert the argument with a spy/wrapper. Do not assert the text). The text assertions are B3 acceptance ①–⑨;
- priority: CLI > TOML > default. When `--track` is omitted, `args.track is None`;
- start refusal: `msl-bundle` + a problem with no workspace → `RunStartError`;
- resume: the parser layer accepts `--track`. When `prepare_resume` has no `--track` it is still bundle (it does not fall back to single).
  A different value → `ResumeRefused`. A recorded `track_version` that does not match the registry → `ResumeRefused`;
  **old-configuration compatibility**: a v2 directory of schema<3 with no `track` block can resume and run as `msl-single`.
  After a v1 directory resumes, `track` is still `None`. A `track` that exists but has an unknown id / a version mismatch → `ResumeRefused`;
- self-check command: the TASK.md check command of a bundle session contains `--track msl-bundle`. The single-session command is character-for-character unchanged;
- **the differential-recheck manual retest command**: the object asserted is the **real return value of `_failure_record(...)`**. The field name is
  **`retest_command`** (`_RECHECK_KEYS`, `orchestrator.py:144`; the write is at `:2086`) — not `record["command"]`.
  `record["retest_command"]` of a bundle run contains `--track msl-bundle`, and feeding it to the CLI as-is makes an envelope
  file **executable** (it is no longer refused as single). The same field of a single run is **character-for-character equal** to today;
- `tcenv eval-v2` itself: the parser accepts `--track`. When `--track msl-bundle`, the rebuilt binding and the value passed to
  `evaluate_candidate(track_id=)` are both `msl-bundle` (a bundle positive case can pass preflight). When `--track` is absent,
  the behavior is character-for-character the same as today;
- v1: an explicit `--track msl-bundle` → `RunStartError` at start (not a silent v1 single);
- an injected executor: `binding.track_id` of `V2LocalEvaluator` disagrees with `orch.binding.track_id` → `RunStartError`;
- bridge: a bundle session submits a single file → **`ok=true` + `report.status="rejected"` + `stage="delivery"` + no GPU**
  (§2.4, not `invalid_request`);
- seed: the first bundle session has `seedless=True` and the seed file does not exist. A later session's `seed_source` is the envelope original text.
  The file is still called `kernel.metal` and can be unpacked by `decode_envelope`;
- **the submission read (G21) end-to-end on the real session path** (**belongs to B2**, because it uses `SessionBrief.track_id` and
  `Orchestrator(track_id=)`. The object asserted is the result of `_one_session_attempt`, not only the return value of `collect_session`):
  positive case — `encode_envelope` writes an envelope whose **device entry contains CRLF**. A fake runner makes the session “hand in” this file →
  `_one_session_attempt` reaches evaluation: `decode_envelope` passes, and the entry bytes, `transport_sha256`, and
  `candidate_sha256` agree with before the write;
  **negative case A (known cost)** — inject one illegal UTF-8 byte into the same file, and the runner reported a token count → the session ends as
  `status="rejected"` + `stage="delivery"`, **no GPU, no outbox**, the `ledger` books this session's `cost_usd`
  and `cost_incomplete is False`. `self.candidates[-1]` exists (`source == ""`, the report `stage="delivery"`,
  `cost_usd` is recorded), `trace` has a `status="rejected"` row, and `self._failure_feedback` is nonempty.
  The event is not `agent_failed`, and `StopRun` is not raised;
  **negative case B (unknown cost)** — the same illegal-byte file, but the runner **has no** token count
  (`invocation.saw_tokens is False`) → it still raises `StopRun("cost_incomplete: ...")`.
  It **must not** forge `cost_incomplete=False` / book the cost as 0 (this is the floor of cost completeness);
  **disk + resume (new, covering the placeholder-file choice of §2.5)** — after negative case A: `candidates/NNN_<label>/`
  contains `<kernel_name>` (the **empty-string placeholder file**) and `report.json`. When `taic resume` reads that directory,
  `_read_candidates` can restore this rejected record (it is not skipped for “missing a kernel file”),
  **and** it is neither `best` nor in `self.cache` (`_sha("")` must not become a trusted cache. This is exactly
  the pit `_cache_this("")` returning `True` today would step in). If this is the only candidate, resume also must not refuse with
  `no candidates/ were stored` (`resume.py:867-870`);
  single — when the same file takes the single branch (`read_text(errors="replace")` + `kernel_text()`), the behavior is
  byte-for-byte the same as today.

### B3 Problem statement and agent guidance (including the required re-sign and trusted-surface registration)

- **Correct three pieces of text the model actually sees**:
  1. `prompts.py:73-74` (the `HARNESS_RULES` sentence “Every workspace is filled with zeros inside the timed command
     buffer”) and `kernel_agent.py:662`: v1 `backend.py:633` and v2 `v2_runtime.py:641` both **clear only a workspace that declares
     `zero`**, while correctness fills every workspace. The original text is wrong for both engines → **this constant body may be changed**
     (it is unrelated to track. Both engines and every track are wrong). Therefore single's “byte-for-byte unchanged” promise is **narrowed to**:
     “byte-for-byte equal to today except for this one correction” (see acceptance ⑧ below, using the executable judgment
     `single_text.replace(NEW_SENTENCE, OLD_SENTENCE) == TODAY_TEXT`);
  2. “workspace tensors are not function parameters” at `prompts.py:170`: in a bundle, workspace
     **is** a kernel parameter bound by name (see the next item). This sentence must be changed, or the agent deletes workspace from the signature and is
     refused directly by `stage_binding.py:181-197`.
  3. **The function that really generates the “Required signature skeleton” must also be track-aware**:
     `TaskBinding.signature_stub()` (`taic/task_binding.py:123-149`) now **explicitly skips every workspace**
     (`if tensor["space"] == "workspace": continue`), and it enters both the system prompt (`prompts.py:176`) and
     TASK.md's `SessionBrief.abi_stub` (`orchestrator.py:3234`). Adding one complete example is not enough: these two code blocks labeled
     “signature skeleton” would keep guiding the agent to omit the workspace parameter. The change: **the method signature is unchanged** (it is still the no-argument
     `signature_stub()`). Inside the method, read `self.track_id` (`TaskBinding.track_id`, `task_binding.py:38`;
     `presentation()` already selects the track by the same field, `:110`). When `delivery == "candidate_bundle"`, **keep**
     the workspace slot (`device float* scale_tab [[buffer(2)]]`, writability consistent with `access`). For single, the output is
     **byte-for-byte unchanged**. The two existing call sites (`prompts.py:176`, `orchestrator.py:3234`) stay no-argument calls.
     **Do not** add a `track_id=` parameter: that would add an argument that might split from `binding.track_id`.
     It must also enter the trusted surface, but **it cannot be registered as a module function**: `signature_stub` is a **method** of `TaskBinding`
     (`taic/task_binding.py:123`). The module has no symbol of the same name. `_symbol_bytes` (`taic/trust.py:155-172`) does
     `getattr(module, symbol)` directly. Writing it that way raises `AttributeError` inside `prompt_fingerprint_parts()` and takes
     `current_prompt_sha1()` down with it. The exact mechanism (written into B3):
     1. `_symbol_bytes` supports a **dotted attribute path**: `label="task_binding.TaskBinding.signature_stub"`,
        the second item is still the module name `taic.task_binding`, and the third item is `"TaskBinding.signature_stub"`.
        When parsing, first `getattr(module, "TaskBinding")`, then `getattr(cls, "signature_stub")`, and
        `inspect.getsource(...)` on the function obtained (method source can be taken by `inspect`). **Hash only that method's source**;
     2. `_PROMPT_FUNCTIONS` appends `("task_binding.TaskBinding.signature_stub", "taic.task_binding",
        "TaskBinding.signature_stub")`;
     3. this helper change in `taic/trust.py` enters the §2.5 allowlist (it affects only parsing. It does not change the bytes of other symbols);
     4. fallback: a dotted-path parse failure must **report an explicit error** (`TypeError`/`ValueError` carrying the label). It cannot silently return empty bytes
        — otherwise a misspelled label would weaken the fingerprint and nobody would notice.
- **Shared wording must be conditional on track, and the keep boundary is given sentence by sentence** (adding one bundle paragraph is not enough: the old sentences would contradict the new paragraph):
  | Current wording | Location | The problem under bundle | Handling |
  |---|---|---|---|
  | "With one `/* taic-launch */` block, that block is the only launch description: several `kernel` functions, each with its own grid, threads, **optional dynamic threadgroup bytes** and optional workspace buffers" | `prompts.py:57-60` (`HARNESS_RULES`) | ① grid/threads in a bundle are decided by geometry; ② a dynamic threadgroup parameter is **not supported** this phase | At bundle render, **delete and replace** with “`host/execution_geometry.json` decides dispatch; `threadgroup_bytes` must be 0; a `[[threadgroup(k)]]` function parameter is not supported this phase” |
  | "With the block, each stage's grid and threads come from the block" | `prompts.py:62-63` | The same | The same (replace with "each stage's grid and threads come from the geometry entry") |
  | "Return the complete source text of everything you define." / "exactly one Metal code block" | `prompts.py:71-74` | What a bundle hands in is an **envelope** (multiple files, packed), not a single code block | Replace with "package the bundle and submit the envelope; do not paste one code block" |
  | "Your candidate MUST carry exactly one `taic-launch` block (grid/threads, optional threadgroup bytes...)" | `prompts.py:167-171` (`system_prompt_v2`) | It gives grid/threads entirely to the launch block | Replace with "the single `taic-launch` block supplies `math` and the launch↔ABI workspace cross-check only" |
  | "必须自带且只能带一个 `/* taic-launch */` 块：**外层不会替你选 grid/threads**。写成 `launch NAME grid=16,1,1 threads=128,1,1`" | `kernel_agent.py:672-674` (the v2 branch of `render_contract`, **TASK.md**) | This sentence points the author at the launch block to choose grid/threads, while the bundle paragraph says dispatch follows geometry — the two are **in the same TASK.md** | The bundle branch replaces it with “dispatch is decided by `host/execution_geometry.json` (grid/threads/stage order/workspace list); the `taic-launch` block must still be exactly one, but it carries only `math` and the workspace↔ABI cross-check.” The single/v1 branch keeps the original text except for the zero-fill sentence |

  **How to implement (the only plan. It is not “append ignore earlier,” and it does **not** split module-level constants)**:
  - `HARNESS_RULES` **keeps its whole original text**, and does only the **zero-fill sentence correction** required by item 1 above. It is not split into several named constants
    (splitting into module-level constants would land the new text on an unregistered symbol; see the next item).
    `_rules_for(backend, delivery)` (`prompts.py:30-44`) renders by `delivery`:
    `single_source` → today's body (**only** the zero-fill correction, no track branch);
    `candidate_bundle` → **inside the function body**, replace the text rendered by the previous step “old sentence → a new sentence local to the function body”
    (the sentences in the right column of the table above), then put the result into `system_prompt_v2`. That is: **the old-sentence constant is not moved. The new sentence is
    a local of `_rules_for`**. The replacement is a runtime string operation, not “splitting the constant apart.”
  - The reason it has to be this way: `system_prompt_v2` begins with `_rules_for(backend)` (`prompts.py:157`).
    If only “ignore earlier” is appended, the old sentences **are necessarily still in the final prompt**, while acceptance ⑧ forbids them from appearing — that writing
    has no implementation that can satisfy it. So the conflicting sentences must **be deleted at the render stage**. They cannot be suppressed by a sentence added later.
  - The **zero-fill correction** of `HARNESS_RULES` belongs to constant content that may be modified (unrelated to track. Both engines are wrong).
    The four bundle conflicting sentences **do not delete the constant original**. They are replaced only on the bundle render path.
  - **Every replacement text must land in “source that is already hashed”** (otherwise changing it would not make `current_prompt_sha1()` change, and an old authorization
    would silently stay valid). `trust.py:154-172` hashes only the symbols registered in `_PROMPT_FUNCTIONS`/`_PROMPT_CONSTANTS`,
    so the **method adopted this phase** is: the four replacement sentences and the geometry/workspace guidance are **all named locals inside the body of `_rules_for`**
    (`inspect.getsource(_rules_for)` hashes the function body together). The bundle-only paragraphs are all written inside
    the body of `system_prompt_v2` (it is registered into `_PROMPT_FUNCTIONS` in B3).
    **It is not allowed** to lift this text to a new module-level constant “for readability”: once it is module-level and unregistered, it bypasses the fingerprint.
    If a module-level constant is really needed later, each constant must be added to `_PROMPT_CONSTANTS` (`trust.py:90-95`) **at the same time**,
    and covered one by one in the discriminative acceptance of B3 below.
  - The judgment standard (executable): concatenate all the bytes of `prompt_fingerprint_parts()`. **Every** replacement sentence must be findable in
    this blob (which shows it is really hashed). See the “discriminative power” part of the B3 acceptance.
  - **`render_contract` must also branch by track** (it renders TASK.md, the agent's second render surface):
    the v2 Chinese sentence at `kernel_agent.py:672-674` is replaced, when `brief.track_id == "msl-bundle"`, by the right column of the last row of the table above.
    The rest (the v1 branch, and the v2 branch of single) keeps the original text except for the zero-fill sentence. The judgment uses `brief.track_id` (B2 has already filled it into
    `SessionBrief`). **Do not** read somewhere else.
  - Trusted surface: `HARNESS_RULES` (`_PROMPT_CONSTANTS`, `taic/trust.py:91-95`), `system_prompt`, `_rules_for`, and
    `render_contract` (`kernel_agent.render_contract`) are already in the fingerprint. **`system_prompt_v2` and
    `_check_command` are not** (they are not in `_PROMPT_FUNCTIONS`, `trust.py:77-88`), and like
    `signature_stub` they are **new registrations**.
- **The problem statement must give a `host/execution_geometry.json` example that can be copied and the field semantics** (this is the file with the highest agent failure rate:
  it is a closed set. One extra field is a refusal). Write clearly:
  - the top level has **exactly** three keys: `schema_version` (currently `1`, `plane.py:38`), `source` (**must be `"candidate"`**),
    `stages` (a nonempty ordered list);
  - the fields of each stage: required `kernel`/`grid`/`threads`. Optional `threadgroup_bytes` (an integer, default 0),
    `workspace` (a name list or `{"name":..., "zero":true}`), `when` (an activation expression), `derived_scalars`.
    `grid`/`threads` are three integer items each, and may use an integer-division expression of a contract symbol;
  - **multi-stage = an ordered stage list**. The execution order is the list order. `when` decides whether a stage is active on that instance;
  - **a dynamic threadgroup parameter is not supported this phase** (this must be written into the problem statement as it is): a **function parameter** of the form
    `threadgroup T name[N] [[threadgroup(k)]]` is refused directly by `stage_binding.py:199-204` (“dynamic threadgroup parameter is not part
    of the ABI”). A **static** `threadgroup T name[N];` declaration inside the kernel body is allowed. The `threadgroup_bytes`
    field is kept (the closed set needs it), but this phase it must be written **0**. A nonzero number is **not** dynamic-memory evidence (when there is no `threadgroup` binding
    there is no allocation at all, `runtime.py:638-640`). The `threadgroup=` of `taic-launch` in the source also does not take part in the bundle's dispatch.
  - Example (the kernel name can be changed directly to the author's):
    ```json
    {
      "schema_version": 1,
      "source": "candidate",
      "stages": [
        {"kernel": "affine_ramp", "grid": ["N", 1, 1], "threads": [1, 1, 1],
         "threadgroup_bytes": 0, "workspace": ["scale_tab"]}
      ]
    }
    ```
    A multi-stage example only needs another object at the same level (for example `{"kernel": "affine_ramp_tail", "grid": ["N", 1, 1],
    "threads": [32, 1, 1], "workspace": ["scale_tab"]}`), and the problem statement says it is the second stage.
- **One existing misleading prompt must be corrected, and the real MSL ABI of workspace must be given**: `prompts.py:170` now writes
  “workspace tensors are not function parameters” — **that is wrong in a bundle**: a kernel that reads the table must bind the workspace by name,
  for example `device float* scale_tab [[buffer(2)]]`. The rules are:
  - the buffer slot order = the ABI declaration order (including workspace). The kernel parameter name must be the same as the ABI tensor name;
  - `stage_binding.py:181-197` requires that workspace parameter to be declared by **this stage's** `workspace` plan;
  - writability must be consistent with `access`: this problem's `scale_tab.access = "write"`. Writing `device const float*` is
    refused by `stage_binding.py:248-255` (“output ... is read-only in the kernel; it must be writable”).
  - The complete shape of known-good (the fp16 tier):
    ```metal
    #include <metal_stdlib>
    using namespace metal;
    kernel void affine_ramp(device const half* x   [[buffer(0)]],
                            device half* y         [[buffer(1)]],
                            device float* scale_tab [[buffer(2)]],   // access: write → 非 const
                            uint i [[thread_position_in_grid]]) {
      y[i] = half(scale_tab[i / SEG] * float(x[i]));   // SEG 来自 attrs 注入的头常量
    }
    /* taic-launch
    math safe
    workspace scale_tab NS*4
    launch affine_ramp grid=N,1,1 threads=1,1,1 workspace=scale_tab
    */
    ```
    The corresponding `host/execution_geometry.json`: `{"schema_version":1,"source":"candidate","stages":[
    {"kernel":"affine_ramp","grid":["N",1,1],"threads":[1,1,1],"threadgroup_bytes":0,
    "workspace":["scale_tab"]}]}` (the launch block's grid/threads are not required to equal the geometry; see below).
  - **bf16**: `half` and `bfloat` are different types. The same signature cannot be reused. If bf16 GPU coverage is claimed, another
    `device const bfloat* x` / `device bfloat* y` variant must be added and the same numeric assertion run. If only the fp16 self-check is run, do not write bf16 GPU coverage in
    the evidence (bf16 is still covered by the CPU `instantiate_v2`/reference tests).
- **The real division of labor of the “two declarations” must be explained** (otherwise the author will think the two have to be equal):
  - **the actual dispatch follows the geometry entry**: `grid`/`threads`/`threadgroup_bytes`/stage order/the workspace list
    all come from `host/execution_geometry.json`;
  - the **unique** `/* taic-launch */` block in the device source is still required. It is responsible for two things: `math fast|safe` (`launch_math`),
    and the launch↔ABI workspace cross-check (`workspace_size_problems`: every workspace declared in the block must be in the ABI,
    and the byte count must equal the ABI span);
  - so **do not** require the source's `grid`/`threads` to equal the geometry — B1's authority case is exactly “when the two disagree, execution still follows
    geometry.” A wrong workspace list/byte count in the source is a hard error.
- **The agent end-to-end list** (one each in TASK.md and `taic/flows/kernel_once/skills/taic-tools/SKILL.md`):
  1) create `device/` and `host/` (the path and role mapping are in B0); 2) run the pack command in TASK.md and overwrite the submission file directly;
  3) use the `tcenv eval-v2 ... --track msl-bundle` in TASK.md (the argument is already there) to see correctness/`dispatch`/`host_runs`;
  4) do not hand-write base64/manifest, do not create a second `taic-launch` block, and do not `#include "x"`.
- **Trusted-surface registration**: add `system_prompt_v2`, `kernel_agent._check_command`, and
  `task_binding.TaskBinding.signature_stub` (all three are model-visible text) to `_PROMPT_FUNCTIONS` at `taic/trust.py:77-88`.
  **Note that `signature_stub` is a method, not a module symbol**, so `_symbol_bytes`
  must also support a dotted attribute path (the mechanism is in item 3 above), or `prompt_fingerprint_parts()` raises `AttributeError`. The B3 delivery list includes re-signing
  `docs/架构/backend-phase0-baseline.json` (the digests checked by `test_backend_phase0.py:55-57`, such as `prompt_sha1` and `system_prompt_sha256`,
  are all updated). The old authorization expires by design.
- **remote workspace**: `workspace_prompt.py` explicitly does not print a control-machine path command (`:23`). A remote session cannot get the pack script.
  Therefore this phase **typed-refuses “bundle + remote workspace” at start** (`RunStartError`, saying a local workspace is needed).
  Remote support is listed as a later extension. This phase does not render a half-executable guide.

Acceptance: `tests/shared/test_search_v2_prompt.py` has at least nine items:
① a bundle session contains the bundle paragraph and the pack/self-check commands; ② a single session does not;
③ a bundle session contains the **full geometry example** (the three top-level keys + the required/optional stage field names + `"source": "candidate"`);
④ a bundle session contains these three rules: **multi-stage is ordered**, **“a dynamic threadgroup parameter is not supported, a static `threadgroup T name[N]` is usable,
`threadgroup_bytes` is written 0 this phase”**, and **dispatch follows geometry while `taic-launch` is responsible only for math and the workspace
cross-check** (and it explicitly **does not contain** the two kinds of wording that would guide the agent to write a kernel that must be refused: “grid/threads in the source must equal geometry” and “a dynamic threadgroup is
driven by geometry”); ⑤ a bundle session contains the **real MSL ABI of workspace**: bind `[[buffer(n)]]` by name,
writability must match `access` (`write` cannot be written `const`), the “must be declared by this stage” rule of `stage_binding.py:181-197`,
and the complete signature/launch block/geometry comparison example of the fp16 tier; ⑥ and explicitly assert that the bundle wording **no longer contains** the old sentence
“workspace tensors are not function parameters”;
⑦ **signature skeleton (assert the two real call sites)**:
  - **call site 1 (the system prompt)**: the skeleton block in the return value of `prompts.system_prompt_v2(orch.binding, use_tools=..., target_id=...)`
    **contains the workspace parameter** (the name, the `[[buffer(k)]]` slot, and the writability corresponding to `access`) —
    this is exactly the no-argument call at `prompts.py:176`;
  - **call site 2 (TASK.md)**: take the brief from the **real `Orchestrator`** — `brief = orch._session_brief(
    seedless=True, label="init", work_dir=tmp)` (`orchestrator.py:3178`. Internally at `:3234` it fills `abi_stub` with
    `self.binding.signature_stub()` and fills `track_id`). Assert
    `brief.track_id == "msl-bundle"` **and** `brief.abi_stub` contains the workspace parameter. Then hand **this real
    brief** to `kernel_agent.render_contract(brief, ...)`, and assert TASK.md also has the same skeleton.
    **Do not** rebuild the input by hand with `dataclasses.replace(brief, abi_stub=binding.signature_stub())` — that cannot catch
    the two regressions “`_session_brief` still takes `abi_stub` from the old binding” or “the new field `track_id` was not connected”;
    (a hand-written `replace` may be kept as a pure renderer unit test of `render_contract`, but it cannot be called a real-call-site acceptance.)
  - **the single control must be regenerated**: switch to an `Orchestrator`/binding with `track_id="msl-single"`, call
    `_session_brief(...)` and `system_prompt_v2(...)` again, and assert both skeletons return to the single shape (no workspace
    parameter). **Do not** only change `binding.track_id` and keep reusing the old bundle's `abi_stub` (that would skip the “regenerate”
    path as well);
  - both call sites follow `binding.track_id`: assert that the signature of `signature_stub()` **has no new parameter**
    (`inspect.signature` has only one `self`), proving there is no second track source;
  - at these two places of a single session, after restoring the single zero-fill correction, they are byte-for-byte equal to today;
⑧ **assert the two render surfaces separately** (the actual return values of `system_prompt_v2(...)` and `kernel_agent.render_contract(...)`):
  - **bundle's `system_prompt_v2`**: each of the four English conflicting sentences **is absent** (`assert "each stage's grid and threads
    come from the block" not in text`, and the other three), and the four replacement bundle sentences are all present. That is “deleted at the render stage,” not
    “append ignore earlier again”;
  - **bundle's `render_contract` (TASK.md)**: each **old Chinese sentence** is absent — at least assert
    `"外层不会替你选 grid/threads" not in task_md` and
    `"必须自带且只能带一个 \`/* taic-launch */\` 块：外层不会替你选 grid/threads" not in task_md`,
    and the replacement sentences (“dispatch is decided by `host/execution_geometry.json`” + “`taic-launch` carries only `math` and
    the workspace↔ABI cross-check”) are both present. **This surface cannot check only the English sentences** (those four English sentences are not in TASK.md in the first place.
    Checking only English would let this render surface pass empty);
  - **both surfaces of single**: `system_prompt_v2` and `render_contract` each have
    `text.replace(NEW_ZERO_SENTENCE, OLD_ZERO_SENTENCE) == TODAY_TEXT`
    (after restoring the single zero-fill correction, it must be byte-for-byte equal to today. `TODAY_TEXT` is the current text constant recorded by B3,
    one each for the prompt and TASK.md), and assert `NEW_ZERO_SENTENCE in text`. single's TASK.md must still **keep**
    the old Chinese sentence (it is the correct guidance for single);
  - both surfaces assert that these do not appear together: (a) “the launch block decides grid/threads” and “dispatch follows geometry,”
    (b) “optional dynamic threadgroup bytes” and “a dynamic threadgroup parameter is not supported,”
    (c) “exactly one Metal code block” and “hand in the packed envelope.”
§ **Trusted-surface acceptance (first prove “it does not crash,” then prove “it has discriminative power”)**:
  1. Call the real `taic.trust.prompt_fingerprint_parts()` and `current_prompt_sha1()` directly — both must
     return normally (today, registering them as module functions would raise `AttributeError`). And assert that the returned label set contains
     `task_binding.TaskBinding.signature_stub`, and that its bytes **equal**
     `inspect.getsource(TaskBinding.signature_stub).encode()` (not the whole module, and not the empty string);
  2. Discriminative power (**an executable writing**: what is changed is the return of `inspect.getsource`, not the source file on disk):
     `_symbol_bytes` (`trust.py:154-172`) takes text through `inspect.getsource(value)`, so
     “monkeypatch the source” or “replace the function object” does not change the file on disk and does not prove the fingerprint changes. The method:
     ```python
     real = inspect.getsource
     def fake(obj, *a, **k):
         text = real(obj, *a, **k)
         return text.replace("def signature_stub", "def signature_stub ", 1) \
             if getattr(obj, "__qualname__", "").endswith("TaskBinding.signature_stub") else text
     monkeypatch.setattr(inspect, "getsource", fake)          # _symbol_bytes 内部 `import inspect` 取的就是它
     assert current_prompt_sha1() != baseline_sha1            # 摘要必须变
     monkeypatch.undo(); assert current_prompt_sha1() == baseline_sha1   # 恢复后必须回到原值
     ```
     Then do a reverse case: the same technique changes only the returned text of an **unrelated** symbol (`taic.task_binding.bind_task`).
     `current_prompt_sha1()` must **not change**.
     (A temporary module file + `importlib.reload` may also be used, but do not write it as the unclear “monkeypatch the source.”)
  3. **Newly added prompt text must be covered one by one (do not test only `signature_stub`)**:
     - **coverage judgment**: concatenate all the bytes of `prompt_fingerprint_parts()` into one blob, and assert that **every** newly added or modified
       model-visible text can be found in this blob — the four bundle replacement sentences, the geometry field guidance, the workspace MSL ABI
       guidance, the zero-fill correction sentence, and the bundle delivery explanation (envelope/pack command/`--track`). If any one cannot be found, it ran off into
       an unregistered module-level constant and must be moved back into a function body or registered in `_PROMPT_CONSTANTS`;
     - **discriminative power**: do the `inspect.getsource`
       monkeypatch above **once each** for `_rules_for` and `system_prompt_v2` (change only one character inside each function body) → `current_prompt_sha1()` must change, and after `undo()` it returns to the original value.
       The four bundle replacement sentences and the bundle paragraph are both inside these two function bodies, so these two monkeypatches cover them;
     - if the implementation chooses to lift some fragments to module-level constants (this plan does not recommend it), then **each** such constant must have its own
       monkeypatch discriminative assertion, and it must be added to `_PROMPT_CONSTANTS` first.
  4. Reverse: when the label is misspelled (`TaskBinding.no_such_method`), it must **report an explicit error**. It cannot silently give empty bytes.
  All four steps are in the same test, and it is **not** “assert that a name appeared in a tuple.”
`test_backend_phase0.py` passes under the new baseline (that test was deleted with the v1 retirement. `docs/架构/backend-phase0-baseline.json` has been re-signed by B3; see that file's `prompt_resign` reason). `bundle + remote workspace` has **no** start-time refusal. The remote `TASK.md` still carries the control machine's pack command. That is a known gap (`搜索-v2接线.md` §7 “known boundaries”).

### B4 Confirmation gate (CPU + a GPU that needs permission)

Change: `confirmation_input` and `V2LocalEvaluator.confirmation_expected` switch to the same wrapper function and receive `track_id`.
Do not change `PortfolioFreeze`/`confirm_subject`/R5 (including the retry loop of `BENCH_ATTEMPTS`: 1 search + at most 3
confirmations).

Acceptance: CPU — a bundle freeze can be recomputed (**`protocol_epoch==2`**, the planner id). `confirmation_expected` takes
`candidate_geometry` for a bundle. GPU (**explicit GPU permission is required**) — a bundle winner's `confirm_subject` → `confirmed`
(identity match, fresh seed ≠ 7, `credits_variant is True`).
Negative case — changing one device byte → the manifest changes. Changing the file order → the manifest does not change. Without permission it can only be marked “the CPU part is done.”

**How to assert “the dispatch stage sequence is consistent” (it must be written clearly, or this item has no object to read)**:
the sidecar returned by `confirm_subject` (`portfolio_confirmation.py:267-296`) stores only `search_report`,
`confirmation_report`, identity, seed, `confirmation_attempts`, and `credits_variant`. It **does not save** any
`PortfolioRunResult.evaluation`. A schema-4 report also has no `dispatch_stages`.
**The call count is not two**: `confirm_subject` calls search once at `:251` (`SEARCH_SEED`). During confirmation,
the `for attempt in range(1, BENCH_ATTEMPTS + 1)` at `:260-296` calls **at most 3 times** (`BENCH_ATTEMPTS == 3`,
`tcenv/bench.py:157`. `timing_uncertain` retries. `confirmed` or another reason exits early). So the test must:

- **replace `tcenv.backends.metal.portfolio_confirmation._evaluate`** (a module-level function, `:122`) with a wrapper,
  capturing **1 search run + every confirmation run** (put them in a list. Do not assume the length). After the call under test ends, use
  the sidecar's `confirmation_attempts` to check the number of confirmations captured (`len(confirmations) ==
  document["confirmation_attempts"]` and `1 <= confirmation_attempts <= BENCH_ATTEMPTS`);
- **each run asserts on its own** that `run.evaluation["dispatch_stages"] == run.evaluation["expected_dispatch_stages"]`
  and `run.evaluation["dispatch"] == run.evaluation["expected_dispatch"]`
  (these keys are only in `run.evaluation`, `portfolio_runner.py:1066-1077`);
- **every confirmation is compared with the search**: `search_run.evaluation["dispatch_stages"] ==
  confirmation.evaluation["dispatch_stages"]`, and `search.record.variant_id ==
  confirmation.record.variant_id` (the same variant) — not a comparison of “once each phase”;
- **do not** read `dispatch`,
  `dispatch_stages`, or `host_runs` from the sidecar's `search_report`/`confirmation_report` or from a schema-4 report — those fields are not there. If a monkeypatch is not wanted, do one more **explicit fresh
  replay** (take the winner envelope's original bytes and call `evaluate_candidate` directly) to produce these objects.

### B4b Publication/archive identity and catalog (must be before B5-b. No GPU is needed)

Change: all of §2.6 (the v2 disk read of `experiments/common.py`, the reason code of `taic/policy.py`, persistence of `kernel_catalog` +
`_archive_if_confirmed`, `_prior_kernel_text`/`_search` gate/`_from_text`/`read_bytes`),
**including the prior-source display name/path refactor of `orchestrator.py:2368,2373`** (without the refactor it is a `TypeError`).

Acceptance (CPU, a synthetic run directory + a synthetic catalog):

- a bundle confirmed positive case: `conclusion_of_run` → `confirmed` + the median speedup;
- a wrong envelope (change the body) → `sha_mismatch`. `best`/`winner` disagree → `sha_mismatch`.
  The sidecar manifest disagrees with the decode → `sha_mismatch`;
- **a bad read/write input does not crash**: a `best.metal` that has an envelope shape but contains **illegal UTF-8 bytes**, a non-ASCII
  `taic-manifest` line, and an envelope with an unknown role → all three return `(unconfirmed, sha_mismatch)`.
  Neither `conclusion_of_run` nor `publication_reason` raises;
- **an unregistered track id (well-typed)**: `result.track = {"track_id": "no-such-track", "track_version": 1,
  "delivery": "single_source"}` → `conclusion_of_run(...)["publication"] is False` and
  `publication_reason(...)["reason"] == "track_mismatch"`. **Neither raises** (what the registry raises is
  `UnsupportedContractCapability`, which must be caught narrowly). Feeding the same record to the preparation stage of `taic resume` →
  `ResumeRefused` (not a traceback);
- **an internally contradictory record**: `track_id=msl-bundle` + a legal `track_version` + `delivery="single_source"` →
  `track_mismatch`. The same contradiction on `run_config.json`, at resume → `ResumeRefused`.
  `result.track` is missing but best is an envelope → `track_mismatch` (no exception is raised).
  `result.track` is malformed (a string / missing `track_id`) → `track_mismatch` (no exception is raised).
  An old v2 record (no `track`) whose best is single-file text → field-for-field the same as today (the legacy rule);
- **track binding**: `result.track` declares `single_source` but best is an envelope → `track_mismatch`.
  The reverse as well (single text + `candidate_bundle`). The `track_id` decoded from the envelope disagrees with `result.track.track_id`
  → `track_mismatch`. `result.track.track_version` disagrees with the registry's current version → `track_mismatch`
  (**the envelope carries the optional `taic-track-version` only for a versioned delivery. When it is absent, do not assert it. The old format is not upgraded**);
- **the single-file judgment is unchanged (including CRLF)**: an existing single-file run directory, with `best.metal` written in CRLF.
  `(publication, reason, speedup)` is equal field by field before and after the change. `transport_sha == sha256(read_bytes())`;
- **catalog persistence**: after confirmation, `meta.json`/`history.jsonl` have both the transport and the manifest digest + the track.
  The blob is still addressed by transport (the old blob hit rate is unchanged);
- **the end-to-end seed path** (not only the return value of `_prior_kernel_text()`): put an envelope
  best in a synthetic catalog, run `_search` (`from_catalog=True`) → the `prior` evaluation actually completes, `self.best` is set, and the log shows
  `-- re-evaluating <catalog best path>` (**proving the prior-source display-name refactor has taken effect, and there is no `None` path operation**),
  and there is **no** `external_duplicate`. A truncated envelope → a typed `RunStartError`.

### B5 A real GPU vertical slice

**Scope**: `inside_timing=true` already has a direct `evaluate_task` positive case (`test_track_a4.py:1149-1176`). What is missing is
the **search/portfolio-derived lifecycle** path and the **multi-stage/multi-source combination**.

#### B5-a The search path (multi-stage and multi-source go here)

`tests/backends/metal/test_search_v2_bundle_gpu.py`, using the fixture problem of `tests/support/shape_portfolio_metal.py`:
`replace(bind_task(..., tasks_root=tmp_path), track_id="msl-bundle")`, through `evaluate_candidate` /
`V2LocalEvaluator` + `confirm_candidate`:

1. **host tiling of the derived lifecycle**: `host_runs` is nonempty, `workspace_bytes == {"scratch": 4*N}` (**equal to the ABI
   span**, not “consistent with the geometry”), `dispatch == expected_dispatch`, `inside_timing is False`;
2. **`inside_timing=true` of the derived lifecycle**: the geometry declares `{"scratch", zero:true}` →
   `run.evaluation["workspace_zero"] == {"scratch": True}`,
   `run.result.execution["workspace_fills"]` is nonempty (**note**: `workspace_fills` is produced only in the evaluator-side
   `ExecutionResult.execution`, `track_adapter.py:456-459`. The portfolio's
   `run.evaluation` does not have this key), `run.result.report["benchmark"]["candidate"]["median_us"] > 0`
   (**do not** write a bare `median_us`: the report has no such name. The bench segment of `evaluate.py:646-655` puts it under
   `benchmark.candidate`);
3. **multi-stage (no dynamic threadgroup parameter) + a dynamic-threadgroup negative case**: two stages, two nonzero buffer parameters,
   `threadgroup_bytes` all 0 → `dispatch_stages == [0,1]`, and each segment's `threadgroup_bytes == 0` in the signature.
   Then add one **negative case**: the kernel declares `threadgroup float scratch[64] [[threadgroup(0)]]` →
   a typed reject. Why this phase does not do a dynamic threadgroup has been checked: a real `[[threadgroup(n)]]` parameter is
   refused directly by `stage_binding.py:200-204` (“dynamic threadgroup parameter is not part of the ABI”).
   PyObjC calls `setThreadgroupMemoryLength` only when a `threadgroup` binding exists (`runtime.py:638-640`).
   The native batch path falls back to PyObjC as soon as there is a `threadgroup` binding (`native_batch.py:263-275`, and `:180-185`
   requires that path's bytes to be 0). So “writing a nonzero `threadgroup_bytes` in the geometry” when there is **no binding** is only
   a number. It is not evidence of “dynamic memory working” — a nonzero number **cannot** be called a dynamic-threadgroup positive case.
   To really make a positive case, the support of `stage_binding`/`runtime`/`native_batch` and the assertion “real memory was allocated and written”
   must enter the change surface together (this phase **does not do that**. It is a runtime extension outside “only connect search”).
4. **multiple device sources** (after the §1.5 fix): two device entries, deterministic concatenation, and one real bundle runs through.

Write into the evidence: `inside_timing=true` goes through PyObjC and one launch per round (`v2_runtime.py:915-933`). The timing root differs from the batch path.

#### B5-b Add one standard problem with a workspace (a publishable slice)

- **Why it is not flash_attention**: its OpSpec has no `space: workspace`. The projection refuses it directly. Adding a tensor would change that problem's
  `opspec/pack` digest and move the already closed P1/P2/P3 evidence. So a new problem is added.
- **A single stage** (multi-stage is covered by B5-a): `y[n] = scale_tab[n // SEG] * x[n]`, where
  `scale_tab[s] = BASE + STEP * s` (fp32). **The concrete contract (it can be landed directly)**:

  > **Oracle interface constraint (the v9 correction)**: the signature of reference is `reference(inputs, attrs)`
  > (`taskcontract/reference.py:5,133-159`). `attrs` = `instance.resolved_attrs`. It **cannot see**
  > `instance.symbols`, and workspace is not in `reference_inputs`/`reference_outputs`. So
  > `SEG/BASE/STEP` **cannot** be symbols — they must be **integer attrs** (a v2 attr value comes only from `default`,
  > and cannot be overridden per size, which matches the semantics “these constants are the same for every size”). `N`/`NS` are still symbols
  > (shape/ABI need them). `HostTilingPlan._names` (`v2_runtime.py:69-80`) eats both symbols and integer
  > `resolved_attrs`, so the host side can evaluate both — **but the oracle can rely only on attrs**. That is the reason for the split.

  - Top level: `spec_version: 2`, `op_name: "<new problem name>"`, `category: "elementwise"`.
  - `symbols`: only `N` and `NS` (a value per tier, `{"min": 1}`). **`SEG/BASE/STEP` do not appear**.
  - `attrs` (integers, the same value for every size): `SEG: {"dtype":"int","default":64,"domain":{"gt":0}}`,
    `BASE: {"dtype":"int","default":2049}`, `STEP: {"dtype":"int","default":2}`.
    Taking `BASE` **> 2048** is deliberate: above 2048 the fp16 spacing is 2, and the odd terms of `tab` **are not exactly representable**,
    so “round scale to fp16 first and then multiply” and “multiply in fp32, and round only once at the output” are **distinguishable**
    on this problem's instance (otherwise `1,3,5,…` are all exactly representable, the two semantics give the same result, and the test cannot catch it). The `tab` range is
    `2049..2049+2*(NS-1)` (paper `2049..2303`, small `2049..2079`), far below the fp16 cap 65504.
    The name deliberately does not use `BLOCK` (`_GEOMETRY_ATTR_TOKENS`, `v2.py:66-87`, is a forbidden word for an attr).
    None of `SEG/BASE/STEP` is in that set.
  - `spec_params`: `["N", "NS"]` (both must be declared symbols).
  - `tensors`:
    - `x`: `role: input`, `dims: ["N"]`, `dtype: "T"` (`type_vars.T = [fp16, bf16]`),
      `layout: contiguous`, `strides: ["1"]`, `space: global`, `access: read`;
    - `y`: `role: output`, `dims: ["N"]`, `dtype: "T"`, `layout: contiguous`, `strides: ["1"]`,
      `space: global`, `access: write`;
    - `scale_tab`: `role: output`, `dims: ["NS"]`, `dtype: fp32`, `layout: contiguous`, `strides: ["1"]`,
      `space: workspace`, `access: write` (fp32 makes the span `4*NS` a multiple of 4. It does not enter the reference inputs/outputs).
  - `sizes` (two tiers, both declare `usage: ["golden","benchmark"]`): `paper: {N: 8192, NS: 128}`,
    `small: {N: 1000, NS: 16}` (`small` is the tail tier: `ceil(1000/64) = 16`).
    The test fixes `NS == ceil(N/SEG)` (`SEG` is taken from `instance.resolved_attrs["SEG"]`).
  - `formula`: `"y[n] = (BASE + STEP * (n // SEG)) * x[n]; the same ramp is materialised into the
    workspace scale_tab[NS] by Host Tiling"`.
  - `type_vars`: `{"T": ["fp16", "bf16"]}`. `category`: `"elementwise"`.
  - `numerics`: `{"acc_dtype": "fp32", "rounding": "single_round_at_output",
    "tolerances": {"fp16": {"rtol": 0.002, "atol_rel": 0.001},
                   "bf16": {"rtol": 0.016, "atol_rel": 0.008}}, "exact": false}`
    (`tolerances` must cover every dtype of `type_vars.T`, or `instantiate_v2` refuses directly).
  - `cases`: `{"names": ["normal"], "inputs": {}}` (no extra case input. `gen_inputs` is optional).
  - `work_accounting`: `{"flops": {"terms": [{"coefficient": 1, "symbols": ["N"]}]},
    "min_bytes": {"terms": [{"tensor": "x"}, {"tensor": "y"}]}}`
    (`_validate_accounting` requires each item to be “exactly one kind of quantity.” The quantity here is `symbols` or `tensor`).
    Why `min_bytes` counts only `x`/`y`: `min_bytes` **does not** automatically exclude workspace. The reason `scale_tab` is explicitly not counted
    is at the **algorithm level** — a legal candidate may recompute the ramp itself and does not need to read that table at all,
    so the table's traffic is not mandatory work of this problem. Writing three items would become a “minimum amount of work” we have no right to require.
  - `discovery` (optional, but this plan requires it to be written. `default_instance` decides the initial locator of `bind_task`):
    `{"phase": 1, "default_instance": {"dtype": "fp16", "size": "paper"},
    "tags": ["workspace", "host-tiling", "bundle"]}`.
  - `reference.py` (uses only `inputs` and `attrs`. **Independent, does not read symbols, does not special-case by N, and does not round the output**):
    ```python
    import torch

    def reference(inputs, attrs):
        # 真实路径里 x 已经是 float32：round_to 会把每个浮点张量先舍入到声明 dtype 再加宽回
        # float32（tensors.py:25-36），v2_runtime.py:261-266 在调 reference 之前就这么做。
        # 所以绝不能拿 x.dtype 推断「声明输出类型」——那是 float32，不是 T。
        x = inputs["x"].to(torch.float64)                # [N]
        seg, base, step = int(attrs["SEG"]), int(attrs["BASE"]), int(attrs["STEP"])
        n = x.shape[0]
        ns = (n + seg - 1) // seg                        # = 声明的 NS；reference 自己算，不读 symbol
        tab = base + step * torch.arange(ns, dtype=torch.float64, device=x.device)
        idx = torch.arange(n, device=x.device) // seg
        return {"y": tab[idx] * x}                       # fp64，交给 harness 用 tolerances 判
    ```
    `import torch` must be written: `load_reference` (`taskcontract/reference.py:471-501`) executes the module as an ordinary module
    (`_load_module`) and **injects no names**. The oracle stays fp64 and unrounded. The output type is declared by `dtype: "T"` of `tensors`.
    **It is not inferred from `x.dtype`**. `y` is the only `reference_outputs`. `scale_tab` is a
    workspace → **it does not enter the reference result** (`_validate` requires only the `reference_outputs` keys to close).
    **Do not** do `.to(torch.float16)` inside reference: `rounding` has not entered `SemanticInstanceV2`.
    The harness's judgment is only `tolerances + scaled_error` (`docs/架构/评测.md`). Rounding inside reference only
    hides a “semantic disagreement” inside the comparison. It does not make the judgment stricter.
  - `baselines.json`/`baselines.py`: **a one-argument runner + the required `BASELINES` mapping. It cannot read the candidate's workspace**. Checked:
    `BaselineRunner` (`baselines.py:89-100`) passes an argument only for each tensor in `task.contract.inputs`. This problem's
    contract `inputs` has only `x` (`track_adapter.py:82-106` excludes a tensor with `space=="workspace"` from `args`),
    so `scale_tab` never reaches the baseline. The writing is fixed as a module-level constant in `baselines.py`:
    ```python
    import torch
    SEG, BASE, STEP = 64, 2049, 2          # 与 opspec attrs 一致；测试断言相等，防止漂移

    def run(x):                            # 唯一参数：contract.inputs = [x]
        n = x.shape[0]
        ns = (n + SEG - 1) // SEG
        tab = BASE + STEP * torch.arange(ns, dtype=torch.float32, device=x.device)   # 独立构造 ramp
        idx = torch.arange(n, device=x.device) // SEG
        return (tab[idx] * x.to(torch.float32)).to(x.dtype)

    # 必须登记：load_baselines（baselines.py:145）要求 BASELINES 是 name -> callable 的 Mapping，
    # 且键集合与 baselines.json 的登记集合**完全相等**，否则新题在 discovery/load 阶段就被拒。
    BASELINES = {"torch_mps": run}
    ```
    The `baselines.json` that closes with it (**can only** be the two keys `schema_version + baselines`:
    `tcenv/taskcontract/schema/baselines.v1.schema.json` (referenced by `BASELINES_SCHEMA_PATH` at `tcenv/taskcontract/baselines.py:32`)
    is `additionalProperties: false`. One extra key is `SchemaFailure`.
    `framework` must align with `torch`/`mlx` supported by `to_framework`):
    ```json
    {"schema_version": 1,
     "baselines": [{"name": "torch_mps", "framework": "torch",
                    "implementation_id": "torch_mps_affine_ramp", "implementation_version": 1,
                    "params": {}}]}
    ```
    The closure is forced by `baselines.py:194-207`: if `BASELINES` is not a `Mapping`, or `missing`/`extra` is nonempty →
    `AssemblyError`. **The real load entry is `load_baselines(task_dir, op_name=...)` (`baselines.py:145`)**.
    The repository has no `load_baseline_package`. The problem test must **really call it** (so the manifest error above is
    exposed directly in the test, not only by checking the `BASELINES` mapping).
    Here `x` **is already the declared dtype** when it reaches the baseline: `BaselineRunner` uses `to_framework(..., a.dtype, ...)`
    to convert the input to `fp16`/`bf16` (`baselines.py:50-73`), so that last `.to(x.dtype)` is the only output rounding
    (aligned with the candidate's “multiply in fp32, round once at the output”).
    Requirements: the ramp is constructed by the baseline **itself** (fp32), the multiply is fp32, and `.to(x.dtype)` happens only at the end once.
    `baselines.json` declares that runner as the target baseline. Missing `baselines.py`, `_confirm_v2` skips confirmation.
    **A GPU numeric test is required**: v2 timing judges only candidate correctness. It does not check the baseline output (the bench segment of `evaluate.py`
    collects only the time of `baseline_runners`), so there must be a test that **needs GPU permission**, using a fixed input
    to assert that the baseline `run(x)` agrees with reference inside `tolerances` — otherwise a baseline whose output is entirely wrong can still
    be the denominator, and the speedup is distorted.
  - `known_good.metal` must also use the same semantics (read fp32 `scale_tab[s]` → multiply in fp32 → round once at the output).
    It cannot lower a table item to `half` first and then multiply. Otherwise the deviation between the reference kernel and the oracle grows with `BASE`, and what is measured is a semantic disagreement, not performance.
  - Host Tiling (`host/tiling.json`):
    ```json
    {"schema_id": "tcenv.metal.host-tiling.1", "schema_version": 1,
     "writes": [{"workspace": "scale_tab", "kind": "linear", "start": "BASE", "step": "STEP",
                 "count": "NS", "stride": 1, "offset": 0, "dtype": "fp32"}]}
    ```
    `BASE/STEP` come from `resolved_attrs` (integer attrs). `NS` comes from `symbols` — both are resolved by
    `_names(instance)` (`v2_runtime.py:69-80`), which is exactly the union of these two sources. The `s`-th
    fp32 written is `BASE + STEP*s`, `s = 0..NS-1`.
- **This problem's own tests** (a test with a fixed fixture cannot stand in as evidence: `test_opspec_v2.py` uses a fixed fixture.
  `test_v2_g0_reference_outputs.py:96-102` parameterizes only RMSNorm/sigmoid):
  `tests/shared/test_<op>_task.py` covers discovery → `load_task_contract` → `instantiate_v2` of every (dtype, size)
  → reference compared with a hand calculation/float64 (including the tail tier) → `NS == ceil(N/SEG)`
  (`SEG` is taken from `instance.resolved_attrs`, **not from a symbol**) → the ABI workspace span (`4*NS`) →
  “reference reads only `inputs`/`attrs`, and agrees with the hand calculation on both fp16/bf16 and both paper/small” →
  **baseline closure**: `load_baselines(task_dir, op_name=...)` (`baselines.py:145`) can load this problem (its
  `validate` runs `baselines.v1.schema.json` first, so one extra or missing key in the document fails. Then the key set of `BASELINES` must be
  exactly the registered `torch_mps`, `baselines.py:194-207`), and `runners["torch_mps"]` is callable,
  and `SEG/BASE/STEP` of `baselines.py` equal `instance.resolved_attrs` →
  **a rounding-semantics discrimination case (bitwise, not a relative error)**: on a **deterministic input**, compare the **final
  `float16` bit patterns** of two construction paths. good/bad both do the same final cast. The only difference is whether scale was pre-rounded:
  ```python
  x = torch.tensor([(i * 37 % 17 - 8) / 8 for i in range(64)])       # 精确可表示的定值输入
  tab = BASE + STEP * torch.arange(NS, dtype=torch.float32)          # 2049, 2051, ...
  idx = torch.arange(64) // SEG
  good = (tab[idx] * x).to(torch.float16)                            # 先 fp32 乘、只在最后舍入
  bad = (tab[idx].to(torch.float16) * x).to(torch.float16)           # 预先把 scale 舍入到 fp16
  assert not torch.equal(good.view(torch.int16), bad.view(torch.int16))   # 至少一个元素位模式不同
  ```
  `BASE=2049` makes this hold: in the fp16 range >2048 the step is 2, `2049 → 2048`, so bad's product is off by one
  ulp as a batch. `1/2049 = 4.8804e-4 < 2**-11 = 4.8828e-4`. **A relative-error definition cannot catch** this difference
  (v9's writing is therefore wrong). If a relative-error check is added separately, the applicable dtype and the premise “a finite normal output” must be written:
  fp16 uses `2**-11`, **bf16 uses its own `2**-8`**, and it is not treated as a substitute for the judgment rule.
  **Do not claim this test fixed the harness's `single_round_at_output`**: `rounding` has not entered
  `SemanticInstanceV2`. The judgment is still only `tolerances + scaled_error`. The current tolerance **accepts** a candidate that pre-rounds scale.
  What this test fixes is **the definition of this problem's reference kernel/baseline** (evidence hygiene), not the judgment semantics.
- **`eval-v2` material, evidence binding, and the command (the shape is settled)**: `tasks/<op>/known_good.metal` stays **raw MSL text**
  (it is a pack file: `taskcontract/loader.py:55,64,418-432` reads it as `contract.known_good` and computes the sha,
  and it enters `contract.fingerprint()` and the task pack), so it **cannot** be handed directly to `eval-v2 --track msl-bundle`
  (a bundle that receives a non-envelope must refuse).
  **Self-check material does not enter the pack**: `V2_STANDARD_FILES` (`loader.py:48-56`) and `STANDARD_TASK_FILES`
  (`pack.py:37-45`) are both **fixed top-level lists**. `task_pack_files()` (`pack.py:246-258`) is not recursive,
  so stuffing `selfcheck/` into the problem directory **does not** enter the task/deployment pack, and it does not change the pack digest
  — it cannot be used as an identity guarantee. This phase's method (do not expand the pack closure):

  | Material | Location | How identity is bound |
  |---|---|---|
  | The device kernel that reads the table | `tasks/<op>/known_good.metal` (inside the pack) | Reuse it **byte for byte** when packing. The test compares `known_good_path.read_bytes()` with the decoded device entry **bytes** (**do not** use `read_text()`. CRLF would be normalized). The identity is `contract.fingerprint_document()["known_good_sha256"]` (`TaskContract` has no `known_good_sha256` attribute, `loader.py:334-360`) |
  | `host/tiling.json`, `host/execution_geometry.json` | `tests/support/msl_bundle_<op>/host/` (a test fixture, not in the pack) | B5-b's evidence JSON records the `sha256` of both. Changing the fixture = re-recording the evidence |
  | The packed submission file | A temporary work directory | The evidence JSON records `transport_sha256` and `candidate_sha256` (the manifest) |

  A reproducible command (written into the B5-b evidence):

  ```
  # 1) 组装 --src（device 直接取 pack 内的 known_good.metal，保证身份绑定）
  <work>/selfcheck-src/device/<kern>.metal          <- tasks/<op>/known_good.metal
  <work>/selfcheck-src/host/tiling.json             <- tests/support/msl_bundle_<op>/host/tiling.json
  <work>/selfcheck-src/host/execution_geometry.json <- tests/support/msl_bundle_<op>/host/execution_geometry.json
  # 2) 打包 → 3) 自测
  uv run --directory <repo> python scripts/msl_bundle_pack.py \
      --src <work>/selfcheck-src --out <work>/selfcheck.envelope.metal
  uv run --directory <repo> python -m tcenv.cli eval-v2 <op> <work>/selfcheck.envelope.metal \
      --dtype fp16 --size <size> --quick --track msl-bundle
  ```

  `--quick` **can only be a compile/ABI/safety/correctness self-check**: `evaluate.py:623-632`, when
  `mode in ("validate","quick")`, `finish("ok", "compiled, ABI ok, safe and correct")` before bench
  and returns. There is no time and no speedup. Performance evidence must run **full/timed** separately (`--timed`, GPU permission is required).

  (The suffix is still `.metal`. It identifies itself by magic. If self-check material is later really required to enter the task pack, both fixed lists,
  the locator/staging closure, and the corresponding assertions of `test_task_contract_v2`/`test_structure` must be changed together — this phase **does not do that**.)
- **The load-bearing acceptance of Host Tiling (bound only to the fixed known-good bundle, not to the search winner)**
  (term: load-bearing evidence = evidence that can by itself prove a mechanism really ran. If it collapses, the conclusion collapses.)
  1. **Positive case (CPU-side identity + a GPU-side fresh replay)**: feed the original bytes of the **known-good envelope** packed above
     directly to `evaluate_candidate(...)` for one **new GPU replay**, and assert from `run.evaluation`
     (the evaluator-side field at `runner.py:404-415`): `host_runs[-1]["writes"] == 4*NS`,
     `source_sha256` is the digest of `host/tiling.json`, that stage's `workspace == ["scale_tab"]`,
     `workspace_zero == {"scale_tab": False}`. Dispatch evidence can also be taken only from `run.evaluation`:
     `run.evaluation["dispatch"] == run.evaluation["expected_dispatch"]`, and
     `run.evaluation["dispatch_stages"] == run.evaluation["expected_dispatch_stages"]`
     (`portfolio_runner.py:1066-1077`. `report` is a schema-4 `EvalReport`. It **has no** top-level `dispatch`
     — writing `report["dispatch"]` is a `KeyError` directly. Existing GPU positive cases assert it this way:
     `test_shape_portfolio_gpu.py:283-299`).
     **Do not** claim “read `winner.host_runs` from an existing search report”: `execution` does not enter the schema-4 document
     (`runner.py:404-415`). `V2LocalEvaluator` keeps only `result.report` (`v2_evaluation.py:106-124`).
     The report on disk has no host/dispatch detail → it must be replayed.
  2. **Negative case (deterministic, not “change it a little”)**: the same device source + a host plan with `start=0, step=0` (the table is all zeros)
     form a second bundle → under a fixed seed, correctness must be `incorrect`. An all-zero table is used instead of “changing start/step
     by one,” so the rewritten value does not still fall inside `tolerances` and turn the negative case into noise.
  3. **Do not require the real search winner to read the table**: the device recomputing the ramp itself is a completely legal algorithm. Requiring it would equal
     “only an algorithm that picked the preferred one passes,” which directly violates candidate freedom. The real winner's acceptance goes only as far as:
     the envelope's real bytes → correctness/ABI/safety → `confirm_subject` → the publication identity
     (`transport_sha`/`manifest_sha`/`track`).
  4. **This item constrains only this problem's acceptance material**. It does not add a task-level refusal semantics, and it does not add a per-task gate.
     `workspace_probe` looks only at the final bytes. It cannot judge whether the device read them.
- **Permission**: see the general rule of §4 (GPU needs permission. A real search + confirmation also needs a separate paid permission).

Acceptance (B5-b is in three segments, and all need GPU permission):

**Segment 1: `tcenv eval-v2 --quick` (no time)**
- `correctness/ABI/safety` all pass (`evaluate.py:623-632` returns before bench. There is no time and no speedup).

**Segment 2: `tcenv eval-v2 --timed` (there is time, but it does **not** produce a confirmation value or a run conclusion)**
- `report["benchmark"]["baselines"]` **really has** a `"torch_mps"` item (**do not** assert `base_runners`: it is only
  a local variable of `evaluate.py:630-634`. The CLI/report/search result do not expose it);
- `report["baseline_us"]["torch_mps"]` is finite and > 0;
- `report["benchmark"]["candidate"]["median_us"]` is finite and > 0;
- `report["speedup"]` is nonempty and finite (`report["speedups"]["torch_mps"]` likewise).

**Segment 3: a real search + confirmation (`confirmed_values` / `conclusion_of_run` appear only here)**
- `confirmed_values` is nonempty. The published speedup of `conclusion_of_run` is **not `None`**
  (to prevent a silently dropped baseline from still yielding `confirmed + speedup=None`);
- baseline numerics: the GPU test asserts `run(x)` agrees with reference inside `tolerances` (the B5-b text above).
- Evidence wording: this problem's `zero=false` → Host Tiling is **outside timing**, while the baseline constructs the ramp itself on every call, so
  the evidence must be marked **steady-state table-reuse**. It **must not** be written as “the two implementations did the same preparation end to end.”
- Identity: `result.json`'s `track.track_id == "msl-bundle"`, `track.delivery == "candidate_bundle"`,
  `confirmation_source_sha256` is the hash of the envelope text, the sidecar `candidate_sha256` is the manifest digest,
  and the **four** load-bearing pieces of evidence above hold.
- B5-a: all four nodes are green (item 3 is implemented as the “dynamic threadgroup parameter is not supported” negative case changed below).

### B6 Regression and documents

- The fast safe suite `uv run pytest -q -m 'not gpu and not llm and not slow'`. The related CPU subset
  `-m 'not gpu and not llm'`. The Metal GPU suite needs permission. On failure, read `logs/pytest/triage/triage_summary.md` first.
- Documents: `docs/架构/v2协议参考.md` adds a “bundle delivery” section (entry/role/the fixed geometry path and media_type,
  the meaning of `taic-launch` in a bundle, the `linear` and integer constraints of Host Tiling, the cost of `zero`,
  the correctness zero/poison semantics and “clear only a declared zero,” and the 1,000,000 byte cap). `docs/架构/搜索-v2接线.md` updates the status.
  This note is marked completed. `experience.md` adds only a measured conclusion. What was not measured is written unverified.
- **The reason-code documents must be synced (B4b added `track_mismatch`)**:
  - the “L. publication verdict / reason closed set” table at `docs/架构/v2协议参考.md:480-499` adds a row
    `track_mismatch` (meaning: “`result.track` disagrees with the delivery shape, `delivery`, or `track_version` of best/winner,
    or is malformed”), and notes its division of labor with `sha_mismatch` (bytes that do not match are `sha_mismatch`. An identity/delivery shape that does not match is
    `track_mismatch`);
  - the `publication_reason` reason-code enumeration list at `docs/架构/数据层.md:519` inserts `track_mismatch` in the **code order** of `taic/policy.py`
    (and keeps the note “take the first hit in code order” true);
  - acceptance: the reason lists in the two documents and the closed set of `taic/policy.py` are **equal item by item** (one test asserts the set and the order,
    not an eye comparison).

---

## 4. Boundaries and risks

### 4.0 Coordination with the v1→v2 migration (settled in the 2026-11-03 discussion)

Another path is migrating every v1 task to v2, and removing v1 support when that is done. **This is consistent with this plan's direction. It is not an obstacle**:

- This plan's integration points (`taic/v2_evaluation.py`, `tcenv/backends/metal/search_candidate.py`, the v2 branch of `orchestrator.py`, `prompts.system_prompt_v2`, the v2 brief of `kernel_agent`) **all land on the v2 path**. They do not depend on v1.
- The **v1 leftovers** in this plan (v1 dispatch of `task_binding`, the v1 branch of `orchestrator`, the v1 system_prompt of `prompts`, the v1 brief of `kernel_agent`) will be deleted when v1 is removed — **that is exactly what that other path does. It does not conflict with this integration, and it makes the integration points purer**.

**The only coordination required**: if the migration changes a v2 interface (`bind_task`, `TaskContract`, `evaluate_task`, `run_portfolio_task`, the envelope, geometry/identity), the integration must **align with the latest interface after the migration**. It cannot be written against the old interface of the time this plan was surveyed. Choose one of two:

1. **Wait for the migration to finish, then integrate by this plan** (the most stable. Do it directly after the interface is frozen).
2. **Align with the current v2 interface first, then integrate** (start once it is confirmed there is no collision. An interface that changed is adjusted to the new interface).

The preference is to start after the migration finishes, so the same batch of files is not changed while the migration is in progress and the work is not redone.

- **GPU and paid permission (the general rule)**: every GPU node — B4's `confirm_subject`, the four nodes of B5-a, and B5-b's reference kernel and real
  search — needs **explicit GPU permission**. B5-b's real search also needs **a separate paid permission**. Without permission that phase can only be marked “the CPU part is done.”
- **workspace is a hard gate at start**: a problem with no `space: workspace` cannot accept a bundle at start (there is no candidate yet then, so `scratch_declared` can only be False).
  At projection time `_require_bundle_shape` takes `bundle_delivery_allowed(workspace_declared or scratch_declared)`. A candidate with a nonempty `scratch` can pass.
- **Declarative Host Tiling has only `kind: linear`, and everything is an integer**: a complex host loop, multi-stage host work, and `input_dependent=True`
  are not written in JSON. They go through `host/tiling.c` (a restricted C99 Host Program; see the entry table at the front). The problem statement must write “`base/step` are integers.”
- **The triple cost of `zero`**: one fill kernel per iteration inside the timing window + dropping the native batch encoder (`native_batch.py:268-275`)
  + pulling host_tiling into the timing window. It goes through PyObjC and one launch per round.
- **Clear semantics**: v1/v2 both clear only what declares `zero`. Correctness fills every workspace (zero/poison are asymmetric) →
  a candidate that depends on an initial zero must be caught by poison.
- **Multiple sources = one compilation unit**: symbols cannot be repeated. There can be only one `taic-launch` block (preflight stops it early). A quoted `#include` is not allowed.
- **A dynamic threadgroup parameter is not supported this phase**: a `[[threadgroup(k)]]` function parameter is refused by `stage_binding.py:199-204`.
  A static `threadgroup T name[N];` is usable. `threadgroup_bytes` must be written 0. A nonzero number does not count as dynamic-memory evidence
  (PyObjC allocates only when a `threadgroup` binding exists, `runtime.py:638-640`. The native batch path also requires 0,
  `native_batch.py:180-185,263-275`).
- **fallback semantics**: the search parent pack is always `fallback=None`. The manifest is generated by the harness. The candidate cannot declare a fallback.
- **Identity bookkeeping**: `transport_sha` (the original bytes of the submission) and `manifest_sha` (the candidate) are not interchangeable. Publication binds them separately by §2.6.
  R5 and `verify_subject_document` are not moved. A change in envelope order affects only the former. **Every hash uses `read_bytes()`**.
- **Reasons are a closed set**: the new `track_mismatch` is an append. Existing reason codes and the judgments of existing runs are unchanged.
- **remote workspace**: this phase refuses bundle + remote workspace at start (`workspace_prompt.py:23` does not print
  a control-machine command, so the remote side cannot run the pack script).
- **prompt fingerprint**: this plan changes `HARNESS_RULES` (**only** the zero-fill sentence correction. The original text is kept, and it contains no new fragment),
  `_rules_for` (a new `delivery` parameter, the four replacement sentences **inside the function body**, and the geometry/workspace guidance),
  `system_prompt_v2` (the bundle paragraph **inside the function body**), `render_contract`,
  `task_binding.TaskBinding.signature_stub`, `_check_command`, and SKILL.md.
  `signature_stub`, `system_prompt_v2`, and `_check_command` are **new** registrations (the latter two were not originally in `_PROMPT_FUNCTIONS`.
  `signature_stub` also needs `_symbol_bytes` to support a dotted path, because it is a method).
  `HARNESS_RULES`/`_rules_for`/`render_contract` are already in `_PROMPT_CONSTANTS`/`_PROMPT_FUNCTIONS`,
  and **the newly added replacement text is all placed inside the bodies of these two already-hashed functions**, so `_PROMPT_CONSTANTS` adds no entry this phase
  — unless a paragraph is really lifted to module level, in which case it must be registered at the same time. → `current_prompt_sha1()` and
  `docs/架构/backend-phase0-baseline.json` must be re-signed. The old authorization expires by design. **All tracks change together**,
  because the zero-fill correction takes effect for every track, while the bundle branch changes only the rendered result and does not change single's bytes (except that one sentence).

---

## 5. Delivery order and the amount of work

| Phase | Content | Depends on | Scale |
|---|---|---|---|
| B0 | The §1.5 fix + source normalization + the pack script + wrapping/preflight + delivery-error classification + the `SessionBrief.track_id` field + `rejected_report()`/`_record_delivery_rejection()` (unit-level acceptance) | — | 24% |
| B1 | Proof that projection/lifecycle are reused (tests only) | B0 | 7% |
| B2 | The whole `Orchestrator(track_id=)` chain + resume + `_check_command`/`retest_command` injection + run_config/result + seed | B0,B1 | 12% |
| B3 | The three pieces of wording (`prompts.py:73-74,170`, `kernel_agent.py:662`) + the v2 bundle paragraph (the geometry closed set + the workspace MSL ABI) + the agent list + trusted-surface registration + re-sign + remote refusal | B0,B2 | 10% |
| B4 | freeze + `confirmation_expected` (with `track_id`) | B1,B2 | 6% |
| B4b | Publication/archive identity + track binding + catalog persistence + the prior-source refactor/seed path (no GPU. The seed and catalog acceptance use a real `Orchestrator`, so it depends on B2) | B0,B2 | 11% |
| B5-a | The derived lifecycle: host tiling / `inside_timing=true` / multi-stage (+ a dynamic-threadgroup negative case) / multiple sources | B2,B4 | 12% |
| B5-b | The new problem (its own tests + pack material/command/evidence binding) + load-bearing evidence + a real search/confirmation | B2,B3,B4,B4b,B5-a | 11% |
| B6 | The full-chain regression (including an envelope end-to-end run directory) + five documents (`v2协议参考.md`, `搜索-v2接线.md`, this note, `experience.md`, `数据层.md`) | all | 7% |

**B4b must be finished before B5-b** (B5-b's acceptance includes the published speedup and the archive). B3 depends on B2 because the conditional paragraph uses
`brief.track_id`. B5-b depends on B3 because a bundle session with no problem-statement guidance cannot be produced. **B5-a depends on B4** because it runs
the `confirm_candidate`/freeze path. **B4b depends on B2** because its seed/catalog acceptance drives a real `Orchestrator`. B0 is the only phase that “must be entirely finished
before continuing.” B5-b is reviewed separately (landing a new problem is a new closed boundary).

---

## 6. Why it is changed this way (v23)

**One sentence (v23)**: v22 made “new text must land in already-hashed source” a rule, but the body still had one old wording
(“`HARNESS_RULES` is split into addressable fragments, and each of the four conflicting sentences is a named constant”), which conflicts directly with the decision on the same page — implementing it
would push the new sentences onto module-level constants again. Also, the trusted-surface acceptance had two “3.”s, while the ending said “these three steps.” v23 changes that paragraph into
the only plan (the constant is kept whole, and `_rules_for` does the old-sentence→local-new-sentence replacement) and aligns the acceptance numbering and the count.

**v22's conclusion (kept)**: v21 fixed three anchors, but missed one trusted-surface self-consistency problem — if the bundle replacement text newly written by B3
is put in an **unregistered** module-level constant, `current_prompt_sha1()` does not change (it hashes only registered symbols), and the old authorization silently
stays valid. And v21's discriminative acceptance tested only `signature_stub`. v22 makes “replacement text must land inside an already-hashed function body” a
hard rule, and expands the acceptance to “every piece of new text can be found in the fingerprint blob” + “one monkeypatch discriminative check each for `_rules_for`/`system_prompt_v2`.”

**v21's conclusion (kept)**: v20 fixed three anchors, but the **acceptance** of two of them was still not executable or would pass empty:
`_symbol_bytes` takes text from `inspect.getsource`. “Monkeypatch the source” neither changes the file on disk nor proves
the fingerprint changes. B3 builds the brief by hand with `dataclasses.replace`, and cannot catch the two regressions “`_session_brief` still takes
`abi_stub` from the old binding” and “the new field `track_id` was not connected.” Also, the §2.6 decision table missed “well-typed but unregistered
track id” — what `TrackRegistry.get` raises is `UnsupportedContractCapability`. If it is not added to the narrow catch,
`conclusion_of_run` raises, which conflicts directly with “every `track_mismatch` does not raise.” v21 changes these three into a writing that is executable
and falsifiable.

**v20's conclusion (kept)**: v19's three structural fixes all hold. The remaining three are “detail anchor” problems: hard-adding a `track_id=` parameter to a `TaskBinding` method that **already holds
`track_id`** (it only creates a second track source, and neither existing call site
passes an argument); writing the schema path of `baselines.json` as a `schema/...` that does not exist in the repository; and B4b added
`track_mismatch` but forgot to make B6 sync the reason-code closed sets of the two current documents — that would make the code and the documents inconsistent immediately after implementation.

**v19's conclusion (kept)**: v18 fixed the cost and status semantics, but the “do not write a kernel file” and “`kernel_path` is unset” it wrote
do not hold in the repository (`Candidate` has no such field, `_save` writes the file unconditionally, and `resume` relies on this file to read a candidate back. When the only candidate
is missing, resume is refused directly). It also made B0 depend on a `SessionBrief.track_id` that did not exist then, made B2 accept prompt text that only B3 writes,
and left a self-contradictory universal negation on the publication legacy rule. v19 pins the disk plan, field ownership, the acceptance boundary, and
the legacy decision table item by item.

**v18's conclusion (kept)**: v17's direction (do not raise, go through `delivery_rejected`) is right, but three details dismantle the semantics just built:
hardcoding `cost_incomplete=False` books an unknown cost as 0 (its value today is `not invocation.saw_tokens`,
and `_one_session_attempt` looks at this field before booking). Hardcoding `status="ok"` rewrites a timeout/process failure
as a normal completion. “Call the same rejected constructor” does not exist on the illegal-byte path — `V2LocalEvaluator._rejected`
requires a legal `EvaluationRequest`. v18 lands these three as: keep the cost/status fields as they are, add
the pure factory `rejected_report()` and the no-GPU disk path of `_record_delivery_rejection()` (write clearly what the candidate, trace, origin,
cost, and failure feedback each record). And move G21's real orchestrator end-to-end from B0 to B2, removing
the circular dependency of `SessionBrief.track_id`.

**v17's conclusion (kept)**: v16 found the right gap (`read_text` of `collect_session`), but the disposal it prescribed walks into
another wrong path — it runs in the session-execution stage. Raising is only recorded by the wide `except` of `_one_session_attempt` as `agent_failed`,
`cost_usd=None`, `cost_incomplete=True`. It neither gets a rejected nor keeps an already billed cost.

**v16's conclusion (kept)**: the three things left after v15 are all “following the writing crashes on the spot or misses a real path”: the trusted surface registers a **method** as a module function
(`getattr(module, "signature_stub")` raises `AttributeError` and takes the whole fingerprint down). B4 writes the confirmation phase as “call each once”
(the real thing is 1 search + at most 3 confirmations, `BENCH_ATTEMPTS == 3`). The most serious is the **real submission path**:
`collect_session` uses `read_text(errors="replace")`. CRLF normalization and U+FFFD replacement make an envelope that was legal
explode at decode — every earlier requirement that “publication/seed both use `read_bytes()`” bypassed this path.

**v15's conclusion (kept)**: v14 straightened out the contradiction in `HARNESS_RULES`, but still missed two holes that “cannot be read / cannot be looked up”: TASK.md's own
Chinese launch guidance (`kernel_agent.py:672-674`) never entered the conflict table, while acceptance ⑧ claims to check `render_contract`
but checks four English sentences that **would not appear in TASK.md in the first place** — that render surface necessarily passes empty. B4's “the dispatch stage sequences of the two phases
are consistent” also has no readable object: the sidecar stores only two reports, and a schema-4 report has no `dispatch_stages`. This edition
brings TASK.md's Chinese sentence into the render-time replacement and gives a Chinese assertion, and changes B4 to assert after capturing `PortfolioRunResult`
(v15 wrote it as “capture twice,” which is wrong: the confirmation phase is at most 3 retries. v16 changed it to “1 search + every confirmation”).

**v14's conclusion (kept)**: v13's table diagnosed correctly, but the prescription it gave contradicted itself — the first paragraph of `system_prompt_v2` is
the complete `HARNESS_RULES` (`prompts.py:157`). “Do not change the constant, only append ignore earlier afterwards” cannot make the old sentences
disappear from the final prompt, while acceptance ⑧ requires them not to appear. At the same time “do not change the constant” conflicts directly with “correct the zero-fill sentence globally” and “this plan will change
`HARNESS_RULES`.” v14 keeps only one plan: **the zero-fill sentence is constant body that may be changed** (unrelated to track),
**the four bundle conflicting sentences are deleted/replaced at render time by `delivery`**, and single's promise is narrowed to “byte-for-byte equal except for that one sentence.”

**v13's conclusion (kept)**: v12 changed the field names correctly, but it was still “writing the interface from memory”: `baselines.json` had an extra
`schema_id` that is not in the schema (the actual `validate` is a `SchemaFailure` directly), and the load function name does not exist. The zero-count positive case let through a `stride=0` that the runtime explicitly
refuses. And **`signature_stub()`, which really generates the “signature skeleton,” was still skipping workspace** (it enters both the system prompt and
TASK.md. Adding one example is useless). The three old sentences in the shared `HARNESS_RULES` (launch decides grid/threads, an optional dynamic
threadgroup, exactly one code block) conflict with the bundle semantics, but stay in effect because of “change only one sentence + append one paragraph.” This edition changes
the baseline document, the span rule, the signature skeleton, and the shared wording to a degree **a test can catch**.

**v12's conclusion (kept)**: v11 corrected the definition of B5-b, but several evidence objects it cited were “imagined”: the baseline was missing
the required `BASELINES` mapping (it would be refused at discovery), `report["dispatch"]` and `workspace_fills` are not in the report at all,
`base_runners` is only a local variable, and the timed self-check was written as if it could produce a confirmation value. The new Host Tiling span formula also
computed an empty write of `count=0` as a negative span, and let a negative start address through. Deeply nested JSON sealed only the envelope path. The problem statement said “a dynamic
threadgroup is not supported” on one side and told the agent to drive it with geometry on the other. This edition replaces all of these with **fields that really exist and a shared
check**, and corrects the two leftovers (`contract.known_good_sha256`, and which file `cmd_eval_v2` belongs to).

**v11's conclusion (kept)**: v10's skeleton is right, but almost every item of the B5-b section stood on the edge of a real interface — the oracle's input is
already fp32 on the real path (`round_to` widens it), so the writing “round only at the output” never took effect. The criterion used a relative error and could not catch
a pre-rounded scale (`1/2049 < 2**-11`). The baseline cannot get the workspace. `--quick` does not measure time at all. The load-bearing evidence either
induces a preferred algorithm or reads an object that is not written to disk. The dynamic-threadgroup “positive case” has no real memory. The problem statement also misstated the MSL ABI of workspace.
Plus the `retest_command` field name, `delivery` consistency, four classes of leaked exceptions, and the Host Tiling span,
this edition changes B5-b from “it reads as reasonable” to “it can be implemented by following it, and it can be falsified.”

**v10's conclusion (kept)**: the direction of v9's three items is right, but the landing left three holes of “copying it crashes / the definition is inconsistent / the summary runs ahead of the body”:
the reference example had no `import torch` (the module is executed bare). The example rounded scale to fp16 first, which is one extra rounding,
conflicts with `single_round_at_output`, and also forks from the reference kernel's fp32 table-read semantics. The retest command of `_failure_record` was written only into
the design paragraph of §2.1, and did not land in the change surface and acceptance of G15/B2 (while the previous round's summary claimed it had been landed). The three have been filled in.

**v9's conclusion (kept)**: after v8 there were still three problems **exposed only when written into a concrete contract**: B5-b put the constants into symbols, while the oracle's
`reference(inputs, attrs)` cannot see symbols (only attrs), and also cannot read workspace — so that problem **cannot have a
reference written at all**. Track command propagation covered only the problem-statement self-check command, and missed the
differential-recheck retest command generated by `_failure_record`. And one acceptance count was written wrong (three → four). All three have been corrected.

**v8's conclusion (kept)**: after v7 five **boundaries were not closed**: the allowlist missed the `taic/cli.py` that actually had to be changed. The problem statement did not give the geometry
closed-set contract (the file the agent is most likely to write wrong). Track still missed the v1 refusal, the injected-executor check, and the `eval-v2` entry. The
**over-limit** path before request construction was still an ordinary `EvaluationError`. The publication disk read's `raw.decode("utf-8")` was not in the narrow `try`. All five have been added to
the body and the acceptance, and none of them adds a task-level semantics.

**v7's conclusion (kept)**: after v6 there were still three details that “following the writing would fail to land” — one treated a non-recursive pack closure as recursive
(`selfcheck/` cannot enter the pack at all), one treated `BASE/STEP` as existing symbols (Host Tiling name evaluation would report undefined),
and one changed only `self.binding` and missed two consumers that read the local `binding` (the problem statement and the evaluator still fall back to `msl-single`).
All three have been changed to a writing that can be landed directly, and the corresponding assertions were added to the acceptance of B2/B3/B5-b.

**v6's conclusion (kept)**: v5 filled in the publication path, the trusted surface, and the preflight closed set, but it had five things that “writing them into the acceptance would crash on the spot or go out of bounds”:
a field that does not exist (the envelope's `track_version`), a missed `None` path operation (the log line of `@catalog`),
a judgment the evidence does not support (using `workspace_probe` to judge “did not read the table”), acceptance material whose shape contradicts itself (`known_good.metal`),
and resume compatibility of an old configuration. v6 corrects them item by item, and also clears places where the original text had already been changed but the summary still asserted the old conclusion.

1. **A field that does not exist cannot enter the acceptance**. The envelope transports only `track_id` (`envelope.py:101-109,265-271`).
   `CandidateArtifact` also has no `track_version`. v5 required decoding it and comparing it with `result["track"]`,
   which either cannot be implemented or secretly upgrades the format — and “do not change the envelope format” is the floor. So only `track_id` is looked at.
   The version and delivery are cross-checked by `result["track"]` × the registry.
2. **Widening the gate is only the first step**. `orchestrator.py:2368,2373` uses `self.from_run / self.best_name`
   for the log inside the gate. When `@catalog`, `from_run is None` — as soon as the gate is widened it is a `TypeError`, and the end-to-end acceptance crashes
   before the prior evaluation. So B4b requires introducing a unified prior-source display name/path first, and then changing the gate, the dup exemption, and the byte read.
3. **Load-bearing can be proved, but “did not read the table” cannot convict**. `workspace_probe` (`v2_runtime.py:945`) looks only at the final bytes.
   It cannot observe whether the device read them. The device recomputing the formula itself is also a completely legal algorithm. So only two pieces of evidence that can really prove load-bearing are kept:
   the specified positive case reads the table (the `host_runs` byte count/digest + the stage's `workspace` declaration), and “the same device + a broken host plan
   → correctness must be wrong.” A candidate that does not read the table can only be “not used as this item's load-bearing evidence.” It **cannot** become a task-level refusal semantics or
   a per-task gate — that would collide directly with the “candidate freedom” invariant.
4. **The shape of the acceptance material must be consistent with the preflight rule, and the identity must be bound to something that really exists**. `known_good.metal` is a pack file,
   pure MSL (`loader.py:55,64,418-432`), while a bundle that receives a non-envelope must refuse — putting the two together is a contradiction. So it continues
   as a pack file and is reused byte for byte when packing (the test compares `known_good_path.read_bytes()` with the decoded device entry
   bytes, so `contract.fingerprint_document()["known_good_sha256"]` is its identity). The host-side `tiling.json`/`execution_geometry.json` are test fixtures placed in
   `tests/support/`, bound by the sha256 recorded in B5-b's evidence JSON, and **do not enter** the task/deployment pack: `V2_STANDARD_FILES`
   and `STANDARD_TASK_FILES` are fixed top-level lists, and `task_pack_files()` is not recursive (`loader.py:48-56`, `pack.py:37-45,246-258`).
   Claiming “stuffing it into the problem directory makes it enter the pack” is wrong.
5. **An old directory must be able to resume**. `artifacts.py:386-392` explicitly lets schema<3 through, so “always take the value from `track.track_id`”
   would jam an old v2 directory. The rule is changed to: an old v2 run missing `track` is restored as `msl-single`, v1 remains `track=None`,
   and only a track that explicitly exists but is illegal / version-mismatched is `ResumeRefused`. And an acceptance “an old configuration resumes without regressing” is added.

The following six items were already corrected in v5 and are kept by this edition:

1. **The wiring must be changed on the runtime object**. resume `replace`s a local binding that is fed only to `load_snapshot`, which is ineffective:
   the `Orchestrator` that really runs is constructed again at `cli.py:539-550`, and `bind_task` once more at `orchestrator.py:640`.
   The only correct entry is to add `track_id` to `Orchestrator`, passed in separately by `cmd_run` and `prepare_resume`.
   The acceptance asserts the three objects `orch.binding`, the real evaluator's binding, and `SessionBrief.track_id`.
2. **The direction of G13 is written by the fact of `_KERNEL_DECL`**. The envelope's body is plaintext. `\bkernel\s+void\b` matches,
   so the real risk is “accept without decoding” (including a truncated/modified envelope). And `@catalog` is dead in three places: the gate, the dup exemption,
   and the external set. The acceptance has to run as far as “the prior evaluation actually completes and the seed is established.”
3. **The bridge's acceptance is consistent with the typed preflight**. A single file in a bundle session can still construct a legal request, so it is a rejected
   `EvaluationResult` → `ok=true`. Writing `invalid_request` would require another check before request construction. This phase chooses the former.
4. **The exception closed set is filled at the source**. `.decode("ascii")` at `envelope.py:180` and `int(...)` of `HostTilingPlan`
   are two real leaks. They are normalized to `EnvelopeError`/`TaskContractError` at the source. The call site recognizes only these two classes,
   and does not catch with one `except ValueError`.
5. **What the publication path lacks is not only the predicate**. The catalog stores only `source_sha256`. `_archive_if_confirmed` does not pass the manifest/track.
   Newline normalization of `read_text()` also makes the transport hash of an old CRLF file disagree. B4b brings the catalog and the caller in together.
   Every hash comes from `read_bytes()`. A CRLF regression and a negative case of cross-attaching single/bundle labels are added. `track_mismatch` is
   **appended** to the reason-code closed set. It does not change any old run.
6. **The trusted surface has to be stated in full**. Both `system_prompt_v2` and `_check_command` are model-visible but not in `_PROMPT_FUNCTIONS`.
   If they are not registered, changing these two functions alone later can bypass the fingerprint. B3 includes “register them on the trusted surface + re-sign the baseline digests under check.”

`workspace_bytes` asserts the ABI span (`4*N`) rather than “consistent with the geometry,” because the latter is wrong together when the geometry is written wrong,
and loses discriminative power.

---

## 7. Implementation record and deviations (edition 24)

The implementation order follows §5: B0 → B1 → B2 → B4b → B4 → B3 → B5 → B6. Below is where each phase landed, the acceptance command, and the deviations from the original plan
(**when there is a conflict, the code of that time wins**).

### 7.1 The code and tests of each phase

| Phase | Code | Tests |
|---|---|---|
| B0 | `track_adapter.py` (`sorted(key=path)`), `v2_runtime.py` (the shared helper `host_write_span()` + normalization of `int()`/`RecursionError` in `from_candidate`), `schema.py` (`RecursionError` → `SchemaError`), `envelope.py` (a non-ASCII manifest line → `EnvelopeError`), `evaluation.py` (`CandidateDeliveryError` + over-limit/surrogate classification), `launch.py` (an over-long decimal → `LaunchRejected`), `search_candidate.py` (`portfolio_for_submission` / `preflight_submission` / `PreflightOutcome` / `bundle_parent_entries`), `scripts/msl_bundle_pack.py`, `evaluate.py::rejected_report`, `v2_evaluation.py` (goes through preflight), `kernel_agent.py` (`SessionBrief.track_id` + the bundle submission reads bytes), `session_supervisor.py` (`delivery_rejected`), `orchestrator.py::_record_delivery_rejection`, `tcenv/cli.py` (`eval-v2 --track`, `read_bytes()`+narrow decode) | `test_search_v2_bundle_preflight.py` (32: nine delivery negative cases, the two items of §1.4, Host Tiling span positive and negative cases, four exception sources), `test_msl_bundle_pack.py` (11), `test_track_bundle_compose.py` (4), `test_search_v2_bundle_session.py` (8) |
| B1 | None (tests only) | `test_search_v2_bundle_reuse.py` (8: projected track, `HostTilingPlan`, lifecycle `("host_tiling","schedule")`, two `inside_timing` cases, geometry authority, three consistency negative cases) |
| B2 | `orchestrator.py` (the `track_id=` parameter, `_resolve_run_track`, `_track_document`, the local binding rebuild **before** `self.binding`, the injected-evaluator check, `_failure_record.retest_command`), `cli.py` (two `--track` parsers, `_requested_track`, `_recorded_track`, `cmd_run`/`prepare_resume` pass-through), `kernel_agent.py` (`_check_command --track`) | `test_search_v2_bundle_track.py` (21: the three-object assertion, start refusal, priority, the resume decision table, the two commands, G21 end-to-end positive and negative cases + disk + an empty source does not enter the cache) |
| B4b | `experiments/common.py` (`_track_binding`, `_manifest_sha256`, `_read_bytes`, `_winner_kernel_path`, the dual-identity binding of `_v2_conclusion_verdict`), `policy.py` (`track_mismatch`), `kernel_catalog.py` + `_archive_if_confirmed` (transport/manifest/track), `orchestrator.py` (`_prior_source_path/_prior_source_label/_read_prior_source`, the `_search` gate, the dup exemption, `read_bytes`) | `test_search_v2_bundle_publish.py` (19), `test_publication_reason_closed_set.py` (3) |
| B4 | `search_candidate.confirmation_input/confirm_candidate(track_id=)`, `_confirm_v2` passes the track, `V2LocalEvaluator.confirmation_expected` takes the same wrapper | CPU: `test_search_v2_bundle_reuse.py` and the publish cases. GPU: `test_search_v2_bundle_gpu.py::test_the_confirmation_freezes_the_bundle_subject_and_replays_the_same_dispatch` (1 search + ≤3 confirmations, asserting `dispatch`/`dispatch_stages` and `variant_id` per run) |
| B3 | `prompts.py` (the replacement sentences of `_rules_for(backend, delivery)`, the bundle paragraph of `system_prompt_v2`, the zero-fill sentence correction), `kernel_agent.py` (the bundle branch of `render_contract` + the Chinese zero-fill sentence), `task_binding.py::signature_stub` (a bundle keeps the workspace slot), `trust.py` (the dotted path + three new registrations), `docs/架构/backend-phase0-baseline.json` re-signed | `test_search_v2_bundle_prompt.py` (17: the two render surfaces, the signature skeleton, trusted-surface blob coverage, three `inspect.getsource` discriminative checks, the reverse case) |
| B5 | The new problem `tasks/affine_ramp/` (`opspec.json`/`reference.py`/`baselines.{json,py}`/`known_good.metal`) + `tests/support/msl_bundle_affine_ramp/` (the host fixture + `evidence.json`) | `test_affine_ramp_task.py` (15 CPU), `test_search_v2_bundle_gpu.py` (8 GPU, all green on this machine) |
| B6 | This note, `v2协议参考.md` (L.1 bundle delivery + `track_mismatch`), `搜索-v2接线.md` (§8 wiring), `数据层.md` (reason codes), `experience.md` (one `reported`) | `test_publication_reason_closed_set.py`, the full fast suite |

### 7.2 Measured acceptance

```
uv run pytest -q -p no:randomly tests/backends/metal/test_search_v2_bundle_preflight.py      # 32 passed
uv run pytest -q -p no:randomly tests/backends/metal/test_msl_bundle_pack.py                # 11 passed
uv run pytest -q -p no:randomly tests/backends/metal/test_track_bundle_compose.py           #  4 passed
uv run pytest -q -p no:randomly tests/backends/metal/test_search_v2_bundle_reuse.py         #  8 passed
uv run pytest -q -p no:randomly tests/backends/metal/test_search_v2_bundle_publish.py       # 19 passed
uv run pytest -q -p no:randomly tests/shared/test_search_v2_bundle_track.py                 # 21 passed
uv run pytest -q -p no:randomly tests/backends/metal/test_search_v2_bundle_session.py       #  8 passed
uv run pytest -q -p no:randomly tests/shared/test_search_v2_bundle_prompt.py                # 17 passed
uv run pytest -q -p no:randomly tests/shared/test_affine_ramp_task.py                       # 15 passed
uv run pytest -q -n 0 -m gpu tests/backends/metal/test_search_v2_bundle_gpu.py              #  8 passed
```

The three self-check segments of B5-b (real Metal):

```
uv run python scripts/msl_bundle_pack.py --src <work>/selfcheck-src --out <work>/selfcheck.envelope.metal
uv run python -m tcenv.cli eval-v2 affine_ramp <work>/selfcheck.envelope.metal --dtype fp16 --size small --quick --track msl-bundle
  -> STATUS ok / compiled, ABI ok, safe and correct（Host Tiling 真跑，workspace 回读）
uv run python -m tcenv.cli eval-v2 affine_ramp <work>/selfcheck.envelope.metal --dtype fp16 --size paper --timed --track msl-bundle --reps 5
  -> candidate 22.14 µs (cv 10.5%) / torch_mps 83.45 µs / 3.769x
     （tests/support/msl_bundle_affine_ramp/evidence.json 记着当时机器繁忙、cv 10.5%，只算 steady-state table-reuse 自测，不是发布数字；发布要第三段的真实搜索加确认）
```

**Segment 3 (the published speedup of a real search + confirmation) was not run**: that is a paid action and needs a separate permission. This problem's
`evidence.json` has `stage_3_search.status = "not_run"`. The corresponding entry in `experience.md` is `reported` rather than
`verified`, and it is not counted in the 13 verified items.

### 7.3 Deviations from the original plan (the code wins)

1. **The bundle parent-pack document of §2.2 does not need a `fallback` key**. The plan wrote “generated by the harness: a single variant, an always-true guard,
   `fallback=None`,” but `fallback` of `candidate-portfolio.v1.json` is an object type (it does not accept `null`) and is not required,
   so the implementation **omits that key** (consistent with the single branch). The semantics are still “there is no fallback.”
2. **The dotted path of `_symbol_bytes` landed as `_resolve_symbol`** (a new helper), not inlined in the original function. The semantics agree with the plan:
   hash only the method source of `TaskBinding.signature_stub`. A failed label parse raises `ValueError`.
3. **The §2.6 decision table adds one implementation detail**: an envelope shape that **cannot be unpacked** (non-UTF-8, a non-ASCII manifest line, an unknown role)
   returns `sha_mismatch` inside `_track_binding`, not `track_mismatch`. The reason is the explicit
   “all three return `(unconfirmed, sha_mismatch)`” in the plan's B4b acceptance, consistent with §2.6 “the disk-read exception closed set → `sha_mismatch`.” `track_mismatch`
   is used only for a row that **can be unpacked but whose identity/shape does not match**.
4. **Over-limit and surrogate classification of `EvaluationRequest`**: `CandidateDeliveryError` inherits `EvaluationError`,
   so the behavior of existing callers of `except EvaluationError` is unchanged. The new narrow catch is only at the three consumption points.
5. **`tcenv/evaluate.py`, `tcenv/evaluation.py`, `tcenv/track/envelope.py`, and `tcenv/schema.py` are all in
   the deployment code closure** (`task_pack_closure(code_import_closure)`). Changing them changes **every** task's
   `deployment_pack_digest`. This was checked before implementation: the `portfolio_freeze_digest` (`a9ce4c31…`) recorded in the then `tests/support/golden/shared/shape-portfolio-阶段验收/P2/evidence/` (now removed from the working tree; the restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`) could no longer be reproduced on the HEAD of that time (what was computed then was `20a89efd…`).
   Restoring all the changes to these files still could not reproduce it. That batch of `test_shape_portfolio_manifest.py` /
   `test_shape_portfolio_resume.py` failures existed before this change. They are not a regression introduced by this plan.
   The later P2-F re-recorded them in a new epoch. The `portfolio_freeze_digest` of the re-recorded P2 `golden.json` (removed from the working tree with the package; the restore command is the same) is `64afe993…`. This note does not change already closed evidence. P3-C's final acceptance was completed afterwards
   (the restore command is in `tests/support/golden/shared/retired.json`).
6. **`track_id` of `Orchestrator(_session_brief)` is assigned in the `SessionBrief(...)` constructor** (the plan wrote “B2 fills the value”).
   The field default is `"msl-single"`, so an old call site (a test that constructs the brief directly) does not need to change.
7. **B5-a's multi-stage positive case needs only one of the two device entries to carry a `taic-launch` block**: `unique_launch_block` checks uniqueness after the
   sources are merged, so two sources each carrying a block are refused by preflight (this is exactly the negative case of §1.4).
8. **`search.geometry_mode` of §2.0 was not implemented.** When msl-single lacks `/* taic-launch */`,
   `tcenv/backends/metal/track_adapter.py` refuses it. The harness does not derive grid or threads. A bundle's dispatch
   comes from `host/execution_geometry.json`.
9. **§2.1 wrote `track_id` as only `msl-single` / `msl-bundle`.** The current `backends/metal/tracks.json` also has `tilelang-pipeline`, whose delivery is `dsl_source_pipeline`. The priority of a new run is still the CLI `--track`, then `[search].track` of `taic.toml`, then `msl-single`. The choices of `--track` come from `load_track_registry().available()`.
10. **A versioned Track delivery added an optional line to the envelope**: `encode_envelope`/`decode_envelope` support the optional `taic-track-version` (`tcenv/track/envelope.py:130-133,204-232`). When a version is present, the manifest must contain both `track_id` and `track_version`. An envelope without this line behaves as before. The v23 original text “the envelope has no `track_version`, and the format is not upgraded” holds only for an old envelope that does not carry a version line. Those places in §6 and §1.2 are kept as the original. §2.6, B4b, and the envelope format block at the front have been updated to the behavior above.





