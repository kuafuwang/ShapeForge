[English](bundle-scratch-worker-geometry.en.md) | [简体中文](bundle-scratch-worker-geometry.md)

# Worker geometry identity for bundle + Host Program + scratch

P2-R fixes one thing: when `msl-bundle` carries a Host Program and the geometry has non-empty scratch, the `ResolvedGeometry` rebuilt by the worker must match the document frozen by the control machine. It does not do Plan 3, does not move SEQ `handoff_states` into scratch, and does not change the OpSpec workspace protocol.

`publication_allowed=false`. NPU remains simulation-only. The prompt surface and trust were not changed.

> **Historical snapshot:** P2-R was the phase that fixed worker geometry reconstruction for bundle + Host Program + non-empty scratch; P2-Q was the preceding scratch/SEQ acceptance phase. The 79 files, digests, test counts, and old-verifier behavior in this page apply only to that time. Old evidence was not rewritten. The current task-pack closure is **78 files**; see [live_anchors.json](../../tests/support/live_anchors.json) for the current digest and prompt identity.

## Where the identity broke

| Term | One-sentence meaning |
| --- | --- |
| `ResolvedGeometry` | The actual launch geometry evaluated for this instance, including resolved scratch element and byte counts |
| `CandidateLifecycle` | The Host/Device work, resources, and initialization responsibilities owned by this candidate during real execution |
| `scratch` | Candidate-geometry intermediate storage, not an OpSpec workspace and not a reference input |
| `document()` | The canonical structured document used for identity comparison. Different fields mean different execution identities |
| Epoch | One acceptance generation with its own identity and evidence boundary. A new fix enters a new generation instead of rewriting an old package |

```mermaid
flowchart LR
  candidate["Candidate ExecutionGeometry<br/>may declare scratch"] --> resolve["The control machine evaluates this instance<br/>ResolvedGeometry + lifecycle"]
  resolve --> frozen["Freeze the document<br/>preserve scratch.numel / nbytes"]
  frozen --> rebuild["The worker rebuilds from that document<br/>restoring scratch field by field"]
  rebuild --> compare{"Does the rebuilt document match<br/>the evaluated geometry?"}
  compare -->|"No"| reject["TaskContractError<br/>different resolved geometry; do not execute"]
  compare -->|"Yes"| next["The identity gate passes<br/>continue with other correctness and safety checks"]
```

P2-R fixed `rebuild` omitting `scratch`. It did not remove the `compare` guard.

## Root cause

The control machine registers `CandidateLifecycle` from the evaluated geometry. `ResolvedGeometry.document()` writes the `scratch` key only when scratch is non-empty, and each stage does the same. After the worker receives this frozen document, `tcenv/v2_worker.py::_lifecycle_from_document` used to rebuild `ResolvedGeometry` and `ResolvedStage` without reading that key.

`tcenv/taskcontract/runner.py` then compares the two documents:

```text
lifecycle.geometry.document() != chosen.geometry.document()
```

Inequality raises `TaskContractError: the lifecycle was registered for a different resolved geometry`. The comparison itself is correct. Both of P2-Q's two-block `uninitialized_poison` ping-pong and the `device_zero` single block passed the lifecycle preflight, then failed here. An empty-scratch KDA bundle and `msl-single` conv2d scratch do not take this Host-Program rebuild path, so they could already run.

The pre-fix rebuild remains in `tests/support/bundle_scratch_identity.py::lifecycle_from_document_before_p2r`. Recomputed with the current P2-Q ping-pong candidate: the frozen document has `scratch`, the old rebuild does not, and the two `document()` values are unequal. The current rebuild is equal.

## Change

Production code has only two sites.

`tcenv/v2_worker.py` adds three reader functions. A missing value, `null`, and an empty list are all treated as empty, and the rebuilt `document()` does not write the `scratch` key. A non-empty list is restored with `ScratchUse.from_document` and `ResolvedScratch.from_document`. The identity-comparison line was not removed. The checks for guard, coverage, and `host_written` were not relaxed.

`ResolvedScratch.from_document` in `tcenv/scratch/spec.py` requires exactly six fields, and it stores `numel` and `nbytes` from the frozen document. It does not recompute them from the size term. Recomputation would let a modified frozen document quietly become consistent at comparison time. A document whose `nbytes` was increased therefore still does not equal the evaluated geometry on the other side.

Old objects that have no scratch field continue through `getattr(..., "scratch", ())`. The default of `ResolvedGeometry.scratch` is still an empty tuple.

## Closure

The task pack at the time of P2-R was the import closure of `tcenv.taskcontract` and `tcenv.opspec`, 79 files. `tcenv/v2_worker.py` is the worker entry and is not among those 79 files. `tcenv/scratch/spec.py` is inside. After `from_document` was added, the file set is unchanged. The digest changed from

`5512395852ea7608a6075e2b6b45dca9bd85f112210af336cf6f8f77f5fd811f`

to

`b5b74185710e5c64cf55ed20cc472f3258e0fe2b1c631bb7f850eeb8dcbb069e`.

Relative to HEAD, the only bytes that changed inside the closure are `tcenv/scratch/spec.py`. `tcenv/v2_worker.py` also changed, but it is not among those 79 files.

The P2-I manifest records the `tcenv/v2_worker.py` of that time as `39ce59320d35066489d88db4eac213c65764e6c57f8932b16fbd6e84a01c370c`. P2-G and P2-H use the same digest. That manifest was not rewritten. The file at the time of P2-R was `a083a36272e31bb9f9edaa60f5df9a57a927facf150582e7b51f087ac65cbe33`. The bytes on disk are no longer that digest, so rerunning the P2-I verifier on this tree still stops on this one file. The P2-J through P2-Q manifests do not contain this file, and the remaining entries still match byte for byte. Tests in P2-N/O/P/Q that pin the old closure digest `55123958…` also fail. This is the same kind of epoch boundary as rerunning P2-H after P2-I: the old manifest keeps the original bytes, and the new fix is not written back into it.

The P2-Q GPU node `test_a_two_buffer_pingpong_satisfies_the_scratch_lifecycle` then accepted two outcomes: the whole run `ok`, or an identity-check failure. After the fix, that device-pointer candidate no longer hits the identity check. It reflects as `readwrite`, and the status is `abi_error`. That node was not changed, so a rerun fails. The archived `seq-handoff-scratch-attempt.json` is still the crash record from that time.

## Empty and non-empty

| Geometry | Worker document |
| --- | --- |
| A historical resolution with no `scratch` key, an empty KDA bundle | Equal to the frozen document; the key is still absent |
| P2-Q two-block poison ping-pong, `device_zero`, `host_written` | Equal to both the evaluated geometry and the whole lifecycle document |
| The same candidate bytes, with only the already-evaluated geometry replaced by non-empty scratch | execution, lifecycle, artifact, native, and `TaskEvaluationResult.identity` all change |

`TaskEvaluationResult.identity` is `fingerprint(document())`. The comparison uses the same bytes of the empty-scratch candidate: the scratch side only injects the already-evaluated ping-pong geometry, then both sides go through `evaluate_task`. `candidate_sha256` is the same. `task_pack_digest` is also the same, both `94f63e548ec4066f762238bf705eb09f1e59c96a28847c84d3ef1b1bee4a21aa`. The top-level fields that change are `geometry_identity`, `bundle_digest`, `artifact_set_digest`, `native_digest`, and `report`.

The report shell is `rejected` on both sides. This CPU report binds the already-attached build into the identity. It does not represent correctness or timing on the device. The leaves that differ in the report are the sha256 and length of the frozen geometry product `execution_geometry.json` (4707 bytes to 5647 bytes), and the artifact, provenance, and native descriptor recomputed from it. `empty_evaluation` is `2f7ead7bf7942ebd4dc699e77e212b918b55ed8518cb023bd50f5aa256a039ff`, `scratch_evaluation` is `c9350833fae927586b2f665cc9cd630b212c82ec1763d1d94fc99ca1be1275e7`, and `evaluation_changed=true`. The leaf-by-leaf difference is in `tests/support/golden/shared/acceptance-epochs/fixtures/p2r/evidence/identity-delta.json`.

Relative to the previous epoch, the code-closure digest changed from `55123958…` to `b5b74185…` because `tcenv/scratch/spec.py` inside the closure changed. That is not the difference between these two evaluations.

If the first use of a single-block `uninitialized_poison` is `read_write` or `read`, it is still a `GeometryError`. The text still requires the first use to be write-only.

## Real Metal

`tests/backends/metal/test_bundle_scratch_geometry_gpu.py` has 5 gpu-marked nodes. The first two are not evaluated on the device: row width only computes `scratch_texture_layout`, and the single-block `read_write` only goes through `preflight_submission`. The last three call `evaluate_candidate`.

The executable candidate is in `tests/backends/metal/bundle_scratch_seq.py`. It does not change `tasks/kda`, and it does not change the KDA fixture in the repository. Each of the two scratch blocks is `H*D*D` fp32 values, `uninitialized_poison`. Stage 0 writes `state_a` with `texture2d<float, access::write>`, stage 1 reads `state_a` and writes `state_b`, and stage 2 reads `state_b` and writes `final_state`. The Host Program of `kda small` publishes 3 pieces, so both poison buffers are written in full by their own producer. The texture row width is 4: the registered single, small, tail (128 elements), and paper (32768 elements) all come out as 4 under `scratch_texture_layout`. Linear index `i` corresponds to `uint2(i % 4, i / 4)`.

The launch block declares only `work_items` and `item_counts`. `handoff_states` remains an OpSpec workspace. This candidate does not bind it.

`kda small`, `mode=quick`, reps 1:

| Candidate | Result |
| --- | --- |
| Texture ping-pong | `ok`. `normal` / `wide_range` / `outlier` all pass. `safety.ok`, with no guard, read-only, or coverage violation. Dispatch is `kda_piece0/1/2`. HostRun `host_status` is 0 |
| The same texture kernel, Host Program `return 1` | `incorrect`. The text contains `host program failed` and `host_tiling returned 1`. It is not the identity check |
| P2-Q device-pointer ping-pong | `abi_error`. `state_a` is declared write and reflects `readwrite`. It is not `different resolved geometry` |
| Single-block `read_write` poison | Preflight `geometry` rejects it, `first used as read_write`, and requires write-only |

## Acceptance

The acceptance directory has left the working tree. The restore command is in `tests/support/golden/shared/retired.json`. Copies of the identity delta and the task-pack closure are in `tests/support/golden/shared/acceptance-epochs/fixtures/p2r`.

11 CPU nodes, 2 backend/geometry nodes, 3 real Metal evaluation nodes. Parent HEAD `a9c1dccce636107c2852995578b05611bf19865b`.

## Not done yet

This texture candidate only proves that a legal scratch bundle can run to completion. It is not a new SEQ implementation, and it has no speed number. The P2-Q conclusion is unchanged: `handoff_states` stays in the workspace. A device pointer still cannot be the first producer of poison. Tests in P2-I through P2-Q that pin the old closure digest fail on this tree. They cannot be cleared by editing those files or by relaxing assertions.
