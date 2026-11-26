[English](v1-retirement-2026-11-23.en.md) | [简体中文](v1-retirement-2026-11-23.md)

# Formal v1 retirement: the v1-track batch

On 2026-11-23 the user explicitly required a formal retirement of v1. This batch handles only the **v1-track archive code package and its direct test entries**, which can be closed on their own. Later specimen migration is not presented as already complete.

## Restore point

- last commit: `bfd58fe716c90c533d948aee1fad68dbf9557263`
- `tests/support/golden/shared/v1-track` tree: `c1a1a61fdcb714ae3508a4769e3d933706b28846`
- 300 Git-tracked files, 3,021,474 bytes (extra pycache in the working tree is not counted)
- Restore command:

  ```bash
  git checkout bfd58fe716c90c533d948aee1fad68dbf9557263 -- tests/support/golden/shared/v1-track
  ```

The pure-v1 `tests/shared/test_track_binding.py` was removed in the same batch. Its historical blob is `eb033f32db92313e6d24f75ac4d42f2431db4549`. Restore command:

```bash
git checkout bfd58fe716c90c533d948aee1fad68dbf9557263 -- tests/shared/test_track_binding.py
```

`retired.json` gained no new row: that file's governance contract accepts only acceptance-package roots. `v1-track` is archived code, not an inventoried acceptance package root, and a single test file is not a tree. This document is the compliant code-retirement record. No inventory row is forged.

## Changes to live entries

- The pure-v1 `test_track_binding.py` was deleted;
- `test_opspec_v2.py`, `test_opspec_varlen.py`, and `test_task_contract_v2.py` dropped cases that targeted only that archive. The rest of the v2 tests remain;
- Inventory/structure no longer keeps a special compatibility branch for `v1-track`;
- No live test or production code opens `tests/support/golden/shared/v1-track` by path.

Verification for this batch: **146 passed**, covering the three v2 test files above, structure, and the full acceptance governance. `git diff --check` passed.

## Removal of the production remote fallback

A later batch deleted the specimen/v1 branches in `tcenv/remote/task_pack.py` and `tcenv/remote/production.py`, and removed the specimen assembly hook in `grpc_service`. Production remote no longer allows an environment-variable fallback to v1. The worker follows only live v2. Cache remains limited to `disabled`. The old v1 cache-mapping tests were deleted with the retirement. Related remote verification is **106 passed**.

## Removal of the v1 worker pipeline and the remaining production fallback

A later batch deleted the v1 worker pipeline in `tests/backends/metal/test_tcenv.py` and the Triton dry-run in `tests/shared/test_triton_specs.py`, and removed the environment-variable specimen branches in `taic/task_binding.py`, `tcenv/worker.py`, `tcenv/xcworker.py`, and `tcenv/triton_runner.py`. Production no longer provides an implicit fallback. After that batch, `tasks.get_task` still rejected every live v1 task. After the remaining v1 maintenance surface was deleted on 2026-11-24, that entry no longer exists.

Shared orchestration tests inject `v1_task_loader` explicitly in `tests/conftest.py`. They enter the old branch only when that task has a specimen, and they do not depend on an environment variable. The track-explore fixture was synced to the current publication contract for candidate/baseline `median_us` and `median_s`. The full set is **45 passed**. The SSE serial recheck passed. The missing staged TileLang frontend for MT1b is classified separately as an environment issue, and is not folded into the v1 retirement.

## Deletion of module-level entries

`tcenv/triton_runner.py` and `tcenv/backends/metal/triton_baseline.py` have been deleted. The Triton CLI and the backend's optional comparison entry were removed with them. The outer `tcenv.evaluate.evaluate()` and the old `tcenv.worker.main()` now refuse explicitly with `UnsupportedContractCapability`. The v1 xctrace main path also refuses. Only `_main_v2` continues to serve. `evaluate_in_process()` and the v2 bounded worker remain. Shared report types and v2 evaluation must not be deleted by mistake.

Related backend/registry/profile/backend-neutral rechecks are **52 passed**. Dedicated Triton runner/baseline tests, old xctrace tests, and cases that call the outer evaluate directly were deleted with the retirement. v2 split tests continue to run.

## v2 fixture migration of shared-mechanism tests

`tests/support/v2_specimen.py` assembles only the production `TaskContract` / `TaskBinding`. It does not rebuild a v1 `Task`, archived geometry, or a historical digest. The structural build fixture uses the current runner's `contract.spec.digest + contract.fingerprint()` identity mapping. `tests/support/orchestrator.py::make_orch` has moved to a real v2 binding and `V2LocalEvaluator`. `make_legacy_orch` is used only for old per-batch confirmation and old remote-adapter tests that have no equivalent v2 path today.

`taic.cli.prepare_resume` gained an optional full-executor injection. Production default behavior is unchanged. Current v2 resume tests no longer treat `evaluate_fn` as a v2 evaluator. `from_run` tests use a complete v2 candidate and the candidate's own launch, and they still run a real preflight. Script confirmation is an explicit CPU stand-in, not fresh Metal evidence.

The final `test_orchestrator.py + test_resume.py` is **136 passed**. The current/explicit legacy runtime and the R4 group are **34 passed**. Search switches are **8 passed**. The run-config, seed, and v2 orchestrator migration is also fixed in commit `50e4227`.

## Current fixture-migration progress and blockers

Later commits `50e4227`, `c7e0c25`, `01d012b`, `c6bd3d5`, `4668cea`, `a8908f8`, `0e87dd9`, `a432bc9`, `82e378f`, and `01028dd` migrated run-config/seed, script orchestration and resume, schema-4, fake-NPU/job worker, batch/committee/target, report readers, SessionBrief, differential recheck, the experiment suite, and the current fingerprint projection. Files that import `v1_tasks`/`v1_specimen` directly dropped from 60 to 42. The rest are mostly explicit legacy, migration oracles, or hardware-prompt-specific tests.

The full subject fixture `v2_subject_confirmation` has candidate-bound reports, a fresh seed, expected values, identity, and a digest. It passes `verify_subject_document` and the on-disk publication predicate. The lightweight structural projection of the fake transport does not claim deployment identity. Optional evaluation identity stays `null`. Tests that need deployment/geometry use the full candidate/preflight fixture.

Two boundaries that cannot be solved by filtering or renaming:

1. The change to `test_ieee.py` was reverted. `affine_ramp`/`kda` declare no IEEE case, varlen has no `small` tier, and `sigmoid_shift` declares IEEE but v2 default sampling does not inject special values. Changing `tasks/` or global sampling would move task and input identity, and needs a separate authorization and evidence. Filtering those tasks out and then claiming full-task IEEE coverage is not allowed.
2. `test_hw_feedback.py` and part of `test_hw_features.py` still depend on the v1 prompt and LoweringProfile constant headers. OpSpec constants on a v2 evaluation task are not that prompt/contract text and cannot be substituted mechanically. Those tests remain explicit legacy until a v2-specific hardware-analysis implementation is written.

Old per-batch confirmation, the old remote evaluator adapter, the pre-R2 digest, and the frozen migration oracle stay isolated in `make_legacy_orch` or a dedicated legacy fixture. They do not count as current v2 coverage. The global specimen hooks in `tests/conftest.py` can be deleted only after every remaining consumer has migrated or been explicitly retired.

## Final retirement boundary (2026-11-24)

Commit `c5d25a6` deleted the global specimen hooks, the `v1_loader`/`v1_only`/production specimen branches, and the execution suites for old per-batch confirmation, the old remote adapter, and v1 validation. Current binding, orchestrator, resume, catalog, local provenance, and launch deadline all follow v2 only. `v1_specimen.py` and the old backend-neutral driver have been deleted.

`v1_tasks.py` retains only frozen task-name constants, because the closed Qingwei simulation package still imports them as report labels. It has no `v1_task()`, no task assembler, and no production call. Historical candidate and contract text is carried by the read-only `v1_archive.py`, which can no longer construct a v1 `Task`. `hw_golden.py` is also now a read-only interface to historical documents, and no longer regenerates a v1 prompt.

The 79-file closure moved from `9cac7a93…` to `ac2d4894…`. The prompt is unchanged. The epoch is `20261124-retire-v1-specimen-hooks.json` (term: the epoch here is one anchor-change record under `tests/support/golden/shared/acceptance-epochs/`, registering the before and after values of the closure/prompt digest and the expected drift. The "epoch" in the data-layer document is `protocol_epoch`. They are different things). The final number for the full safe suite is the last report of this round. The MT1b/hmz environment boundary must be listed separately and must not be mixed into the v1 regression.

The final full safe suite is **5735 passed, 17 skipped, 7 failed**. Failure classification: MT1b is missing the staged TileLang frontend; two P2 trust digests are existing historical-anchor drift; `status_is_clean` is the worktree-head registration limit of the current anchor-only commit; observe SSE, NPU cleanup, and the real scorecard all passed in single-process rechecks and are concurrency/corpus-window issues, not regressions from this batch. Those failures were not deleted or turned into skips, and they were not presented as all green.

## Qingwei simulation protocol v2 migration (2026-11-24)

The user then explicitly authorized a complete deletion of the live v1 task-name labels and a migration of the Qingwei simulation protocol. The old `docs/架构/清微NPU数据模拟` package was not rewritten in place: six files, 35,707 bytes, retired to Git history at commit `c6df47a4e98dca836ed4d8182f23d6051e648bc9`, tree `626858d30e15df426513ef1cb5283dbfd0d5ccac`. The restore command is in `retired.json`.

The replacement package is `docs/架构/清微NPU数据模拟-v2`. The data task is still the real v2 `sigmoid/fp16/small/seed 7`. The independent protocol fixture is now v2 `sem_attention_odd_scale/fp16/small`. The fake worker uses the current v2 report projection. The report schema is `local.qingmicro-npu-data-simulation.2`. Request, candidate, bundle, and receipt identity were regenerated. The single-byte tamper negative case is kept. The new manifest is introduced once by the `20261124-retire-qingmicro-v1-simulation` epoch. Introducing it again on the same path is rejected.

`tests/support/v1_tasks.py` has been deleted. The `V1_TASK` / `V1_KERNEL` aliases in current Python sources have also been cleaned up. `test_live_python_has_no_v1_task_labels` prevents them from being reintroduced. Historical fixtures and retired packages can still show the old wording in Git history, but they are not current executable inputs. The six RPCs, field numbers, HMAC, BlobChannel, and the remote EvalReport schema were not changed. Every result remains `simulated=true` and `publication_allowed=false`. NPU-P0 remains blocked.

Verification: the new package's full verifier passed, and field-by-field replay matches. Related focused regression is 288 passed. Governance/docs/collection recheck after the fix is 54 passed. The final full safe suite is **5739 passed, 17 skipped, 6 failed**. Three failures are the existing MT1b staged frontend and two historical trust anchors. The other three scorecard/SSE/omission concurrency-window items all passed in serial rechecks. No GPU, paid model, or real NPU was run. Those classified failures were not presented as all green.

## Deleting the remaining v1 maintenance surface (2026-11-24)

The user was further explicit: deleting v1 is to reduce compatibility maintenance, not to keep an archive layer that exists only to be read. That batch uses the full commit `bdaed153a147ceab0851f76a02dc02d7be7d3851` as the restore point. It deletes the empty v1 registry, `tasks/semantic.py`, `LegacyStandardTask`, the old local evaluator/CLI/worker branches, the A5/B1–B4 migration oracles, `v1_archive`/`v2_mapping`/`frozen_tasks`, the old prompt goldens, and experiment drivers that served only the old execution path. Matching tests/fixtures can be restored from the same commit. They are not inventoried acceptance package roots, so they are not written into `retired.json`, which accepts only package roots.

Current v2 `_evaluate_in_process` must receive the `task_obj` and `execution` the caller has already resolved. It does not reassemble the task inside the worker. `tasks/` now contains only each task's own v2 document/reference. Current v2 projection types such as `tcenv/task.py` remain. Observe's read-only parsing of historical runs/reports remains. The current six RPCs and schema versions are not deleted. `tcenv show` and the current suite entry moved to v2. The old eval/naive/baseline CLI and old experiment entries replaced by the new mechanism are gone.

The production code closure dropped from 79 to **78** files. The digest moved `ac2d4894…` → `fb794829f4543c147d0a130b1b159f4ad51b062f8c695fc8bbf03736e9802c43`. What left is `tcenv/selfcheck.py`, which the old execution path had brought in. The prompt SHA-1 is unchanged. The new epoch is `20261124-remove-v1-task-system.json`. Registered reports in the Qingwei v2 package keep their original bytes. A full replay of the current code is stored separately as `docs/可信harness/qingmicro-v2-replay-20261124-remove-v1.json` and is verified field by field by `tests/shared/test_qingmicro_v2_replay.py`. Old reports are not rewritten to absorb a deployment-digest change. The current focused parallel regression is **473 passed, 4 skipped**. The final full safe suite is **5253 passed, 13 skipped, 5 failed**: two failures are existing historical trust anchors; the observe SSE, endpoint, and remote-queue concurrency-timing items all passed in serial rechecks. No old function reference, closure anchor, or doctor error remains. No GPU, paid model, or real NPU was run, and these five classified failures are not presented as all green.

## Real Metal verification (2026-11-25)

The user then authorized a GPU run. Under MetalToolchain 27A266a the final full GPU suite is **207 passed, 1 skipped, 2 failed**. Builder, frozen track, scratch, TileLang, varlen, and the current fresh identity were all rechecked. The per-launch median speedup of 0.9935 did not reach >1.0 / an extra 3%. Shape-portfolio is `timing_uncertain`. The two performance/timing gates remain failed. They were not loosened, and they were not rerun repeatedly in search of green. The current fresh subject is saved as three `docs/可信harness/*-20261124-remove-v1.json` files. The old archive is not rewritten. See the [GPU verification record](gpu-validation-v1-cleanup-2026-11-25.md).
