[English](v2-remote-staging-success-2026-11-23.en.md) | [简体中文](v2-remote-staging-success-2026-11-23.md)

# v2 remote staging: Submit→fresh result→replay→cancel→cleanup has run through

This document records the real VM→Mac staging result of the final code. The previous [block record](real-ssh-remote-staging-2026-11-23.md) is kept as history and is not rewritten. **This run used live OpSpec v2 and did not use a specimen; model cost was $0, and there was no search or paid call.**

## What was fixed

1. **task-pack provider**
   - The non-specimen production path now uses `load_task_contract(...).fingerprint()`;
   - At the time, specimen was still left to v1 mechanism tests, and live v2 was no longer sent into `tasks.get_task`. From 2026-11-24 the v1 maintenance surface, specimen hooks, and `tasks.get_task` have been deleted; current task loading goes only through the v2 task contract.
2. **worker evaluation**
   - `ProductionBackend` uses the existing `V2LocalEvaluator` on the non-specimen path;
   - `worker.main()` was corrected to pass a `ProductionBackend()` instance, removing the entry `AttributeError` on `function.evaluate`;
   - Only `cache_policy=disabled` is accepted now. reuse/refresh are an explicit typed rejection and do not silently apply v1 cache semantics.
3. **macOS worker creation**
   - The remote JobEngine now uses a real `posix_spawn`, avoiding fork-exec poll-state inheritance after gRPC initialization;
   - After dup2, every other valid parent FD is closed, including gRPC poll pipes; `/dev/fd` is enumerated and each entry is `fstat`'d, filtering directory-stream FDs that are already invalid;
   - When a pipe source FD equals the target, skip `DUP2(fd,fd)` and explicitly set inheritable;
   - Keep every target standard FD, covering the collisions where the parent stdin/stdout/stderr are closed separately;
   - The new session, process-group kill, and wait/poll/reap remain; if FDs cannot be enumerated, do not fall back to fork.
4. **service lifecycle**
   - The previous commit already fixed `wait_for_termination(0)` causing the process to exit by itself about one second after start.

An independent reviewer marked the final standard-FD fix `done=true` and accepted the commit.

## Final real staging identity

- client: Ubuntu 22.04.3 / aarch64 VM, calling the Mac over a real SSH network and mTLS;
- task: live `relu/fp16/small`, `msl-single`, protocol 3;
- site/device: `v2-staging-m4` / `apple-m4-max`; worker_build=`v2-posix-spawn-staging`;
- task-pack digest `c224bd8dfacb01d737b4b5df46930a035df8a4bfe16d5aba4228ee3de08ed588`;
- task fingerprint `dbda7ad2481958269f0fa4defa469131fb2877e2638c0d4d29b25767ea843e61`;
- candidate SHA-256 `155602d00a64140c46f675d837d594acd1a4e7666c867a5b21da63188f0ebed3`;
- evaluator epoch `5be56f9e6b1ddf9347e953a134b33f4845c12642f763f84d066f189fcbeac98c`;
- `cache_policy=disabled`, `legacy_specimen=false`, `measurement_kind=measured`, `publication_allowed=false`.

## Submit and fresh result

The final request `v2-relu-quick-3` returned:

- `status=ok`, `correctness.ok=true`;
- attempt `attempt-4-3665611365b146c8`;
- receipt `9f5f9fe8be95237d54d0a78250d81dd4d2624249a141efbcd2950a1704b94141`;
- lease fence 4; signature key `v2-staging-m4/key-1`.

(Term: a lease fence is the lease sequence number incremented each time an attempt is dispatched; the receipt must match it to the attempt. A result from an old attempt cannot be treated as this attempt's result.)

This is an actual Mac Metal evaluation result, not a fake backend or capabilities-only evidence.

## Replay

`formal` was executed once more on the same request:

- attempt, receipt, lease fence, and evaluator epoch are all identical to the fresh result;
- no new attempt was created, and a fresh remeasurement was not disguised.

## Cancel

A second request, `v2-relu-cancel-2`:

- Submit returned `queued`; at the Cancel response it was `running`;
- the final durable snapshot is `cancelled`, `cancel_requested=true`;
- attempt `attempt-5-5021fba777ef4266`.

## Cleanup and regression

- After SIGTERM the service stopped, the port was no longer listening, and no worker was left behind;
- the VM client directory was deleted; this run's CA/client key/HMAC/grant and dedicated state were deleted;
- the final related CPU regression was **165 passed**; of those, the spawn focus was **6 passed**, covering gRPC FD identity, stdin/stdout/stderr closed, and process-group reaping;
- `git diff --check` passed.

## Scope and unfinished boundary

- This acceptance covers only **live v2 `msl-single` + `cache_policy=disabled` + process-worker development staging**.
- The result is not extrapolated to bundle, Host Program, TileLang, reuse/refresh cache, container isolation, or a finished production deployment.
- There is no NPU or second real-device evidence, and no speedup publication; `publication_allowed=false`.
