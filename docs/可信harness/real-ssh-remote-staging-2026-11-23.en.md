[English](real-ssh-remote-staging-2026-11-23.en.md) | [简体中文](real-ssh-remote-staging-2026-11-23.md)

# Real SSH and remote Metal staging: what passed and what blocked

This pass checked the real remote execution layer after the user authorized it. Model cost was $0. There was no search and no paid call. **The real SSH workspace and remote mTLS capabilities succeeded. The remote Metal quick evaluation did not.** Docker/fake backends, simulated NPU, and a capabilities handshake are not written up as device-correctness evidence.

## 1. Real SSH workspace: passed

The target was an Ubuntu 22.04.3 LTS / aarch64 VM in local VMware, reached by a real SSH connection as `kuafu@172.16.145.130`. `eval@` still only gets `publickey denied` and was not used.

A real `SshWorkspaceTransport` was executed:

- `TASK.md` and `kernel.metal` were staged. The manifest digest is `de30548187fa2e98cac0c8b90df8292edc4565ffc9868a3a02f6716ff615773c`.
- The receipt id is `2e76813b9d5d6261243cdb78f5e5554ebb44c41d27a595a97d03036f0f5873ec`. After the read, every field matched.
- Both files were collected at their original bytes. A missing file was not fabricated.
- After an agent-style replacement of `kernel.metal` with a symlink pointing at `/etc/passwd`, `collect` refused with a typed `WorkspaceError(kind=path)` and did not return bytes from outside the workspace.
- Only this session directory was deleted. After cleanup the workdir does not exist.

This evidence covers only transport/receipt/read/cleanup. It does not cover a real hmz fence, isolation, escape, or an agent call. `agent_called=false`, `metal_called=false`, `isolation_verified=false`.

## 2. Production deploy preflight: two independent boundaries

### A v2 task-pack cannot be registered by the production provider of that time

The first attempt used the then-current `relu/fp16/small`. `python -m tcenv.remote.grpc_service --check` refused while recomputing the fingerprint: the provider still called v1 `tasks.get_task`, and that entry explicitly refuses a v2 standard entry. So at that time `production_v2_deployable=false`. That entry was deleted on 2026-11-24. The live v2 full chain is the success record at the end of this note. Changing the six RPCs or using a specimen cannot impersonate it. (Term: a specimen is a test fixture stuffed into the retired v1 task structure, only to check the network protocol. It is not a live v2 task and it does not go through the v2 task contract.)

### The service exits by itself about one second after start

On the first start of legacy staging, `grpc_service.main` logged listening and then exited with no error after about one second. The root cause was that the main loop treated the immediate return of `wait_for_termination(0)` as “ingress has already terminated.” This was fixed so a signal event owns shutdown, `finally` closes ingress and the engine together, and `tests/shared/test_remote_admin.py` gained a regression that the process must stay alive until it receives SIGTERM. After the fix the service keeps listening and is stopped normally by SIGTERM when the test ends.

## 3. Legacy mTLS staging: capabilities succeeded, Metal Submit failed

To keep checking the network protocol, the v1 `sem_attention_odd_scale/fp16/small` specimen and the process-worker development path were used explicitly. This is not production v2 evidence and not container-deployment evidence.

- site/device: `staging-m4` / `apple-m4-max`; worker_build=`d0b8c4e+process-staging`;
- pack digest `3f4e8f9adbcf053b9764a9da1a81512991ad5a537be7173b7e0194e2bd0d15ca`;
- task fingerprint `ac74773255df6a7afe4ef1af188f3315f6a4312e82ebda28756c1b152abbe201`;
- candidate `tests/support/golden/metal/backend_phase0_kernel.metal`, SHA-256 `dd9c31df8c49ba6093b130fe7aac638710af7df266c66d9cd1e58d0a902e4005`;
- the client ran on the VM. The four remote client/contracts/conformance files have the same byte-for-byte SHA as the Mac side;
- mTLS endpoint `172.16.145.1:7443`, SAN `evaluator.local`. The short-lived grant and the HMAC keyring were used only for this session.

The real GetCapabilities sent by the VM returned `ok=true`:

- evaluator epoch `6366dbd6f09aa892d26c48aead8a06236c1d05c92455e84abdb62072532bb955`;
- API `tcenv.remote.v1.evaluator-api.1`, evidence `tcenv.remote.v1.evidence.1`;
- request digest `sha256-rfc8785-v1`, signature `hmac-sha256-v1`, key id `staging-m4/key-1`.

The two later Metal quick Submits, with independent request ids, were both `EvaluationUnavailable(code=worker_failed)`: after macOS gRPC initialization, the process-worker fork reported `FD from fork parent still in poll list`. Setting `GRPC_ENABLE_FORK_SUPPORT=1` did not remove it, so there was no further retry. **There is no valid Metal quick report, no device correctness, no completed resume/cancel evidence, and no published number.**

This shows that the process-worker development path cannot carry staging Metal evaluation on the current macOS+gRPC combination. A container is a different execution surface, but a Linux container cannot be used to claim that Apple Metal is available. What is needed is a spawn-safe worker supervisor or a deployment path that is actually supported. There is no silent fallback.

## 4. Cleanup, regression, and boundary

- The service was stopped with SIGTERM. The port is no longer listening. No worker was left behind.
- The VM client credential directory and the SSH session directory were both deleted.
- This session's local CA, client key, HMAC, grant, and dedicated state directory were all deleted.
- The related non-GPU regression is **97 passed**. `git diff --check` passed.
- `publication_allowed=false`. NPU remains simulation-only.

The next step that would actually close remote Metal verification must first solve current v2 task-pack/worker support and the macOS worker creation model, then do one Submit → fresh result → replay/cancel/cleanup. The capabilities success of that time does not count toward those unfinished items. After this blockage, the live v2 `msl-single` full chain already ran through in the [success record](v2-remote-staging-success-2026-11-23.md). This note does not change the failure numbers from that time.
