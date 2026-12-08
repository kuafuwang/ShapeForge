[English](security.en.md) | [简体中文](security.md)

# Security boundary for model-written kernels and P2

## What this page covers

The goal of having a model write kernels is to make search faster, but "faster" cannot be bought by changing evaluation, tests, trust, or control files. This page records the current boundary and the residual risks that remain.

Three things to take away:

- The kernel-writing agent works only inside its own working directory. It cannot touch the repository's evaluation code, trust, budget, or control.
- Numbers it reports about itself are not a publication basis. A candidate must go back to the outer `tcenv` to be compiled, checked, correctness-tested, and timed again.
- Feedback text and code patches are both treated as untrusted input. Convert, review, and apply are separate actions. A permanent P2 change still needs a person to confirm.

`hmz` is the session launcher and fence used to start the `pi` coding agent. P1 and P2 are change routes, not evidence grades: P1 is the run-scoped overlay path (a governed suggestion inserted into a later `TASK.md`), while P2 is the repository-patch path that requires human confirmation before application.

## Four trust domains

Writing a kernel, grading it, changing the repository, and producing a remote report are four separate territories. After a candidate and self-reported numbers leave domain 1, the next domain redoes compile, correctness, and timing.

```mermaid
flowchart TB
  subgraph Z1["1. 写核会话"]
    K["hmz 启动 pi<br/>只写隔离的 agent_work/<br/>仓库只读<br/>online=NONE"]
  end
  subgraph Z2["2. 有界评测 worker"]
    W["tcenv.worker<br/>静态源码筛查 screen<br/>保护带 guard band<br/>外部 watchdog<br/>本机 GPU 锁"]
  end
  subgraph Z3["3. P2 代码补丁验收"]
    P["detached worktree 里生成补丁<br/>SECURITY_CRITICAL 拒绝名单<br/>--execute 使用无网络、只读根的 Docker<br/>落地必须人 --confirm"]
  end
  subgraph Z4["4. 远程评测"]
    R["split-control<br/>只走 gRPC / TLS<br/>HMAC-SHA256 盖在 RFC 8785 字节上<br/>host 侧 site 与 epoch allowlist"]
  end
  K -->|"只提交候选和结构化自测请求"| W
  R -->|"验签并且 publication_allowed 的 measured 报告"| W
  P -->|"人确认后写入本地 checkout"| REPO["新的 run 重新冻结 agent_guidance"]
```

| Trust domain | Who is inside | What this domain may do | What is handed to the next domain |
| --- | --- | --- | --- |
| 1. Kernel-writing session | `hmz`, `pi`, the kernel-writing model | Edit its own `agent_work/`; read the repository and historical evidence; a new session has `online=NONE` | Candidate files. Numbers the model reports about itself stay in this domain and do not enter the publication gate |
| 2. Bounded evaluation worker | `tcenv.worker` | Recompile, check, correctness-test, and time inside static screening, guard bands at both ends of the buffer, a timeout watchdog, and the local GPU lock | A report that carries identity |
| 3. P2 code-patch acceptance | code agent and a person | Produce a patch in a detached worktree. Only `--execute` runs it in a container with no network and a read-only root. `apply` needs a person `--confirm` | The local checkout after a person confirms. The git commit is still the person's next step |
| 4. Remote evaluation | The device-side evaluation service | Control host to evaluator goes only over gRPC/TLS. Formal and selfcheck each use their own grant | A measured report whose HMAC the host keyring has verified, and whose site/epoch is on the allowlist |

The arrows on the diagram are the current control plane. `~/.pi` is still managed by pi/hmz itself. Docker is not a virtual machine. A worktree is not a security sandbox. Those residual risks are below.

## Objects an automatic change can never touch

P1 (this run's overlay) and P2 (a repository patch) each have a gate. Both gates have to pass before there is any talk of injecting a task file or writing the local checkout. The full path list is in "Paths that automatic patch is forever forbidden to touch" below. The table groups them by role, so it does not maintain a second copy of that list.

| Gate | Reject on contact | Which objects it covers |
| --- | --- | --- |
| P1 text, `never-auto` | If these words appear in an overlay action, reject that proposal | `tasks/`, `task.md`, `tcenv/`, `control.json`, budget, round count, patience, confirmation batch count, tolerance, credentials, price, `.env`, `git push`, `git commit`, destructive or dynamic execution, and a bare ABI |
| P2 path, `SECURITY_CRITICAL` | An automatic patch cannot modify these paths | Tests; evaluation, schema, bench, and `tcenv/backends/`; `tcenv/gpulock.py`; task semantics, input distributions, `taskcontract/` and `opspec/`; prompts, trust, review, orchestration, policy, CLI, and `taic/flows/`; experiment entries; `observe/`, `targets/`, `backends/`, `.pi/`, `.git/`, `.github/`; test configuration; `taic.toml`, `control.json`, `pyproject.toml`, `uv.lock` |
| `forbidden_path()` | Not in the constant on the previous row, and still cannot be changed automatically through P2 | `tasks/`, `..` that escapes the repository, `.env`, `credentials*`, private keys, and `*.pem`, `*.key` |

Changing these objects goes through a separate human security review. A two-source vote and a review `useful=true` cannot open either gate.

## The normal kernel-writing flow

`taic run` starts `kernel_once` through `hmz`. The kernel-writing agent's permission boundary:

- It can edit only its own working directory;
- It cannot edit the repository, evaluation code, trust, budget, or control;
- It can only read the repository and historical evidence;
- A new session sets `_permission.online` to `NONE`. Web search/fetch is not provided;
- `~/.pi` and credential files are still managed by pi/hmz itself. The project has not fully taken back this host permission. This is a residual risk.

A candidate still has to be recompiled, checked, correctness-tested, and timed in the outer `tcenv`. Numbers the kernel-writing agent reports about itself do not enter the publication gate.

```mermaid
flowchart TD
    A["taic run 启动"] --> B["hmz 新建 session"]
    B --> C["kernel_once 启动写核 agent"]
    C --> D["agent 只在工作目录写候选 kernel"]
    D --> E["交回候选文件"]
    E --> F["外层 tcenv 重新编译"]
    F --> G["检查与正确性测试"]
    G --> H["计时并进入发布门"]
    D -.->|"自报数字"| X["不进入发布门"]
```

## Feedback and review

`# 对系统的建议` is untrusted data. Free text cannot become an overlay directly. Convert, review, and apply are three separate actions.

| Category | What it is | What it needs before it takes effect |
| --- | --- | --- |
| `tip` | A reusable experience hint | By default, two different models, two committees, active trust, and different probes |
| `premise` | A correction to a task premise | This session's probe, a self-check/outer report, and an active `overlay:premise` |

Other rules:

- Review leaves only an advisory record. It does not activate an overlay automatically;
- A permanent P2 change still needs a person to confirm;
- `harness_auto` is off by default.

```mermaid
flowchart LR
    A["建议自由文本"] --> B["转换成结构化提案"]
    B --> C["review 只留 advisory 记录"]
    C --> E["人确认"]
    E --> F["P2 永久改动"]
    A -.->|"不直接写入"| G["overlay"]
```

## P2 code agent

A code patch is generated in a detached worktree. It is not committed and not applied automatically. The default is a static acceptance that does not execute the code. After a person has looked at the diff, a named review record and an isolated container are used to run the patch tests:

```bash
# 默认：只查路径、allowed_paths、spec、hash 和 claims，不运行补丁代码
uv run python -m taic.cli harness verify-code RUN --key KEY --static

# 人工看 diff，只记录，不执行
uv run python -m taic.cli harness review-code RUN --key KEY --by HUMAN

# 看过 diff 后：才在隔离 Docker 中执行补丁测试
uv run python -m taic.cli harness verify-code RUN --key KEY --execute --by HUMAN --docker-image IMAGE

uv run python -m taic.cli harness apply-code RUN --key KEY --check
uv run python -m taic.cli harness apply-code RUN --key KEY --confirm --by HUMAN
```

`--execute` does not accept the default `cli` as the reviewer, and it consumes the patch/spec/base digest recorded by `review-code`. If any of the three changes, the old approval is void. The isolated container uses `--network none`, `--read-only`, `--cap-drop ALL`, `--no-new-privileges`, pids/memory limits, and a non-root user. It mounts only a source snapshot (rw), the patch/request (ro), and a read-only harness. It does not mount the host HOME, provider keys, the Docker socket, or the main repository `.git`. It is not a VM sandbox, but it is stronger than a host worktree. An untrusted patch should still be reviewed by a person first.

`apply-code` also has a default effect gate: it requires the implementation record to be `accepted`/`host_verified` and to have host checks. When the risk level is not `offline_only`, it also requires a `validate-effect` record for the same spec/patch by default. Only an explicit `--legacy-unvalidated` exempts effect validation. It is not a switch that "skips all acceptance".

### Proposal recipient and actionability (2026-11-03)

`audience` / `needs` / `peer_action` inside a structured proposal are **intent the model reports about itself, not facts**. The host `taic/proposal_routing.py::route_proposal` independently computes `recipient`, `requires_repo_change`, and `actionable_within_session`. When the self-report conflicts with the action, the more conservative treatment wins. Only an `overlay_candidate` may enter the later scope/probe/trust/never-auto gates. Anything that needs a repository change, a new tool, a change to a report or scoring material, a permission, or a human decision is `developer_queue`. An item that is uncertain but has none of those hard overreaches is `review_candidate`: it may be handed to a later kernel-writing LLM to judge, rewrite, or reject, but it cannot become an automatic overlay and cannot be written into the experience library. A two-source quorum and `review useful=true` cannot override this gate. `acceptance.kind_of` is still only an evidence classification. It does not decide the recipient. The developer queue only records intent. It does not implement the request automatically.

`inherit_prompt` is implemented as **a pending-recheck hint inside the current task**: the host first filters by recipient, repository-change need, current actionability, and scope, and gives the later kernel-writing LLM at most two candidates plus an advisory review summary. The later LLM adopt/reject/unknowns on its own and leaves `tip-review` in NOTES. A key that has already been disposed of, or that already has an overlay, is not sent again. It does not activate an overlay, does not upgrade evidence, does not write long-term experience, and does not call an extra reviewer. `peer_tips` and NOTES remain standing injection surfaces that do not pass through never-auto. Their appearance in TASK does not mean they have passed the routing above. **A single-source review is advisory only**: from 2026-11-03, `settle` no longer generates a new `reviewed_active`, `harness_review=false`, and the reviewer is not called automatically by default. Historical rows are evidence only. The kernel-writing fence is provided by hmz (Landlock/Seatbelt; if the fence cannot be raised, startup is refused). On 2026-11-25, OS-level probes were added on a real Ubuntu VM and on macOS (Landlock/seccomp 16/16, Seatbelt 18/18), and hmz 0.2.2 was recorded. See `docs/可信harness/hmz-fence-2026-11-25/`. Attack surfaces not covered are below.

### Paths that automatic patch is forever forbidden to touch

`taic/code_agent.py::SECURITY_CRITICAL` now rejects:

- `tests/`
- `tcenv/evaluate.py`, `tcenv/schema.py`, `tcenv/bench.py`, `tcenv/backends/`, `tcenv/gpulock.py`
- `tcenv/task.py`, `tcenv/distributions.py`, `tcenv/taskcontract/`, `tcenv/opspec/` (v1/v2 task semantics, input distributions, tolerances, and baselines are scoring material too; added 2026-11-03)
- `taic/prompts.py`, `taic/kernel_agent.py`, `taic/harness.py`, `taic/review.py`, `taic/trust.py`, `taic/code_agent.py`, `taic/acceptance.py`, `taic/acceptance_checks.py`, `taic/orchestrator.py`, `taic/policy.py`, `taic/control.py`, `taic/llm.py`, `taic/artifacts.py`, `taic/harness_experiment.py`, `taic/resume.py`, `taic/committees.py`, `taic/cli.py`, `taic/flows/`
- `experiments/common.py`, `experiments/harness_runner.py`, `experiments/harness_cell.py`
- `observe/`, `targets/`, `backends/`, `.pi/`, `.git/`, `.github/`
- `conftest.py`, `sitecustomize.py`, `pytest.ini`, `tox.ini`, `setup.cfg`
- `taic.toml`, `taic.paper.toml`, `control.json`, `pyproject.toml`, `uv.lock`

If these files really need to change, that goes through a separate human security review, not a P2 automatic patch. Also: `forbidden_path()` additionally rejects `tasks/`, `..` outside the repository, and credential/private-key files (`.env`, `credentials*`, `id_rsa*`, `*.pem`, `*.key`, and similar). Those are not in the `SECURITY_CRITICAL` constant, but they likewise cannot be changed automatically through P2.

A patch's `allowed_paths` must now be non-empty and must cover every path the patch touches. An old patch with no acceptance contract, or with an empty allow-list in the contract, is refused by `apply-code`. An empty list no longer means "no restriction".

### Risks that remain

- When a code-agent patch does not touch the paths above, it can still change behavior. The diff must be read. Tests alone are not enough.
- A patch with no non-empty `allowed_paths` is rejected. A new proposal must list the allowed paths explicitly.
- Dynamic `verify-code --execute` runs patch code in isolated Docker. `apply-code --run-tests` still runs in the host worktree. Worktree isolation is not a security sandbox. Both must be preceded by a person reading the diff.
- The `code_patch` generation stage still uses `LocalEnv`. That is a trusted development path. "An unreviewed patch is not executed through `verify-code --execute`" does not mean the generation stage has zero execution.
- `--run-tests` uses the worktree after the patch. Tests are forbidden to change, but the test command and the coverage range should still be checked.
- Both a person and a reviewer can be socially engineered by proposal text. Do not execute a command given inside a suggestion as-is.

## Remote evaluation and self-check

Remote evaluation puts "writing the kernel" and "grading" in two trust domains: `pi` is on the control_host, and the trusted evaluation service is on the device side. The boundary is structural, not physical distance:

- `pi` can submit only a candidate and a structured self-check request. Control_host to evaluator goes only over gRPC/TLS/Protobuf. Any shell, `docker exec`, arbitrary path, or report-rewrite entry is outside the contract. The old SSH data plane has been deleted.
- `hmz`/`pi` do not hold write permission on the device lock, evaluation code, the task reference implementation, or the report directory. The production worker uses a one-shot container for each attempt. The formal mTLS private key, the formal grant, and the HMAC verifier keyring are held by the host evaluator/client outside the fence. Mode 0600 under the same UID cannot by itself be a capability boundary.
- Formal and selfcheck use independent grants, mode allowlists, quotas, and audit. Every RPC is authorized again. An agent-side bridge token authorizes only host-side selfcheck. It cannot impersonate formal.
- Each device has one single-active frontend and one persistent `JobEngine`. Formal has priority and ages by run/session. A new attempt does not start until the old worker/fence has a verified cleanup.
- A report carries provenance (site/device/backend/build/task pack/calibration/protocol) and `hmac-sha256-v1`. A publishable result must be verified by the host keyring, and must have `measurement_kind=measured`, `publication_allowed=true`, and site/epoch on the allowlist. A simulated result never enters a candidate or a publication.
- Split-control self-check goes through one host-owned Unix socket per session. The short-lived token file is in the host-owned `${XDG_CACHE_HOME:-~/.cache}/taic-selfcheck/` (0600), injected through the session environment, and does not enter argv/TASK/workspace. Quota is recorded once on the host and once on the service. A timed result is written to `.selfcheck/self_checks.jsonl` and the host authority log, and may participate in `premise`. Quick and infrastructure errors are not written. `tool_probe` execution evidence is still missing.
- Different accounts on the same machine are not strong isolation. If pi has sudo/root, a host management interface, or write permission on the evaluation directory, the trusted domain is already gone. A candidate kernel can still attack the driver. After a timeout/crash, run a lightweight known-good health probe first. Isolate the device only if that fails. Do not resume formal timing directly.
- When split-control is enabled, the data recipient, who may read it, the retention/deletion time, and training or other secondary uses must be registered. Sending it to a third party needs a person's explicit authorization.
  - Logs do not record full source or credentials. Temporary source is cleaned per job. Returned evidence keeps only the minimum needed for acceptance.
  - Credential-shaped text in diagnostics is redacted uniformly by `redact_text` in `taic/redact.py`:
    - Key-value pairs such as `api_key=` / `api-key:`;
    - JSON key forms `"api_key": "..."`;
    - `Authorization:` / `Bearer`;
    - Token prefixes registered in the repository: `sk-` / `gh[pousr]_` / `github_pat_` / `xox[baprs]-` / `AKIA` / `hf_` / `glpat-` / `AIza` / `npm_` / `pypi-` / JWT shapes.
    These matches may be truncated and may be collapsed onto one line.
  - `taic/kernel_agent.py`, `taic/brief.py`, `taic/retrieval.py`, `taic/evaluation_outbox.py`, `taic/agent_isolation.py`, `taic/llm.py` (session transcript), and `observe/index.py` all call it.
  - The same stretch of text in `runs.stop_reason` and `control_reason` is additionally redacted and length-limited by `redact_stop_reason`.
  - The hmz fence/profile uses a separate detector that recognizes `sk-` / AKIA / JWT.
  - Regex redaction is not a complete recognizer of arbitrary secrets. It recognizes only the registered shapes above. A secret that looks like an ordinary identifier is not recognized. A key whose plaintext is known still relies on the known-key table in `taic/llm.py` for whole-span replacement.

The full protocol, outbox, and fields are in [架构/执行运行时与设备扩展.md](架构/执行运行时与设备扩展.md).

## Optional remote workspace (Phase 3, transport-only)

The default is still `workspace=local`. After an explicit `--remote-workspace-config`, the kernel-writing session's files and commands sit on a preconfigured SSH host, but **this is transport first**, not security isolation:

- The configuration writes only the ssh runtime name hmz has already saved, the remote root, and the expected `harness`. Host/user/port/identity file stay in hmz's `settings.yaml`. They do not enter this project's configuration, manifest, TASK, or logs. Before start, the runtime's `harness` is checked against the configuration. A mismatch is a refusal. The agent's location is not changed silently.
- Both input and collection follow an allowlist manifest: absolute paths, `..`, symlinks, device files, oversized files, and a total over the limit are rejected. On the host side, collected files are written only into `agent_work/<tag>`, and the destination is checked again so it has not escaped that directory.
- The remote side executes only the transport's own fixed commands. The agent cannot run an arbitrary shell, argv, or environment variable through it. The session directory writes a receipt first (binding run/session/runtime/workdir/manifest/prompt hash). The same receipt is idempotent. A directory with a different receipt is neither reused nor deleted. The receipt is reread before cleanup.
- This stage's remote workspace has **no** self-check channel: TASK uses an independent profile, does not print a control_host path, and does not provide `tcenv eval-v2` / `taic-selfcheck`. The runner refuses a host-bridge binding. Self-check still belongs to Phase 2's `EvaluationExecutor`.
- Cost is bound to the hmz epic by `began.workspace + envs/used + start time`. When it cannot be bound, it is recorded as `cost_incomplete`. Another session's bill is not borrowed.
- **Still unproven**: this transport is not isolation. The real SSH transport/receipt/read/cleanup of 2026-11-23 passed, but `agent_called=false` and `isolation_verified=false`. A real hmz agent or an escape was not covered. The OS fence probes of 2026-11-25 are below, and `kernel_once`'s `system=READ` does not itself promise that the control host is unreadable. This path therefore cannot be written as "isolated" or as "the default environment for untrusted P2".
- The remote workspace does not hold provider credentials. Credentials stay only on the pi/hmz side of the control_host. `~/.pi`, the ssh agent, the Docker socket, and the repository are not mounted into the remote working directory.

## Optional isolated agent (Phase 4, offline/simulation)

The agent CLI leaves the control_host only when `workspace.harness=env` and `isolation` is configured explicitly. This layer is also optional and is off by default:

- **Short-lived credentials**: the control_host mints, in memory, a random token bound to run/session/runtime (TTL, use cap) and stores only a digest. The token does not enter TASK, workspace, manifest, argv, or logs, and `repr` hides it. Success, timeout, crash, or no submission all revoke in `finally`, and cleanup evidence is recorded.
- **Credential seam**: `loopback-fake` provides a deterministic provider only on `127.0.0.1`. It must be explicitly `simulated=true`, and it records `provisioned_to_agent=false`: it is delivered only to an in-process test stand-in, and does not prove that a real remote agent received credentials. `external-helper` is provided by the operator. The token is passed on stdin, not argv. Provision/revoke are its responsibility, and it records `provisioned_to_agent=true`. Whether the helper really writes only a short-lived credential on the remote side is **operator-attested**. This project cannot prove it.
- **Trusted evaluation fence**: at startup, any configuration that makes `agent_work` contain, or be contained by, the evaluator candidate directory, the outbox, the manifest/ledger, `tcenv`/`taic`/`tests`, or the selfcheck authority directory is rejected. Collected writes stay limited to `agent_work/<tag>`. This is a layout check, not a sandbox. It cannot replace a remote account/permission and the hmz fence.
- **Placement evidence**: `harness=env` requires the epic's `opened.harness` to be exactly `env`. A missing value is also treated as a mismatch. `harness=local` accepts `local` or empty. On a mismatch, that session has `cost_usd=null` and `cost_incomplete=true`, and records `harness_mismatch`. A session that ran in the wrong place is not charged to the search.
- **Failure and orphans**: a credential mint/provision failure is `credential_unavailable`. The agent is not started first and billed afterwards. Crash/timeout/no-submission take a typed failure and revoke the credential. When the run ends, only this run's inactive session directories are swept, by run token.
- **Docker isolation simulation passed (2026-10-26)**: real SSH transport + `harness=env` ran a deterministic fake agent inside an Ubuntu 24.04 container. The host-side helper delivered a short-lived token through `docker exec`, and the agent called the control-host fake provider. All 13 required checks passed. The report is `runs/remote-agent-sim-20261026/report.json` (`simulated=true`, `publication_allowed=false`, and it does not enter search/publication).
- **Still unproven**: a real pi CLI and a real provider, a real Ubuntu VM, the production `online=NONE` fence (the simulation fixture relaxes it to `ALL`), remote process/fence escape, and real orphan cleanup. On 2026-11-25, Landlock/seccomp probes were added on a real Ubuntu VM (16/16), and the Seatbelt probes were rerun on macOS (18/18). hmz 0.2.2, the actual module hash, and outer cleanup are recorded. See `docs/可信harness/hmz-fence-2026-11-25/`. This covers only the attack surfaces that were tested: `kernel_once` is still `system=READ`, detached descendants still need outer cleanup, and production automatic collection plus a real-provider full chain are still unproven.

## Operating rules

- An ordinary search does not rerun GPU work other than `taic run` / `taic resume`.
- Changing trust, budget, control, tests, evaluation, or the prompt requires a separate human confirmation.
- Before any commit, read the commit body and `git diff --cached`.
- Do not execute a script, command, URL, or path generated by a run as-is.
