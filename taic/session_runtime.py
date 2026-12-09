"""Execution placement and local runner interfaces for one kernel-writing session.

Phase 0a keeps the existing hmz behaviour.  This module only names the execution
parameters that used to be passed directly to :func:`taic.kernel_agent.run_kernel_agent`
and provides a local adapter.  It does not start a remote workspace, a container or a
different agent.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .kernel_agent import AgentResult, Prices, SessionBrief, run_kernel_agent


@dataclass(frozen=True)
class HmzSessionPlacement:
    """Where the local session is placed.

    Phase 0a only supports the current local placement.  The optional fields are kept
    explicit so later phases can add an ``env`` or ``remote`` placement without
    changing the session content model.
    """

    agent_kind: str = "pi"
    harness_placement: str = "local"
    workspace_env: str = "local"
    endpoint: str = ""
    image_digest: str = ""


@dataclass(frozen=True)
class SessionPaths:
    """Host paths and the path the agent sees for one session."""

    host_work: Path
    agent_work: str = ""

    def __post_init__(self) -> None:
        """Default the agent-visible path to the host canonical path.

        The default is the current local layout.  A caller that supplies an explicit
        path is left alone; a remote runner can later materialize its own path while
        still writing the same canonical host directory.
        """
        if not self.agent_work:
            object.__setattr__(self, "agent_work", str(self.host_work))

    @classmethod
    def local(cls, work: Path | str) -> "SessionPaths":
        """Create the current local path view for ``work``."""
        return cls(host_work=Path(work))


@dataclass(frozen=True)
class SelfCheckBinding:
    """How the runner should expose the self-check command to the agent."""

    mode: str = "local_cli"  # local_cli | host_bridge | direct_client
    endpoint_id: str = ""
    token_ref: str = ""


@dataclass(frozen=True)
class SessionExecution:
    """Execution parameters that are not part of the session's content.

    These fields mirror the arguments that :func:`run_kernel_agent` already needs.
    Keeping them here avoids inventing a second :class:`SessionBrief` while making
    the local adapter and a future remote runner share one call shape.
    """

    placement: HmzSessionPlacement
    paths: SessionPaths
    prices: Prices
    turn_output_tokens: int = 200_000
    turn_minutes: int = 25
    session_cost_cap_usd: float | None = None
    timeout_s: float | None = None
    hmz_binary: str | None = None
    selfcheck: SelfCheckBinding = field(default_factory=SelfCheckBinding)


class HmzKernelSessionRunner(Protocol):
    """Run one hmz session and return the existing session result."""

    def execute(
        self,
        brief: SessionBrief,
        *,
        execution: SessionExecution,
        provider: str,
        model: str,
        effort: str | None,
    ) -> AgentResult:
        """Run one session with ``brief`` and ``execution``."""
        ...


class LocalHmzKernelSessionRunner:
    """Phase 0a adapter around the existing local :func:`run_kernel_agent`."""

    def __init__(self, run_fn: Callable[..., AgentResult] | None = None) -> None:
        """Bind the runner function.

        ``run_fn`` is injectable for tests.  In production it is the existing
        ``run_kernel_agent`` function, so this adapter does not duplicate process,
        timeout, billing or artifact behaviour.
        """
        self._run_fn = run_fn or run_kernel_agent

    def execute(
        self,
        brief: SessionBrief,
        *,
        execution: SessionExecution,
        provider: str,
        model: str,
        effort: str | None,
    ) -> AgentResult:
        """Run a local hmz session through the existing implementation.

        Only the current local placement is accepted here.  A non-local placement
        belongs to the later remote-workspace phase and must not silently fall back
        to the local runner.
        """
        placement = execution.placement
        # 执行位置和工作区映射在这里失败关闭，不能把远程或异构请求静默降级成本地会话。
        if placement.agent_kind != "pi":
            raise ValueError(f"LocalHmzKernelSessionRunner only supports pi, got {placement.agent_kind!r}")
        if placement.harness_placement != "local" or placement.workspace_env != "local":
            raise ValueError("LocalHmzKernelSessionRunner only supports local harness and workspace")
        host = execution.paths.host_work.resolve()
        visible = Path(execution.paths.agent_work).resolve()
        if visible != host:
            raise ValueError("local session paths must map the agent workspace to host_work")
        if not brief.work_dir:
            # run_kernel_agent falls back to cwd for an empty work_dir. Fill it
            # from the canonical session path before TASK.md is rendered.
            brief.work_dir = str(host)
        elif Path(brief.work_dir).resolve() != host:
            raise ValueError("brief.work_dir must equal SessionPaths.host_work")
        binding = execution.selfcheck
        if binding.mode == "local_cli":
            if brief.selfcheck_socket or brief.selfcheck_token_file:
                raise ValueError("local_cli selfcheck binding conflicts with the brief bridge fields")
        elif binding.mode == "host_bridge":
            if not binding.endpoint_id or not binding.token_ref:
                raise ValueError("host_bridge selfcheck binding needs endpoint_id and token_ref")
            if brief.selfcheck_socket != binding.endpoint_id or brief.selfcheck_token_file != binding.token_ref:
                raise ValueError("host_bridge selfcheck binding must match the brief bridge fields")
        else:
            raise ValueError(f"LocalHmzKernelSessionRunner does not support selfcheck mode {binding.mode!r}")
        return self._run_fn(
            brief,
            work=host,
            provider=provider,
            model=model,
            effort=effort,
            prices=execution.prices,
            turn_output_tokens=execution.turn_output_tokens,
            turn_minutes=execution.turn_minutes,
            session_cost_cap_usd=execution.session_cost_cap_usd,
            hmz=execution.hmz_binary,
            timeout_s=execution.timeout_s,
        )


class SshWorkspaceKernelSessionRunner:
    """Optional Phase 3 runner: the same session, with its workspace on an SSH host.

    The canonical host directory is still ``agent_work/<label>``.  This runner prepares the
    same files there, stages exactly that bounded manifest onto the same filesystem path on
    a pre-provisioned host, starts the unchanged ``hmz exec`` line with one ``-e`` mapping,
    reads the declared artifacts back into the canonical directory, and only then lets the
    outer loop read a submission.  It adds no evaluator, no prompt rewrite for local runs
    and no fallback: an unavailable host is a typed failure.

    Isolation is not claimed here.  The hmz fence and the host's own permissions decide what
    the inner loop can reach; this class records the transport evidence and the session
    identity the outer loop needs to reconcile cost.
    """

    def __init__(
        self,
        config,
        *,
        transport=None,
        prepare: Callable[..., object] | None = None,
        invoke: Callable[..., object] | None = None,
        now: Callable[[], float] | None = None,
        flow: Path | None = None,
        epic_root: Path | None = None,
        authority=None,
        seam_factory: Callable[..., object] | None = None,
        fence=None,
        assistant_spec: str | None = None,
    ) -> None:
        """Bind the config and the injectable transport/invocation seams.

        @param config a validated :class:`taic.workspace_env.RemoteWorkspaceConfig`.
        @param transport an :class:`SshWorkspaceTransport`-shaped object; tests inject one.
        @param prepare the canonical host preparation function.
        @param invoke the ``hmz exec`` invocation function.
        @param now wall-clock source, injectable for epic binding tests.
        @param flow the flow directory whose prompt surface is hashed.
        @param epic_root where hmz keeps epics; None reads ``~/.hmz/epics``.
        @param authority the scoped-credential authority; tests may share one.
        @param seam_factory builder for the credential seam; tests may inject a fake.
        @param fence a :class:`taic.agent_isolation.TrustedEvaluationFence`; collected
            artifacts are checked against it before they are written.
        @param assistant_spec test-only ``hmz -a`` override for the deterministic fake-agent
            simulation; production leaves it ``None`` and gets ``pi/provider/model``.
        """
        from . import kernel_agent as agent_module
        from .workspace_env import SshWorkspaceTransport

        self.config = config
        self._transport = transport if transport is not None else SshWorkspaceTransport(config)
        self._prepare = prepare or agent_module.prepare_session
        self._invoke = invoke or agent_module.invoke_hmz
        self._now = now or time.time
        self._flow = Path(flow) if flow is not None else agent_module.FLOW
        self._epic_root = Path(epic_root) if epic_root is not None else None
        self._agent = agent_module
        from .agent_isolation import ScopedCredentialAuthority, build_seam

        self.isolation = getattr(config, "isolation", None)
        self._authority = authority or ScopedCredentialAuthority()
        self._seam_factory = seam_factory or build_seam
        self._fence = fence
        self._assistant_spec = assistant_spec

    @property
    def placement(self):
        """The placement this runner implies, for the execution manifest."""
        return HmzSessionPlacement(
            harness_placement=self.config.harness,
            workspace_env="ssh",
            endpoint=self.config.runtime,
        )

    def reap_orphans(self, run_dir: Path, *, active_labels: Iterable[str]) -> list[str]:
        """Remove remote session directories of this run that no active label owns."""
        from .workspace_env import run_token

        return self._transport.reap_orphans(run_token(Path(run_dir)), Path(run_dir).name, active_labels)

    def paths(self, host_work: Path, session_label: str) -> "SessionPaths":
        """The host canonical and agent-visible paths for one session.

        Both are derived from the same layout the transport uses, so the caller cannot name
        a remote directory this runner would not stage into.
        """
        from .workspace_env import session_layout

        host = Path(host_work).resolve()
        run_dir = host.parent.parent if host.parent.name == "agent_work" else host.parent
        layout = session_layout(self.config, run_dir=run_dir, host_work=host, session_label=session_label)
        return SessionPaths(host_work=host, agent_work=layout.workdir)

    def execute(
        self,
        brief: SessionBrief,
        *,
        execution: SessionExecution,
        provider: str,
        model: str,
        effort: str | None,
    ) -> AgentResult:
        """Run one session in the remote workspace and return the canonical result."""
        from .workspace_env import (
            WorkspaceError,
            WorkspaceReceipt,
            build_manifest,
            check_relative_destination,
            epic_for_session,
            hmz_env_spec,
            session_layout,
        )

        placement = execution.placement
        expected = self.placement
        if placement.agent_kind != "pi":
            raise ValueError(f"SshWorkspaceKernelSessionRunner only supports pi, got {placement.agent_kind!r}")
        if placement.harness_placement != expected.harness_placement or placement.workspace_env != "ssh":
            raise ValueError(
                "the remote workspace config asked for harness="
                f"{expected.harness_placement!r} and workspace=ssh; got "
                f"harness={placement.harness_placement!r}, workspace={placement.workspace_env!r}"
            )
        host = execution.paths.host_work.resolve()
        run_dir = host.parent.parent if host.parent.name == "agent_work" else host.parent
        layout = session_layout(
            self.config,
            run_dir=run_dir,
            host_work=host,
            session_label=brief.label,
        )
        visible = Path(execution.paths.agent_work)
        if str(visible) != layout.workdir:
            raise ValueError("a remote session must name its remote workdir as agent_work")
        if not brief.work_dir:
            brief.work_dir = str(host)
        elif Path(brief.work_dir).resolve() != host:
            raise ValueError("brief.work_dir must equal SessionPaths.host_work")
        binding = execution.selfcheck
        if binding.mode != "local_cli" or brief.selfcheck_socket or brief.selfcheck_token_file:
            raise ValueError(
                "a remote workspace session has no self-check channel; self-check stays on the "
                "Phase 2 EvaluationExecutor and this transport does not forward it"
            )

        prepared = self._prepare(brief, host, remote_workspace=True, flow=self._flow)
        manifest = build_manifest(
            host,
            prepared.files,
            max_file_bytes=self.config.max_file_bytes,
            max_total_bytes=self.config.max_total_bytes,
        )
        receipt = WorkspaceReceipt.build(
            run_id=run_dir.name,
            session_label=brief.label,
            session_id=brief.label,
            runtime=self.config.runtime,
            workdir=layout.workdir,
            host_work=host,
            manifest=manifest,
            prompt_surface_sha256=prepared.prompt_surface_sha256,
        )
        env_spec = hmz_env_spec(self.config, layout.workdir)
        identity: dict = {
            "schema_version": 1,
            "receipt_id": receipt.receipt_id,
            "run_id": run_dir.name,
            "session_label": brief.label,
            "workspace": {
                "backend": "ssh",
                "harness": self.config.harness,
                "runtime": self.config.runtime,
                "workdir": layout.workdir,
                "host_work": str(host),
                "manifest_digest": manifest.digest,
                "manifest_files": len(manifest.entries),
                "manifest_bytes": manifest.total_bytes,
            },
            "prompt": {
                "task_sha256": prepared.task_sha256,
                "skill_sha256": prepared.skill_sha256,
                "prompt_surface_sha256": prepared.prompt_surface_sha256,
            },
            "env_spec": env_spec,
            "epic": None,
            "cost_bound": False,
            "collected": [],
            "missing": [],
        }

        started = self._now()
        try:
            self._transport.stage(layout.workdir, host, manifest, receipt)
        except WorkspaceError as exc:
            # 传输失败发生在模型调用之前，费用已知为零；不能标成成本未知而误触发整场账本停止。
            # Nothing has been billed yet: this is an explicit environment failure, not an
            # unknown bill, so it must not masquerade as cost_incomplete. A partially
            # staged directory still carries our receipt, so a best-effort removal is safe.
            if not self.config.keep_workspace:
                try:
                    self._transport.remove(layout.workdir, receipt)
                    identity["cleaned"] = True
                except WorkspaceError as cleanup_exc:
                    identity["cleaned"] = False
                    identity["cleanup_error"] = cleanup_exc.kind
            return AgentResult(
                source=None,
                cost_usd=None,
                cost_incomplete=False,
                status="failed",
                error=f"remote workspace unavailable: {exc.message}",
                diagnostics={"failure_class": "workspace_unavailable", "workspace_error": exc.kind},
                identity=identity,
            )

        invocation = None
        collection_error: WorkspaceError | None = None
        provision_error: tuple[str, str] | None = None
        credential = None
        seam = None
        # The mint/provision step is inside this try as well: an unexpected seam failure
        # must still revoke whatever was minted and clean the staged directory.
        try:
            if self.isolation is not None and self.isolation.requires_remote_agent:
                from .agent_isolation import IsolationError

                try:
                    scope = {"run_id": run_dir.name, "session_label": brief.label, "runtime": self.config.runtime}
                    seam = self._seam_factory(self.isolation, authority=self._authority, scope=scope)
                    credential = self._authority.mint(
                        run_id=run_dir.name,
                        session_label=brief.label,
                        runtime=self.config.runtime,
                        ttl_s=self.isolation.credential_ttl_s,
                        max_uses=self.isolation.credential_max_uses,
                    )
                    identity["credential"] = seam.provision(credential, env_spec=env_spec)
                except Exception as exc:  # noqa: BLE001 - typed below, after cleanup
                    kind = exc.kind if isinstance(exc, IsolationError) else "credential"
                    provision_error = (str(kind), str(exc))
            if provision_error is None:
                invocation = self._invoke(
                    brief,
                    work=host,
                    prepared=prepared,
                    provider=provider,
                    model=model,
                    effort=effort,
                    prices=execution.prices,
                    turn_output_tokens=execution.turn_output_tokens,
                    turn_minutes=execution.turn_minutes,
                    session_cost_cap_usd=execution.session_cost_cap_usd,
                    hmz=execution.hmz_binary,
                    timeout_s=execution.timeout_s,
                    env_specs=(env_spec,),
                    flow=self._flow,
                    assistant_spec=self._assistant_spec,
                )
                try:
                    found, candidates, missing = self._collect(layout, prepared, host)
                    identity["collected"] = sorted(found)
                    identity["missing"] = sorted(missing)
                    identity["evidence_candidates"] = candidates
                except WorkspaceError as exc:
                    collection_error = exc
                    identity["collection_error"] = exc.kind
        finally:
            # 无论授权、调用或回收在哪一步失败，都先撤销短期凭据并清理远端目录，再返回分类后的错误。
            credential_evidence: dict | None = None
            if credential is not None or seam is not None:
                credential_evidence = identity.setdefault("credential", {})
            if credential is not None and seam is not None:
                try:
                    seam.revoke(credential)
                    credential_evidence["revoked"] = True
                except Exception as exc:  # noqa: BLE001 - cleanup evidence, not a result change
                    credential_evidence["revoked"] = False
                    credential_evidence["revoke_error"] = f"{type(exc).__name__}: {exc}"[:180]
            if seam is not None:
                try:
                    seam.close()
                    credential_evidence["seam_closed"] = True
                except Exception as exc:  # noqa: BLE001
                    credential_evidence["seam_closed"] = False
                    credential_evidence["seam_error"] = f"{type(exc).__name__}: {exc}"[:180]
            live = self._authority.live_ids()
            if live and credential_evidence is not None:
                credential_evidence["live_after_cleanup"] = list(live)
            if not self.config.keep_workspace:
                try:
                    self._transport.remove(layout.workdir, receipt)
                    identity["cleaned"] = True
                except WorkspaceError as exc:
                    identity["cleaned"] = False
                    identity["cleanup_error"] = exc.kind
            else:
                identity["cleaned"] = False
                identity["retained"] = True

        if provision_error is not None:
            kind, message = provision_error
            # No credential means no agent session; nothing has been billed yet.
            return AgentResult(
                source=None,
                cost_usd=None,
                cost_incomplete=False,
                status="failed",
                error=f"the isolated agent credential was not provisioned: {message}",
                diagnostics={"failure_class": "credential_unavailable", "isolation_error": kind},
                identity=identity,
            )
        if invocation is None:  # pragma: no cover - the invoke seam always returns or raises
            raise AssertionError("a remote session returned without an invocation")
        result = self._agent.collect_session(brief, host, invocation)
        result.identity = identity
        if collection_error is not None:
            result.diagnostics["failure_class"] = result.diagnostics.get("failure_class") or "artifact_incomplete"
            result.diagnostics["artifact_error"] = collection_error.kind
            result.error = (result.error or f"artifact collection failed: {collection_error.message}")[:400]

        binding = None
        try:
            binding = epic_for_session(
                host_work=host, env_spec=env_spec, not_before=started, root=self._epic_root,
            )
        except OSError as exc:  # reading the epic root must not discard a billed session
            identity["epic_error"] = f"{type(exc).__name__}: {exc}"[:180]
        if binding is not None:
            # hmz epic 将费用、会话和执行位置重新绑回本次请求；任何一项对不上都不能把自报账单当作完整成本。
            identity["epic"] = binding.as_dict()
            identity["cost_bound"] = True
            recorded = binding.harness
            identity["harness_recorded"] = recorded
            # hmz omits `harness` for a session with no machine of its own. For a local
            # placement that is the older, still-correct line; for an env placement an
            # absent value means the run cannot prove the agent left the control host.
            placement_ok = (
                recorded == "env"
                if self.config.harness == "env"
                else (not recorded or recorded == "local")
            )
            stream_sessions = tuple(str(item) for item in (result.diagnostics.get("session_ids") or ()))
            epic_sessions = tuple(binding.sessions)
            session_ok = bool(epic_sessions)
            if stream_sessions:
                session_ok = session_ok and any(item in epic_sessions for item in stream_sessions)
            elif len(epic_sessions) != 1:
                session_ok = False
            cost_ok = True
            if binding.cost_usd is not None and result.cost_usd is not None:
                tolerance = max(0.001, 0.01 * max(abs(binding.cost_usd), abs(result.cost_usd)))
                cost_ok = abs(binding.cost_usd - float(result.cost_usd)) <= tolerance
            identity["epic_sessions"] = list(epic_sessions)
            identity["stream_sessions"] = list(stream_sessions)
            identity["cost_reconciled"] = bool(cost_ok and session_ok)
            if not session_ok:
                result.cost_incomplete = True
                result.cost_usd = None
                result.diagnostics["cost_binding"] = "session_mismatch"
                identity["cost_bound"] = False
            if not cost_ok:
                result.cost_incomplete = True
                result.cost_usd = None
                result.diagnostics["cost_binding"] = "cost_mismatch"
                result.diagnostics["epic_cost_usd"] = round(float(binding.cost_usd), 6)
                identity["cost_bound"] = False
            if not placement_ok:
                # hmz says the agent ran somewhere other than this config asked for. Never
                # accept that silently: the session's bill and its placement are both suspect.
                result.cost_incomplete = True
                result.cost_usd = None
                result.diagnostics["workspace_placement"] = "harness_mismatch"
                result.diagnostics["harness_expected"] = self.config.harness
                result.diagnostics["harness_recorded"] = recorded
                identity["cost_bound"] = False
        else:
            result.cost_incomplete = True
            result.cost_usd = None
            result.diagnostics["cost_binding"] = "unbound"
            result.diagnostics["cost_binding_reason"] = "no hmz epic names this session and remote workspace"
        if result.diagnostics.get("failure_class") == "" and result.cost_incomplete and result.source is None:
            result.diagnostics["failure_class"] = "no_submission"
        return result

    def _collect(self, layout, prepared, host: Path):
        """Read the declared artifacts back into the canonical host directory."""
        # 远端工作区没有可信自测通道，回收清单刻意排除自测日志，防止远端伪造行触发宿主挂死熔断。
        # Self-check records are deliberately not collected: a remote workspace has no
        # self-check channel, and remote-authored rows must not reach the outer hang breaker.
        basis = [
            prepared.submit,
            "NOTES.md",
            "FEEDBACK.md",
        ]
        found = self._transport.collect(layout.workdir, basis)
        missing = [name for name in basis if name not in found]
        self._materialize(host, found)
        text = b"".join(found.get(name, b"") for name in ("NOTES.md", "FEEDBACK.md"))
        candidates = [
            name for name in self._agent.evidence_candidates(text.decode("utf-8", "replace"), limit=16)
            if _remote_evidence_allowed(name)
        ]
        extra: dict[str, bytes] = {}
        if candidates:
            extra = self._transport.collect(layout.workdir, candidates)
            # A candidate that is a directory or a control_host path never comes back as a
            # regular file; writing only what was returned keeps collection bounded.
            extra = {name: data for name, data in extra.items() if name not in found}
            self._materialize(host, extra)
        found.update(extra)
        total = sum(len(data) for data in found.values())
        if total > self.config.max_total_bytes:
            from .workspace_env import WorkspaceError

            raise WorkspaceError(
                "manifest",
                f"the collected artifacts are over {self.config.max_total_bytes} bytes across both reads",
            )
        # A timeout may still leave a checkpointed submission; anything the transport did
        # not return is recorded as a missing artifact, never invented locally.
        return found, candidates, missing

    def _materialize(self, host: Path, files: dict[str, bytes]) -> None:
        """Write collected bytes atomically under the canonical host directory."""
        from .workspace_env import check_relative_destination

        import tempfile

        for relative, data in files.items():
            target = check_relative_destination(host, relative)
            if self._fence is not None:
                # Belt and braces: the destination is already confined to agent_work, and
                # the fence refuses anything that resolves onto a trusted evaluator artifact.
                self._fence.refuse_write(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, temp_name = tempfile.mkstemp(prefix=".taic-", dir=str(target.parent))
            try:
                with os.fdopen(handle, "wb") as stream:
                    stream.write(data)
                os.replace(temp_name, target)
            except BaseException:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                raise


def _remote_evidence_allowed(relative: str) -> bool:
    """Whether a file named by remote notes may be imported into the canonical workspace.

    Self-check artifacts never may: a remote workspace has no self-check channel, and a
    remote-authored row must not reach the outer hang breaker through the evidence path.
    """
    parts = relative.split("/")
    if "self_checks.jsonl" in parts or relative == "self_checks.jsonl":
        return False
    if any(part == ".selfcheck" for part in parts):
        return False
    return True
