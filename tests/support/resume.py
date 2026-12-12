"""Reusable resume/CLI helpers shared by tests."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .fakes import make_response, make_usage
from .orchestrator import KERNEL, code
from .v2_specimen import CallbackV2Evaluator, bind_v2


def ns(run_dir: Path, **kw) -> argparse.Namespace:
    """@brief 造一个覆盖 ``taic resume`` 全部命令行参数的命名空间，默认值取“什么都不改”。

    @param run_dir 运行目录。
    @param kw 需要覆盖的字段，例如 ``add_budget`` 或 ``max_rounds``。
    @return 填好默认值再叠加 ``kw`` 的 ``argparse.Namespace``。
    """
    base = dict(run_dir=str(run_dir), add_budget=None, budget=None, dry_run=False, who="cli", config=None, preset=None, model=None, branches=None, max_rounds=None,
                effort=None, no_tools=False, profile_best=False, profile_poor=False, plan_mix=False, init_samples=None, patience=None,
                lift_count_limits=False, accept_cost_gap=False)
    base.update(kw)
    return argparse.Namespace(**base)

def prepare_v2_resume(cli, args, **kwargs):
    """Inject a real v2 executor into the production resume path for current run directories."""
    from dataclasses import replace

    config_path = Path(args.run_dir) / "run_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if config.get("task_mode") == "v2":
        if kwargs.get("evaluate_fn") is not None and kwargs.get("evaluator") is None:
            target_id = str((config.get("target") or {}).get("id") or "apple-m4-max")
            binding = bind_v2(config["task"], config["dtype"], config.get("size", "paper"), target_id=target_id)
            track = config.get("track") or {}
            if track:
                binding = replace(binding, track_id=track["track_id"], track_version=track["track_version"])
            kwargs["evaluator"] = CallbackV2Evaluator(binding, kwargs["evaluate_fn"])
    prepared = cli.prepare_resume(args, **kwargs)
    if config.get("task_mode") == "v2" and hasattr(kwargs.get("client"), "script"):
        from taic.kernel_agent import agent_for_script

        prepared[0].agent_runner = agent_for_script(kwargs["client"].script, KERNEL)
    return prepared


def install_resume_target(monkeypatch, root: Path, target_id: str):
    """Install a second Metal-profile target through the test composition root only.

    This is a CPU resume fixture, not a new production target or device claim.  The real backend
    registry still resolves ``metal``; only the target profile and its prompt documents are scoped
    to this test.  The production lowering guard is bypassed solely for this non-device fixture.
    """
    if target_id == "apple-m4-max":
        from tcenv.target import load_target

        return load_target(target_id)
    from dataclasses import replace

    import taic.target as taic_target
    import taic.orchestrator as orchestrator
    import tcenv.target as target_module

    original_load = target_module.load_target
    original_require_profile = orchestrator.require_target_profile
    profile_root = root / "targets" / target_id
    profile_root.mkdir(parents=True)
    marker = f"CPU-only resume target: {target_id}\n"
    (profile_root / "device.md").write_text(marker, encoding="utf-8")
    (profile_root / "experience.md").write_text("simulated resume fixture; no device evidence\n", encoding="utf-8")
    profile = replace(
        original_load("apple-m4-max"), id=target_id, root=profile_root,
        display_name=marker.strip(),
    )

    def load_for_test(requested=None):
        if (requested or "apple-m4-max") == target_id:
            return profile
        return original_load(requested)

    def require_profile_for_test(backend_id, requested_target):
        if requested_target == target_id:
            return ()
        return original_require_profile(backend_id, requested_target)

    monkeypatch.setattr(target_module, "load_target", load_for_test)
    monkeypatch.setattr(taic_target, "load_target", load_for_test)
    monkeypatch.setattr(orchestrator, "require_target_profile", require_profile_for_test)
    return profile


def script_for(counter: dict | None = None, usage=None):
    """@brief 造一个内容驱动的脚本化模型：答复只取决于提示词，与调用顺序无关。

    @param counter 可选的计数器字典；置 ``kill_at`` 后在第 N 次调用里抛出 ``SystemExit`` 模拟进程被杀。
    @param usage 可选的用量对象，未给时用 ``make_usage()``。
    @return 接收消息列表的 ``route`` 函数，供假客户端调用。
    """
    pat = {"A": ["status=compile_error", "speed=1.4"], "B": ["speed=1.2"], "C": ["status=incorrect", "status=incorrect", "status=incorrect"]}

    def route(messages, **kw):
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
            if counter.get("kill_at") == counter["n"]:
                raise SystemExit("killed")
        u = usage or make_usage()
        last = messages[-1]["content"]
        if "Translate this Triton kernel" in last:
            return make_response(code("speed=1.0"), usage=u)
        if "Diagnose the dominant bottleneck" in last:
            rnd = max([int(m) for m in re.findall(r"^- round (\d+):", last, re.M)] or [0]) + 1  # distinct plan titles in every round
            plans = [{"title": f"{t}{rnd}", "change": f"do {t}"} for t in "ABC"]
            return make_response("```json\n" + json.dumps({"bottleneck": "m", "analysis": "a", "plans": plans}) + "\n```", usage=u)
        if "Implement exactly this optimization plan" in last:
            title = re.search(r"\*\*(.+?)\*\*", last).group(1)
            return make_response(code(f"{pat[title[0]][0]} // {title}"), usage=u)
        if "evaluation of your kernel failed" in last:
            title = re.search(r"\*\*(\w\d+)\*\*", messages[1]["content"]).group(1)
            n = int(re.search(r"repair attempt (\d+)/", last).group(1))
            seq = pat[title[0]]
            return make_response(code(f"{seq[min(n, len(seq) - 1)]} // {title}"), usage=u)
        raise AssertionError(last[:80])

    return route

def mark_dead(run_dir: Path) -> None:
    """@brief 让测试进程扮演被杀的进程：改掉 ``state.json`` 里的 pid，使下一个进程看到它已死。

    @param run_dir 运行目录，其中的 ``state.json`` 会被重写。
    """
    st = json.loads((run_dir / "state.json").read_text())
    st["pid"] = 2**22 + 4242
    (run_dir / "state.json").write_text(json.dumps(st))
