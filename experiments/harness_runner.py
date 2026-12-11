"""Controlled harness experiments: inspectable dry-run first, explicit live execution later."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from taic.harness_experiment import ExperimentError, collect_arm, materialize_arm, plan_cells, read_plan, summarize_result, toml_document
from tcenv.schema import write_json_atomic


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)


def _cell_id(seed: int, arm: str, ordinal: int) -> str:
    return f"seed-{seed}-pair-{ordinal}-{arm}"


def build_cells(plan: dict, *, out_dir: Path, repo: Path) -> list[dict]:
    """Build deterministic AB/BA pairs. This creates directories, never starts a model or GPU."""
    plan = read_plan(plan)
    out_dir = Path(out_dir)
    repo = Path(repo)
    out_resolved = out_dir.resolve()
    repo_resolved = repo.resolve()
    try:
        relative = out_resolved.relative_to(repo_resolved)
    except ValueError as exc:
        raise ExperimentError("experiment worktrees must stay inside the repository") from exc
    if not relative.parts or relative.parts[0] != "runs":
        raise ExperimentError("experiment worktrees must be created under runs/")
    base = plan["base_commit"]
    if not base:
        raise ExperimentError("an executable plan needs an explicit base_commit")
    _git(repo, "cat-file", "-e", f"{base}^{{commit}}")
    patch = out_dir / "treatment.patch"
    if plan["change_sha256"]:
        if not patch.is_file() or hashlib.sha256(patch.read_bytes()).hexdigest() != plan["change_sha256"]:
            raise ExperimentError("the treatment patch is missing or differs from the plan")
    cells = []
    previous = out_dir / "cells.json"
    if previous.is_file():
        old = json.loads(previous.read_text(encoding="utf-8"))
        if old.get("experiment_id") == plan["experiment_id"] and isinstance(old.get("cells"), list):
            return old["cells"]
    for index, identity in enumerate(plan_cells(plan)):
        seed = identity["seed"]
        for arm in (("control", "treatment") if index % 2 == 0 else ("treatment", "control")):
            cell = _cell_id(seed, arm, index)
            worktree = out_dir / "worktrees" / cell
            run_dir = out_dir / "runs" / cell
            config = out_dir / "configs" / f"{cell}.toml"
            raw_config = out_dir / "configs" / f"{cell}.json"
            if worktree.exists() and not (worktree / ".git").exists() or run_dir.exists() and any(run_dir.iterdir()):
                raise ExperimentError(f"refusing to overwrite existing experiment cell {cell}")
            worktree.parent.mkdir(parents=True, exist_ok=True)
            config.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not worktree.exists():
                    _git(repo, "worktree", "add", "--detach", str(worktree), base)
                if arm == "treatment" and subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=worktree, capture_output=True, text=True).returncode != 0:
                    applied = subprocess.run(["git", "apply", str(patch)], cwd=worktree, capture_output=True, text=True)
                    if applied.returncode:
                        raise ExperimentError(f"treatment patch does not apply at {base}: {applied.stderr or applied.stdout}")
                verify_cell_import(worktree)
                material = materialize_arm(plan, arm, seed)
                config.write_text(toml_document(material["raw"]), encoding="utf-8")
                write_json_atomic(raw_config, material["raw"])
            except Exception:
                if worktree.exists():
                    subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=repo, capture_output=True)
                raise
            cells.append({"cell": cell, "seed": seed, "arm": arm, "pair_index": identity["pair_index"], "repetition": identity["repetition"], "order": identity["order"], "worktree": str(worktree), "run_dir": str(run_dir), "config": str(config), "raw_config": str(raw_config), "base_commit": base, **material})
    write_json_atomic(out_dir / "cells.json", {"schema_version": 1, "experiment_id": plan["experiment_id"], "cells": cells})
    return cells


def dry_run(plan: dict, *, out_dir: Path, repo: Path) -> dict:
    cells = build_cells(plan, out_dir=out_dir, repo=repo)
    return {"schema_version": 1, "experiment_id": plan["experiment_id"], "executed": False, "authorization": plan["authorization"], "cells": cells, "total_budget_cap_usd": plan["max_total_budget_usd"]}


def _live_run_one(task, dtype, size, run_dir, *, config_path, worktree: Path, **kwargs):
    """Use the cell interpreter, so treatment and control import different source trees."""
    from tcenv.children import forget, kill_group, popen_group
    from types import SimpleNamespace

    request = {
        "task": task,
        "dtype": dtype,
        "size": size,
        "run_dir": str(run_dir),
        "config": config_path,
        "target_id": kwargs.get("target_id") or "apple-m4-max",
        "seed": kwargs["seed"],
        "track_id": kwargs.get("track_id") or "msl-single",
        "track_version": kwargs.get("track_version"),
        "overrides": {key: value for key, value in kwargs.items() if key in {"budget", "branches", "max_rounds"}},
    }
    request_path = Path(run_dir).parent / "requests" / f"{Path(run_dir).name}.json"
    request_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(request_path, request)
    proc = popen_group([worktree / ".venv" / "bin" / "python" if (worktree / ".venv" / "bin" / "python").is_file() else __import__("sys").executable, "-m", "experiments.harness_cell", str(request_path)], cwd=worktree, env={**dict(__import__("os").environ), "PYTHONPATH": str(worktree)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = proc.communicate()
    finally:
        kill_group(proc)
        forget(proc)
    result_path = Path(run_dir) / "cell_result.json"
    if proc.returncode or not result_path.is_file():
        raise ExperimentError("experiment cell failed: " + (stderr or stdout)[-2000:])
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    return SimpleNamespace(spent_usd=payload["spent_usd"], stop_reason=payload["stop_reason"], run_seed=payload["run_seed"])


def _decisions_dir(plan: dict, out_dir: Path, repo: Path) -> Path:
    """@brief 把实验事件写回源 run 目录，同时拒绝 source.run_id 的路径穿越。"""
    source_run = str((plan.get("acceptance_spec", {}).get("source") or {}).get("run_id") or "").replace("\\", "/")
    if not source_run:
        return Path(out_dir)
    rel = Path(source_run)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ExperimentError("experiment source run must stay under runs/")
    root = (Path(repo) / "runs").resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise ExperimentError("experiment source run must stay under runs/")
    return target


def _recovered_cell_spend(plan: dict, cell: dict) -> float | int | None:
    """Validate a completed child left behind by an interrupted outer process.

    ``None`` means that the cell has no output and is safe to start.  Any non-empty
    directory that cannot be validated needs human inspection; in particular, this
    function never removes output or falls back to launching the cell again.
    """
    run_dir = Path(cell["run_dir"])
    try:
        if not run_dir.exists():
            return None
        if not run_dir.is_dir():
            raise ExperimentError("run_dir is not a directory")
        if not any(run_dir.iterdir()):
            return None
        result_path = run_dir / "result.json"
        cell_result_path = run_dir / "cell_result.json"
        if not result_path.is_file() or not cell_result_path.is_file():
            raise ExperimentError("partial child artifacts: result.json and cell_result.json are both required")
        collected = collect_arm(
            plan,
            run_dir,
            cell["arm"],
            pair_index=cell.get("pair_index"),
            repetition=cell.get("repetition"),
            order=cell.get("order"),
        )
        payload = json.loads(cell_result_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ExperimentError("cell_result.json must be an object")
        spent = payload.get("spent_usd")
        collected_spent = collected.get("spent_usd") if isinstance(collected, dict) else None
        for label, value in (("cell_result", spent), ("collected arm", collected_spent)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ExperimentError(f"{label} has no finite nonnegative spent_usd")
        tolerance = max(0.01, abs(float(collected_spent)) * 0.01)
        if abs(float(spent) - float(collected_spent)) > tolerance:
            raise ExperimentError("cell_result spent_usd does not match the collected arm")
        run_seed = payload.get("run_seed")
        if isinstance(run_seed, bool) or run_seed != cell["seed"]:
            raise ExperimentError("cell_result run_seed differs from the planned seed")
        return spent
    except Exception as exc:  # noqa: BLE001 - all damaged prior output fails closed
        detail = f"{type(exc).__name__}: {exc}"[:1000]
        raise ExperimentError(f"needs-inspection: cannot recover experiment cell {cell['cell']}: {detail}") from exc


def execute_plan(plan: dict, *, out_dir: Path, repo: Path, allow_spend: bool = False, allow_gpu: bool = False, approved_by: str = "", runner=None) -> dict:
    """Run only an explicitly authorized plan. The default dry-run never reaches this function."""
    plan = read_plan(plan)
    if plan["status"] != "authorized" or not allow_spend or not allow_gpu or approved_by.strip() in {"", "cli"}:
        raise ExperimentError("live execution needs an authorized plan, --allow-spend, --allow-gpu and a named --by")
    cells = build_cells(plan, out_dir=out_dir, repo=repo)
    if runner is None:
        runner = _live_run_one
    from .common import experiment_commitment, fits_cap
    previous_rows = []
    previous = out_dir / "execution.json"
    if previous.is_file():
        old = json.loads(previous.read_text(encoding="utf-8"))
        if old.get("experiment_id") == plan["experiment_id"]:
            previous_rows = [row for row in old.get("cells", []) if isinstance(row, dict)]
    records = []
    for row in previous_rows:
        if row.get("status") != "completed":
            continue
        try:
            # 旧 runner 会把跑完但汇总不出本臂证据的 cell（例如 no_valid_initial_kernel）
            # 标成 completed；resume 若照单全收，聚合阶段才发现，而这行又会被跳过永远不重跑。
            # 加载时重新收集一次，收不出来就降级为 failed，交由下方的 fail-closed 恢复路径处理。
            collect_arm(
                plan,
                Path(row["run_dir"]),
                row["arm"],
                pair_index=row.get("pair_index"),
                repetition=row.get("repetition"),
                order=row.get("order"),
            )
        except Exception as exc:  # noqa: BLE001 - 任何校验失败都不能继续当 completed
            records.append({**row, "status": "failed", "error": f"previously completed cell is not collectable: {type(exc).__name__}: {exc}"[:2000]})
        else:
            records.append(row)
    done = {row["cell"] for row in records if row.get("status") == "completed"}

    def persist_execution() -> None:
        write_json_atomic(previous, {"schema_version": 1, "experiment_id": plan["experiment_id"], "cells": records})

    for cell in cells:
        if cell["cell"] in done:
            continue
        prior = [row for row in previous_rows if row.get("cell") == cell["cell"] and row.get("status") != "completed"]
        attempt = len(prior) + 1
        base = {**cell, "attempt": attempt}
        if prior:
            base["previous_attempts"] = prior
        commitment = experiment_commitment(out_dir)
        if not fits_cap(commitment, plan["budget_per_arm_usd"], plan["max_total_budget_usd"]):
            records.append({**base, "status": "over_cap"})
            persist_execution()
            continue
        recovered_spent = _recovered_cell_spend(plan, cell)
        if recovered_spent is not None:
            records.append({**base, "status": "completed", "spent_usd": recovered_spent, "recovered": True})
            persist_execution()
            continue
        raw_path = Path(cell["config"])
        run_dir = Path(cell["run_dir"])
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
        record_index = len(records)
        records.append({**base, "status": "running"})
        persist_execution()
        try:
            args = dict(cell["run_args"])
            task, dtype, size = args.pop("task"), args.pop("dtype"), args.pop("size")
            result = runner(task, dtype, size, run_dir, config_path=str(raw_path), log=lambda _message: None, worktree=Path(cell["worktree"]), **args)
        except Exception as exc:  # noqa: BLE001 - keep the failed cell for inspection and resume
            records[record_index] = {**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:2000]}
        else:
            try:
                # completed 必须意味着“本臂证据可汇总”。cell 进程退出码为 0 只代表
                # RunResult 落盘；像 no_valid_initial_kernel 这样的 run 收不出证据，
                # 这里直接标 failed，而不是留到聚合阶段才炸、还因 completed 被跳过。
                collect_arm(
                    plan,
                    run_dir,
                    cell["arm"],
                    pair_index=cell.get("pair_index"),
                    repetition=cell.get("repetition"),
                    order=cell.get("order"),
                )
            except Exception as exc:  # noqa: BLE001 - keep the failed cell for inspection and resume
                records[record_index] = {**base, "status": "failed", "error": f"uncollectable arm: {type(exc).__name__}: {exc}"[:2000]}
            else:
                records[record_index] = {**base, "status": "completed", "spent_usd": result.spent_usd}
        # BaseException bypasses the failed-cell path, leaving the durable running row.
        persist_execution()
    grouped = {}
    for cell in records:
        grouped.setdefault(cell["arm"], []).append(cell)
    if any(cell["status"] != "completed" for cells in grouped.values() for cell in cells):
        return {"schema_version": 1, "experiment_id": plan["experiment_id"], "status": "inconclusive", "cells": records}
    result = {"schema_version": 1, "plan": plan}
    for arm, items in grouped.items():
        measurements = [collect_arm(plan, Path(cell["run_dir"]), arm, pair_index=cell.get("pair_index"), repetition=cell.get("repetition"), order=cell.get("order")) for cell in items]
        # Combining must not take the first cell's identity and hide drift in a later cell.
        first_identity = measurements[0].get("execution_identity")
        if any(item.get("execution_identity") != first_identity for item in measurements[1:]):
            raise ExperimentError(f"{arm} cells do not share one execution_identity")
        combined = {key: value for key, value in measurements[0].items() if key not in {"seeds", "repetitions"} and not (isinstance(value, dict) and "samples" in value)}
        combined["seeds"] = plan["seeds"]
        combined["repetitions"] = plan["repetitions"]
        combined["unavailable_metrics"] = [
            entry for item in measurements for entry in item.get("unavailable_metrics", [])
        ]
        combined["spent_usd"] = sum(row["spent_usd"] for row in measurements)
        combined["session_cost_usd"] = round(sum(float(row.get("session_cost_usd") or 0.0) for row in measurements), 6)
        combined["non_session_cost_usd"] = round(sum(float(row.get("non_session_cost_usd") or 0.0) for row in measurements), 6)
        combined["model_totals"] = [row for item in measurements for row in item.get("model_totals") or []]
        combined["run_digests"] = [run_digest for item in measurements for run_digest in item.get("run_digests") or []]
        measured = []
        for item in measurements:
            for key, value in item.items():
                if isinstance(value, dict) and "samples" in value and key not in measured:
                    measured.append(key)
        for key in measured:
            rows = [item[key] for item in measurements if isinstance(item.get(key), dict) and "samples" in item[key]]
            combined[key] = {
                **rows[0],
                "samples": [sample for row in rows for sample in row["samples"]],
                "run_digests": [run_digest for row in rows for run_digest in row["run_digests"]],
                "cells": [cell for row in rows for cell in row["cells"]],
            }
        result[arm] = combined
    from taic.harness_experiment import METRICS
    for metric in METRICS:
        if any(metric in result[arm] for arm in ("control", "treatment")) and not all(metric in result[arm] for arm in ("control", "treatment")):
            raise ExperimentError(f"paired metric {metric} is missing from one arm")
    summary = summarize_result(result)
    write_json_atomic(out_dir / "result.json", result)
    decisions_dir = _decisions_dir(plan, out_dir, repo)
    decisions_dir.mkdir(parents=True, exist_ok=True)
    event = {
        "event": "experiment_result", "experiment_id": plan["experiment_id"],
        "proposal_key": plan["proposal_key"], "spec_sha256": plan["spec_sha256"],
        "change_sha256": plan["change_sha256"], "spent_usd": sum(float(result[arm]["spent_usd"]) for arm in ("control", "treatment")),
        "result_path": str(out_dir / "result.json"), "t": time.time(),
    }
    with (decisions_dir / "harness_decisions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return {"schema_version": 1, "experiment_id": plan["experiment_id"], "status": summary["effect"]["status"], "cells": records, "result": result, "summary": summary}


def verify_cell_import(worktree: Path) -> None:
    """@brief 静态检查 cell 的源码树，绝不 import 不可信 worktree。

    dry-run 不能为了验证导入路径而执行 sitecustomize、taic 初始化或测试插件。
    真正的导入由获授权后的 cell 进程完成。
    """
    init = worktree / "taic" / "__init__.py"
    if init.is_symlink() or not init.is_file():
        raise ExperimentError("the cell does not contain its own taic package")
