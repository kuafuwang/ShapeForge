"""D1: a CPU-only second backend traverses TAIC v2 composition without Metal imports."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from taic.llm import LLMConfig, SearchConfig
from taic.orchestrator import Candidate, Orchestrator, RunResult
from taic.v2_evaluation import V2LocalEvaluator
from tcenv.contract_errors import UnsupportedContractCapability
from tcenv.evaluation import EvaluationUnavailable
from tcenv.evaluate import EvalReport

from ..support.fakes import FakeClient
from ..support.npu_sim.taic_v2 import (
    SIM_SOURCE,
    SIM_TRACK_ID,
    SIM_TRACK_VERSION,
    SimulatedV2SubmissionOperations,
    install_simulated_v2_target,
)
from ..support.resume import ns
from ..support.v2_specimen import V2_TASK, bind_v2


class _BlockMetalImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tcenv.backends.metal" or fullname.startswith("tcenv.backends.metal."):
            raise AssertionError(f"second-backend public path imported {fullname}")
        return None


@pytest.fixture
def no_metal_imports(monkeypatch):
    before = set(sys.modules)
    monkeypatch.setattr(sys, "meta_path", [_BlockMetalImports(), *sys.meta_path])
    yield
    imported = {
        name for name in set(sys.modules) - before
        if name == "tcenv.backends.metal" or name.startswith("tcenv.backends.metal.")
    }
    assert imported == set()


def _configs():
    llm = LLMConfig(
        base_url="http://x", api_key="sk-test-0123456789abcdef", model="fake",
        reasoning_effort="off", use_tools=False, truncation_retry=False,
    )
    search = SearchConfig(
        budget_usd=1.0, max_rounds=1, max_repair_tries=0, eval_reps=3,
        kernel_agent="pi", stop_at_roofline=False, abi_guard=False,
        target_note=False, rich_history=False, status_lines=False, plan_ledger=False,
    )
    return llm, search


def _new_orch(tmp_path: Path, target_id: str, *, allow_simulated: bool = True):
    binding = bind_v2(V2_TASK, "fp16", "small", target_id=target_id)
    binding = replace(binding, track_id=SIM_TRACK_ID, track_version=SIM_TRACK_VERSION)
    evaluator = V2LocalEvaluator(binding)
    llm, search = _configs()
    model_calls = []

    def no_model(messages, **kwargs):
        model_calls.append(messages)
        raise AssertionError("this offline composition test must not call a model")

    orch = Orchestrator(
        V2_TASK, "fp16", "small", llm, search, run_dir=tmp_path / "run",
        client=FakeClient(no_model), binding=binding, evaluator=evaluator,
        target_id=target_id, log=lambda _message: None, seed=123,
        allow_simulated=allow_simulated,
    )
    return orch, evaluator, model_calls


def test_second_backend_preflight_formal_selfcheck_and_simulated_confirmation(
    tmp_path, monkeypatch, no_metal_imports,
):
    profile, backend = install_simulated_v2_target(monkeypatch, tmp_path, queue_depth=2)
    orch, evaluator, model_calls = _new_orch(tmp_path, profile.id)
    config = json.loads((orch.run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["target"]["backend"] == "sim-npu"
    assert (config["track"]["track_id"], config["track"]["track_version"]) == (
        SIM_TRACK_ID, SIM_TRACK_VERSION,
    )
    assert "SIMULATED CPU TEST BACKEND" in orch.system
    assert model_calls == []

    request = orch._evaluation_request(SIM_SOURCE, mode="full", seed=7, reps=3, label="sim")
    formal = evaluator.formal(request)
    report = EvalReport.from_json(formal.report)
    assert report.status == "ok"
    assert report.build["build_kind"] == "simulator"
    assert report.speedup is None and report.candidate_us is None
    assert report.benchmark == {"simulated": True, "timing_available": False}
    assert formal.provenance.measurement_kind == "simulated"
    assert formal.provenance.publication_allowed is False
    assert formal.provenance.device_id == backend.instance_id != profile.id
    with pytest.raises(EvaluationUnavailable, match="simulated evaluation") as refused:
        orch._check_publication(formal)
    assert refused.value.code == "simulated_result"

    quick_request = replace(request, kind="selfcheck", request_id="sim-selfcheck", mode="quick")
    quick = evaluator.selfcheck(quick_request)
    timed_request = replace(request, kind="selfcheck", request_id="sim-timed", mode="timed")
    timed = evaluator.selfcheck(timed_request)
    assert quick.provenance.measurement_kind == timed.provenance.measurement_kind == "simulated"
    assert quick.report["speedup"] is None and timed.report["speedup"] is None

    # A genuinely different resource rule reaches this backend; there is no Metal limit fallback.
    rejected = evaluator.formal(
        orch._evaluation_request(SIM_SOURCE.replace("queue=1", "queue=3"), mode="full", seed=7, reps=3, label="too-deep")
    )
    assert rejected.report.status == "rejected"
    assert rejected.report.stage == "resource"
    assert "exceeds target limit 2" in rejected.report.message
    assert ("v2_preflight", profile.id) in backend.calls

    expected = evaluator.confirmation_expected(
        task=V2_TASK, dtype="fp16", size="small", target_id=profile.id, source=SIM_SOURCE,
    )
    assert expected["simulated"] is True
    assert expected["publication_allowed"] is False
    with pytest.raises(UnsupportedContractCapability, match="cannot.*activate"):
        orch.v2_operations.activation_expectation()

    orch.best = Candidate(idx=0, label="sim", source=SIM_SOURCE, report=report)
    result = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    asyncio.run(orch._confirm_v2(result))
    assert ("v2_confirm", profile.id) in backend.calls
    assert result.confirmed_status == "simulated_result"
    assert result.confirmed_speedup is None and result.confirmed_values == []
    assert result.confirmations[0]["search_speedup"] is None
    sidecar = json.loads(next((orch.run_dir / "confirmations").glob("*.json")).read_text(encoding="utf-8"))
    assert sidecar["simulated"] is True
    assert sidecar["fresh_confirmation"] is False
    assert sidecar["confirmation_report"]["speedup"] is None
    assert sidecar["publication_allowed"] is False
    assert model_calls == []


def test_interface_only_simulated_track_is_not_production_available(tmp_path, monkeypatch, no_metal_imports):
    profile, _backend = install_simulated_v2_target(monkeypatch, tmp_path)
    from taic.orchestrator import RunStartError

    with pytest.raises(RunStartError, match="interface_only"):
        _new_orch(tmp_path, profile.id, allow_simulated=False)


@pytest.mark.parametrize("bad_speedup", [None, float("nan"), 0.0, -1.5, "fast"])
def test_confirmed_sidecar_without_a_finite_positive_speedup_is_not_a_confirmation(
    tmp_path, monkeypatch, no_metal_imports, bad_speedup,
):
    """@brief sidecar 报 confirmed 却拿不出有限正数加速比：不算确认，收尾日志也不会格式化崩溃。"""
    profile, _backend = install_simulated_v2_target(monkeypatch, tmp_path)
    orch, evaluator, model_calls = _new_orch(tmp_path, profile.id)
    request = orch._evaluation_request(SIM_SOURCE, mode="full", seed=7, reps=3, label="sim")
    report = EvalReport.from_json(evaluator.formal(request).report)
    orch.best = Candidate(idx=0, label="sim", source=SIM_SOURCE, report=report)

    def confirmed_without_speedup(*_args, **_kwargs):
        return {
            "schema_id": "tcenv.portfolio.subject-confirmation.1",
            "instance_key": "fp16/small/benchmark",
            "status": "confirmed",
            "reason": None,
            "identity": {"kind": "match"},
            "coverage_kind": "tune_confirmation",
            "confirmation_seed": 11,
            "confirmation_report": {"speedup": bad_speedup, "candidate_us": None, "baseline_us": {}},
        }

    monkeypatch.setattr(orch.v2_operations, "confirm", confirmed_without_speedup)
    result = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    asyncio.run(orch._confirm_v2(result))
    assert result.confirmed_status == "timing_uncertain"
    assert result.confirmed_speedup is None and result.confirmed_values == []
    assert result.confirmations[0]["status"] == "timing_uncertain"
    assert orch._confirm_winner is None
    assert model_calls == []


def test_confirmed_sidecar_with_a_finite_positive_speedup_still_confirms(
    tmp_path, monkeypatch, no_metal_imports,
):
    """@brief 确认守护只拦缺失/非法加速比；合法的 confirmed 仍照常记 confirmed_status=ok。"""
    profile, _backend = install_simulated_v2_target(monkeypatch, tmp_path)
    orch, evaluator, _model_calls = _new_orch(tmp_path, profile.id)
    request = orch._evaluation_request(SIM_SOURCE, mode="full", seed=7, reps=3, label="sim")
    report = EvalReport.from_json(evaluator.formal(request).report)
    orch.best = Candidate(idx=0, label="sim", source=SIM_SOURCE, report=report)

    def confirmed_with_speedup(*_args, **_kwargs):
        return {
            "schema_id": "tcenv.portfolio.subject-confirmation.1",
            "instance_key": "fp16/small/benchmark",
            "status": "confirmed",
            "reason": None,
            "identity": {"kind": "match"},
            "coverage_kind": "tune_confirmation",
            "confirmation_seed": 11,
            "confirmation_report": {"speedup": 1.25, "candidate_us": 80.0, "baseline_us": {"mlx": 100.0}},
        }

    monkeypatch.setattr(orch.v2_operations, "confirm", confirmed_with_speedup)
    result = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    asyncio.run(orch._confirm_v2(result))
    assert result.confirmed_status == "ok"
    assert result.confirmed_speedup == 1.25 and result.confirmed_values == [1.25]
    assert result.candidate_us == 80.0 and result.baseline_us == {"mlx": 100.0}
    assert orch._confirm_winner is orch.best


def test_simulated_resume_finishes_without_a_billed_generation_session(
    tmp_path, monkeypatch, no_metal_imports,
):
    """@brief 模拟运行续跑拿不到实测种子，不许先开一场计费的初始生成再被评测拒绝。"""
    from types import SimpleNamespace

    profile, _backend = install_simulated_v2_target(monkeypatch, tmp_path)
    orch, _evaluator, model_calls = _new_orch(tmp_path, profile.id)
    orch.search = replace(orch.search, max_rounds=5)
    orch.best = None  # restore() drops the persisted simulator report; there is no seed
    generation_calls = []

    async def _no_generation():
        generation_calls.append("initial_generation")

    monkeypatch.setattr(orch, "_initial_generation", _no_generation)

    res = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    orch._resume = SimpleNamespace(rounds_done=3, search_finished=True, next_round=3, stagnant=0, partial=None)
    asyncio.run(orch._search_resumed(res))
    assert res.stop_reason == "resumed_for_confirmation"
    assert generation_calls == [] and model_calls == []

    res = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    orch._resume = SimpleNamespace(rounds_done=5, search_finished=True, next_round=5, stagnant=0, partial=None)
    asyncio.run(orch._search_resumed(res))
    assert res.stop_reason == "max_rounds"
    assert generation_calls == [] and model_calls == []

    res = RunResult(str(orch.run_dir), V2_TASK, "fp16", "small", "fake")
    orch._resume = SimpleNamespace(rounds_done=1, search_finished=False, next_round=1, stagnant=0, partial=None)
    asyncio.run(orch._search_resumed(res))
    assert res.stop_reason == "no_valid_initial_kernel"
    assert generation_calls == [] and model_calls == []


def test_physical_instance_fields_change_the_local_epoch_without_touching_legacy_metal(
    tmp_path, monkeypatch, no_metal_imports,
):
    profile, backend = install_simulated_v2_target(monkeypatch, tmp_path)
    orch, evaluator, _ = _new_orch(tmp_path, profile.id)
    request = orch._evaluation_request(SIM_SOURCE, mode="quick", seed=7, reps=1, label="identity")
    baseline = evaluator._provenance(request)
    assert baseline.device_id == backend.instance_id

    from taic.backend_tracks import load_backend_track_registry

    clone = type(backend)(
        backend.track_registry_path(), instance_id=backend.instance_id,
        resource_generation="2",
    )
    changed = SimulatedV2SubmissionOperations(
        clone, load_backend_track_registry(clone).get(SIM_TRACK_ID, version=SIM_TRACK_VERSION),
    )
    changed_evaluator = V2LocalEvaluator(evaluator.binding, operations=changed)
    perturbed = changed_evaluator._provenance(request)
    assert perturbed.epoch != baseline.epoch
    assert perturbed.target_id == baseline.target_id == profile.id
    assert perturbed.device_id == baseline.device_id

    # The existing Metal operation keeps its historical target alias and exact old epoch fields.
    from tcenv.device_identity import LocalDeviceIdentity

    legacy = LocalDeviceIdentity.legacy_target("apple-m4-max")
    assert legacy.device_id == "apple-m4-max"
    assert legacy.epoch_document() == {}


@pytest.mark.parametrize("target_id", ["sim-npu-resume-a", "sim-npu-resume-b"])
def test_second_backend_dry_run_resume_restores_frozen_selection_without_writes(
    tmp_path, monkeypatch, no_metal_imports, target_id,
):
    profile, backend = install_simulated_v2_target(monkeypatch, tmp_path, target_id)
    orch, _evaluator, model_calls = _new_orch(tmp_path, profile.id)
    simulated = _evaluator.formal(
        orch._evaluation_request(SIM_SOURCE, mode="quick", seed=7, reps=1, label="resume-sim")
    )
    orch.best = Candidate(
        idx=0, label="resume-sim", source=SIM_SOURCE,
        report=EvalReport.from_json(simulated.report),
    )
    orch.candidates.append(orch.best)
    orch._finish(RunResult(
        str(orch.run_dir), V2_TASK, "fp16", "small", "fake", stop_reason="budget_exhausted",
    ))
    run_dir = orch.run_dir
    result_doc = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    state_doc = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert result_doc["best_speedup"] is None
    assert result_doc.get("search_seed_speedup") is None
    assert state_doc["best_speedup"] is None
    assert state_doc["search_seed_speedup"] is None
    assert all(item["speedup"] is None for item in result_doc["candidates"])
    before = {str(path.relative_to(run_dir)): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}

    from taic import cli

    resumed, snapshot, report, _info, _budget = cli.prepare_resume(
        ns(run_dir, dry_run=True, add_budget=2.0, target=None, track=None),
        client=FakeClient(lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("no model"))),
        log=lambda _message: None,
    )

    assert report["dry_run"] is True
    assert resumed.target_id == profile.id
    assert resumed.target.backend == "sim-npu"
    assert resumed.best is None
    assert resumed.cache == {}
    assert (resumed.track_id, resumed.track_version) == (SIM_TRACK_ID, SIM_TRACK_VERSION)
    assert resumed.evaluator.binding.target_id == profile.id
    assert resumed.evaluator.v2_operations.track_id == SIM_TRACK_ID
    assert snapshot.system == resumed.system == orch.system
    after = {str(path.relative_to(run_dir)): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    assert after == before
    assert model_calls == []
    assert not (run_dir / "resume.lock").exists()
