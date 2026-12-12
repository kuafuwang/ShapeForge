"""Recorded target resolution happens before every v2 resume assembly step.

All executions are scripted CPU fixtures.  The second target is installed only by the test
composition root; it is not a production target and provides no device/timing evidence.
"""

from __future__ import annotations

import json

import pytest

import taic.task_binding as task_binding_module
from taic import cli, prompts
from taic.orchestrator import RunStartError
from tests.support.fakes import FakeClient, make_usage
from tests.support.orchestrator import fake_eval, make_orch, run
from tests.support.resume import install_resume_target, mark_dead, ns, prepare_v2_resume, script_for
from tests.support.v2_specimen import V2_TASK, CallbackV2Evaluator, bind_v2


@pytest.mark.parametrize("target_id", ["apple-m4-max", "resume-metal-cpu"])
def test_prepare_resume_restores_the_recorded_target_before_binding(
    tmp_path, monkeypatch, target_id,
):
    """Two targets restore their own task/Track/prompt/evaluator, with byte-identical dry-run."""
    profile = install_resume_target(monkeypatch, tmp_path, target_id)
    evaluation_calls = []
    base_evaluate = fake_eval(evaluation_calls)

    def evaluate_for_target(*args, **kwargs):
        report = base_evaluate(*args, **kwargs)
        report.target_id = target_id
        return report

    original = make_orch(
        tmp_path, script_for(usage=make_usage(miss=100_000, out=50_000)), [],
        budget=0.15, max_rounds=3, max_repair=2,
        patience=20, evaluate_fn=evaluate_for_target, target_id=target_id,
    )
    run(original)
    run_dir = tmp_path / "run"
    mark_dead(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    expected_track = (config["track"]["track_id"], config["track"]["track_version"])
    before = {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in run_dir.rglob("*") if path.is_file()
    }
    evaluation_count = len(evaluation_calls)

    bind_calls = []
    real_bind = task_binding_module.bind_task

    def spy_bind(name, dtype, size, **kwargs):
        bind_calls.append((name, dtype, size, kwargs.get("target_id")))
        return real_bind(name, dtype, size, **kwargs)

    monkeypatch.setattr(task_binding_module, "bind_task", spy_bind)
    model_calls = []

    def no_model(messages, **kwargs):
        model_calls.append(messages)
        raise AssertionError("dry-run resume must not call a model")

    resumed, snapshot, report, _info, _budget = prepare_v2_resume(
        cli,
        ns(run_dir, dry_run=True, add_budget=5.0, target=None, track=None),
        client=FakeClient(no_model), evaluate_fn=evaluate_for_target,
        log=lambda _message: None,
    )

    assert bind_calls == [(V2_TASK, "fp16", "small", target_id)]
    assert resumed.target_id == target_id
    assert resumed.binding.target_id == target_id
    assert resumed.evaluator.binding.target_id == target_id
    assert (resumed.track_id, resumed.track_version) == expected_track
    assert (resumed.evaluator.binding.track_id, resumed.evaluator.binding.track_version) == expected_track
    assert profile.device_doc.read_text(encoding="utf-8") in resumed.system
    assert resumed.system == prompts.system_prompt_v2(
        resumed.binding, use_tools=resumed.cfg.use_tools, target_id=target_id,
    )
    assert snapshot.system == resumed.system
    assert report["dry_run"] is True
    assert model_calls == []
    assert len(evaluation_calls) == evaluation_count
    after = {
        str(path.relative_to(run_dir)): path.read_bytes()
        for path in run_dir.rglob("*") if path.is_file()
    }
    assert after == before
    assert not (run_dir / "resume.lock").exists()


def test_orchestrator_rejects_an_evaluator_from_another_target(tmp_path, monkeypatch):
    """The evaluator's binding must carry the same target as the task and prompt."""
    target_id = "resume-metal-cpu"
    install_resume_target(monkeypatch, tmp_path, target_id)
    binding = bind_v2(V2_TASK, "fp16", "small", target_id=target_id)
    wrong_evaluator = CallbackV2Evaluator(bind_v2(V2_TASK, "fp16", "small"), fake_eval([]))

    with pytest.raises(RunStartError, match="injected evaluator is target"):
        make_orch(
            tmp_path, script_for(), [], binding=binding, evaluator=wrong_evaluator,
            target_id=target_id,
        )


def test_resume_rejects_an_unknown_recorded_target_before_task_binding(tmp_path, monkeypatch):
    """An unknown target is a typed pre-assembly refusal, never an apple-m4-max fallback."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_config.json").write_text(json.dumps({
        "task_mode": "v2", "task": V2_TASK, "dtype": "fp16", "size": "small",
        "target": {"id": "target-that-is-not-registered"},
        "track": {"track_id": "msl-single", "track_version": 1, "delivery": "single_source"},
    }), encoding="utf-8")
    before = (run_dir / "run_config.json").read_bytes()
    bind_calls = []
    monkeypatch.setattr(
        task_binding_module, "bind_task",
        lambda *args, **kwargs: bind_calls.append((args, kwargs)),
    )

    with pytest.raises(cli.ResumeRefused, match="target-that-is-not-registered") as refusal:
        cli.prepare_resume(
            ns(run_dir, dry_run=True, target=None, track=None),
            client=FakeClient([]), log=lambda _message: None,
        )

    assert refusal.value.code == 5
    assert bind_calls == []
    assert (run_dir / "run_config.json").read_bytes() == before
    assert list(run_dir.iterdir()) == [run_dir / "run_config.json"]


@pytest.mark.parametrize(
    ("schema_version", "target_block"),
    [
        pytest.param(3, "__absent__", id="schema3-missing-target-block"),
        pytest.param(3, {}, id="schema3-empty-target-block"),
        pytest.param(3, {"id": ""}, id="schema3-empty-target-id"),
        pytest.param(3, None, id="schema3-null-target-block"),
        pytest.param(2, "__absent__", id="schema2-missing-target-block"),
    ],
)
def test_resume_rejects_a_current_record_without_target_id_instead_of_falling_back(
    tmp_path, monkeypatch, schema_version, target_block,
):
    """A schema>=2 run_config with no recorded target.id must refuse, never resume as apple-m4-max."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    document = {
        "schema_version": schema_version,
        "task_mode": "v2", "task": V2_TASK, "dtype": "fp16", "size": "small",
        "track": {"track_id": "msl-single", "track_version": 1, "delivery": "single_source"},
    }
    if target_block != "__absent__":
        document["target"] = target_block
    (run_dir / "run_config.json").write_text(json.dumps(document), encoding="utf-8")
    before = (run_dir / "run_config.json").read_bytes()
    bind_calls = []
    monkeypatch.setattr(
        task_binding_module, "bind_task",
        lambda *args, **kwargs: bind_calls.append((args, kwargs)),
    )

    with pytest.raises(cli.ResumeRefused, match="no recorded target.id") as refusal:
        cli.prepare_resume(
            ns(run_dir, dry_run=True, target=None, track=None),
            client=FakeClient([]), log=lambda _message: None,
        )

    assert refusal.value.code == 5
    assert bind_calls == []
    assert (run_dir / "run_config.json").read_bytes() == before


def test_a_historical_config_without_a_schema2_target_block_still_falls_back(tmp_path):
    """Unreadable or pre-schema-2 run_config documents keep the historical apple-m4-max fallback."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert cli._recorded_target(run_dir, None) == "apple-m4-max"

    (run_dir / "run_config.json").write_text("{not json", encoding="utf-8")
    assert cli._recorded_target(run_dir, None) == "apple-m4-max"

    (run_dir / "run_config.json").write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    assert cli._recorded_target(run_dir, None) == "apple-m4-max"

    # schema 1 (and unversioned) records predate the target block entirely.
    (run_dir / "run_config.json").write_text(json.dumps({"schema_version": 1, "task": V2_TASK}), encoding="utf-8")
    assert cli._recorded_target(run_dir, None) == "apple-m4-max"

    (run_dir / "run_config.json").write_text(json.dumps({
        "task_mode": "v2",
        "track": {"track_id": "msl-single", "track_version": 1, "delivery": "single_source"},
    }), encoding="utf-8")
    assert cli._recorded_target(run_dir, None) == "apple-m4-max"
