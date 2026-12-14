"""``taic otel`` projects a transcript to OTLP JSON. It does not run unless invoked."""

from __future__ import annotations

import json
from pathlib import Path

from taic import cli
from taic.otel_export import export_run

_ALLOWED = {
    "service.name",
    "gen_ai.operation.name",
    "gen_ai.agent.name",
    "gen_ai.provider.name",
    "gen_ai.request.model",
    "gen_ai.response.finish_reasons",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cache_write.input_tokens",
    "gen_ai.tool.name",
    "error.type",
}
SECRET = "sk-PLANTED-otel-secret-0123456789"


def _write(run: Path, rows: list[dict]) -> None:
    run.mkdir()
    (run / "transcript.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _spans(document: dict) -> list[dict]:
    return document["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _attrs(span: dict) -> dict[str, object]:
    found = {}
    for item in span.get("attributes", []):
        value = item["value"]
        if "stringValue" in value:
            found[item["key"]] = value["stringValue"]
        elif "intValue" in value:
            found[item["key"]] = int(value["intValue"])
        elif "arrayValue" in value:
            found[item["key"]] = [entry["stringValue"] for entry in value["arrayValue"]["values"]]
    return found


def _assert_only_standard_keys(document: dict) -> None:
    blob = json.dumps(document)
    assert SECRET not in blob
    assert "cost_usd" not in blob
    assert "committee" not in blob
    assert "self_checks" not in blob
    resource = document["resourceSpans"][0]["resource"]["attributes"]
    assert {item["key"] for item in resource} <= _ALLOWED
    for span in _spans(document):
        assert {item["key"] for item in span.get("attributes", [])} <= _ALLOWED


def test_agent_and_chat_lines_become_genai_spans(tmp_path):
    """@brief 会话行变成 invoke_agent，对话行变成 chat，工具只留名字。

    @param tmp_path pytest 提供的临时目录。
    """
    run = tmp_path / "run"
    _write(run, [
        {
            "event": "agent", "label": "r1", "provider": "DeepSeek", "model": "deepseek-flash",
            "committee": "first", "outcome": "evaluated", "cost_usd": 0.2,
            "self_checks": 3, "tokens": {"input": 11, "output": 7, "cache_read": 5, "cache_write": 2},
        },
        {
            "event": "chat", "label": "planner", "model": "demo", "seconds": 1.5,
            "finish_reason": "tool_calls", "cost_usd": 0.01,
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 3}},
            "messages": [{"role": "user", "content": SECRET}],
            "reply": {"content": SECRET, "tool_calls": [
                {"id": "1", "function": {"name": "bash", "arguments": SECRET}},
            ]},
        },
        {"event": "resume", "n": 1},
        {"not": "json"},
    ])
    (run / "transcript.jsonl").write_text(
        (run / "transcript.jsonl").read_text(encoding="utf-8") + "{bad\n", encoding="utf-8"
    )
    before = (run / "transcript.jsonl").read_bytes()
    document, summary = export_run(run)
    assert (run / "transcript.jsonl").read_bytes() == before
    _assert_only_standard_keys(document)
    spans = _spans(document)
    agent = next(span for span in spans if span["name"] == "invoke_agent r1")
    chat = next(span for span in spans if span["name"] == "chat demo")
    tool = next(span for span in spans if span["name"] == "execute_tool bash")
    assert agent["kind"] == 1 and agent["parentSpanId"] == spans[0]["spanId"]
    assert _attrs(agent)["gen_ai.operation.name"] == "invoke_agent"
    assert _attrs(agent)["gen_ai.provider.name"] == "deepseek"
    assert _attrs(agent)["gen_ai.usage.input_tokens"] == 11
    assert _attrs(agent)["gen_ai.usage.cache_read.input_tokens"] == 5
    assert chat["kind"] == 3
    assert _attrs(chat)["gen_ai.usage.input_tokens"] == 10
    assert _attrs(chat)["gen_ai.usage.output_tokens"] == 4
    assert _attrs(chat)["gen_ai.usage.cache_read.input_tokens"] == 3
    assert _attrs(chat)["gen_ai.response.finish_reasons"] == ["tool_calls"]
    assert tool["parentSpanId"] == chat["spanId"]
    assert _attrs(tool) == {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "bash"}
    assert "arguments" not in json.dumps(tool)
    assert summary["agent"] == 1 and summary["chat"] == 1 and summary["tools"] == 1
    assert summary["unconverted"] == {"resume": 1, "unknown": 1}
    assert summary["dropped_lines"] == 1
    again, _ = export_run(run)
    assert _spans(again)[0]["traceId"] == spans[0]["traceId"]


def test_a_failed_session_sets_error_status_and_a_later_error_marks_the_chat(tmp_path):
    """@brief 失败结局和随后的 error 行只改 span 状态，不另造一条记录。

    @param tmp_path pytest 提供的临时目录。
    """
    run = tmp_path / "run"
    _write(run, [
        {"event": "agent", "label": "r1", "provider": "moonshot", "model": "k3", "outcome": "agent_failed", "error": "boom"},
        {"event": "chat", "label": "planner", "model": "demo", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        {"event": "error", "label": "planner", "status": 429, "error": "slow down"},
        {"event": "error", "label": "missing"},
    ])
    document, summary = export_run(run)
    spans = _spans(document)
    agent = next(span for span in spans if span["name"] == "invoke_agent r1")
    chat = next(span for span in spans if span["name"] == "chat demo")
    assert agent["status"]["code"] == 2
    assert _attrs(agent)["error.type"] == "agent_failed"
    assert chat["status"]["code"] == 2 and _attrs(chat)["error.type"] == "429"
    assert summary["unconverted"] == {"error": 1}
    assert all(span["name"] != "error" for span in spans)


def test_cli_writes_outside_the_run_and_refuses_to_write_inside(tmp_path, capsys):
    """@brief 显式命令把 OTLP 写到运行目录外；目录内的 --out 被拒绝且不落文件。

    @param tmp_path pytest 提供的临时目录。
    @param capsys pytest 的输出捕获器。
    """
    run = tmp_path / "run"
    _write(run, [{"event": "agent", "label": "r1", "provider": "deepseek", "model": "flash", "outcome": "evaluated"}])
    inside = run / "trace.json"
    code = cli.main(["otel", str(run), "--out", str(inside)])
    captured = capsys.readouterr()
    assert code == 5 and not inside.exists()
    assert "inside the run directory" in captured.err

    outside = tmp_path / "out" / "trace.json"
    code = cli.main(["otel", str(run), "--out", str(outside)])
    captured = capsys.readouterr()
    assert code == 0 and outside.is_file()
    document = json.loads(outside.read_text(encoding="utf-8"))
    assert _spans(document)[1]["name"] == "invoke_agent r1"
    summary = json.loads(captured.out)
    assert summary["agent"] == 1
    assert not (run / "trace.json").exists()

    code = cli.main(["otel", str(tmp_path / "missing")])
    captured = capsys.readouterr()
    assert code == 5 and "not a run directory" in captured.err


def test_search_and_the_board_do_not_call_the_exporter():
    """@brief 搜索和看板的源码不引用这个投影。"""
    root = Path(__file__).resolve().parents[2]
    for rel in ("taic/orchestrator.py", "taic/llm.py", "observe/app.py", "observe/index.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "otel_export" not in text
        assert "cmd_otel" not in text
