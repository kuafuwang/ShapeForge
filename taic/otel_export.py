"""Read-only OTLP projection of one run's ``transcript.jsonl``.

Search, resume, and the board never call this. The transcript stays the record.
The projection uses OpenTelemetry GenAI semantic conventions v0.1.0 for the
fields that convention defines: an in-process ``invoke_agent`` span per ``agent``
line, a client ``chat`` span per ``chat`` line, and an ``execute_tool`` span
when a kept reply names a tool. Dollars, committee, self-checks, message
bodies, and publication numbers stay in the run directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .llm import split_usage, token_counts

#: Pinned GenAI semantic-conventions release. A later rename is a new projection, not a second reader.
GENAI_SEMCONV = "0.1.0"

_FAILURES = frozenset({"agent_failed", "provider_failed", "agent_no_submission", "cost_incomplete"})
_SPAN_INTERNAL = 1
_SPAN_CLIENT = 3
_STATUS_OK = 1
_STATUS_ERROR = 2
_MIN_SPAN_NS = 1_000_000


class OtelExportError(ValueError):
    """The run directory cannot be projected. The directory is left unchanged."""


def export_run(run_dir: Path) -> tuple[dict, dict]:
    """Project ``run_dir/transcript.jsonl`` into one OTLP/JSON trace document.

    @param run_dir 运行目录。只读其中的 ``transcript.jsonl``。
    @return ``(OTLP JSON 文档, 计数摘要)``。摘要里的 ``unconverted`` 是没有标准字段可写的行。
    @raises OtelExportError 目录或转录缺失、不可读，或转录不是文件。
    """
    folder = Path(run_dir)
    if not folder.is_dir():
        raise OtelExportError(f"{folder} is not a run directory")
    path = folder / "transcript.jsonl"
    if not path.is_file():
        raise OtelExportError(f"{path} is not a transcript file")
    try:
        base_ns = path.stat().st_mtime_ns
    except OSError as exc:
        raise OtelExportError(f"{path} is not readable ({exc})") from exc
    trace_id = hashlib.sha256(f"shapeforge-run\n{folder.resolve()}".encode()).hexdigest()[:32]
    spans: list[dict] = []
    by_label: dict[str, dict] = {}
    counts = {"agent": 0, "chat": 0, "tools": 0}
    unconverted: dict[str, int] = {}
    dropped = 0
    cursor = base_ns

    def _stamp(duration_ns: int) -> tuple[int, int]:
        nonlocal cursor
        start = cursor
        cursor = start + duration_ns
        return start, cursor

    root_id = _span_id(trace_id, 0, "root")
    # The root is a container for one search. It is not a GenAI operation.
    root = _span(
        trace_id=trace_id, span_id=root_id, parent="", name=folder.name or "run",
        kind=_SPAN_INTERNAL, start=base_ns, end=base_ns + _MIN_SPAN_NS, attributes=[], status_code=_STATUS_OK,
    )
    spans.append(root)

    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise OtelExportError(f"{path} is not readable ({exc})") from exc
    with handle:
        for index, line in enumerate(handle, start=1):
            if not line or line.isspace():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                dropped += 1
                continue
            if not isinstance(row, dict):
                dropped += 1
                continue
            event = row.get("event")
            if event == "agent":
                start, end = _stamp(_MIN_SPAN_NS)
                span = _agent_span(trace_id, root_id, index, row, start, end)
                spans.append(span)
                _remember(by_label, row, span)
                counts["agent"] += 1
            elif event == "chat":
                start, end = _stamp(_duration_ns(row.get("seconds")))
                span = _chat_span(trace_id, root_id, index, row, start, end)
                spans.append(span)
                _remember(by_label, row, span)
                counts["chat"] += 1
                for tool_index, name in enumerate(_tool_names(row)):
                    tool = _tool_span(trace_id, span["spanId"], index, tool_index, name, start, end)
                    spans.append(tool)
                    counts["tools"] += 1
            elif event == "error":
                if not _attach_error(by_label, row):
                    _bump(unconverted, "error")
            else:
                _bump(unconverted, str(event or "unknown"))

    if len(spans) > 1:
        root["startTimeUnixNano"] = spans[1]["startTimeUnixNano"]
        root["endTimeUnixNano"] = spans[-1]["endTimeUnixNano"]

    document = {
        "resourceSpans": [{
            "resource": {"attributes": [_string_attr("service.name", "shapeforge")]},
            "scopeSpans": [{
                "scope": {"name": "taic.otel_export", "version": f"genai-{GENAI_SEMCONV}"},
                "spans": spans,
            }],
        }],
    }
    summary = {
        "semconv": f"genai-{GENAI_SEMCONV}",
        "spans": len(spans),
        **counts,
        "unconverted": unconverted,
        "dropped_lines": dropped,
    }
    return document, summary


def refuse_output_inside_run(run_dir: Path, out: Path) -> None:
    """Reject an output path that would write the projection back into the run.

    @param run_dir 运行目录。
    @param out 调用方给出的输出路径。
    @raises OtelExportError 输出路径落在运行目录里或与它相同。
    """
    folder = Path(run_dir).resolve()
    target = Path(out)
    probe = target if target.exists() else target.parent
    try:
        resolved = probe.resolve()
    except OSError as exc:
        raise OtelExportError(f"cannot resolve {out} ({exc})") from exc
    if resolved == folder or _is_relative_to(resolved, folder) or _is_relative_to(target, folder):
        raise OtelExportError(f"{out} is inside the run directory; the projection is not written back there")
    if target.exists() and target.resolve() == (folder / "transcript.jsonl").resolve():
        raise OtelExportError("refusing to overwrite transcript.jsonl")


def _agent_span(trace_id: str, parent: str, index: int, row: dict, start: int, end: int) -> dict:
    label = str(row.get("label") or "session")
    attributes = [_string_attr("gen_ai.operation.name", "invoke_agent"), _string_attr("gen_ai.agent.name", label)]
    provider = _text(row.get("provider"))
    model = _text(row.get("model"))
    if provider:
        attributes.append(_string_attr("gen_ai.provider.name", provider.lower()))
    if model:
        attributes.append(_string_attr("gen_ai.request.model", model))
    attributes.extend(_token_attrs(token_counts(row.get("tokens"))))
    outcome = _text(row.get("outcome"))
    failed = outcome in _FAILURES
    if failed:
        attributes.append(_string_attr("error.type", outcome))
    return _span(
        trace_id=trace_id, span_id=_span_id(trace_id, index, label), parent=parent,
        name=f"invoke_agent {label}", kind=_SPAN_INTERNAL, start=start, end=end,
        attributes=attributes, status_code=_STATUS_ERROR if failed else _STATUS_OK,
        status_message=_text(row.get("error")) if failed else "",
    )


def _chat_span(trace_id: str, parent: str, index: int, row: dict, start: int, end: int) -> dict:
    model = _text(row.get("model")) or "unknown"
    attributes = [
        _string_attr("gen_ai.operation.name", "chat"),
        _string_attr("gen_ai.request.model", model),
    ]
    provider = _text(row.get("provider"))
    if provider:
        attributes.append(_string_attr("gen_ai.provider.name", provider.lower()))
    usage = row.get("usage")
    if isinstance(usage, dict):
        hit, miss, write, out = split_usage(usage)
        # input_tokens is the prompt total. Cache read and cache write are the breakdown.
        attributes.extend(_token_attrs((hit, hit + miss + write, write, out)))
    finish = _text(row.get("finish_reason"))
    if finish:
        attributes.append(_array_attr("gen_ai.response.finish_reasons", [finish]))
    return _span(
        trace_id=trace_id, span_id=_span_id(trace_id, index, model), parent=parent,
        name=f"chat {model}", kind=_SPAN_CLIENT, start=start, end=end,
        attributes=attributes, status_code=_STATUS_OK,
    )


def _tool_span(trace_id: str, parent: str, index: int, tool_index: int, name: str, start: int, end: int) -> dict:
    return _span(
        trace_id=trace_id, span_id=_span_id(trace_id, index, f"tool-{tool_index}-{name}"), parent=parent,
        name=f"execute_tool {name}", kind=_SPAN_INTERNAL, start=start, end=end,
        attributes=[
            _string_attr("gen_ai.operation.name", "execute_tool"),
            _string_attr("gen_ai.tool.name", name),
        ],
        status_code=_STATUS_OK,
    )


def _token_attrs(counts: tuple[int, int, int, int]) -> list[dict]:
    """Map ``(cache_read, input_tokens, cache_write, output)`` onto GenAI usage attributes.

    Zero counts are omitted. Cache read and cache write are recorded beside
    ``input_tokens``; this projection does not add them into a second total.
    """
    cache_read, prompt, cache_write, output = counts
    pairs = (
        ("gen_ai.usage.input_tokens", prompt),
        ("gen_ai.usage.output_tokens", output),
        ("gen_ai.usage.cache_read.input_tokens", cache_read),
        ("gen_ai.usage.cache_write.input_tokens", cache_write),
    )
    return [_int_attr(key, value) for key, value in pairs if value > 0]


def _tool_names(row: dict) -> list[str]:
    reply = row.get("reply")
    if not isinstance(reply, dict):
        return []
    names = []
    for call in reply.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = _text(function.get("name") or call.get("name"))
        if name:
            names.append(name)
    return names


def _attach_error(by_label: dict[str, dict], row: dict) -> bool:
    label = _text(row.get("label"))
    span = by_label.get(label) if label else None
    if span is None:
        return False
    status = row.get("status")
    error_type = str(status) if isinstance(status, int) and not isinstance(status, bool) else "error"
    span["status"] = {"code": _STATUS_ERROR, "message": _text(row.get("error"))[:180]}
    attributes = [item for item in span.get("attributes", []) if item.get("key") != "error.type"]
    attributes.append(_string_attr("error.type", error_type))
    span["attributes"] = attributes
    return True


def _remember(by_label: dict[str, dict], row: dict, span: dict) -> None:
    label = _text(row.get("label"))
    if label:
        by_label[label] = span


def _duration_ns(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _MIN_SPAN_NS
    seconds = float(value)
    if seconds < 0 or seconds != seconds or seconds == float("inf"):
        return _MIN_SPAN_NS
    return max(int(seconds * 1_000_000_000), _MIN_SPAN_NS)


def _span_id(trace_id: str, index: int, name: str) -> str:
    return hashlib.sha256(f"{trace_id}\n{index}\n{name}".encode()).hexdigest()[:16]


def _span(*, trace_id, span_id, parent, name, kind, start, end, attributes, status_code, status_message="") -> dict:
    span = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": kind,
        "startTimeUnixNano": str(int(start)),
        "endTimeUnixNano": str(int(end)),
        "status": {"code": status_code},
    }
    if parent:
        span["parentSpanId"] = parent
    if attributes:
        span["attributes"] = attributes
    if status_message and status_code == _STATUS_ERROR:
        span["status"]["message"] = status_message[:180]
    return span


def _string_attr(key: str, value: str) -> dict:
    return {"key": key, "value": {"stringValue": value}}


def _int_attr(key: str, value: int) -> dict:
    return {"key": key, "value": {"intValue": str(int(value))}}


def _array_attr(key: str, values: list[str]) -> dict:
    return {"key": key, "value": {"arrayValue": {"values": [{"stringValue": item} for item in values]}}}


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _bump(counts: dict[str, int], key: str) -> None:
    counts[key] = counts.get(key, 0) + 1


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except (OSError, ValueError):
        return False
    return True
