"""One-job evaluator worker.

The worker is intentionally a separate process from the broker.  Its stdin is a
single request frame and its stdout is a single result frame; stderr is for a
short diagnostic tail only.
"""

from __future__ import annotations

import sys
from typing import BinaryIO, Protocol

from .protocol import EvaluationRequest, ProtocolError, read_frame, write_frame


class RemoteBackend(Protocol):
    """The small backend boundary used by the worker."""

    def evaluate(self, request: EvaluationRequest) -> dict:
        """Return ``{"report": dict, "evidence": ..., "receipt": ...}``."""
        ...


def run_once(backend: RemoteBackend, reader: BinaryIO, writer: BinaryIO) -> int:
    """Read one request, evaluate it, and write one result frame."""
    # worker 生命周期限定为“一进程一请求一结果”；此进程不隐式重试或恢复，租约与恢复由外层控制面负责。
    frame = read_frame(reader)
    if frame.frame_type != "request":
        raise ProtocolError("worker expected a request frame")
    request = EvaluationRequest.from_dict(frame.payload)
    if request.request_id != frame.request_id:
        raise ProtocolError("worker frame and request id disagree")
    result = backend.evaluate(request)
    if not isinstance(result, dict) or not isinstance(result.get("report"), dict):
        raise ProtocolError("backend returned no report object")
    # stdout 只承载协议帧，诊断走 stderr；request_id 已与帧头核对，结果不能错挂到另一个请求。
    write_frame(
        writer,
        "result",
        request.request_id,
        {
            "report": result["report"],
            "evidence": result.get("evidence"),
            "receipt": result.get("receipt"),
            "signature": str(result.get("signature") or ""),
        },
    )
    return 0


def main() -> int:
    from .production import ProductionBackend

    # run_once expects an object with evaluate(), not the module-level function.
    return run_once(ProductionBackend(), sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
