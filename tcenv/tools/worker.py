"""Isolated tool worker. The parent supervises heartbeats and writes the result."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def main() -> int:
    from tcenv.schema import write_json_atomic
    from tcenv.worker import _install_heartbeat

    raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(raw["out"])
    from .manifest import ToolError, canonical_digest, validated_result
    from .registry import get_tool, load_handler, role_capabilities

    try:
        # 角色 capability、request digest 和 manifest/source 身份必须先闭合，才能调用 handler；
        # 父进程只消费落盘结果，不能把子进程退出或自述成功直接当作有效测量。
        manifest = get_tool(raw["tool_id"])
        required = set(manifest.capabilities)
        if not required <= role_capabilities(raw["session_role"]):
            raise ToolError("the worker role lacks the approved tool capabilities")
        if canonical_digest(raw["request"]) != raw["request_digest"]:
            raise ToolError("request digest mismatch")
        from tcenv.backends.registry import load_backend
        from tcenv.target import load_target

        backend = load_backend(load_target(str(raw["request"]["target_id"])).backend)
        _install_heartbeat(raw.get("heartbeat"), backend)
        handler = load_handler(manifest)
        result = validated_result(manifest, handler(raw["request"], manifest=manifest))
        write_json_atomic(out, result)
        return 0 if result["status"] == "ok" else 1
    except Exception as exc:  # noqa: BLE001 - a tool crash is data, never a host crash
        # 工具异常也转换为受限 error 结果并非零退出；错误路径不会生成 ok 状态或伪造 metrics。
        result = {
            "schema_version": 1, "tool_id": str(raw.get("tool_id") or ""), "version": "",
            "request_digest": str(raw.get("request_digest") or ""),
            "tool_manifest_sha256": "", "status": "error", "metrics": {}, "units": {},
            "target_id": "", "protocol_version": "", "stdout_excerpt": "",
            "error": f"{type(exc).__name__}: {exc}\n" + "".join(traceback.format_exc().splitlines(True)[-4:]),
        }
        write_json_atomic(out, result)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
