"""Restore probe files named by feedback from the scratch archives.

``prune_work`` used to archive every probe and ``v/`` file. A measured premise names that file;
after the move the premise still exists in the index, but the file does not. This script reads
the session's FEEDBACK.md/NOTES.md, finds each named file in ``scratch/<label>*.tar.gz`` and
puts it back under the work directory. New sessions keep the evidence in place.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from pathlib import Path

TOKEN = re.compile(r"[A-Za-z0-9_./-]+\.(?:py|metal|md|json|sh|txt)")
SKIP_TOP = {"tcenv", "taic", "tasks", "observe", "experiments", "docs", "targets", "backends", "runs"}


def _tokens(work: Path) -> list[str]:
    """@brief 从 FEEDBACK.md / NOTES.md 里抽出被引用的探针文件路径。

    @param work 单个会话的 ``agent_work`` 目录。
    @return 可以尝试从归档里恢复的相对路径列表。
    """
    text = ""
    for name in ("FEEDBACK.md", "NOTES.md"):
        try:
            text += (work / name).read_text(encoding="utf-8", errors="replace") + "\n"
        except OSError:
            continue
    out = []
    for token in TOKEN.findall(text):
        clean = token.strip()
        if clean.startswith("PWD/"):
            clean = clean[4:]
        if not clean or clean.startswith("/"):
            continue
        parts = Path(clean).parts
        if not parts or ".." in parts:
            continue
        if parts[0] in SKIP_TOP:
            continue
        out.append(clean)
    return out


def _restore(run: Path, work: Path, token: str, apply: bool) -> dict | None:
    """@brief 在 ``scratch`` 归档里找到被引用的文件并放回工作目录。

    @param run 运行目录。
    @param work 该会话的 ``agent_work`` 目录。
    @param token 反馈里提到的相对路径。
    @param apply 为真时真的写文件；为假时只报告将要恢复什么。
    @return 恢复记录字典；文件已在、或归档里找不到时返回 ``None``。
    """
    # r11.p0/bench2.py belongs to a sibling session.
    parts = Path(token).parts
    target_work = work
    member_name = token
    if len(parts) > 1 and re.fullmatch(r"r\d+\.p\d+", parts[0]):
        target_work = run / "agent_work" / parts[0]
        member_name = "/".join(parts[1:])
    destination = target_work / member_name
    if destination.is_file():
        return None
    # 目标必须留在会话目录内：member 名再像路径，也不许把字节写到 agent_work 之外。
    try:
        destination.resolve().relative_to(target_work.resolve())
    except (OSError, ValueError):
        return None
    candidates = sorted((run / "scratch").glob("*.tar.gz"))

    def find(*, exact: bool):
        # 先在全部归档里找精确同名，再考虑 ``v/bench.py`` 这类后缀匹配；
        # 否则排序在前的归档里的后缀命中会抢走后面归档里的精确同名文件。
        for archive in candidates:
            try:
                with tarfile.open(archive, "r:gz") as tar:
                    for member in tar.getmembers():
                        if not member.isfile():
                            continue
                        name = member.name.lstrip("./")
                        if name == member_name or (not exact and name.endswith("/" + member_name)):
                            return archive, name
            except (OSError, tarfile.TarError):
                continue
        return None

    found = find(exact=True) or find(exact=False)
    if found is None:
        return None
    archive, stored_name = found
    if apply:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(archive, "r:gz") as tar:
                member = next(
                    (m for m in tar.getmembers() if m.isfile() and m.name.lstrip("./") == stored_name),
                    None,
                )
                extracted = tar.extractfile(member) if member is not None else None
                if extracted is None:
                    return None
                destination.write_bytes(extracted.read())
        except (OSError, tarfile.TarError):
            return None
    return {"run": str(run), "token": token, "archive": str(archive), "dest": str(destination), "applied": apply}


def main(argv: list[str] | None = None) -> int:
    """@brief ``python -m experiments.restore_feedback_evidence`` 的入口，默认干跑。

    @param argv 命令行参数；为 ``None`` 时取 ``sys.argv``。
    @return 进程退出码，正常结束时为 0。
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.restore_feedback_evidence")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.runs)
    rows = []
    for work in sorted(root.rglob("*/agent_work/*")):
        if not work.is_dir():
            continue
        run = work.parent.parent
        for token in _tokens(work):
            found = _restore(run, work, token, args.apply)
            if found:
                rows.append(found)
    print(json.dumps({"mode": "apply" if args.apply else "dry-run", "restored": len(rows), "rows": rows}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
