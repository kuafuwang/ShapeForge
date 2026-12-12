"""A probe named by feedback can be restored from the scratch archive."""

from __future__ import annotations

import tarfile
from pathlib import Path

from experiments.restore_feedback_evidence import _restore


def test_a_named_probe_is_restored_from_scratch(tmp_path):
    """@brief 验证 FEEDBACK.md 中实测过的探针文件能从 scratch 归档里恢复回 agent 工作目录。

    @param tmp_path pytest 提供的临时目录，用来搭建 run 目录、agent_work 与 scratch 归档。
    """
    run = tmp_path / "run"
    work = run / "agent_work" / "r1"
    work.mkdir(parents=True)
    (work / "FEEDBACK.md").write_text("[已实测: probe.py | x | 1.0 us]\\n")
    scratch = run / "scratch"
    scratch.mkdir()
    with tarfile.open(scratch / "r1.tar.gz", "w:gz") as tar:
        tar.add(work / "FEEDBACK.md", arcname="probe.py")
    assert not (work / "probe.py").exists()
    row = _restore(run, work, "probe.py", True)
    assert row is not None and (work / "probe.py").is_file()


def _archive(path: Path, members: dict[str, bytes]) -> None:
    """@brief 造一个带指定成员（名字 → 字节）的 scratch 归档。

    @param path 归档文件路径。
    @param members 成员名到内容的映射。
    """
    import io

    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_an_exact_member_wins_over_an_endswith_match_in_an_earlier_archive(tmp_path):
    """@brief 排序在前的归档里的 ``v/bench.py`` 不能抢走后面归档里精确同名的 ``bench.py``。

    @param tmp_path pytest 提供的临时目录。
    """
    run = tmp_path / "run"
    work = run / "agent_work" / "r1"
    work.mkdir(parents=True)
    scratch = run / "scratch"
    scratch.mkdir()
    _archive(scratch / "a.tar.gz", {"v/bench.py": b"wrong\n"})
    _archive(scratch / "z.tar.gz", {"bench.py": b"right\n"})
    row = _restore(run, work, "bench.py", True)
    assert row is not None
    assert (work / "bench.py").read_bytes() == b"right\n"


def test_a_token_that_climbs_out_of_the_work_dir_writes_nothing(tmp_path):
    """@brief ``../../pwned.json`` 这类 token 不许把字节写到 agent_work 之外。

    @param tmp_path pytest 提供的临时目录。
    """
    run = tmp_path / "run"
    work = run / "agent_work" / "r1"
    work.mkdir(parents=True)
    scratch = run / "scratch"
    scratch.mkdir()
    _archive(scratch / "r1.tar.gz", {"pwned.json": b"{}\n"})
    row = _restore(run, work, "../../pwned.json", True)
    assert row is None
    assert not (run / "pwned.json").exists()
    assert not (tmp_path / "pwned.json").exists()
