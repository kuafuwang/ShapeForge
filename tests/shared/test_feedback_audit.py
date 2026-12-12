"""feedback_audit 的判定：空占位只认整段空，探针丢失的 verified 不能被写成 adopted。"""

from __future__ import annotations

import json
import types


def _item(seq, digest, *, section, premise, text):
    """@brief 构造一条待审反馈看板条目。

    @param seq 反馈行序号。
    @param digest 正文摘要。
    @param section 所属章节。
    @param premise 采集时存储的前提状态。
    @param text 正文。
    @return 看板条目字典。
    """
    return {
        "run_id": "run", "seq": seq, "digest": digest, "label": "r1.p0",
        "task": "conv2d", "model": "m", "section": section, "premise": premise, "text": text,
    }


def _run_audit(tmp_path, monkeypatch, items):
    """@brief 用桩掉的看板与探针检查跑一次真实 ``main()``，返回写出的 JSON 数据。

    @param tmp_path pytest 提供的临时目录。
    @param monkeypatch pytest 的替换工具。
    @param items 待审条目列表。
    @return 审计 JSON 的内容。
    """
    from experiments import feedback_audit

    monkeypatch.setattr(
        feedback_audit, "get_index",
        lambda: types.SimpleNamespace(read_only=lambda: None),
    )
    monkeypatch.setattr(
        feedback_audit, "review_board",
        lambda conn, status: {"items": items, "pending_total": len(items)},
    )
    monkeypatch.setattr(feedback_audit, "_probe_exists", lambda token, work, repo: False)
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    assert feedback_audit.main(["--out-json", str(out_json), "--out-md", str(out_md)]) == 0
    return json.loads(out_json.read_text(encoding="utf-8"))


def test_empty_means_the_whole_text_is_empty_not_a_prefix(tmp_path, monkeypatch):
    """@brief “无法……”开头的真实建议不是空占位；整段“无/没有/none”才是。

    @param tmp_path pytest 提供的临时目录。
    @param monkeypatch pytest 的替换工具。
    """
    items = [
        _item(1, "a", section="对系统的建议", premise="", text="无法复现这个问题，建议保留记录"),
        _item(2, "b", section="对系统的建议", premise="", text="无"),
        _item(3, "c", section="需要帮助", premise="", text="没有。"),
        _item(4, "d", section="需要帮助", premise="", text="None"),
    ]
    data = _run_audit(tmp_path, monkeypatch, items)
    verdicts = {row["digest"]: row["verdict"] for row in data["rows"]}
    assert verdicts["a"] != "drop_empty"
    assert verdicts["b"] == verdicts["c"] == verdicts["d"] == "drop_empty"


def test_a_verified_premise_whose_probe_is_gone_is_probe_lost_not_adopted(tmp_path, monkeypatch):
    """@brief stored=verified 但探针找不到时判 probe_lost；apply 的默认分支会把它留在 pending。

    @param tmp_path pytest 提供的临时目录。
    @param monkeypatch pytest 的替换工具。
    """
    items = [
        _item(1, "a", section="被否决的前提", premise="verified", text="[已实测: gone.py | x | 1]"),
    ]
    data = _run_audit(tmp_path, monkeypatch, items)
    row = data["rows"][0]
    assert row["verdict"] == "probe_lost"
    assert data["groups"]["probe_lost"] == [row["id"]]

    from experiments.apply_feedback_audit import actions

    body = actions({"rows": [row]})[0]["body"]
    assert body["status"] == "pending"
