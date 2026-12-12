"""Write one kernel by asking the pi coding agent, through hmz, to edit a file.

The search does not call the chat API to write kernels. One hmz session reads ``TASK.md``
and writes one submission file whose name is ``submission_name``. ``kernel.metal`` is the
seed, placed before the session, and the search does not read it. A missing submission
means this session returned no kernel. A number the agent prints is not the search result.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLMError
from .redact import redact_text
from .parse import extract_source, is_candidate_envelope

from .target import skill_path
from .experience_prompt import filter_experience_for_prompt

FLOW = Path(__file__).resolve().parent / "flows" / "kernel_once"
SKILL = skill_path("msl_reference")
EXPERIENCE = skill_path("experience")
_KERNEL = re.compile(r"\bkernel\s+void\s+(\w+)\b")
_USAGE = re.compile(r"([A-Za-z_]+)=(-?\d+(?:\.\d+)?)")
_NAME_PART = re.compile(r"[^A-Za-z0-9._-]+")
_DIAG_PREVIEW_CHARS = 240
# 一场会话的墙钟。hmz 的回合预算先到；这个秒数只在进程不退出时杀掉它。
def process_timeout_s(turn_minutes: int) -> float:
    """@brief 算出杀掉 hmz 进程的墙钟秒数。

    hmz 自己的流程预算（回合分钟 + 收尾分钟 + 流程余量）通常先到；这个秒数只用在进程
    不肯退出时，再多留一分钟，让更长的回合仍然能拿到收尾。

    @param turn_minutes 一场会话的回合预算，单位为分钟。
    @return 进程超时的秒数。
    """
    return (int(turn_minutes) + WRAP_MINUTES + FLOW_SLACK_MINUTES + 1) * 60


_PEER_HEADER = "本任务前序避坑提示（队友交接，仅限本运行参考；凡未附探针文件名与实测数字的硬件/算法上限断言，一律按未验证处理，鼓励你写探针翻案）："
WRAP_OUTPUT_TOKENS = 4000
WRAP_MINUTES = 3
FLOW_SLACK_MINUTES = 2
PROCESS_TIMEOUT_S = process_timeout_s(25)
TASK_MAX_BYTES = 12_000
SCRATCH_MAX_BYTES = 50_000_000
#: ``tcenv cli`` 的 ``--dtype`` 只收这两个（``cli_common._common`` 与 ``cli ab`` 同一套），
#: 所以任务书不给别的 dtype 写 ``ab`` 命令：``tasks/sem_int_*`` 的 i32 题拿到的会是一条
#: argparse 必然拒绝的命令。测试对着真实 parser 的 choices 断言，避免两处漂移。
AB_DTYPES = frozenset({"fp16", "bf16"})


class AgentError(LLMError):
    """@brief hmz 或 pi 无法完成这一回合。"""


@dataclass
class Prices:
    """@brief 每百万 token 的美元单价。

    价格从凭据文件读取。日志里永远不打印这些费率。
    """

    input: float
    output: float
    cache_read: float
    cache_write: float

    def as_dict(self) -> dict:
        """@brief 取记在一场会话花费旁边的费率。

        记下来的是当时的单价，后来的读者因此不必依赖今天的价格文件。

        @return 四个费率的字典：``input``、``output``、``cache_read``、``cache_write``。
        """
        return {"input": self.input, "output": self.output, "cache_read": self.cache_read, "cache_write": self.cache_write}


@dataclass
class SessionBrief:
    """@brief 一场编码 agent 会话的契约。

    字段由编排器填；本模块只负责把它渲染成 `TASK.md` 的文本。
    """

    repo: Path
    task_name: str
    dtype: str
    size: str
    kernel_name: str
    triton_source: str
    description: str
    contract_text: str
    abi_stub: str
    rtol: float
    atol_rel: float
    seed_source: str | None = None
    seed_report_json: str = ""
    scorecard: str = ""
    history: str = ""
    failure: str = ""
    notes_summary: str = ""
    bound_line: str = ""
    evidence: str = ""
    reps: int = 15
    require_contract_launch: bool = False
    selfcheck_max_timed: int = 20
    selfcheck_max_gpu_s: float = 120.0
    selfcheck_allow_validate: bool = True
    min_improvement: float = 1.005
    noise_z: float = 2.0
    seedless: bool = False
    peer_tips: str = ""
    label: str = "init"
    work_dir: str = ""
    guidance_dir: str = ""
    target_id: str = "apple-m4-max"
    #: The one delivery mechanism of this run: ``msl-single`` (one file) or ``msl-bundle`` (an
    #: envelope of several files).  The field lives here because ``collect_session`` receives only
    #: the brief -- it never sees the ``TaskBinding`` -- and it decides whether the submission is
    #: read as text or as exact bytes.  ``Orchestrator`` fills it from its binding.
    track_id: str = "msl-single"
    harness_overlay: str = ""
    inherit_prompt: str = ""
    file_ext: str = ".metal"
    #: v2 标准目录任务：没有 Triton 源，规格是 OpStatement + 只读 reference，启动必须自带 taic-launch。
    v2: bool = False
    reference_source: str = ""
    language_label: str = "Metal"
    source_fence: str = "metal"
    reference_skill: str = "msl_reference"
    # Empty means the current local ``tcenv.cli eval`` command.  A host bridge
    # sets this to its per-session socket.  TASK.md still shows only quick/timed.
    # The paired command exists for the bridge and the CLI; writing it into the
    # task book waits for E1.
    selfcheck_socket: str = ""
    selfcheck_token_file: str = ""
    # Empty is the legacy MSL extractor.  Backends may provide a declaration
    # regex without serializing a callable into the session brief.
    source_name_pattern: str = ""
    # The next four are off unless the search turned the matching switch on.
    # Empty/false leaves TASK.md byte-identical to the single-draft history text.
    record_direction: bool = False
    prior_drafts: str = ""
    use_task_ledger: bool = False
    ledger_text: str = ""
    plateau: bool = False
    sweep_tool: bool = False
    # Empty unless this session is the treatment arm of one explicit experience-overlay run.
    # Default sessions leave both blank, so TASK.md and experience.md stay byte-identical.
    run_id: str = ""
    experience_overlay: object | None = None

    @property
    def seed_name(self) -> str:
        """@brief 种子文件名。

        @return ``kernel`` 加本语言的文件后缀，默认 ``kernel.metal``。
        """
        return f"kernel{self.file_ext}"


@dataclass
class AgentResult:
    """@brief 一场 hmz 会话留在磁盘上的东西，以及按它的 token 数算出的美元。

    ``status`` 取 ``ok``、``timeout``、``failed`` 三者之一：只有超时算 GPU 不应答，
    worker 崩溃是 harness 侧失败，单独计数，不触发挂死熔断。
    """

    source: str | None
    cost_usd: float | None
    cost_incomplete: bool
    status: str  # ok, timeout, failed
    error: str = ""
    spent: dict = field(default_factory=dict)
    pruned: dict = field(default_factory=dict)
    notes: str = ""
    feedback: str = ""
    self_checks: int = 0
    self_check_timeouts: int = 0
    # A worker crash is not a GPU hang: it is a harness-side failure, and only timeouts trip the
    # hang breaker. The two are counted apart so ``max_hangs=1`` cannot end a run on a SchemaError.
    self_check_crashes: int = 0
    self_check_gpu_s: float = 0.0
    # Structured hmz/pi diagnostics. These explain an agent_failed without changing its meaning.
    diagnostics: dict = field(default_factory=dict)
    diagnostics_path: str = ""
    # Host-owned session identity evidence. Empty for the local default; an optional remote
    # workspace fills it with the receipt, batch/epic binding and prompt-surface hashes.
    identity: dict = field(default_factory=dict)


def epic_spend_by_label(run_dir: Path, *, root: Path | None = None) -> dict[str, float] | None:
    """@brief 一场运行的 hmz epic 花费，按会话标签汇总。

    A killed parent can leave its hmz session running: the session keeps calling the provider and
    writes its ``usage`` to ``~/.hmz/epics/.../epic.jsonl``, but the transcript never gets an agent
    event. The workspace basename is the session label (``init``, ``r2.p0``), so the caller can
    compare these totals with the labels the transcript did record and carry only the difference.

    @param run_dir 运行目录。
    @param root epic 根目录，缺省 ``~/.hmz/epics``（测试可注入）。
    @return ``{label: cost}``；没有可匹配的 epic 时为 ``None``。
    """
    base = Path(root) if root is not None else Path.home() / ".hmz" / "epics"
    if not base.is_dir():
        return None
    work = (Path(run_dir) / "agent_work").resolve()
    totals: dict[str, float] = {}
    for path in base.rglob("epic.jsonl"):
        workspace = ""
        cost = 0.0
        seen_usage = False
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("event") == "began" and isinstance(event.get("workspace"), str):
                workspace = event["workspace"]
            elif event.get("event") == "usage":
                number = event.get("cost")
                if isinstance(number, (int, float)) and not isinstance(number, bool):
                    cost += float(number)
                    seen_usage = True
        if not workspace or not seen_usage:
            continue
        try:
            if not Path(workspace).resolve().is_relative_to(work):
                continue
        except (OSError, ValueError):
            continue
        label = Path(workspace).name
        totals[label] = totals.get(label, 0.0) + cost
    return totals or None


def epic_spend(run_dir: Path, *, root: Path | None = None) -> float | None:
    """@brief ``epic_spend_by_label`` 的合计；没有可匹配的 epic 时为 ``None``。"""
    totals = epic_spend_by_label(run_dir, root=root)
    return sum(totals.values()) if totals else None


def submission_name(task: str, dtype: str, size: str, label: str, file_ext: str = ".metal") -> str:
    """@brief 算出本场会话必须创建的交卷文件名。

    名称是 ``{task}-{dtype}-{size}-{label}{file_ext}``。``label`` 是会话标识
    （``init``、``r3.p0``），所以同一次运行里的两场会话不会撞名。字母、数字、``.``、
    ``_`` 和 ``-`` 之外的字符一律变成 ``-``。外层不负责创建这个文件。

    @param task 任务名。
    @param dtype 数据类型。
    @param size 规模。
    @param label 会话标签，如 ``init``、``r3.p0``。
    @param file_ext 文件后缀，缺省 ``.metal``；没有点时自动补一个点。
    @return 交卷文件名。
    """
    parts = []
    for raw in (task, dtype, size, label):
        piece = _NAME_PART.sub("-", str(raw).strip()).strip("-.")
        parts.append(piece or "x")
    return "-".join(parts) + (file_ext if str(file_ext).startswith(".") else "." + str(file_ext))


def kernel_text(text: str, kernel_name: str, *, source_fence: str = "metal", source_name_pattern: str | None = None) -> str | None:
    """@brief 取出 ``text`` 里的内核源码。

    优先用围栏块；没有围栏时，整份文件只要声明了内核就算数。``source_fence`` 不是
    ``metal`` 时只认那个语言的围栏标签。

    @param text agent 写出的原始文本。
    @param kernel_name 期望的内核函数名。
    @param source_fence 围栏语言标签，缺省 ``metal``。
    @param source_name_pattern 可选 backend 声明正则；缺省保持 MSL 整文件兜底。
    @return 源码文本；取不到时为 ``None``。
    """
    tags = None if source_fence == "metal" else {source_fence}
    # Metal always takes the legacy path, even when the orchestrator supplies
    # its explicit declaration regex; taic-launch priority must not change.
    pattern = None if source_fence == "metal" else source_name_pattern
    fenced = extract_source(text, kernel_name, tags=tags, source_name_pattern=pattern)
    if fenced:
        return fenced
    body = (text or "").strip("\n")
    if is_candidate_envelope(body):
        return body + "\n"
    if source_fence != "metal" and source_name_pattern:
        return body + "\n" if re.search(source_name_pattern, body) else None
    # Legacy MSL fallback.  Non-MSL backends supply a pattern above rather
    # than borrowing kernel-void/taic-launch recognition.
    if "taic-launch" in body and _KERNEL.search(body):
        return body + "\n"
    if _KERNEL.search(body) and re.search(r"\bkernel\s+void\s+" + re.escape(kernel_name) + r"\b", body):
        return body + "\n"
    return None


def agent_spec(provider: str, model: str, effort: str | None = None) -> str:
    """@brief 拼出 ``-a assistant=`` 的值。

    pi 的模型名写成 ``provider/id``，推理强度写成 ``:effort`` 后缀。

    @param provider provider 名。
    @param model 模型名。
    @param effort 推理强度；为空时只写 ``provider/id``。
    @return 传给 hmz 的 assistant 规格字符串。
    """
    spec = f"pi/{provider}/{model}"
    if effort:
        spec = f"{spec}:{effort}"
    return spec


def load_prices(path: Path, provider: str, model: str) -> Prices:
    """@brief 读某个模型的单价。

    同一份文件里还存着 API key：本函数不返回它们，调用方也不得把整份文档写进日志。

    @param path 凭据与价格文件的路径。
    @param provider provider 名。
    @param model 模型名。
    @return 该模型的四项费率。
    @raises AgentError 文件读不出或不是合法 JSON、provider 没有凭据、模型缺失，
        或输出价格不是正数时。
    """
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise AgentError(f"cannot read model prices from {path}: {exc}") from exc
    providers = doc.get("providers") if isinstance(doc, dict) else None
    prov = providers.get(provider) if isinstance(providers, dict) else None
    if not isinstance(prov, dict) or not prov.get("apiKey"):
        raise AgentError(f"no credentials for provider {provider}")
    found = None
    for item in prov.get("models") or []:
        if isinstance(item, dict) and item.get("id") == model:
            found = item.get("cost") if isinstance(item.get("cost"), dict) else None
            break
    if not found or not isinstance(found.get("output"), (int, float)) or found.get("output") <= 0:
        raise AgentError(f"no output price for {provider}/{model}")
    output = float(found["output"])
    return Prices(
        input=float(found.get("input", output)),
        output=output,
        cache_read=float(found.get("cacheRead", found.get("input", output))),
        cache_write=float(found.get("cacheWrite", found.get("input", 0)) or 0),
    )


def output_tokens_for(usd: float, price_out_per_million: float) -> int:
    """@brief 算 ``usd`` 在 ``price_out_per_million`` 下能买多少输出 token。

    @param usd 预算的美元数。
    @param price_out_per_million 每百万输出 token 的美元单价。
    @return token 数，至少 1。
    @raises AgentError 输出单价不是正数时。
    """
    if price_out_per_million <= 0:
        raise AgentError("output price must be positive")
    return max(1, int(float(usd) / float(price_out_per_million) * 1_000_000))


def dollars_for(spent: dict, prices: Prices) -> float:
    """@brief 按 token 数算一场会话的美元花费。

    ``reasoning`` 不计价：pi 已经把它算进 output 里。费率表里没有的计数类型直接跳过。

    @param spent token 计数，键为 ``input``、``output``、``cache_read``、``cache_write``。
    @param prices 这场会话用的费率。
    @return 美元花费。
    """
    rates = {
        "input": prices.input,
        "output": prices.output,
        "cache_read": prices.cache_read,
        "cache_write": prices.cache_write,
    }
    total = 0.0
    for kind, tokens in spent.items():
        rate = rates.get(kind)
        if rate is None or not isinstance(tokens, (int, float)):
            continue
        total += float(tokens) / 1_000_000 * rate
    return total


def parse_spent(value) -> dict[str, float]:
    """@brief 从 hmz 的一行 ``result`` 里取 token 计数。

    ``hmz exec --json`` 用 ``default=str`` 写 ``spent``，而 ``Usage`` 不是 dict，所以这个字段是
    字符串 ``Usage(input=1, output=2)``；传进来是 dict 也接受。

    @param value ``spent`` 字段的原始值。
    @return 计数类型的 token 数；认不出来时为空字典。
    """
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if isinstance(value, str) and value.startswith("Usage("):
        return {name: float(num) for name, num in _USAGE.findall(value)}
    return {}


# hmz closes a turn either way. ``kind=failed`` carries the same ``spent`` record as ``result``
# (hmz/coganchor/agents/pi.py: _answered), so billing only the result lines under-counts whatever
# a failed turn already cost. The two kinds are exclusive per turn, so they cannot double count.
_SPENT_EVENTS = frozenset({"result", "failed"})


def spend_from_stream(text: str) -> tuple[dict[str, float], bool]:
    """@brief 把每个关回合的行上的 ``spent`` 累加起来。

    hmz 不管成败都关掉一回合，``kind=result`` 与 ``kind=failed`` 都带同样的 ``spent`` 记录，
    所以两种行都算。每行是一个回合而不是累计值，因此逐行相加。

    @param text hmz 的 stdout 与 stderr 拼起来的流。
    @return ``(各计数类型的总和, 是否见过至少一个 token 计数)``。后者决定 ``cost_incomplete``：
        它说的是有没有账单，不是这一回合有没有成功。
    """
    totals: dict[str, float] = {}
    saw = False
    for line in text.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("kind") not in _SPENT_EVENTS:
            continue
        parsed = parse_spent(obj.get("spent"))
        if not parsed:
            continue
        saw = True
        for kind, tokens in parsed.items():
            totals[kind] = totals.get(kind, 0.0) + tokens
    return totals, saw


def _diagnostic_text(value, limit: int) -> str:
    """Return a bounded diagnostic string with common API-key forms redacted."""
    return redact_text(str(value or "").strip(), limit=limit)


def diagnostics_from_stream(text: str) -> dict:
    """Read the structured health of an ``hmz exec --json`` stream.

    hmz already exposes the backend session id and maps pi's final ``errorMessage`` to a
    ``kind=failed`` event. Keep those facts beside the token accounting instead of requiring a
    forensic search through the global pi session directory. The final response text is private to
    this function: ``run_kernel_agent`` may save a short preview only when no kernel was submitted.
    """
    sessions: list[str] = []
    result_turns = failed_turns = tool_calls = 0
    last_kind = ""
    last_error = ""
    response = ""
    for line in text.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        session = obj.get("session")
        if isinstance(session, str) and session and session not in sessions:
            sessions.append(session)
        kind = obj.get("kind")
        if kind == "tool":
            tool_calls += 1
        if kind not in _SPENT_EVENTS:
            continue
        last_kind = str(kind)
        if kind == "failed":
            failed_turns += 1
            last_error = _diagnostic_text(obj.get("text") or "the turn failed", 400)
            response = ""
        else:
            result_turns += 1
            response = str(obj.get("text") or "")
    return {
        "schema_version": 1,
        "session_ids": sessions,
        "result_turns": result_turns,
        "failed_turns": failed_turns,
        "tool_calls": tool_calls,
        "last_terminal_kind": last_kind or None,
        "last_error": last_error,
        "response_chars": len(response),
        "response_sha256": hashlib.sha256(response.encode("utf-8", errors="replace")).hexdigest() if response else None,
        "_response_text": response,
    }


def _shell(value: str) -> str:
    """@brief 给要拼进 shell 命令的一段文本加引号。

    @param value 原始值。
    @return 可安全拼进 shell 命令的单引号形式。
    """
    return shlex.quote(str(value))


def _self_check_dir(brief: SessionBrief) -> Path:
    """@brief 取本场会话的自测挂死日志目录，放在 agent 沙箱写得进的会话工作目录里。

    早先的版本把这个目录放在 ``<run>/session_checks``，以免删掉工作副本会把挂死计数清零。
    结果沙箱拒绝在那里 ``mkdir``，每次计时的自测在付过基准费用之后都崩掉（17 份 agent
    报告）。工作目录本来就是 agent 的信任边界，所以让日志保持可写，并把它随会话一起归档。

    @param brief 本场会话的契约。
    @return ``<工作目录>/.selfcheck`` 路径。
    """
    work = _work_path(brief)
    return work / ".selfcheck"


def _work_path(brief: SessionBrief) -> Path:
    """@brief 取本场会话的工作目录。

    契约里给了 ``work_dir`` 就用它（解析成绝对路径），否则用当前目录。

    @param brief 本场会话的契约。
    @return 工作目录的绝对路径。
    """
    if brief.work_dir:
        return Path(brief.work_dir).resolve()
    return Path.cwd()


def _check_command(brief: SessionBrief, mode: str) -> str:
    """@brief 拼自测/评测命令，路径一律写成绝对路径。

    ``uv run --directory`` 会把工作目录换掉，所以 repo 与交卷文件都用绝对路径。

    @param brief 本场会话的契约。
    @param mode ``quick`` 只对答案，``timed`` 对答案并计时。
    @return 一条可直接粘进 shell 的命令字符串。
    """
    name = submission_name(brief.task_name, brief.dtype, brief.size, brief.label, brief.file_ext)
    work = _work_path(brief)
    repo = Path(brief.repo).resolve()
    parts = [
        "uv", "run", "--directory", _shell(str(repo)),
        "python", "-m", "tcenv.cli", "eval-v2" if brief.v2 else "eval", _shell(brief.task_name), _shell(str(work / name)),
        "--dtype", _shell(brief.dtype),
        "--size", _shell(brief.size),
        "--quick" if mode == "quick" else "--timed",
        "--target", _shell(brief.target_id),
    ]
    if brief.v2:
        from .track_prompt import prompt_style_for_id

        if prompt_style_for_id(brief.track_id).explicit_track:
            # A non-default delivery must be explicit; the current single-file command stays
            # character-for-character what it was.
            parts.extend(["--track", _shell(brief.track_id)])
    if brief.selfcheck_socket:
        if not brief.selfcheck_token_file:
            raise ValueError("a host selfcheck bridge needs a per-session token file")
        # The bridge owns task/target/reps/quota and supplies the socket/token
        # through the session environment. The agent supplies only the
        # workspace-relative submission and the fixed mode flag, so the
        # credential never appears in argv or TASK.md.
        parts = [
            "uv", "run", "--directory", _shell(str(repo)),
            "python", "-m", "taic.selfcheck_bridge",
            "--workspace", _shell(str(work)),
            "--kernel", _shell(name),
            "--quick" if mode == "quick" else "--timed",
        ]
        return " ".join(parts)
    if mode == "timed":
        parts.extend(["--self-check-dir", _shell(str(_self_check_dir(brief)))])
        parts.append("--reps")
        parts.append(str(int(brief.reps)))
        parts.append("--min-improvement")
        parts.append(str(brief.min_improvement))
        parts.append("--noise-z")
        parts.append(str(brief.noise_z))
        if brief.seed_source and not brief.seedless:
            parts.extend(["--seed-report", _shell(str(work / "report.json"))])
        if brief.require_contract_launch:
            parts.append("--require-contract-launch")
    elif brief.require_contract_launch:
        parts.append("--require-contract-launch")
    return " ".join(parts)


def _host_probe_command(brief: SessionBrief) -> str:
    """@brief 拼出在 CPU 上编译并试跑受限 C99 ``host/tiling.c`` 的自检命令。

    @param brief 本场会话的契约。
    @return ``tcenv.cli host-probe`` 命令字符串。
    """
    repo = Path(brief.repo).resolve()
    return " ".join([
        "uv", "run", "--directory", _shell(str(repo)),
        "python", "-m", "tcenv.cli", "host-probe", _shell(brief.task_name),
        "--source", "<你的 src 目录>/host/tiling.c",
        "--dtype", _shell(brief.dtype),
        "--size", _shell(brief.size),
        "--target", _shell(brief.target_id),
    ])


def _sweep_command(brief: SessionBrief) -> str:
    """@brief 拼出 ``sweep-v2`` 命令。只在 ``sweep_tool`` 打开时写进任务书。

    @param brief 本场会话的契约。
    @return 在仓库根跑 ``tcenv.cli sweep-v2`` 的命令字符串。目录由写核的人自己准备。
    """
    repo = Path(brief.repo).resolve()
    parts = [
        "uv", "run", "--directory", _shell(str(repo)),
        "python", "-m", "tcenv.cli", "sweep-v2", _shell(brief.task_name), "<候选目录>",
        "--dtype", _shell(brief.dtype),
        "--size", _shell(brief.size),
        "--target", _shell(brief.target_id),
    ]
    if brief.v2:
        from .track_prompt import prompt_style_for_id

        if prompt_style_for_id(brief.track_id).explicit_track:
            parts.extend(["--track", _shell(brief.track_id)])
    # 配额目录是本场 .selfcheck，和普通 --timed 同一份。候选目录只提供文件。
    parts.extend(["--self-check-dir", _shell(str(_self_check_dir(brief)))])
    parts.extend(["--reps", str(int(brief.reps))])
    parts.extend(["--noise-z", str(brief.noise_z)])
    parts.extend(["--min-improvement", str(brief.min_improvement)])
    return " ".join(parts)


def _ab_command(brief: SessionBrief) -> str:
    """@brief 拼出 ``ab`` 命令。只在本题是 v2 标准题、dtype 受支持且不是 host bridge 会话时写进任务书。

    这一段不跟 ``sweep_tool`` 走：``sweep-v2`` 消耗 ``--timed`` 配额，``ab`` 只读。
    和 ``_sweep_command`` 同一种拼法：仓库目录走 ``--directory``，其余参数取本场的。
    候选文件由写核的人自己造；第一份是对照。不传 ``--self-check-dir``，因为 ``ab``
    不读写自测账本，也不占 ``--timed`` 配额。

    @param brief 本场会话的契约。
    @return 在一段 GPU 窗口里交错计时多份候选的命令字符串。
    """
    from .track_prompt import prompt_style_for_id

    repo = Path(brief.repo).resolve()
    parts = [
        "uv", "run", "--directory", _shell(str(repo)),
        "python", "-m", "tcenv.cli", "ab", "<候选A>", "<候选B>",
        "--task", _shell(brief.task_name),
        "--dtype", _shell(brief.dtype),
        "--size", _shell(brief.size),
        "--target", _shell(brief.target_id),
    ]
    if prompt_style_for_id(brief.track_id).explicit_track:
        parts.extend(["--track", _shell(brief.track_id)])
    return " ".join(parts)


def _feedback_check_command(brief: SessionBrief) -> str:
    """@brief 拼出检查 ``FEEDBACK.md`` 格式的命令。

    @param brief 本场会话的契约。
    @return 在会话工作目录里跑 ``taic.agent_feedback check`` 的命令字符串。
    """
    work = _work_path(brief)
    repo = Path(brief.repo).resolve()
    return " ".join([
        "uv", "run", "--directory", _shell(str(repo)),
        "python", "-m", "taic.agent_feedback", "check", _shell(str(work / "FEEDBACK.md")),
        "--work", _shell(str(work)),
    ])


def _clip_bytes(text: str, limit: int) -> str:
    """@brief 按字节预算截断 UTF-8 文本，且不切碎字符。

    @param text 待截断的文本。
    @param limit 字节上限。
    @return 不超预算时为原文，否则为截断后的文本；边界上的多字节字符被丢掉而不是切一半。
    """
    raw = (text or "").encode("utf-8")
    if len(raw) <= limit:
        return text
    return raw[: max(0, limit)].decode("utf-8", "ignore")


_TRUNC_MARK = "\n…（本段已截断；全文见本目录文件）"


def _cap_within(text: str, limit: int) -> str:
    """@brief 裁到一个严格的字节上限内，连截断标记也算在上限里。

    ``_cap_task`` 的上限只管正文，标记另算；给别的段落预留字节时不能让它越界。

    @param text 段落文本。
    @param limit 包含截断标记在内的总字节上限。
    @return 不超过 ``limit`` 字节的文本。
    """
    body = (text or "").strip()
    if len(body.encode("utf-8")) <= limit:
        return body
    return _cap_task(text, max(0, limit - len(_TRUNC_MARK.encode("utf-8"))))


def _cap_task(text: str, limit: int) -> str:
    """@brief 按字节预算裁掉一个动态段落。

    全文仍然留在磁盘上，裁剪处会写一行标记说明这件事。

    @param text 段落文本。
    @param limit 字节上限。
    @return 首尾去空白的段落；超预算时截断并追加一行截断标记。
    """
    body = (text or "").strip()
    if len(body.encode("utf-8")) <= limit:
        return body
    return _clip_bytes(body, max(0, limit)).rstrip() + _TRUNC_MARK


def render_contract(brief: SessionBrief, *, max_bytes: int = TASK_MAX_BYTES) -> str:
    """@brief 渲染写进 ``TASK.md`` 的 KDA 形状任务契约，动态段有硬字节预算。

    契约、签名、命令与证据规则是必需段。统一态势块最先进入动态区，内部按
    overlay、宿主账本、队友未核实线索排序并共享独立字节预算；账本可能在这道预算内
    按整行缩短。其余成绩单、失败反馈、NOTES、历史与额外证据按优先级在整体预算内加入，
    被省掉的段落会点名仍然保存它的文件名。平台期仍预留字节，不会被后面的 NOTES 挤掉。

    @param brief 本场会话的契约。
    @param max_bytes 整份 TASK.md 的字节预算，缺省 ``TASK_MAX_BYTES``。
    @return TASK.md 的完整文本（末尾一个换行）。
    """
    quick = _check_command(brief, "quick")
    timed = _check_command(brief, "timed")
    from .track_prompt import prompt_style_for_id

    track_style = prompt_style_for_id(brief.track_id).style_id if brief.v2 else "msl-single"
    submit = submission_name(brief.task_name, brief.dtype, brief.size, brief.label, brief.file_ext)
    from .situation_block import DYNAMIC_BUDGET_BYTES, situation_for_brief

    situation = situation_for_brief(brief)
    situation_text = situation.text
    overlay_present = bool(brief.harness_overlay)
    lines = [
        f"# 目标",
        (f"把算子 `{brief.task_name}` 写成 {brief.language_label}，dtype `{brief.dtype}`，规模 `{brief.size}`。"
         if brief.v2 else
         f"把 Triton 算子 `{brief.task_name}` 写成 {brief.language_label}，dtype `{brief.dtype}`，规模 `{brief.size}`。"),
        brief.description.strip(),
        "",
    ]
    if brief.v2:
        lines += [
            "规格是上面的 OpSpec 题面与派生 ABI；没有 Triton 源。下面的只读参考实现是判分 oracle，不许 import，也不许抄进候选：",
            "```python",
            brief.reference_source.rstrip(),
            "```",
            "",
        ]
    else:
        lines += [
            "Triton 源码是规格，按它的语义写，不按名字或注释：",
            "```python",
            brief.triton_source.rstrip(),
            "```",
            "",
        ]
    lines += [
        "# 正确性",
        f"容差 |out - ref| <= {brief.rtol} * |ref| + {brief.atol_rel} * scale。",
        "NaN、Inf 必须和参考一致，符号也要一致。输入保持 `device const`，不许改。",
        "声明 `zero` 的工作区在每次计时迭代里由评测填零，这次填零算进你的时间；没声明 `zero` 的工作区保留你的 Host Tiling 计划写进去的内容。",
        "",
        "# 约束",
        brief.contract_text.strip(),
        "",
        "签名骨架：",
        f"```{brief.source_fence}",
        brief.abi_stub.rstrip(),
        "```",
        "",
        ("本场交付的是 `tilelang-pipeline/2`：写 TileLang Python DSL，不写 MSL。候选必须包含 `kernel.py` 和 "
         "`host/execution_geometry.json`；算法、IRModule work-list、grid/threads 与 workspace 都由你决定。声明一个 "
         "`KERNEL` 或有序 `KERNELS`，几何中的 kernel 名要与 frontend 发出的符号一致。不要交 `taic-launch` 块、"
         "HostTilingPlan 或生成的 MSL。"
         if track_style == "tilelang-pipeline" else
         "本场交付的是 `msl-bundle`：dispatch 由 `host/execution_geometry.json` 决定（grid/threads、stage 顺序、workspace 名单），`/* taic-launch */` 块仍必须恰好一个，但它只承担 `math fast|safe` 与 workspace↔ABI 交叉检查。"
         "把 `device/**/*.metal`、`host/tiling.c`（受限 C99 Host Program，变长/输入驱动调度必选）或 `host/tiling.json`（仅限与输入无关的线性填表，二者二选一不可共存）、`host/execution_geometry.json` 打包成一个 envelope 交卷，不要只交一个代码块。"
         "每个 stage 的 `[[buffer(0..n-1)]]` 槽位必须从 0 连续编号，外层按参数名字绑定该 stage 实际用到的 ABI 张量与 workspace。"
         "`threadgroup` 参数本期不支持，`threadgroup_bytes` 写 0。"
         if track_style == "msl-bundle" else
         "必须自带且只能带一个 `/* taic-launch */` 块：外层不会替你选 grid/threads。写成 "
         "`launch NAME grid=16,1,1 threads=128,1,1`，NAME 与你的 kernel 函数同名。`grid=(16, 1, 1)` 和 `grid=16, 1, 1` 是同一个网格。"
         "除法必须整除。不是合同常量的名字，编译前就会被拒绝。`math fast` 或 `math safe` 只能有一行。"
         if brief.v2 else
         "没有 `/* taic-launch */` 时，启动配置用契约里的。有的话，写成 "
         "`launch NAME grid=16,1,1 threads=128,1,1`。`grid=(16, 1, 1)` 和 `grid=16, 1, 1` 是同一个网格。"
         "除法必须整除。不是契约常量的名字，编译前就会被拒绝。`math fast` 或 `math safe` 只能有一行。"),
        "最多 32 段。不许纹理。不许把任何旧核原文贴回来。",
        "着色器校验在你退出之后由外层做。插桩会把线程组内存报大，边界写保守些。",
        *(
            [
                "",
                "# 打包与自测（TileLang）",
                "1) 在 `src/kernel.py` 写 `@T.prim_func`；2) 写 `src/host/execution_geometry.json`（闭集：`schema_version`/`source`/`stages`）。",
                "打包命令（直接覆盖交卷文件，原子替换；不要手写 base64 或 manifest，packer 不执行候选）：",
                "```",
                f"uv run --directory {brief.repo} python scripts/tilelang_pack.py --src <你的 src 目录> --out {submit}",
                "```",
                "自测命令已带 `--track tilelang-pipeline`，它读取 envelope；`--quick` 看编译/ABI/安全/正确性，`--timed` 才有时间。",
            ]
            if track_style == "tilelang-pipeline"
            else []
        ),
        *(
            [
                "",
                "# 打包与自测（msl-bundle）",
                "1) 在 `src/device/` 下写至少一个 `*.metal`；"
                "2) 写 `src/host/tiling.c`（受限 C99 Host Program，读取 `inputs->cu_seqlens` 等写出有效 span 并返回 `0`/`SF_HOST_OK`；"
                "与输入无关的纯线性填表才写 `src/host/tiling.json` 的 `kind: linear`，两者严禁同时存在）；"
                "3) 写 `src/host/execution_geometry.json`（闭集：`schema_version`/`source`/`stages`；由 `host/tiling.c` 写入的 workspace 严禁再标 `\"zero\": true`）。",
                "若使用 `host/tiling.c`，先在 CPU 上单独编译并试跑 Host Program（不占 GPU）：",
                "```",
                _host_probe_command(brief),
                "```",
                "打包命令（支持 `host/tiling.c` 或 `host/tiling.json`，直接覆盖交卷文件，原子替换；不要手写 base64 或 manifest）：",
                "```",
                f"uv run --directory {brief.repo} python scripts/msl_bundle_pack.py --src <你的 src 目录> --out {submit}",
                "```",
                "自测命令已带 `--track msl-bundle`，它读的是 envelope 本身；`--quick` 只看编译/ABI/安全/正确性，"
                "`--timed` 才有时间。不要新建第二个 `taic-launch` 块，也不要 `#include \"...\"`。",
            ]
            if track_style == "msl-bundle"
            else []
        ),
        f"本场要交的文件是 `{submit}`。外层只读这个文件。开场时它不存在。",
        f"你写了它，外层就把里面的内容当作你交回的核。你不写它，外层记这场没有交回内核。",
        f"`{brief.seed_name}` 在有种子时已经放在本目录，只供阅读。外层不读它。改它不算交卷。",
        f"某版一过 `--quick` 就用 `cp` 复制成 `{submit}.tmp`，再用 `mv` 替换成 `{submit}`，别等结束；更快且合格也这样替换。无合格版时放最近一版，不抄种子。checkpoint 不代替外层判卷。",
        "",
        "`experience.md` 是这个项目已经测过的东西：哪些启动契约与 tile 划算、哪些算子已经贴着带宽屋顶、"
        "哪个库换了算法。它是线索不是规则：你自己测出来的数比它高。",
        "",
        "# 前提要自己测",
        "成绩单、上一轮笔记和参考资料里关于这台机器的断言（某种操作数类型的矩阵乘加多快、某条指令存不存在、某个上限是多少）都是假设，不是事实。成绩单印了按操作数类型实测的矩阵峰值；再往细的速率没有人替你测过。若一句断言决定某个算法能不能做（例如「这种数据类型进矩阵单元就慢一倍」），先写一个几十行的小探针把它测出来，再决定放弃。只凭一句没测过的断言放弃的方向，不算试过；放弃时把这句断言原样写进 NOTES 并标「未验证」，下一轮可以重开。探针的写法在技能 `taic-tools` 里。",
        "",
        "# 验证命令",
        "只对答案，不计时：",
        "```",
        quick,
        "```",
        "",
        "# 评测命令",
        "对答案并计时。协议和外层相同。自测数字只供你判断，不进种子，也不进对外的加速比。",
        "```",
        timed,
        "```",
        "上面两条命令里的交卷文件和 report.json 是绝对路径。不要改成相对路径。",
        "命令会把一行结果追加到本目录的 `self_checks.jsonl`。出现过 timeout 或 crash 之后，再跑 `--timed` 会被拒绝。",
        *(["交卷前请在 `--timed` 后面加 `--validate` 跑最后一次：那一遍会开插桩校验（抓越界和竞争），外层也会做同一件事，早发现能省一场会话。"] if brief.selfcheck_allow_validate else []),
        f"这个目录最多记 {brief.selfcheck_max_timed} 次 `--timed`，累计 {brief.selfcheck_max_gpu_s:g} 秒。超过之后 `--timed` 会拒绝，你仍可交卷，外层照常测。",
        "在本目录运行。GPU 锁是机器上那一把，不要改锁路径，也不要自己另写一把。",
        "一个不返回的核会冻住显示器。",
        "",
        "# 晋升标准",
        f"外层换种子要同时快过 {brief.min_improvement} 倍，并且超过 {brief.noise_z} 个标准误。",
        "这个门槛要用你这一版自己的 cv，所以这里不算一个目标微秒数。`--timed` 每次会印「够换种子」或「不够」。那一行注明自测不算数。",
    ]
    if brief.seedless:
        lines += [
            "",
            f"现在没有种子，也没有 `{brief.seed_name}`。先把一颗核写进 `{submit}`。外层评测合格，它就成为种子。",
        ]
        if brief.prior_drafts.strip():
            lines += [
                "",
                "# 前面的初稿",
                brief.prior_drafts.strip(),
                "这一稿要换一个算法族，不要沿用上面已经写过的方向。",
            ]
    lines += [
        "",
        "# 这个系统怎么工作",
        "你在一场接力里：两个委员会轮流，一轮一场新会话，对话不带过去。外层判卷是机械的。你自报的数字不进种子，也不进对外的加速比。",
        "固定的是合同签名、容差、围栏和预算。可质疑的是笔记、文档和队友留下的前提。你可以读整个仓库，只能写本目录。",
        f"本场的主产出始终是 `{submit}`；先写一版可交的核，再实验。`NOTES.md`/`FEEDBACK.md` 当场追加；每版记一行，每个坑或否决前提也记一行。",
        "给系统的建议只给人看，有人在看板复核后改仓库。给下一棒的避坑提示只在本运行内往下传，不跨题目。放弃某个方向所依据的断言必须写进「被否决的前提」节，不要夹在避坑里。",
        "**没有内容就不要写。** 你的输出按 token 计费：某一节没话说就整节省略，不要写「无」「（空）」「none」这类占位符——它们是纯成本，看板还要逐条清理。整份 `FEEDBACK.md` 都没有内容时，不要创建这个文件。",
        "文件开头一行 `kind: prompt|skill|tool|rule|decision`，可以写多个，用逗号分开；没有系统层面的建议或求助时，这一行也不要写。",
        "有内容时按这五个标题写，只写有话的那几节：`# 需要帮助`、`# 对系统的建议`、`# 卡住的原因`、`# 给下一棒的避坑提示`、`# 被否决的前提`。"
        "缺权限、sudo、许可证、凭据：当场写 `# 需要帮助`，能绕开也写。建议附 ```harness-proposal 块（见 HARNESS.md）。",
        "被否决的前提只写这两种：",
        "`[已实测: 文件名 | 一句命题 | 数字和单位]`",
        "`[未验证 | 一句命题 | 为什么没测]`",
        "探针格只写一个文件名。参数写进命题格或数字格。引用同运行别的会话，写 `r9.p0/sim_w63.py` 这种以 `agent_work` 为根的路径。",
        "「已实测」要写清测的是哪条命题。「会不会算错」和「误差多大」是两条。",
        "写完跑一次：",
        "```",
        _feedback_check_command(brief),
        "```",
        "比较两版快慢或做消融之前，先读技能 `taic-tools` 的「测量」节。动手前先读本目录的 `device.md` 和 `experience.md`。再查仓库 `docs/`、本运行 `agent_work/*/NOTES.md`。",
    ]
    lines += [
        "",
        "# 证据",
        "在本目录维护 `NOTES.md`：每一版改了什么、自测微秒和 cv、留下还是放弃、理由。",
    ]
    if brief.record_direction:
        lines.append(
            "NOTES.md 的第一行写成 `direction: <算法族或启动几何>`。没有这一行时，外层记为未声明。"
        )
    lines += [
        "涉及硬件上限的断言（速率、指令、容量）必须附探针文件名和实测数字；没有实测的写「未验证」。被否决的方向连同否决它的数字一起记，方便下一位复核。",
        "这是交给下一位的记录。下一位看不到这次对话。",
        "",
        f"交卷文件 `{submit}` 里一直放目前最好的一版。外层只读这个文件。",
    ]
    # 静态段的文字留在这个函数体里，因为 ``current_prompt_sha1`` 只哈希注册过的函数源码
    # （``taic/trust.py::_PROMPT_FUNCTIONS``）。搬进 helper 会让任务书改字却不动指纹，
    # 旧授权就会无声地继续有效。``taic/task_delivery.py::_sweep_suffix`` 另有一份独立的
    # 副本做静态边界对账，两份字节由 ``tests/shared/test_taskbook_ab.py`` 钉死；命令本身
    # 仍只有 ``_sweep_command`` 与 ``_ab_command`` 各一份定义。
    #
    # ``ab`` 不跟 ``sweep_tool`` 共用一个开关：``sweep-v2`` 每份文件各走一次完整外层评测、
    # 消耗 ``--timed`` 的 20 次/120 秒配额，默认关有配额理由；``ab`` 只读，不写 `.selfcheck`、
    # 不占配额、``promotable=false``。唯一仍要排除的是 host bridge（``selfcheck_socket`` 非空）：
    # 那条路径的计时在远端，本机 ``ab`` 的读数不代表权威口径。所以 ``sweep_tool`` 关着时
    # 只写 ``ab`` 那一节；开着时两节都写，sweep 那段的指针照旧跟着 ``ab`` 段同生同灭。
    ab_available = brief.v2 and brief.dtype in AB_DTYPES and not brief.selfcheck_socket
    # ab 只对 CLI 的 --dtype 取值（fp16/bf16）与 v2 题写：i32 题（tasks/sem_int_*）
    # 与 v1 题拿到的是 argparse 必然拒绝或绑不上的命令，不该出现在任务书里。
    ab_lines = (
        [
            "",
            "# 同一段窗口里比较多个变体",
            "`sweep-v2` 每份文件各跑一次外层评测，名次里带着窗口之间的漂移。要看同一段 GPU 窗口里谁快，用 `ab`：给 2 到 16 份完整候选文件，它交错计时，第一份是对照。它读的是融合命令缓冲的 GPU 时间戳，和 `--timed` 报的 `candidate_gpu_us_median` 同一个量；每份给 median、min、cv，再给每份相对对照的逐轮配对比，`--json` 打 `tcenv.ab.1`。",
            "**只读**：不写 `.selfcheck`、不占 `--timed` 的 20 次/120 秒配额、文档里 `promotable` 是 `false`。这是你自己的工地测量，不是发布证据，也不能代替交卷前那次 `--timed`。",
            "正确性问本题自己的 quick 评测：算错的文件仍会计时（消融要看那个时间），但标成不可排序、不进名次；不安全的文件不进计时循环；第一份必须算对，否则整次拒绝。",
            "`--control` 不是 `ab` 的参数，它加在计时那条 `eval-v2` 上：`eval-v2 ... --timed --control`。同一段窗口里把同一份字节再启动一次，报告里 `benchmark.control.resolvable_relative` 就是这段窗口能分辨的最小相对差别，同一份字节本该读 1.000。它默认关，计时成本翻倍。这版快了 1% 而它大于 1%，就是这段窗口分不清这个差。",
            "```",
            _ab_command(brief),
            "```",
        ]
        if ab_available
        else []
    )
    if brief.sweep_tool and brief.selfcheck_socket:
        lines += [
            "",
            "# 一条命令比较多个变体",
            "这场的计时评测走 host bridge。这里不提供 `sweep-v2`，以免绕过远端评测和 host 权威配额。",
        ]
    elif brief.sweep_tool:
        rank_line = (
            "名次按各自对最强基线的加速比。噪声用加速比的标准误和本场的 `noise_z`。缺统计量标成未知。"
            "这一版不把多个候选放进同一个进程里交错计时"
        )
        # 指针只在紧跟的那一节真的存在时指过去；否则任务书会指一个没有的段落。
        rank_line += "；要在一段窗口里排先后，用下面那条 `ab`。" if ab_available else "。"
        lines += [
            "",
            "# 一条命令比较多个变体",
            "把最多 16 个完整候选文件放进一个目录。文件由你自己生成。框架不提供模板，也不替你选参数。",
            "每个文件走和 `--timed` 相同的外层评测。候选目录只放文件；自测行记在本场 `.selfcheck`，和普通 `--timed` 共用 20 次、120 秒和挂死记录。",
            "任何一个 timeout 或 crash 会立刻停下，之后的计时，包括普通 `--timed`，都会被拒绝。",
            rank_line,
            "```",
            _sweep_command(brief),
            "```",
        ]
        lines += ab_lines
    elif ab_available:
        # ``sweep_tool`` 关着：只有 ab 段，不写 sweep-v2 段，也不写那段候选目录说明。
        lines += ab_lines
    out = "\n".join(lines) + "\n"
    blocks: list[tuple[str, str]] = []
    if situation_text:
        # G6: one cleaned dynamic block and one shared budget. Overlay remains
        # first inside it, followed by the host ledger and unverified peer leads.
        blocks.append(("本轮态势", situation_text))
    if not brief.seedless:
        # An active reviewed tip is more important than the scorecard. The unified
        # situation block stays first so a nearly full contract cannot squeeze it out.
        context = ["", "# 当前现场", f"种子在 `{brief.seed_name}`。交卷写 `{submit}`，不要改种子文件。"]
        if brief.scorecard:
            context += ["", "外层成绩单：", _cap_task(brief.scorecard, 1000)]
        if brief.bound_line:
            context += ["", _cap_task(brief.bound_line, 300)]
        blocks.append(("当前现场", "\n".join(context) + "\n"))
        if brief.failure:
            blocks.append(("上一轮外层失败反馈", "\n\n上一轮外层失败反馈：\n" + _cap_task(brief.failure, 1000)))
        if brief.notes_summary:
            blocks.append((
                "上一轮 NOTES",
                "\n\n上一轮 NOTES（硬件上限类断言未附实测数字的，按未验证处理）：\n" + _cap_task(brief.notes_summary, 1800),
            ))
        if brief.plateau:
            blocks.append((
                "平台期",
                "\n\n# 平台期\n" + _cap_task(
                    "这一场不在当前结构上微调。从没被计时否定的方向里另选算法族或启动几何。"
                    "先在 NOTES 写下假设是什么、依赖哪几条记录、什么观察会否定它。",
                    900,
                ),
            ))
        if not brief.use_task_ledger and brief.history:
            blocks.append(("最近的历史", "\n\n最近的历史：\n" + _cap_task(brief.history, 400)))
        if brief.evidence:
            blocks.append(("现场证据", "\n\n" + _cap_task(brief.evidence, 600)))
        blocks.append((
            "自测对照",
            "\n\n" + _cap_task(
                "合同里的外层成绩和你自己跑出来的数字对不上时，先把评测命令里的交卷文件换成 "
                + _shell(str(_work_path(brief) / brief.seed_name))
                + " 跑一次 `--timed`，再改。交卷前的自测用上面的命令，文件名是交卷文件。",
                400,
            ),
        ))

    omitted: list[str] = []
    # The active overlay is already first in ``blocks``. Reserve only a small note when
    # the overlay is present; reserving the full note as well would leave no room for a
    # nearly full contract plus the reviewed tip.
    # For v2 tasks whose mandatory statement + generated host_contract.h + reference oracle
    # already exceed the default 12KB v1 budget (e.g. varlen_kda is ~90KB), guarantee at least
    # 6000 bytes of dynamic budget so the current-site scorecard, failure feedback, NOTES and
    # peer tips are never completely starved in rounds 2+.
    base_bytes = len(out.encode("utf-8"))
    effective_max = (
        max(max_bytes, base_bytes + 6000)
        if brief.v2 and max_bytes == TASK_MAX_BYTES and base_bytes + 2400 > max_bytes
        else max_bytes
    )
    limit = max(0, effective_max - (200 if situation_text else 420))
    # The unified situation block is already first and manages the overlay /
    # ledger / peer layers within its own budget. Only the plateau still needs
    # a full-text reservation here. When situation text exists, also reserve a
    # bounded current-site span so the seed and scorecard are not squeezed out.
    reserve_after = [0] * len(blocks)
    has_situation = any(name == "本轮态势" for name, _text in blocks)
    for i in range(len(blocks) - 2, -1, -1):
        name, text = blocks[i + 1]
        keep = name == "平台期" and brief.plateau
        reserve = len(text.encode("utf-8")) if keep else 0
        if has_situation and name == "当前现场":
            reserve = min(420, len(text.encode("utf-8")))
        reserve_after[i] = reserve_after[i + 1] + reserve
    for i, (name, text) in enumerate(blocks):
        room = limit - len(out.encode("utf-8")) - reserve_after[i]
        if name == "本轮态势":
            fitted = situation_for_brief(
                brief, budget_bytes=min(DYNAMIC_BUDGET_BYTES, max(0, room)), strict_budget=False,
            )
            if fitted.text and len(fitted.text.encode("utf-8")) <= room:
                out += fitted.text
                continue
            # Only an impossible fixed-heading/ledger fit drops the whole block.
            omitted.append(name)
            continue
        if name == "当前现场":
            # A block that already fits is written verbatim, including the seed
            # line and scorecard. Only an actually oversized block is trimmed.
            if len(text.encode("utf-8")) <= room:
                out += text
                continue
            # Keep the seed line and as much of the scorecard as the remaining room allows,
            # instead of dropping the whole block and leaving the agent without its scorecard.
            # Also leave the active overlay its reserved bytes even when the current-site
            # block would otherwise fit exactly.
            cap = max(0, room - 120)
            if cap >= 80:
                trimmed = _cap_task(text, cap)
                if trimmed:
                    out += trimmed
                    continue
            omitted.append(name)
            continue
        if room <= 0:
            omitted.append(name)
            continue
        if len(text.encode("utf-8")) <= room:
            out += text
            continue
        if name == "上一轮 NOTES" and room >= 80:
            # NOTES still live in NOTES.md. Give the space to the ledger.
            out += _cap_within(text, room)
            continue
        omitted.append(name)
    if omitted:
        full_note = (
            "\n\n# 本轮省略（上下文预算）\n"
            f"以下段落因 {effective_max} 字节预算未附：" + "、".join(omitted) + "。\n"
            "全文在本目录的 NOTES.md、FEEDBACK.md、feedback.jsonl 和 state.json；需要时读取，不要假设它们为空。\n"
        )
        compact_note = (
            "\n\n# 本轮省略（上下文预算）\n"
            "全文在本目录的 NOTES.md、FEEDBACK.md、feedback.jsonl 和 state.json；需要时读取，不要假设它们为空。\n"
        )
        note = compact_note if overlay_present else full_note
        room = effective_max - len(out.encode("utf-8"))
        if len(note.encode("utf-8")) > room:
            # Preserve the actionable file pointer instead of clipping the full
            # omission list halfway through a word. The structured receipt keeps
            # the complete omitted-block list even when this note becomes compact.
            note = compact_note
        if room > 0:
            out += _clip_bytes(note, room)
    return out


def _self_check_summary(work: Path) -> tuple[int, int, float, int]:
    """@brief 汇总自测日志。

    超时说明 GPU 不再应答；崩溃是 worker 侧的错误（SchemaError、OOM、被杀掉的子进程），
    不能触发挂死熔断。

    @param work 会话工作目录。
    @return ``(checks, timeouts, gpu_s, crashes)``，即自测次数、超时数、GPU 秒数与崩溃数；
        日志不存在时为全 0。
    """
    from tcenv.selfcheck import authority_log

    # Prefer the host record: the agent can edit or delete either workspace
    # mirror, but must not be able to hide a timed-out self-check from the
    # outer hang breaker.
    path = authority_log(work)
    if not path.is_file():
        path = work / "self_checks.jsonl"
    if not path.is_file():
        return 0, 0, 0.0, 0
    count = timeouts = crashes = 0
    gpu_s = 0.0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        count += 1
        if row.get("status") == "timeout":
            timeouts += 1
        elif row.get("status") == "crash":
            crashes += 1
        elapsed = row.get("elapsed_s")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            gpu_s += float(elapsed)
    return count, timeouts, gpu_s, crashes


def _guidance_source(brief: SessionBrief, name: str, fallback: Path) -> Path:
    """@brief 取一份指导文件：本运行有冻结快照就用快照，否则用仓库里的文件。

    @param brief 本场会话的契约。
    @param name 文件名，如 ``device.md``。
    @param fallback 仓库里的原始路径。
    @return 实际要用的文件路径。
    """
    if brief.guidance_dir:
        snap = Path(brief.guidance_dir) / name
        if snap.is_file():
            return snap
    return fallback


def _resolve_guidance(brief: SessionBrief) -> tuple[dict[str, Path], tuple[str, dict | None] | None]:
    """@brief 解析本场会话的指导文件，并在写会话文件之前完成经验渲染/摘要核对。

    不创建 ``work`` 目录，也不写任何文件；:func:`validate_session_guidance` 与
    :func:`stage_guidance` 共用这一份逻辑，避免提前写入之后再被拒绝。

    @param brief 本场会话的契约。
    @return 已选源文件映射与经验渲染结果。
    """
    mapping = (
        ("device.md", skill_path("device", brief.target_id)),
        (f"{brief.reference_skill}.md", skill_path(brief.reference_skill, brief.target_id)),
        ("experience.md", skill_path("experience", brief.target_id)),
    )
    chosen_for: dict[str, Path] = {}
    experience_payload: tuple[str, dict | None] | None = None
    for name, src in mapping:
        chosen = _guidance_source(brief, name, src)
        if not chosen.is_file():
            continue
        chosen_for[name] = chosen
        if name != "experience.md":
            continue
        # Resolve the experience text before copying anything. A lightweight brief
        # with no binding never reads ``repo``. A recorded render digest that
        # disagrees with this raw text is refused before any session file is written.
        from .experience_overlay import render_session_experience

        experience_payload = render_session_experience(brief, chosen.read_text(encoding="utf-8"))
    return chosen_for, experience_payload


def validate_session_guidance(brief: SessionBrief) -> None:
    """@brief 在写任何会话文件之前跑与 :func:`stage_guidance` 相同的渲染/摘要校验。

    The orchestrator calls this before it stages a seed report or creates the session
    directory.  A refused overlay digest therefore cannot leave an early ``report.json``,
    seed kernel or ``experience.md`` behind.  It writes nothing.

    @param brief 本场会话的契约。
    @raises ExperienceOverlayError 渲染或摘要不符时。
    """
    _resolve_guidance(brief)


def stage_seed_report(work: Path, brief: SessionBrief) -> None:
    """@brief 写种子 ``report.json`` 的唯一 writer。

    A non-seedless session gets the seed report; a seedless session is never written here and
    this function never deletes an existing file.  ``prepare_session`` and the orchestrator's
    pre-bridge staging both use this rule, so there is no second uncontrolled writer.

    @param work 会话工作目录。
    @param brief 本场会话的契约。
    """
    if brief.seed_report_json and not brief.seedless:
        (work / "report.json").write_text(brief.seed_report_json)


def stage_guidance(work: Path, brief: SessionBrief) -> None:
    """@brief 把设备说明、经验文件和语言参考拷进会话工作目录。

    运行里有冻结快照时优先用快照。

    @param work 会话工作目录，不存在时创建。
    @param brief 本场会话的契约。
    """
    work.mkdir(parents=True, exist_ok=True)
    chosen_for, experience_payload = _resolve_guidance(brief)
    for name, chosen in chosen_for.items():
        if name == "experience.md":
            # The frozen snapshot keeps the raw file for provenance; only the verified
            # sections reach the session workdir (reported/stale/retired and raw
            # ``[harness …]`` bullets stay out of the prompt). A treatment binding
            # appends one frozen overlay after that filter. No binding keeps the
            # filtered file byte-identical and removes a sidecar left by an earlier arm.
            text, record = experience_payload
            (work / name).write_text(text, encoding="utf-8")
            sidecar = work / "experience_overlay.json"
            if record is None:
                sidecar.unlink(missing_ok=True)
            else:
                from .experience_overlay import dumps

                sidecar.write_text(dumps(record), encoding="utf-8")
        else:
            shutil.copyfile(chosen, work / name)



_WORK_KEEP = frozenset({"NOTES.md", "FEEDBACK.md", "self_checks.jsonl", "TASK.md", "HARNESS.md", ".selfcheck", ".notes"})


_EVIDENCE_TOKEN = re.compile(r"[A-Za-z0-9_./-]+\.(?:py|metal|md|json|sh|txt)")


def evidence_candidates(text: str, *, limit: int | None = 16) -> list[str]:
    """@brief 从反馈或笔记文本里取出被点名的相对路径候选。

    只做格式与安全筛选，不检查文件是否存在：远端 workspace 要先用这份清单去取文件，再决定
    哪些真的存在。``..``、绝对路径和兄弟会话路径在这里就被丢掉。

    @param text FEEDBACK.md 或 NOTES.md 的文本。
    @param limit 候选数量上限；``None`` 表示不设上限（prune 保留集合仍按旧行为）。
    @return 去重后的 POSIX 相对路径，保持出现顺序。
    """
    from .workspace_env import WorkspaceError, _safe_relative

    found: list[str] = []
    seen: set[str] = set()
    for token in _EVIDENCE_TOKEN.findall(text or ""):
        clean = token.strip()
        if clean.startswith("PWD/"):
            clean = clean[4:]
        if clean.startswith("runs/"):
            continue
        parts = Path(clean).parts
        if not parts:
            continue
        # A token such as r11.p0/bench2.py belongs to a sibling work directory.
        if len(parts) > 1 and re.fullmatch(r"r\d+\.p\d+", parts[0]):
            continue
        try:
            relative = _safe_relative("/".join(parts))
        except WorkspaceError:
            continue
        if relative in seen:
            continue
        seen.add(relative)
        found.append(relative)
        if limit is not None and len(found) >= limit:
            break
    return found


def _evidence_paths(work: Path) -> set[str]:
    """@brief 取会话自己的反馈或笔记里点名的顶层条目。

    一条已实测的前提会指向探针文件。把这些文件归档掉，会让下一次解析把 ``verified`` 降级成
    ``downgraded``；所以那个文件（或它所在的整个小目录）留在原地。

    @param work 会话工作目录。
    @return 需要保留的顶层条目名集合。
    """
    text = ""
    for name in ("FEEDBACK.md", "NOTES.md"):
        path = work / name
        try:
            text += path.read_text(encoding="utf-8", errors="replace") + "\n"
        except OSError:
            continue
    keep: set[str] = set()
    for relative in evidence_candidates(text, limit=None):
        top = relative.split("/", 1)[0]
        if (work / top).exists():
            keep.add(top)
    return keep


def prune_work(work: Path, *, label: str, keep: set[str] | None = None, max_bytes: int = SCRATCH_MAX_BYTES) -> dict:
    """@brief 把会话的超额草稿归档，并从 ``agent_work`` 里删掉。

    外层要读的文件（NOTES、FEEDBACK、``.notes``、self_checks、TASK.md、kernel.metal、交卷文件）保留。
    其余东西——探针变体、``v/`` 消融源码、随手写的脚本——打成
    ``<run>/scratch/<label>.tar.gz`` 后删除。若压缩包本身超过 ``max_bytes``，就丢掉压缩包，
    改由一份 JSON 清单记录删了什么：这里要的是硬上限，不是无界的第二份拷贝。

    @param work 会话工作目录。
    @param label 会话标签，用作归档文件名。
    @param keep 额外要保留的顶层条目名。
    @param max_bytes 压缩包的字节上限，缺省 ``SCRATCH_MAX_BYTES``。
    @return 归档结果字典：``archived``、``archive``、``kept``、``bytes``、``reason`` 等。
    """
    work = Path(work)
    if not work.is_dir():
        return {"archived": [], "kept": [], "bytes": 0, "reason": "no work dir"}
    keep = set(_WORK_KEEP) | {str(name) for name in (keep or ())}
    keep |= _evidence_paths(work)
    entries = [path for path in work.iterdir() if path.name not in keep]
    kept = sorted(path.name for path in work.iterdir() if path.name in keep)
    if not entries:
        return {"archived": [], "kept": kept, "bytes": 0}

    def size_of(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    total = sum(size_of(path) for path in entries)
    run_dir = work.parent.parent
    scratch = run_dir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label or work.name).strip("-") or "session"
    archive = scratch / f"{safe}.tar.gz"
    index = 1
    while archive.exists():
        archive = scratch / f"{safe}.{index}.tar.gz"
        index += 1
    archived: list[str] = []
    reason = ""
    try:
        with tarfile.open(archive, "w:gz") as tar:
            for path in entries:
                tar.add(path, arcname=path.name)
                archived.append(path.name)
    except (OSError, tarfile.TarError) as exc:
        reason = f"archive failed: {type(exc).__name__}"
        archived = []
        archive.unlink(missing_ok=True)
    if archive.is_file() and archive.stat().st_size > max_bytes:
        reason = f"archive over {max_bytes} bytes"
        archive.unlink(missing_ok=True)
    if reason:
        (scratch / f"{safe}.json").write_text(json.dumps({
            "label": label, "reason": reason, "bytes": total,
            "entries": [{"name": path.name, "bytes": size_of(path)} for path in entries],
        }, indent=1), encoding="utf-8")
    # 压缩失败时压缩包已被删掉，源文件是唯一的拷贝；只有“超过硬上限”这条有文档的
    # 路径（留了 JSON 清单）才允许继续删源文件。
    if not reason.startswith("archive failed"):
        for path in entries:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
    return {
        "archived": archived,
        "archive": str(archive) if archive.is_file() else None,
        "kept": kept,
        "bytes": total,
        "reason": reason,
    }


@dataclass(frozen=True)
class PreparedSession:
    """The canonical host files one session starts from, and the prompt-surface hashes.

    ``run_kernel_agent`` writes these before ``hmz exec`` starts; the optional SSH workspace
    runner writes the same files and then stages exactly this list, so both placements hand
    the agent the same contract, seed and guidance.
    """

    submit: str
    seed: str
    files: tuple[str, ...]
    task_sha256: str
    skill_sha256: str
    prompt_surface_sha256: str
    delivery_receipt_path: str = ""


@dataclass(frozen=True)
class HmzInvocation:
    """What one ``hmz exec`` process left behind, before any artifact is interpreted."""

    status: str  # ok, timeout, failed
    returncode: int | None
    stdout: str
    stderr: str
    #: The same human-readable failure the pre-refactor ``run_kernel_agent`` reported.
    error: str
    spent: dict
    saw_tokens: bool
    cost_usd: float | None
    elapsed_s: float
    argv: tuple[str, ...]


def prepare_session(
    brief: SessionBrief,
    work: Path,
    *,
    remote_workspace: bool = False,
    flow: Path = FLOW,
    task_text: str | None = None,
) -> PreparedSession:
    """Write the canonical local session directory and hash its prompt surface.

    This is the one place a session's inputs are created, for both placements.  The local
    TASK renderer is byte-for-byte the one used before the optional transport existed; a
    remote workspace gets its own renderer that does not print control_host paths.
    ``task_text`` replaces that renderer when the caller already has the TASK body.

    @param brief the session contract.
    @param work canonical host work directory; created if missing.
    @param remote_workspace render the transport-only TASK for a session with no local check.
    @param flow the flow directory whose skills are part of the prompt surface.
    @param task_text TASK.md 的全文。``None`` 时仍走原来的本地或远程渲染。
    @return the prepared paths and hashes.
    """
    work.mkdir(parents=True, exist_ok=True)
    submit = submission_name(brief.task_name, brief.dtype, brief.size, brief.label, brief.file_ext)
    submit_path = work / submit
    submit_path.unlink(missing_ok=True)
    seed_path = work / brief.seed_name
    seed_wanted = bool(brief.seed_source) and not brief.seedless
    # The seed kernel is prompt surface too. Session guidance is staged before it,
    # because the experience render and its digest checks live there and a refused
    # render/digest must not leave an early seed kernel or a fresh report.json behind.
    # ``report.json`` keeps the old rule: this function only writes it, never deletes
    # one, so a seedless session's pre-existing copy stays byte-identical.
    if not seed_wanted:
        seed_path.unlink(missing_ok=True)
    stage_guidance(work, brief)
    if seed_wanted:
        seed_path.write_text(brief.seed_source)
    stage_seed_report(work, brief)
    from .harness import write_template

    write_template(work)
    renderer = "override" if task_text is not None else ("remote" if remote_workspace else "local")
    from .situation_block import SituationBudgetError

    try:
        if task_text is not None:
            rendered_task = task_text
        elif remote_workspace:
            from .workspace_prompt import render_remote_contract

            rendered_task = render_remote_contract(brief)
        else:
            rendered_task = render_contract(brief)
        (work / "TASK.md").write_text(rendered_task)
        from .workspace_env import prompt_surface_digest

        task_sha, skill_sha, combined = prompt_surface_digest(work, flow)
        from .task_delivery import record_receipt

        _receipt, receipt_path = record_receipt(
            brief, work, rendered_task, renderer=renderer, task_sha256=task_sha,
        )
    except SituationBudgetError as exc:
        (work / "TASK.md").unlink(missing_ok=True)
        from .task_delivery import record_situation_failure

        record_situation_failure(work, exc.receipt, renderer=renderer)
        raise
    files = ["TASK.md"]
    if seed_path.is_file():
        files.append(brief.seed_name)
    for name in ("report.json", "HARNESS.md", "device.md", f"{brief.reference_skill}.md", "experience.md", "experience_overlay.json"):
        if (work / name).is_file():
            files.append(name)
    return PreparedSession(
        submit=submit,
        seed=brief.seed_name,
        files=tuple(files),
        task_sha256=task_sha,
        skill_sha256=skill_sha,
        prompt_surface_sha256=combined,
        delivery_receipt_path=str(receipt_path or ""),
    )


def _bridge_token(brief: SessionBrief) -> str:
    """Read this session's short-lived selfcheck token, if a bridge was provisioned."""
    if not brief.selfcheck_socket:
        return ""
    if not brief.selfcheck_token_file:
        raise AgentError("a host selfcheck bridge needs a per-session token file")
    try:
        token = Path(brief.selfcheck_token_file).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise AgentError(f"cannot read the host selfcheck token: {exc}") from exc
    if not token or len(token) > 512:
        raise AgentError("the host selfcheck token is empty or too large")
    return token


def hmz_argv(
    brief: SessionBrief,
    prepared: PreparedSession,
    *,
    binary: str,
    provider: str,
    model: str,
    effort: str | None,
    turn_output_tokens: int,
    turn_minutes: int,
    session_cost_cap_usd: float | None,
    env_specs: Sequence[str] = (),
    flow: Path = FLOW,
    assistant_spec: str | None = None,
) -> list[str]:
    """Build the exact ``hmz exec`` line for one session.

    ``env_specs`` is empty for every default run, so the local argv is unchanged.  A remote
    workspace adds one ``-e`` mapping and nothing else.  ``assistant_spec`` is a test seam
    for the deterministic fake-agent simulation; production always uses ``agent_spec``.
    """
    flow_minutes = int(turn_minutes) + WRAP_MINUTES + FLOW_SLACK_MINUTES
    return [
        binary, "exec", "-f", str(flow),
        *[part for spec in env_specs for part in ("-e", spec)],
        "-a", f"assistant={assistant_spec or agent_spec(provider, model, effort)}",
        "-p", f"turn_output_tokens={int(turn_output_tokens)}",
        "-p", f"turn_minutes={int(turn_minutes)}",
        "-p", f"wrap_output_tokens={WRAP_OUTPUT_TOKENS}",
        "-p", f"wrap_minutes={WRAP_MINUTES}",
        "-p", f"submit_name={prepared.submit}",
        "-p", f"seed_name={prepared.seed}",
        "-p", f"budget.duration={flow_minutes}m",
        *(["-p", f"budget.cost={float(session_cost_cap_usd):g}"] if session_cost_cap_usd is not None else []),
        "--json",
        "--", f"Read TASK.md in this directory and do it. Write the finished kernel to {prepared.submit}. The search does not read {prepared.seed}.",
    ]


def invoke_hmz(
    brief: SessionBrief,
    *,
    work: Path,
    prepared: PreparedSession,
    provider: str,
    model: str,
    effort: str | None,
    prices: Prices,
    turn_output_tokens: int,
    turn_minutes: int,
    session_cost_cap_usd: float | None = None,
    hmz: str | None = None,
    timeout_s: float | None = None,
    env_specs: Sequence[str] = (),
    flow: Path = FLOW,
    assistant_spec: str | None = None,
) -> HmzInvocation:
    """Run one ``hmz exec`` and collect its streams, status and token counts.

    The session is billed whether or not the process exits cleanly, so a timeout is a
    returned status rather than an exception.
    """
    binary = hmz or shutil.which("hmz")
    if not binary or not Path(binary).is_file():
        raise AgentError("hmz is not on PATH; install it with `uv tool install hmz`")
    bridge_token = _bridge_token(brief)
    argv = hmz_argv(
        brief, prepared,
        binary=binary, provider=provider, model=model, effort=effort,
        turn_output_tokens=turn_output_tokens, turn_minutes=turn_minutes,
        session_cost_cap_usd=session_cost_cap_usd, env_specs=env_specs, flow=flow,
        assistant_spec=assistant_spec,
    )
    if timeout_s is None:
        timeout_s = process_timeout_s(turn_minutes)
    status = "ok"
    error = ""
    started = time.monotonic()
    try:
        from tcenv.children import forget, kill_group, popen_group

        # Do not inherit a previous session's bridge capability. The only
        # surviving token is this session's short-lived selfcheck token, and
        # only when a bridge was actually provisioned.
        env = dict(os.environ)
        for name in ("TAIC_SELFCHECK_SOCKET", "TAIC_SELFCHECK_TOKEN", "TAIC_SELFCHECK_TOKEN_FILE"):
            env.pop(name, None)
        if bridge_token:
            env["TAIC_SELFCHECK_SOCKET"] = brief.selfcheck_socket
            env["TAIC_SELFCHECK_TOKEN"] = bridge_token
        proc = popen_group(
            argv, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env, preserve_env=("TAIC_SELFCHECK_TOKEN",) if bridge_token else (),
        )
    except OSError as exc:
        raise AgentError(f"could not start hmz: {exc}") from exc
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            kill_group(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                kill_group(proc)
                stdout, stderr = "", ""
            status = "timeout"
            error = f"hmz did not finish within {timeout_s:.0f}s"
    finally:
        kill_group(proc)
        forget(proc)
    elapsed = time.monotonic() - started
    stream = (stdout or "") + "\n" + (stderr or "")
    spent, saw_result = spend_from_stream(stream)
    cost = dollars_for(spent, prices) if saw_result else None
    returncode = proc.returncode
    if status != "timeout" and returncode not in (0, None):
        status = "failed"
        error = (stderr or stdout or "").strip()[-400:]
    return HmzInvocation(
        status=status,
        returncode=returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        error=error,
        spent=spent,
        saw_tokens=saw_result,
        cost_usd=cost,
        elapsed_s=elapsed,
        argv=tuple(argv),
    )


def collect_session(
    brief: SessionBrief,
    work: Path,
    invocation: HmzInvocation,
) -> AgentResult:
    """Read the canonical local files back into the result the outer loop consumes.

    For a remote workspace the runner has already materialized exactly these files into
    ``work``; this step is identical for both placements, which is what keeps candidate
    layout, feedback parsing, self-check counting and pruning on one code path.
    """
    submit_path = work / submission_name(brief.task_name, brief.dtype, brief.size, brief.label, brief.file_ext)
    bundle_bad_utf8 = False
    from .track_prompt import prompt_style_for_id

    envelope_delivery = prompt_style_for_id(brief.track_id).envelope if brief.v2 else False
    if envelope_delivery:
        # An envelope travels as exact bytes: ``read_text`` normalizes CRLF and replaces invalid
        # UTF-8 with U+FFFD, which turns a legal bundle into "a taic-file body is not followed by
        # its end marker".  ``kernel_text`` is skipped for the same reason: it extracts a fenced
        # code block, and an envelope is not one.
        raw = submit_path.read_bytes() if submit_path.is_file() else b""
        if not raw:
            source = None
        else:
            try:
                source = raw.decode("utf-8")
            except UnicodeDecodeError:
                # Never raise here: this runs inside the billed session, so raising would lose the
                # cost and rewrite the outcome as ``agent_failed``.  The typed rejection is
                # recorded after the status is known.
                source = None
                bundle_bad_utf8 = True
    else:
        # The session is already billed at this point. A non-UTF-8 byte in a comment must degrade to a
        # replacement character, not raise away the AgentResult that carries the cost.
        written = submit_path.read_text(encoding="utf-8", errors="replace") if submit_path.is_file() else ""
        source = kernel_text(written, brief.kernel_name, source_fence=brief.source_fence, source_name_pattern=brief.source_name_pattern or None)
    notes = ""
    notes_path = work / "NOTES.md"
    if notes_path.is_file():
        notes = notes_path.read_text(encoding="utf-8", errors="replace")
    from .agent_feedback import FILE_CAP, read_feedback_text

    feedback, _over = read_feedback_text(work / "FEEDBACK.md")
    if len(feedback) > FILE_CAP:
        feedback = feedback[-FILE_CAP:]
    protected = _self_check_summary(_self_check_dir(brief))
    # The workspace-root ``self_checks.jsonl`` is agent-writable and no current flow
    # writes it; only a host-authority record for the root may move the outer hang
    # breaker (the remote runner already refuses forged rows the same way).
    from tcenv.selfcheck import authority_log as _authority_log

    beside = _self_check_summary(work) if _authority_log(work).is_file() else (0, 0, 0.0, 0)
    checks = protected[0] + beside[0]
    timeouts = protected[1] + beside[1]
    gpu_s = protected[2] + beside[2]
    crashes = protected[3] + beside[3]
    status = invocation.status
    error = invocation.error
    diagnostics = diagnostics_from_stream(invocation.stdout or "")
    response = str(diagnostics.pop("_response_text", "") or "")
    diagnostics["hmz_returncode"] = invocation.returncode
    if status == "timeout":
        diagnostics["failure_class"] = "timeout"
    elif status == "failed":
        diagnostics["failure_class"] = "process_failed"
    elif source is not None:
        diagnostics["failure_class"] = ""
    elif diagnostics["last_terminal_kind"] == "failed":
        diagnostics["failure_class"] = "turn_failed"
    elif diagnostics["last_terminal_kind"] == "result":
        diagnostics["failure_class"] = "no_submission_after_result"
    else:
        diagnostics["failure_class"] = "no_submission"
    if bundle_bad_utf8 and status == "ok":
        # The one case this branch owns: the session finished normally and wrote its submission, but
        # the bytes are not text.  A timeout/process failure keeps its own class (setting it here
        # would hide an agent/provider failure behind a delivery verdict).
        diagnostics["delivery"] = {
            "stage": "delivery",
            "reason": "invalid_utf8",
            "path": str(submit_path),
            "message": (
                "the submitted bundle file is not valid UTF-8; re-package it and submit the envelope bytes "
                "unchanged"
            ),
        }
        diagnostics["failure_class"] = "candidate_delivery"
    if not error and source is None and diagnostics["last_error"]:
        error = diagnostics["last_error"]
    diagnostics_path = ""
    if source is None and response:
        # A normal answer with no submission is the one case where a short response preview is
        # needed to diagnose an irrelevant/model-confused turn. Never persist the whole stream.
        run_root = work.parent.parent if work.parent.name == "agent_work" else work.parent
        folder = run_root / "agent_diagnostics"
        name = (_NAME_PART.sub("_", brief.label).strip("._") or "session") + f"-{time.time_ns()}.json"
        path = folder / name
        detail = dict(diagnostics)
        detail["label"] = brief.label
        detail["response_preview"] = _diagnostic_text(response, _DIAG_PREVIEW_CHARS)
        try:
            from .control import write_json_atomic

            folder.mkdir(parents=True, exist_ok=True)
            write_json_atomic(path, detail)
            diagnostics_path = path.relative_to(run_root).as_posix()
        except OSError as exc:
            diagnostics["diagnostics_write_error"] = f"{type(exc).__name__}: {exc}"[:180]
    try:
        pruned = prune_work(
            work, label=brief.label,
            keep={submission_name(brief.task_name, brief.dtype, brief.size, brief.label, brief.file_ext), brief.seed_name},
        )
    except OSError as exc:  # pruning is housekeeping; it must not discard the billed session
        pruned = {"error": f"{type(exc).__name__}: {exc}"}
    return AgentResult(
        source=source, cost_usd=invocation.cost_usd, cost_incomplete=not invocation.saw_tokens,
        status=status, error=error,
        spent=invocation.spent, notes=notes, feedback=feedback, self_checks=checks, self_check_timeouts=timeouts,
        self_check_crashes=crashes, self_check_gpu_s=gpu_s, pruned=pruned,
        diagnostics=diagnostics, diagnostics_path=diagnostics_path,
    )


def run_kernel_agent(
    brief: SessionBrief,
    *,
    work: Path,
    provider: str,
    model: str,
    effort: str | None,
    prices: Prices,
    turn_output_tokens: int,
    turn_minutes: int,
    session_cost_cap_usd: float | None = None,
    hmz: str | None = None,
    timeout_s: float | None = None,
    task_text: str | None = None,
) -> AgentResult:
    """@brief 跑一场 hmz 会话。

    超时也照样返回内核文件，不抛异常：会话已经计费，成本必须带回给调用方。

    @param brief 本场会话的契约。
    @param work 会话工作目录，不存在时创建。
    @param provider provider 名。
    @param model 模型名。
    @param effort 推理强度；为空时不带后缀。
    @param prices 该模型的费率。
    @param turn_output_tokens 这一回合的输出 token 上限。
    @param turn_minutes 这一回合的分钟预算。
    @param session_cost_cap_usd 这次 attempt 的外层 hmz 美元上限；None 时不加 ``budget.cost``。
    @param hmz hmz 可执行文件路径；``None`` 时从 PATH 上找。
    @param timeout_s 进程墙钟超时秒数；``None`` 时按回合预算推算。
    @param task_text 传给 ``prepare_session`` 的 TASK.md 全文；``None`` 时仍渲染原来的契约。
    @return 本场会话的结果。
    @raises AgentError hmz 不在 PATH 上，或进程起不来时。
    """
    binary = hmz or shutil.which("hmz")
    if not binary or not Path(binary).is_file():
        raise AgentError("hmz is not on PATH; install it with `uv tool install hmz`")
    _bridge_token(brief)  # both checks happen before any session file is written
    prepared = prepare_session(brief, work, task_text=task_text)
    invocation = invoke_hmz(
        brief, work=work, prepared=prepared,
        provider=provider, model=model, effort=effort, prices=prices,
        turn_output_tokens=turn_output_tokens, turn_minutes=turn_minutes,
        session_cost_cap_usd=session_cost_cap_usd, hmz=binary, timeout_s=timeout_s,
    )
    return collect_session(brief, work, invocation)


def agent_for_script(script, kernel_name: str):
    """@brief 给「假 chat 客户端就是唯一模型」的那些测试用的替身。

    一次调用是一场会话。第一次无种子的调用是草稿；之后的调用依次要 plan A、B、C，
    老的分脚本测试就是靠这个区分答案的。真实搜索不走这条路。

    @param script 假的 chat 脚本，接收消息列表并返回响应。
    @param kernel_name 期望的内核函数名。
    @return 一个 ``run(brief, tag)`` 可调用对象，返回 ``AgentResult``。
    """
    step = {"n": 0}

    def run(brief: SessionBrief, tag: str):
        del tag
        if brief.seedless and brief.failure:
            last = "The evaluation of your kernel failed\n" + brief.failure
        elif brief.seedless:
            last = "Translate this Triton kernel"
        else:
            title = "ABC"[step["n"] % 3]
            step["n"] += 1
            last = f"Implement exactly this optimization plan **{title}**\n" + (brief.history or "")
        resp = script([{"role": "user", "content": last}])
        text = ""
        choices = getattr(resp, "choices", None)
        if choices:
            text = choices[0].message.content or ""
        elif isinstance(resp, str):
            text = resp
        source = kernel_text(text, kernel_name, source_fence=brief.source_fence, source_name_pattern=brief.source_name_pattern or None)
        usage = getattr(resp, "usage", None)
        if usage is None:
            cost = 0.01
        else:
            hit = float(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
            miss = float(getattr(usage, "prompt_cache_miss_tokens", 0) or 0)
            out = float(getattr(usage, "completion_tokens", 0) or 0)
            cost = hit * 0.006 / 1_000_000 + miss * 0.30 / 1_000_000 + out * 1.20 / 1_000_000
        return AgentResult(
            source=source, cost_usd=cost, cost_incomplete=False,
            status="ok" if source else "failed", error="" if source else "no kernel",
        )

    return run


def preflight(committees, credentials: Path, hmz: str | None = None) -> None:
    """@brief 在任何会话开始之前，先查 hmz、流程目录、凭据和输出价格。

    @param committees 本次搜索的委员会列表，每个只看第一成员。
    @param credentials 凭据与价格文件的路径。
    @param hmz hmz 可执行文件路径；``None`` 时从 PATH 上找。
    @raises AgentError hmz 不在 PATH 上、kernel 流程目录缺失、assistant 规格 hmz 不接受，
        或某个成员的凭据与输出价格读不出来时。
    """
    binary = hmz or shutil.which("hmz")
    if not binary:
        raise AgentError("hmz is not on PATH; install it with `uv tool install hmz`")
    if not FLOW.is_dir():
        raise AgentError(f"kernel flow is missing: {FLOW}")
    for committee in committees:
        member = committee.members[0]
        effort = member.cfg.reasoning_effort
        spec = agent_spec(member.provider, member.model, effort)
        if not re.fullmatch(r"pi/[^/\s]+/[^:\s]+(?::[A-Za-z0-9._-]+)?", spec):
            raise AgentError(f"hmz would not accept -a assistant={spec}")
        load_prices(credentials, member.provider, member.model)
