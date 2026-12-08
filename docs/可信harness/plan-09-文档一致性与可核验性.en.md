[English](plan-09-文档一致性与可核验性.en.md) | [简体中文](plan-09-文档一致性与可核验性.md)

# plan-09: document consistency and verifiability

Status: a design plan, not yet implemented; check date: 2026-10-26. This round changes only Markdown under `docs/可信harness/`, and does not change code, configuration, PDFs, or tests; `taic`, a model, and a GPU were not run. The new files, commands, and checks below are plans and cannot be written as "already passed."

> **Reader guide, 2026-11-26**: the repository now has `tests/shared/test_docs_integrity.py` and `tests/shared/test_doc_visual.py`, covering entry documents, internal links/anchors, and the offline reader. This page's “no unified check” statement and paths such as `taic/doc_audit.py` remain a design snapshot from 2026-10-26. They do not mean there are still zero checks today, nor that the planned full doc↔code check has landed.

## Flow at a glance

A static check can find a broken link, a missing path, or constant drift, but it cannot prove a behavior statement or an effect conclusion. Classify the claim first, then choose the check.

```mermaid
flowchart TD
  D["One document claim"] --> C{"Which layer?"}
  C -->|"Link or path"| L["Check the relative target and anchor"]
  C -->|"Constant or code symbol"| S["Read-only AST / TOML comparison"]
  C -->|"Behavior or effect"| B["Behavior test, evidence, and human review<br/>static scanning cannot replace these"]
  L --> R["Report error / warning / unverified"]
  S --> R
  B --> R
  R --> N["Do not rewrite historical snapshots automatically"]
```

## Current decision

- **This batch does only**: relative links, a reconciliation of the README and the `plan-NN` set, document corrections (a)–(d), and a narrow check of `MAX_OVERLAY`, `TASK_MAX_BYTES`, evaluation `PROTOCOL_VERSION`, the current committee provider/model, and each flow's `_permission` against `docs/security.md`.
- **Inputs**: Markdown in this directory, the README/plan file set, `taic.toml`, and the source of the four constants.
- **This batch does not**: hundreds of `path:line` items as blocking or default warnings, network checks, a large PDF registry, or automatic rewriting; model-name drift in `AGENTS.md` is proposed as a separate document correction.
- **Completion product**: a read-only check report and a small number of explicit document patches; the fence write surface must be explained by the actual implementation, and the word `ALL` must not be read by itself. Line-number drift is for human review only; frozen designs move into `archive/` to shrink the maintenance surface.
- **Where failure goes**: read `logs/pytest/triage/triage_summary.md` and the handoff first; before the checker is implemented, a planned command must not be written as already run.

## 1. Angle and problem

Documents are the "contract" of this direction: agents read paths, switches, and safety boundaries from them, and people judge from them which numbers have already been verified. The problem is that documents, code, and configuration drift separately; a relative link still existing does not mean the link text, path depth, behavior claim, and configuration value are still correct.
This direction currently has no unified automatic check covering doc↔code/config, claim provenance, and links/paths. Existing local examples are writing the test layout as assertions (`tests/shared/test_structure.py:24-80`) and requiring `verified` experience to carry a source, a measurement, and a boundary (`tests/shared/test_wiki_experience.py:42-70`). That approach should be extended rather than inventing a separate faith in documents.
This pass did not find a general Markdown/doc drift checker in `scripts/` or `tests/`; a relative-link check that passed after the directory merge also has no repeatable command found inside the repository. Whether external CI has another check: **unverified**. Therefore "it was checked by hand once" cannot impersonate a regular regression.

## 2. Goals / non-goals

| Goal | Non-goal |
| --- | --- |
| Give the current implementation, the design baseline, historical snapshots, and unverified claims different verification rules | Turn all prose into a template, or let a regex judge whether natural language is true |
| Do a read-only report and a concrete correction list first, then add offline checks, and finally enter the regular CPU suite | Have this plan batch-edit documents, change run configuration, or rewrite historical runs |
| Provide a traceable check for links, paths, symbols, key constants, and configuration snapshots | Check external links online by default, automatically download literature, call a model, or use a GPU |
| Record source, version, and date for numbers, behavior claims, and paper citations | Use a passing check to replace a behavior test, human review, an evidence signature, or an effect experiment |
| Establish a lightweight maintenance routine for this folder and the paper index | Globally replace historical model names, old thresholds, and historical results with current values |

## 3. Current evidence and the concrete correction list

### (a) The pi session path has one extra level
- Current state: `docs/架构/hmz.md:63` writes `<epic>/<场次>/sessions/pi/sessions/`; the actual layout is composed by `humanize@19b3dc59:src/hmz/runtime/epic.py:145-146,902-903` and `src/hmz/coganchor/backends.py:2671-2676`, and there is no per-turn level. The docstring at `observe/detail.py:866` has the same extra level, while the glob at `observe/detail.py:875` is correct.
- Suggested text: "A pi session lives at `<epic>/sessions/<cli>/sessions/<workspace>/<started>_<id>.jsonl`; the current `cli=pi`, and there is no further nesting by session." Later, change only the explanation in `hmz.md` and that docstring, and keep the correct glob; other hmz versions are unverified.

### (b) Writing `hmz web` as "read-only"
- Current state: "a read-only view of Humanize sessions" at `docs/架构/hmz.md:85` can be read as the service being read-only, but `docs/架构/可观测.md:233` already says it can start or steer an epic; the source also has start/stop and a settings POST (`humanize@19b3dc59:src/hmz/web/held.py:86-100,753-790`, `src/hmz/web/settings.py:123-127`).
- Suggested text: "It uses epic/session only as a data source for auxiliary display, and does not read search candidates, the confirmation gate, or trust; but the service itself is not read-only, and includes start, stop, steer, and settings writes. Loopback, a key per start, the same-origin check, and the SameSite cookie are defenses, not an authorization that bypasses `taic`; page operations that start a real run need human authorization."

### (c) `online=NONE` is easy to read as the whole session being physically offline
- Current state: `docs/security.md:20` only says "does not provide web search/fetch"; in fact the network is cut under the CLI, and a loopback proxy allows only allowlisted hosts, while the model API must still be reachable (`humanize@19b3dc59:src/hmz/coganchor/fence/proxy.py:1-18,131-156`).
- Suggested text: "`_permission.online=NONE` means the CLI is forbidden to connect outward directly, and may reach only model/login-related allowlisted hosts through the loopback proxy; it does not provide general web search/fetch, but it does not mean the whole session is physically offline." Whether content can leave through an allowed host or a local service is still marked **unverified**, and is not written as absolute leak prevention.

### (d) Cache "not writable" is mixed up with "redirected"
- Current state: `docs/架构/hmz.md:62` writes that `~/.cache` and Clang's default module cache are not writable; the fence actually puts cache environment variables that cannot be written at the original location into this session's scratch (`humanize@19b3dc59:src/hmz/coganchor/fence/wrap.py:64-75,95-116`), which is the more precise claim.
- Suggested text: "`TMPDIR` points at this session's temporary directory; related cache environment variables are redirected to this session's scratch according to writability, including the default cache / Clang module-cache cases the document names." Do not infer from this that the original path is always writable, or that direct-path write capability has been fully verified; those are listed separately as **unverified**.

### (e) Committee configuration and "current default" document drift
- Current state: committees follow `[[committees.members]]` in `taic.toml`. second is now `kimi-code` / `k3.1-pro`. `docs/README.md` does not exist; do not recreate it. The Search section of `AGENTS.md` should match `taic.toml`. `kimi-k3` in historical pilot reports is the name at the time, and a check must not globally forbid old model names. Grant strings in `targets/apple-m4-max/trust.toml` do not automatically equal deployment identity.
- Suggested text (only for pages that describe the current state): "Committees follow `[[committees.members]]` in `taic.toml`; second is now `kimi-code` / `k3.1-pro`." Historical reports keep the value at the time and mark the snapshot date; a check must not globally forbid old model names. A mapping between a configuration name and an authorization name can be resolved only by a human-approved alias (plan-03); a document must not treat one name as the other. The Search section of `AGENTS.md` has already been written as this current value.

### (f) A literature item that failed to download has only a short note and lacks a durable status
- Current state: `docs/可信harness/papers/导读.md` records that the "Trustworthy LLM Harnesses…" preprint was not downloaded because of HTTP 403, and states that it has not been peer-reviewed; this is a correct starting point, but later retrieval, version, and review status have no unified field.
- Suggested text to append: "Full-text status=not obtained; latest attempt=`<实际日期>`, HTTP 403; verification status=original not read, bibliographic clue only." After a lawful copy is obtained, record the actual source URL, version, download date, filename, and SHA-256, then change the status; before it is read, its framework or numbers must not be paraphrased from the title.

## 4. Layers of verifiability

| Layer | What a machine can reliably check | Human review / boundary that must remain |
| --- | --- | --- |
| Markdown links and images | The relative target exists, URL decoding, out of bounds, `file` separated from the anchor | Whether the link text is apt; an external URL is syntax-checked by default and is not probed online |
| Inline paths and file existence | Registered repo-relative files/directories, line ranges, and an explicit `--run-config` file | `<id>`, `RUN_DIR`, command output, and archived artifacts cannot be failed with one cut |
| Terms and switch names | A registered vocabulary, TOML keys, CLI flags, and whether a configuration boolean still exists | The meaning of "read-only," "offline," and "default" cannot rest on keywords alone |
| Constants and configuration snapshots | Values extracted by AST/TOML, compared with registered document values; distinguish base, paper, and historical runs | Whether the document chose the right layer to write, and whether a historical difference is reasonable |
| Code symbols in files | Function/class/assignment symbols exist in the Python AST, without import or execution | A symbol existing does not prove the call chain, the deployed version, or correct behavior |
| Behavior claims and code | Whether a checkable route/constant/test reference exists, and the version is recorded | "Not writable," "no network," and "will start" must look at the actual implementation; an offline behavior test is added when necessary, and an untested external version is marked unverified |

## 5. Concrete mechanism suggestions

### 5.1 Where the offline checker lives, and its rules
- The core goes in `taic/doc_audit.py` and uses only the standard library to read text, AST, and TOML; `scripts/check_docs.py` is only the CLI. Both, plus `docs/doc_audit.toml` and `tests/support/doc_cases/`, are planned products and do not exist now. Default stdout; before exit it does not change documents, refresh SQLite, read credentials, or go online.
- Backend-independent assertions go in `tests/shared/test_doc_integrity.py`; minimal Markdown/TOML/AST fixtures go in `tests/support/doc_cases/`; only a loader/helper may live in `tests/support/`, and support does not hold `test_*.py`. Only Metal-specific document behavior goes into `tests/backends/metal/`, following `tests/README.md:71-99,116-152`.
- Static checks do not add `gpu`/`llm` markers; design them first as fast CPU cases. Whether `slow` is needed must be decided by measurement, and cannot be preset from the document count (marker rules are in `tests/README.md:154-190`).
- A full strict check covers real Markdown relative links; ignore example links inside fenced code, inline code, and HTML comments. Anchors are warning-only until the slug rule is fixed; external links are not requested by default.
- **Index and directory reconcile both ways.** The plan-link set in section 2 of `docs/可信harness/README.md` must equal the actual set of `docs/可信harness/plan-NN-*.md` (the historical file `human-in-loop…plan.md` does not count as plan-NN); a missing row, an extra row, or a mismatched filename or number is an error. The README plan index registers only the link and a one-sentence summary, and does not copy the plan's conclusion numbers. `papers/导读.md` is the only bibliographic and commentary source, and its §2 detailed entries are the authoritative place for numbers and definitions; if the §1 overview and the §3 mechanism table repeat a conclusion, they must be locatable to the same detailed entry, and must not add or rewrite a number in the index alone. The checker warns on a number that is unique to the index or inconsistent with the detailed entry, rather than forbidding the guide from writing commentary.
The following `repo_current`, external checkout, citation lint, and snapshot rules are later work and do not belong to this batch:

- Inline `path:line` / `path::symbol` first checks only claims registered in `docs/doc_audit.toml`. A missing path or symbol is an error; line-number drift is only a warning and suggests a new line number, so an unrelated insertion does not lock the document.
- **How to write an external checkout.** Documents in this repository cite sibling checkouts (for example `humanize@19b3dc59:src/…:line`, `kda-260927-kda/bench.py:55`), and those paths are not inside this repository, so a link/path checker cannot resolve them directly. Registering such a claim must use the `external` class, and `locator` must be written as `../<checkout>@<rev>:<repo相对路径>:<line>`; compare for real only when the sibling checkout exists and HEAD matches `<rev>`, otherwise report `unverified` rather than an error. An external path not written in this format always gets a "cannot locate" warning, and must not be judged as a file in this repository.
- Every claim in the manifest must contain `claim_class=repo_current|repo_historical|external|design|theory`, `source`, `source_version`, `locator`, `checked_at`, and `scope`; `external` also contains `evidence=author_report|secondary_report|author_repetition|local_reproduction|independent_reproduction`. A missing item is `unverified` and must not be written as a current fact.
- A paper citation may register `citation_locator`: the label set of `section|appendix|table|figure`, taken from an offline-extracted title/TOC (`pdftotext` text is enough, no network), for an **optional dangling-label lint**: a registered label not found in the text reports `citation_unresolved`, report-only, and does not block by default. **It can only find "a label that does not exist was cited"**; it is completely ineffective against "the label exists but the content does not support the conclusion" — the RRSI `B.6`/`E.2`, Harmony `App. C`/`K.6`, and HarnessDev `§5` found this round all really exist and would all be let through. High-impact citations still need a human spot check: `claim → local PDF filename + section/table/page + supporting passage`, and record the reviewer and the date.
- `theory` also contains `assumptions_locator`; a survey's corpus count/ratio also contains `corpus_locator`, the search window, and the cutoff. `verified_by_checker` only means fields and extractable values were checked; it cannot upgrade an author report, a formal argument, or a PDF hash into a local/independent reproduction; `independent_reproduction` is used only for a third-party reproduction with an independent subject and a checkable run.

### 5.2 A single source for constants, snapshots, and run_config drift
- Code/configuration is the only authority for the current value; the manifest registers only "document location + extraction rule + source location + claim type," and does not copy a third expected value. A new table may be generated directly; existing narrative uses a snapshot test and does not automatically overwrite prose.
- First registrations: `MAX_OVERLAY=1800` (`taic/harness.py:86`, characters), `TASK_MAX_BYTES=12_000` (`taic/kernel_agent.py:56`, UTF-8 bytes; "12KB" cannot be read as 12×1024), evaluation `PROTOCOL_VERSION="3"` (`tcenv/schema.py:16`), and the current committee provider/model (`taic.toml:52-57`); remote protocol `"1"` (`tcenv/remote/protocol.py:21`) is only a distinguishing note. Budget, preset merge, run_config, and external benchmark snapshots are later work and are not in this batch's acceptance.
- Budget must state the layer: paper constant `15.0` (`taic/llm.py:212,286`), base configuration `50.0` (`taic.toml:17`), `relay_budget_usd=2.0` (`taic.toml:19`, `taic/llm.py:323`). These are current source facts, not performance or cost numbers newly measured by this plan.
- Preset merge reuses only the pure file function `load_raw_config` (`taic/llm.py:348-377`); a document check must not call `load_config` (`taic/llm.py:381-408`), which reads credentials.
- `--config-drift` separately reports differences between the current base/paper configuration and the registered document; only an explicit `--run-config RUN_DIR/run_config.json` reconciles one frozen run with its historical document. The machine first reports `match / mismatch / expected_historical_difference / unknown`; `doc_stale` and `config_changed` can be judged only by a person using dates and git history, and the checker does not guess the cause. Never rewrite an old run_config to the current value, and do not scan `runs/` by default.
- Citing an external benchmark number requires an associated snapshot: `benchmark@version/split`, `task_role=development|feedback|heldout|OOD`, metric/full denominator and failure handling, harness/seed commit, model route, evaluator/judge, `evidence`, and the original-text location; a missing item can be marked only `unverified`.
- A cross comparison or a SOTA claim also needs `comparison_scope=paired_local|same_window|external_reference`, trials/aggregation (when the original text does not explain this well enough, the field value is `unclear`, the body is marked "not explained well enough," and the report status can still only be `unverified` and must not be upgraded to `verified_by_checker`), the evaluation window, model effort/decoding, budget/timeout/step cap, and memory/delegation/network/evolution switches; Creation/Evolution must also separately register creator-or-proposer, development env, executor, and frozen artifact. When comparison fields are incomplete, it can only be listed alone as an "author report," and must not be ranked.
- token/cost must declare the inclusion scope of creator/proposer, executor, judge, and probe; the checker only checks snapshot fields against document values/sources, does not claim to reproduce the experiment, and does not prove that configurations of different papers are comparable.

### 5.3 False-positive control, and not locking the documents
- The blocking scope contains only real relative links and explicitly registered `repo_current` claims; everything else is reported first. Placeholders, historical snapshots, external versions, and design examples are exempted with a machine-readable status; an exemption must carry a reason and a review date, and globally ignoring a word or a document is forbidden.
- The report distinguishes `verified_by_checker`, `stale`, `unverified`, and `not_applicable`; unchecked / not networked cannot be counted as a pass. A person may change wording as long as the registered machine-readable value, source, and status still agree.
- Changes to code line numbers, section numbers, titles, and numbers should output a correction suggestion rather than an automatic rewrite. Any automatic generation is limited to an explicitly marked generated region; human-review conclusions outside that region are not touched.

## 6. Document writing rules and a template for a new plan

1. Every document marks its type at the front, and the body clearly separates `设计基线 / 当前实现 / 未验证`; a historical snapshot must mark the snapshot date, mixed writing must be split into sections, and a goal sentence must not be written as already shipped. "Design baseline | current implementation | risk" at `docs/可信harness/架构与理论.md:411-419` is an existing example.
2. A factual number (threshold, amount, performance, sample count, test count) must give a source and a date in the sentence or a table note; section numbers are not in this class. A current constant gets `path::symbol + 核对日期`, a measurement gets `run/result 或命令 + 日期 + 范围`, and an external number gets the paper version and page/section. If it was not run, do not fill a result, and do not infer the current count from an old test count.
3. Unify terms: `默认` must name base/paper/effective run; `当前` means the current checkout and carries a check date; `只读` must separate data source from service route; `离线` must separate no web tool, a network fence, and a check that does not go online; `已验证` means only that the listed checks passed in the stated scope.
4. A paper entry writes at least the title, author/institution (mark unchecked if unknown), a persistent ID/URL, version and version date, publication status, retrieval date, and full-text location / not-obtained status; a local PDF also writes the actual `source_url`, download date, and `sha256`, and a cited conclusion or number also gives the page/section. A preprint always writes "preprint, not peer-reviewed; read the original before citing," and a formal venue must also give the official source; do not guess from arXiv.
5. A new filename uses `plan-NN-简短中文标题.md`, with NN starting at two digits; take the largest existing number in this folder and add one. The number is created after a maintainer registers it, is not reused, and does not overwrite; the historical `human-in-loop…plan.md` does not occupy the sequence. A concurrency conflict is resolved by the later creator changing the number; an old plan is not edited to make room.
6. When paraphrasing acceptance/reliability, return to the original definition, and separate `evaluated/admissible/selected` from evaluation uncertainty/search repetition; an author redrawing randomness and repeating the search is recorded only as `author_repetition`, and must not be written as a third-party reproduction. `显著/稳定/复现` must carry the corresponding interval, repetition count, and scope, and must not be used without evidence.
7. When citing both raw and audited definitions, the auditor, coverage, adjustment rule, and denominator must be listed side by side, and the two must not be swapped; "the audit did not find it" must not be changed into "it does not exist." `SOTA/最佳` is written only as an author/leaderboard claim with a comparison set and an as-of date, and `author_report` or `secondary_report` cannot be omitted.

The minimum template for a new plan is below; when a section has no content, write "none / unverified," and do not delete the status boundary:

```text
# plan-NN：标题
状态：设计计划（不是当前实现）；核对日期：YYYY-MM-DD；默认离线。
## 当前决定（本批做 / 不做 / 完成产物 / 失败去向）
1 目标与非目标
2 现状证据（稳定符号优先，path:line 只作当前快照）
3 分阶段步骤（每阶段输入、产物与退出条件）
4 离线验收（只列该阶段真实可运行项）
5 风险、回滚与其他 plan 边界
附录：文献与变更索引（可选；不重复正文）
```

This folder may later add an index registering each number, angle, status, and latest check date. The index uses Where to look in `docs/agent-skills.md` and `AGENTS.md`; do not create `docs/README.md`, and do not copy each plan's conclusions. A code/configuration change and the documents it affects should be updated in the same commit, or an explicit dated `stale/unverified` correction item should be left.

## 7. Paper index and material maintenance (later; not implemented in this phase)

- Supplementary downloads are looked up by hand in the order DOI/publisher or the preprint's official page, the author's public homepage, and an institutional repository; record each source and date, and do not bypass a 403, a captcha, or a paywall. If it is still unavailable, keep "not obtained / original not read," and do not impersonate having read it with a title or a second-hand abstract.
- A supplementary download is a separate online operation and does not belong to the default checker; if obtaining the material costs money, it **needs human authorization**, and is never an acceptance step. After a PDF is obtained, compute SHA-256 and record the file version; the hash proves only that the bytes match, not the source, peer review, or that the content is correct.
- `docs/可信harness/papers/导读.md` remains the only bibliographic and commentary source. **Planned additions** are machine-readable registry fields (the current `导读.md` has no `translations`/SHA fields, and the checker does not exist yet; see §1). An overview link is not a second bibliography; the planned checker reconciles detailed-entry records with PDFs in the `papers/` root both ways: a missing registered file, an unregistered file, or one file corresponding to several detailed entries is an error, and registered SHAs are checked. `<id>_<name>.zh.pdf` is grouped by basename into the same item's `translations`, does not require its own detailed entry, but must be able to find the corresponding English entry in the registry and register the translation SHA; a translation with no English original cannot be treated as "original read." The `2026-10-25` index snapshot (a first batch of 17, then 3 harness-measurement papers and 14 RSI topical papers added, 34 English original PDFs in total + several Chinese translations (as of 2026-10-25 21:36, 34 Chinese translations and 68 PDFs in total, using `find docs/可信harness/papers -maxdepth 1 -name '*.zh.pdf' | wc -l` and `find docs/可信harness/papers -maxdepth 1 -type f -name '*.pdf' | wc -l`; the Chinese-translation count and the total are moving quantities) + 2 blog posts; Chinese translations are not counted in the paper count) is not a permanent quota.
- The arXiv ID in a filename must equal the item's persistent ID; when the same ID+version corresponds to several SHAs, or the version is unmarked, do not overwrite silently, and send it to human review. A PDF existing, being readable, or having a matching SHA proves only that the artifact is registered, not the version content, the source, peer review, or a reproduction in this repository; do not hand-maintain a second synonymous list.
- Putting a PDF in the repository is weighed paper by paper: a publicly licensed original that needs offline page-by-page citation and a fixed version is suitable to store; a file with unclear license, a duplicate translation, large size pressure, or nobody citing it may keep only a persistent link, version, retrieval date, and known SHA. Restricted material and credentials must not be stored; deleting the current file also does not erase git history.
- Maintenance routine: run the offline check before merge; once a month, a human read-only drift report, and recheck failed downloads / new versions. When a new version is found, add a version record and do not silently overwrite the old citation; whether to change the adoption of a conclusion is still a human review.

## 7.1 Narrow check after new literature (2026-10-27)

This section records only document corrections already completed and later check points. **It does not start a registry, automatic download, or large-scale citation lint.**

- `papers/` now has **51 English originals + 35 Chinese translations, 86 PDFs in total** (counted on 2026-11-26; the 2026-10-27 inventory was 50 + 34, and the 16 newly moved in are included): `find docs/可信harness/papers -maxdepth 1 -name '*.pdf' ! -name '*.zh*.pdf' | wc -l` and `find docs/可信harness/papers -maxdepth 1 -name '*.zh*.pdf' | wc -l`; the authoritative place for bibliography and commentary is still [papers/导读.md](papers/导读.md).
- `docs/paper/` is a download index for public-account posts and NPU supplementary material, not a second bibliography for the trusted harness; the trusted-harness bibliography still has `papers/导读.md` as its only source. `论文价值评估.md`, `NPU与昇腾资料.md`, and `LLM与NPU-DSL：为什么被选中、如何为LLM设计.md` are internal study materials and cannot serve as independent external evidence.
- NKI-Agent, NPUEval, and JAXBench currently have only arXiv HTML / reading notes, **have no local PDF, and a local link must not be forged**. A new citation must distinguish "local PDF," "arXiv HTML," "local project/document," and "second-hand blog or notes."
- The public repository of CANNBot-DSL is samples/docs/accuracy tests, and the backend is provided by a wheel; as of the search, an official implementation of AscendCraft was not found; CAKE, CANNBot-CAKE, and CANNBot-DSL are different objects, and similar titles cannot be merged into one citation.
- What can still be checked repeatedly now is relative links, table column counts, fenced code, and whether a PDF is registered and exists. A link existing or a PDF being readable does not prove a paper's conclusion, version, peer review, or a reproduction in this repository.

## 8. Phased steps

- **Phase 0 (this batch): a narrow check and explicit corrections.** Do relative links, README/plan set reconciliation, document corrections (a)–(d), the four narrow constant/identity checks, and a boundary comparison of each flow's `_permission` with `docs/security.md`; model-name drift in `AGENTS.md` is proposed as a separate document patch and does not wait for the checker. A frozen design keeps only the archive link, and hundreds of line numbers are not treated as default warnings.
- **Later phases.** Registered `repo_current` symbols, run_config, the PDF registry, citation lint, CI inclusion, and online material maintenance are reviewed separately. Hundreds of `path:line` items do not enter blocking and do not enter default warnings; only stable symbols and the current snapshot are kept for human review.

## 9. Acceptance criteria (all offline commands)

This batch accepts only: Chinese/space relative links, fake links in fenced code, a README that under-registers, over-registers, or mis-registers a plan, the four narrow constants and the current provider/model, and the suggested text of (a)–(d). Drift in `AGENTS.md` is handled separately, and historical model names are not globally replaced; line-number drift does not enter blocking or default warnings. On failure, read `logs/pytest/triage/triage_summary.md` and the handoff first.

```bash
# 最小 checker 实现后才可运行
uv run python scripts/check_docs.py --root . --format text
uv run pytest -q -n 0 tests/shared/test_doc_integrity.py tests/shared/test_structure.py
```

The PDF registry, `citation_locator`, run_config drift, external benchmark snapshots, and network checks are all later work; a planned command must not be written as already passed.

## 10. Risks, rollback, boundaries, and references

- **False positives / locked text:** a regex may misread Markdown, and line numbers will drift. Bound the check by real links + registered claims, and warn only on line numbers; on rollback, remove the new test from the regular suite, keep the read-only CLI, and do not restore known-wrong wording.
- **One source becoming many:** the manifest, generated tables, and prose may drift again. expected is read only from code/configuration or a historical file; rolling back the generated region is enough, and human-reviewed text is not changed automatically.
- **False assurance:** a path existing, a hash matching, or "there is a test reference" does not prove that a behavior or a paper conclusion is true. The report must show the verification layer and unverified items, and all-green cannot replace safety or effect evidence.
- **Material risk:** PDFs may bring copyright, size, and stale-version problems; review before storing, and rollback only removes the binary that is currently unsuitable and keeps the bibliography, without pretending history can be erased.
- **Boundary:** plan-01/02 govern acceptance behavior and effect, plan-03/04 govern authorization and execution evidence, plan-05/06 govern review quality and runtime safety, and plan-07/08 govern the knowledge lifecycle and adoption cost; this document only repairs document claims, provenance, and repeatable checks, does not change those mechanisms, and does not impersonate plan-04's evidence signature with claim provenance.

## Appendix: literature and change index

For lookup only; the body is not restated round by round. Paper numbers were not reproduced in this repository.

| Date | Where it affects | Evidence file |
| --- | --- | --- |
| 2026-10-25 | Body rules and boundaries corresponding to the literature | `2609.01437_harnessdev.pdf`, `2608.08311_ouroboros-reviewed-core-evolution.pdf`, `2609.24972_rrsi-regularized-harness-rsi.pdf`, `2607.07663_rsi-survey-bounded-to-autonomous.pdf` |
| 2026-10-26 | Current decision, phases, acceptance, and cross-plan ownership | `审核意见-plan-01至09.md` |
| 2026-10-27 | Narrow check after new literature | 50 English + 34 Chinese translations = 84 PDFs; bibliography registration, the HTML/local-PDF distinction, and the internal-material boundary were added, and the registry was not started |
