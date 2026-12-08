[English](experience-overlay-injection.en.md) | [简体中文](experience-overlay-injection.md)

# Treatment injection of the experience overlay

P2-T connects the experience overlay frozen by P2-S into the real session of the treatment group (the side with the change under test). The default search and the control group (the side without the change) do not see this text. This phase does not start `taic run`, `taic resume`, or `taic track-explore --config`, and it does not run a GPU benchmark. Live search is not authorized and has not been executed. Plan 3 and Plan 4 are both unfinished. `publication_allowed=false`. NPU remains simulation-only.

`docs/架构/shape-portfolio实施计划.md` was pinned by P2-I. This page and `AGENTS.md` record this phase. The P2-S manifest, evidence, and contract keep their original bytes. This is the P2-T phase snapshot, checked against the archive on 2026-11-26; current status follows [AGENTS.md](../../AGENTS.md).

## Read first: injection is only one stage of the lifecycle

The **treatment group** sees the overlay under test, while the **control group** does not. A sidecar is the companion file that records the overlay path and digests. An overlay is prompt text, **not hardware evidence**. Successful injection proves byte and binding consistency, not that the lesson works, and grants no publication permission.

| Lifecycle question | Answer in this page |
| --- | --- |
| Where does the experience come from | P2-S curates and freezes it from traceable fresh subjects or explicit non-candidate probes. Sources and boundaries are in [verified-experience-search-prep.en.md](verified-experience-search-prep.en.md) |
| Who reviews it | People review the text and experiment protocol; a named approver separately authorizes GPU, spend, and δ. Scripts check bytes, bindings, and results but do not replace human review |
| How is it injected | Append exactly one frozen text to treatment's `experience.md`; run, sidecar, and on-the-spot render digests must agree |
| How adoption is decided | A later controlled pair uses its preregistered primary metric, not the fact that a session write succeeded |
| How it retires | A prompt/protocol change makes old grants stale; lessons marked `stale`/`retired` are filtered out. Frozen files and old runs stay unchanged, and stopping new bindings stops later injection |

```mermaid
flowchart LR
  source["reviewed sources"] --> frozen["P2-S frozen overlay"]
  frozen --> bind["P2-T explicit binding to a treatment run"]
  bind --> inject["session experience.md<br/>exactly one copy"]
  inject --> experiment["later controlled pairing<br/>not executed in this phase"]
  experiment --> decision{"does the primary metric support adoption?"}
  decision -->|no| stop["do not adopt or write global experience"]
  decision -->|yes| review["separate adoption and prompt-epoch review"]
  frozen -->|stale / retired| retire["filtered out<br/>stop new bindings and retain history"]
```

## Where the injection lands

The experience a kernel-writing agent reads is the `experience.md` that `prepare_session` places in the session directory. `stage_guidance` first takes the original bytes of this round's `agent_guidance/experience.md`, then applies the original filter.

The control group and the default search stop at this step. The filtered result is 13415 bytes, SHA-256 `e972450e333550739378afe9362e17470bc9f59fba089a849835e28402a8fea2`.

Before filtering, the treatment group appends P2-S `evidence/experience-overlay.md` after the original text. The rendered result is 25469 bytes, SHA-256 `8e5adbecd3f764904ceab72c2e35fc7534d08931fde0a24210292cdf23513304`. The marker sentence appears exactly once in the session file. The frozen snapshot itself stays the repository original, and the global `targets/apple-m4-max/experience.md` is not written.

The binding is recorded in this round's directory as `experience_overlay.json`. When `run_config.json` already exists, the same record, without the body text, is written to the top-level `experience_overlay`. The session directory's `experience_overlay.json` records the path, the byte SHA-256, the rendered SHA-256, `arm`, and the run once more. An environment variable does not constitute a binding.

Before the session file is written, these three records must agree: the run directory's `experience_overlay.json`, the object of the same name inside `run_config.json`, and the digest rendered this time from the frozen snapshot. The check includes `rendered_experience_sha256` and the byte count. Changing only the rendered digest is also rejected. It does not leave a session sidecar whose digest is correct while the run record is still the old value. When both files are present, deleting the `experience_overlay` key from `run_config.json` is rejected the same way, and that rejection happens before `device.md` and the session experience are written. `--render-only` does not write `run_config.json`. A treatment group that has only the run file is still legal. A session with no binding still does only the original filter, and it does not read `brief.repo`.

`taic/orchestrator.py` keeps the bytes in the P2-I manifest. The search entry is `experiments.common.run_one`: after the orchestrator has written `run_config.json` and the frozen snapshot, the treatment group calls `install_run_overlay`. The following `prepare_session` reads the binding from this round's directory. Resuming the same directory checks that record again. A run identity that does not match is rejected. Another round's control directory does not have this file.

The two render paths share the original filter. Only treatment appends the frozen text before filtering, and checks the binding against the on-the-spot render before writing the session.

```mermaid
flowchart TD
  raw["run frozen snapshot<br/>original experience.md"] --> control["control group / default search<br/>original filter only"]
  raw --> append["treatment<br/>append one frozen overlay after the original"]
  append --> filter["the same verified filter<br/>exactly one marker"]
  control --> control_out["session experience.md<br/>0 overlays"]
  filter --> verify{"before writing the session<br/>sidecar, run_config, and on-the-spot render agree?"}
  verify -->|yes| treatment_out["session experience.md<br/>exactly 1 overlay"]
  verify -->|no| reject["reject<br/>do not write session experience"]
```

The overlay is not a second task contract. A body that contains `## 任务合同` or 「这是权威任务规则」 ("this is the authoritative task rule") is rejected. An empty file, a digest that does not match, a path that leaves the repository, and a marker that is not exactly one copy are rejected the same way.

## Identity

| Item | After injection |
| --- | --- |
| current_prompt_sha1 | `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`, `prompt_changed=false` |
| experience.md | `3bc1760a4373329dc633a5193286ca41dbee82f8930ecccab959017675b81dba` |
| Task pack | 79 files, `b5b74185710e5c64cf55ed20cc472f3258e0fe2b1c631bb7f850eeb8dcbb069e` |
| Overlay file | `8e3b9f975cb3988e03af09a12e131bfdb8a699631c8780d544d3836f4bdb97cc` |
| msl-single system prompt for gemm_silu fp16 small | 36031 bytes, `b8446c3bfcececdd708561bc8d3e34365044320c9c291efed3812b0da8965f35`, the same for both groups, and it does not contain the marker |

`SearchConfig` has no new field. The default `run_config.json` does not contain `experience_overlay`. Both groups have the control defaults for `init_samples`, `task_ledger`, `plateau_after`, and `sweep_tool`. The committees are still first/second from `taic.toml`.

The experience plan's `search_eval_seed` is 7. `--execute` passes that value to both groups as `run_one(..., seed=7)`, and the orchestrator writes it as `seed` and `run_seed` in `run_config.json`. Both groups' confirmation master key is `confirmation_master_seed(7)`. The four-switch plan does not pass `seed`. Each run still draws its own `run_seed`.

The evaluation request during a v2 search is the literal 7 in the orchestrator (`phase_seed = 7 if self._v2`). In the trace, the `eval_seed` of a row with `eval_seed_from=search` records that literal, and the summarizer requires it to equal 7. That is not the return value of `eval_seed(run_seed, phase, label, source)`. That function derives a 48-bit seed for v1 search and for confirm, recheck, and domain. `eval_seed(7, "search", ...)` is not 7. Confirmation rows are not required to equal 7.

Pairing for the experience plan therefore looks at two things: the search-phase `eval_seed` is the literal 7, and both sides' `result.json` have `run_seed` equal to 7. Changing only a plan field, or copying a 7 into a `--render-only` manifest, does not write `run_config.json`. The four-switch summary does not read `run_seed`.

Before execution the frozen matrix is also checked. Each pair's task, dtype, size, and rep must be the same, with one cell each for control and treatment. Odd pairs are AB, even pairs are BA, and the cell count equals `tasks × pairs × 2`. `committees` must equal the first/second read from `taic.toml` at that time. It cannot be only a display field. If a cell or a committee does not match, the runner is refused before it is called.

After this round's absolute paths are canonicalized away, the two groups' `TASK.md` files are the same. The system prompts are the same. The only differences are the `experience.md` in the session and that digest sidecar.

## Rendering and approval

A dry-run of `experiments/search_yield_ab.py --factor experience-overlay` writes `injection_ready: true`. That means the injection path is connected. It does not mean the search has been approved.

`--render-only` calls `prepare_session` on four cells and writes `render-only.json`. It produces no candidate, calls no model, and is not a search result. Live search remains unauthorized and unexecuted.

`--execute` still has four gates: `--allow-spend`, `--allow-gpu`, a non-empty `--approved-by`, and a finite positive `--delta`. If any gate is missing it returns 2 before creating a directory. When all four are present, the treatment group hands the overlay path and the byte digest to the runner, and the control group does not carry those two items. This phase's approver, δ, and tolerable overrun are empty. Acceptance does not call the production implementation of this runner.

P2-S `manifest.sha256` keeps its original bytes. The live `experiments/search_yield_ab.py` and `tests/shared/test_experience_search_prep.py` already have different digests relative to that manifest. The rest of the P2-S deliverables still match the manifest.

## Still not authorized

- The approver, δ, tolerable overrun, and execution record are all empty. Even if a paired result is run later, a conclusion still cannot be drawn.
- $12 is still the commitment ceiling for "whether the next cell can start", not a bill ceiling.
- The global `experience.md` cannot be written with this overlay, or `current_prompt_sha1` would move.
- Plan 3 is not finished. Plan 4 has not started.
- `publication_allowed=false`. NPU remains simulation-only.
