[English](compact-experience-overlay.en.md) | [简体中文](compact-experience-overlay.md)

# Task-retrieved compact experience overlay

P2-V is the next experience text after P2-U `verdict=no_gain`. It prepares one short overlay only for `gemm_silu` / `fp16` / `small` / `apple-m4-max`, and it reuses the treatment injection that P2-T already verified. This phase does not install it as the default experience. It does not start `taic run`, `taic resume`, or `taic track-explore --config`, and it does not run a GPU benchmark. This is a new unapproved experiment. A live search is unauthorized and has not been executed. Plan 4 has not started. `adopt_compact_overlay=false`. `publication_allowed=false`. NPU remains simulation-only.

`docs/架构/shape-portfolio实施计划.md` is pinned by P2-I. This note and `AGENTS.md` record this phase. The full overlay of P2-S, the `no_gain` conclusion of P2-U, and the manifests from P2-I through P2-U keep their original bytes. This is the P2-V phase snapshot, checked against the archive on 2026-11-26; current status follows [AGENTS.md](../../AGENTS.md).

## Read first: where the compact overlay sits in the lifecycle

“Compact” only projects the full experience into shorter prompt text under exact task conditions; it does not upgrade the evidence level. An overlay is text read by the model, **not hardware evidence**. Every number in it still has to be checked against the original fresh subject or probe report.

| Term | Plain-language meaning | Boundary in this note |
| --- | --- | --- |
| exact four-tuple | task, dtype, size, and target must all be equal | No keyword or substring matching, which could install a lesson on the wrong task |
| projection | Select the one required lesson from reviewed experience | Changes text scope without rewriting the original evidence |
| treatment / control | The group with the overlay / the group without it | Task text, system prompt, and protocol must otherwise match |
| render-only | Render real sessions and check text and digests only | No model call, no candidate, and not a search result |
| `adopt_compact_overlay=false` | This compact text was not adopted as default experience | No online retirement is needed because it was never installed by default |

```mermaid
flowchart TD
  source["complete reviewed experience"] --> select["exact projection by task / dtype / size / target"]
  select --> compact["freeze the 974-byte compact overlay"]
  compact --> render["render-only: check both renderings and digests"]
  render --> gates{"named approval, GPU, spend, and δ for a new experiment?"}
  gates -->|no, the state here| dry["do not execute<br/>adopt_compact_overlay=false"]
  gates -->|a separate future phase| review["the code refusal must still be lifted and re-accepted<br/>P2-U approval cannot be inherited"]
  dry --> history["retain P2-U no_gain and this unexecuted preparation<br/>no global write and no publication"]
  source -->|obsolete lesson| retire["human-reviewed stale / retired mark<br/>filter it out without rewriting frozen history"]
```

For the full lifecycle of sources, review, injection, pairing, adoption, and retirement see [verified-experience-search-prep.en.md](verified-experience-search-prep.en.md). This page adds only an unauthorized, unexecuted compact candidate. If an adopted lesson later expires, retirement means stopping new bindings and marking it `stale`/`retired`, not rewriting an old run.

## How it is selected

The selector is an exact four-tuple, not a keyword filter. The only projection is:

| Field | Value |
| --- | --- |
| task | `gemm_silu` |
| dtype | `fp16` |
| size | `small` |
| target_id | `apple-m4-max` |
| lesson_id | `gemm-silu-reg` |
| projection_id | `gemm-silu-fp16-small` |

In the catalog, `gemm-silu-reg` has both small and paper. The body takes only the small row. paper, `reg_speedup_vs_best`, and `hard_lower_bound_over_reg` appear only in the omitted fields of the projection record. Their numbers are not copied into the overlay. The other lessons are omitted by id: `conv2d-paper-shared-u`, `conv2d-paper-scalar-ablation`, `conv2d-small-single-stage`, `gemm-silu-occupied-retry`, `bitdelta-reg`, `bitdelta-small-search-best`, `gemm-splitk-stop`, `seq-serial-handoff`, `seq-tail-decision-measurement`, `seq-single-self-check`, `p2r-worker-geometry`. A different case, the same substring, or a switch to paper / another task is refused.

## What the body keeps

The frozen file is `tests/support/golden/shared/acceptance-epochs/fixtures/p2v/evidence/compact-overlay.md`, 974 bytes, SHA-256 `fd72abf078d9d5a7cd2118ee5263a3c83e5695c044c0bc0cc6ca86758a0aa3d1`.

Only this observation is kept. The numbers come from the fresh subject and probe of P2-O. Before writing the body they have to match `decision.json`, `scratch-probe.json`, `reg-small-confirmation.json`, and `docs/架构/gemm-silu-scratch-headroom.md`:

- A one-shot SiLU intermediate stays in registers.
- GLOBAL scratch does not save FLOPs. It also adds an fp32 write/read, a barrier, a producer/consumer, and a dispatch. There is no candidate that writes GLOBAL.
- REG fresh is 1.8252 µs. The original value is 1.8252153147444679 µs, confirmation seed 3775173618909035, identity `match`, search seed 7.
- The two-stage no-fill floor is 8.7713 µs. The original value is 8.771250140853226 µs, `fill_bytes_per_iteration=0`, `stages=2`, the kernels are `probe_touch_producer` and `probe_touch_consumer`, `not_a_candidate=true`.
- These two microsecond numbers are measured structural bounds. They are not a published speedup. The candidate still owns its algorithm and tiling. The body does not specify candidate tiling. Correctness and fresh identity still follow the original contract. `publication_allowed=false`.

`Confidence: verified` is the mark the existing filter uses to keep this section. It is the same kind of mark the full overlay uses. The marked sentence is still that one sentence from P2-S, exactly one copy. The overlay is not a second task contract.

## Rendering

The injection surface is still the `experience.md` that `prepare_session` writes into the session. There is no second channel. The audit field set stays as it was in P2-T. Compact and full are distinguished by path, byte SHA-256, and rendered SHA-256.

| Text | Bytes | SHA-256 |
| --- | --- | --- |
| Control session | 13415 | `e972450e333550739378afe9362e17470bc9f59fba089a849835e28402a8fea2` |
| Full overlay file | 12059 | `8e3b9f975cb3988e03af09a12e131bfdb8a699631c8780d544d3836f4bdb97cc` |
| Full treatment session | 25469 | `8e5adbecd3f764904ceab72c2e35fc7534d08931fde0a24210292cdf23513304` |
| Compact overlay file | 974 | `fd72abf078d9d5a7cd2118ee5263a3c83e5695c044c0bc0cc6ca86758a0aa3d1` |
| Compact treatment session | 14389 | `93b65a30a3b1de5addaabda1e1249cf72295e7396d6627981baaa5511c748c81` |

The session increment measured by P2-U is 25469 − 13415 = 12054. The increment of the compact treatment session is 14389 − 13415 = 974, the same as the compact file's byte count. What was removed is 11080 bytes, which is 0.9191969470715116 of the original 12054-byte increment. The full file is 5 bytes larger than that session increment. That 12059-byte P2-S file keeps its original bytes. This phase does not change it.

The control group (the side without the change) has 0 copies. The treatment group (the side with the change under test) has exactly 1 copy. The system prompt is the same for both groups. The digest inside the 36031 bytes is still `b8446c3bfcececdd708561bc8d3e34365044320c9c291efed3812b0da8965f35`, and it does not contain the overlay. Tampering with the rendered digest, installing the wrong side, or copying the record into another round is refused before the session file is written. A wrong task and a paper shape are refused before the `runs/` directory is written.

## The new dry-run

The plan is in `tests/support/golden/shared/acceptance-epochs/fixtures/p2v/evidence/dry-run-plan.json`. The schema is `shapeforge.p2v-compact-overlay-plan.1`, the epoch is `p2v-compact-experience-overlay-1`, and the experiment id is `p2v-compact-experience-overlay`. The inner plan is still the P2-T experience plan: `gemm_silu`, fp16, small, two pairs, AB/BA, a soft budget of $3 per cell. $12 is still the committed cap on whether the next cell may start. `approved_by`, `delta`, `tolerable_overrun`, and `execution_record` are all empty. `executed=false`.

The P2-U conclusion is still `verdict=no_gain`, `adopt_overlay=false`. That experiment's approver, δ = 0.01, and the later mention of raising the cap to $15 stay in P2-U. `inherits_p2u_approval=false`. `experiments/experience_compact.py --execute` and `experiments/search_yield_ab.py --execute`, even with `--allow-spend`, `--allow-gpu`, an approver, and a positive δ, still return 2 before creating a directory or calling the runner. The four gates of the full overlay keep the P2-T behavior: when the gates are complete, the path still enters the existing runner. The compact file does not enter that path.

`--render-only` writes the real sessions of the four cells. It produces no candidate, calls no model, and is not a search result. A live search is still unauthorized and unexecuted.

## Identity

| Item | P2-V |
| --- | --- |
| current_prompt_sha1 | `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`, `prompt_changed=false` |
| experience.md | `3bc1760a4373329dc633a5193286ca41dbee82f8930ecccab959017675b81dba` |
| Task pack | 79 files, `b5b74185710e5c64cf55ed20cc472f3258e0fe2b1c631bb7f850eeb8dcbb069e` |
| parent HEAD | `d3388497aabaf2a687f3f1d65801c87edd9fdd9c` |
| Previous parent HEAD | `a9c1dccce636107c2852995578b05611bf19865b` |
| orchestrator.py | `458cd29093fd36fd87fb2f500d8bcbe935bfa2d1d6a0fb583bde4b7c868795bd` |
| Previous orchestrator.py | `35832a11e22bf3a5a222f541157ac85e02a5a2d17d2ad925dc575fb2511e9ef1` |
| Live `experiments/search_yield_ab.py` | `413df71af15af76524aaea28ed80e581543b56365b3ff0be4185ed25734fbca6` |
| Live `taic/experience_overlay.py` | `55ebc524f4c0b0feb6c23325b1e3cc77512ad0519b83ab122cc46b3cb8211ec5` |
| Normalized TASK.md of both groups | `7ad7dfe8a3be4ed0245f07ffa8bd27abc50e52507a41bb47f2d8b7fb73d028bb` |

The commit message of `d3388497aabaf2a687f3f1d65801c87edd9fdd9c` is `fix: stop v2 task text from requiring eval-v2 --validate`. It only changed the already committed `taic/orchestrator.py` and `tests/shared/test_search_v2_bundle_prompt.py`: v2's `brief.selfcheck_allow_validate=False`, and TASK.md no longer requires the nonexistent `eval-v2 --validate`. This commit does not change experience rendering, `current_prompt_sha1`, or the 79-file pack. The control session is still 13415 bytes, the full treatment session is still 25469 bytes, the compact treatment session is still 14389 bytes, and the rendered SHA-256 is still `93b65a30a3b1de5addaabda1e1249cf72295e7396d6627981baaa5511c748c81`. The system-prompt digest is still `b8446c3bfcececdd708561bc8d3e34365044320c9c291efed3812b0da8965f35`.

`seedless_kernel_brief` used to leave `selfcheck_allow_validate` at the default True, so the rendered task text still required `--validate` and was no longer field-by-field equal to the orchestrator's seedless brief. The minimal fix is that v2 also writes False. The bytes of experience.md do not change because of that. In the unpaid render, the normalized TASK.md of the control group and the treatment group are both `7ad7dfe8a3be4ed0245f07ffa8bd27abc50e52507a41bb47f2d8b7fb73d028bb`. Neither contains `--validate`. Both contain `eval-v2`.

A future compact search sends the control group and the treatment group down the same orchestrator path, sharing this corrected TASK.md. Inside a pair, the only difference is still the overlay. If this plan, which has not been executed, is compared with the sessions P2-U already ran, the task text has also changed. Overlay length cannot be called the only variable.

In the P2-T manifest, `experiments/search_yield_ab.py` is still pinned at `1ce450fb9804e1efdd624bb3d51542d10f6ea35fd68d0051170e4a46686cd7f8`, and `taic/experience_overlay.py` is still pinned at `982439a7233b1f3261a7cacd342dee877d3cbce37247c9c1c592e2408f7df4db`. In the P2-I manifest, `taic/orchestrator.py` is still pinned at `35832a11e22bf3a5a222f541157ac85e02a5a2d17d2ad925dc575fb2511e9ef1`. In the P2-M manifest, `tests/shared/test_search_v2_bundle_prompt.py` is still pinned at `1ecefb12391d0faf02083afaa11d02050d1a8eec802fb6a9fa131245bd31bf6b`. The known drift set of P2-S is still `experiments/search_yield_ab.py` and `tests/shared/test_experience_search_prep.py`. `taic/kernel_agent.py` still matches the P2-T manifest's `c5ca855cb3869744c279483bd68c9109e7f024a6ef0154325eacca1dfb052ecf`. These historical manifests and the evidence from P2-I through P2-U were not rewritten.

Rerunning `verify.py` for P2-T or P2-U now fails. That is historical-anchor drift: the parent HEAD of both acceptance baselines is still `a9c1dccce636107c2852995578b05611bf19865b`, the orchestrator pin is still `35832a11e22bf3a5a222f541157ac85e02a5a2d17d2ad925dc575fb2511e9ef1`, and the live HEAD and orchestrator are already the new values in the table above. The dry-run `git_head` of P2-T is also still the old HEAD. P2-U's own history check still requires P2-I to drift only `tcenv/v2_worker.py`, with every other pinned file byte-identical. These failures cannot be removed by rewriting P2-T or P2-U.

## Still unauthorized

- The approver, δ, tolerable overrun, and execution record of the new experiment are all empty.
- P2-U's approval cannot start this one.
- Even if the four gates are filled in, the compact experiment now refuses to execute. Execution requires a separate phase and a change to this refusal.
- The global `experience.md` cannot be written with this overlay, or `current_prompt_sha1` would move.
- `adopt_compact_overlay=false`. Plan 4 has not started.
- `publication_allowed=false`. NPU remains simulation-only.
- When comparing with the sessions P2-U already executed, the task text has also changed. Overlay length cannot be called the only variable.
- `review-r1-superseded.json` keeps `done=true` from before d338849 as it was. That signature does not cover the current HEAD.
