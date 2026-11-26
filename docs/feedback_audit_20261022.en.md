[English](feedback_audit_20261022.en.md) | [简体中文](feedback_audit_20261022.md)

# Agent-feedback pending-review census (2026-10-22)

## What this page is about

Source: `/Users/kuafu/CLionProjects/ai_lowerling/data/observe.sqlite`, `status='pending'`, **174** rows in total. This report only reads the index and the run directories. It does not call a model and does not start a GPU.

Reading this report, separate three things first:

- **Only 60 rows can be treated as measured evidence.** The condition is that the premise contains a `[已实测: ...]` mark and that the probe file can be found in `agent_work` now.
- **The 39 rows whose probe was missing at capture** have already been rewritten by the parser to `[未验证: ...]`. They can only be a "do not try this again" clue.
- **The 35 rows the agent itself marked `[未验证]`** are informative. They are not evidence.

## Conclusions

- 174 rows = **134 rejected premises** + **31 suggestions to the system** + **9 requests for help**.
- Can be treated directly as measured evidence: **60 rows** (including 83 `[已实测]` lines; the probe files all exist now).
- System suggestions that are valid and still open: **8 rows**; need a policy decision: **10 rows**; already fixed in the current code: **15 rows**.
- Explicitly unverified premises: **74 rows** (35 `[未验证]` + 39 downgraded because the probe was missing at capture). They can only be a "do not try this again" clue. They cannot be evidence.
- Should not enter pending review: **7 empty placeholders** ("none / nothing / not needed"); 33 non-empty suggestions/help requests merge into 10 topics, of which **23 rows are repeats of the same topic**.
- Line level: 83 `[已实测]` lines, of which 83 have a probe and 0 are missing; 74 `[未验证]` lines; 190 analysis/supplement lines.

```mermaid
flowchart TD
    P["pending 共 174 条"] --> A["被否决的前提 134"]
    P --> B["对系统的建议 31 + 需要帮助 9 = 40"]
    A --> A1["verified 60<br/>行内带已实测、探针在<br/>可当证据"]
    A --> A2["downgraded 39<br/>采集时探针缺失<br/>只当线索"]
    A --> A3["unverified 35<br/>agent 自标未验证<br/>只当线索"]
    B --> B1["fixed_in_code 15<br/>当前代码已修"]
    B --> B2["policy_decision 10<br/>改的是预算/晋升门槛，待政策决定"]
    B --> B3["actionable_open 8<br/>有效但还开放"]
    B --> B4["drop_empty 7<br/>空占位，应删"]
```

## Classification counts

### By verdict

| verdict | Count |
| --- | ---: |
| valid_measured | 60 |
| missing_probe_at_capture | 39 |
| open_unverified | 35 |
| fixed_in_code | 15 |
| policy_decision | 10 |
| actionable_open | 8 |
| drop_empty | 7 |

### By section

| section | Count |
| --- | ---: |
| Rejected premises | 134 |
| Suggestions to the system | 31 |
| Requests for help | 9 |

### Rejected premises: by stored premise

| stored premise of a rejected premise | Count |
| --- | ---: |
| verified | 60 |
| downgraded | 39 |
| unverified | 35 |

### System suggestions / help requests: by topic (including empty placeholders)

| System suggestion / help-request topic (including empty placeholders) | Count |
| --- | ---: |
| self_check_dir | 7 |
| budget | 7 |
| relative_path | 7 |
| other | 7 |
| roofline | 5 |
| bench2 | 2 |
| dce | 2 |
| xctrace | 1 |
| seed_report | 1 |
| max_threads | 1 |

### System suggestions / help requests: by topic (excluding empty placeholders)

| Non-empty system suggestion / help-request topic | Count |
| --- | ---: |
| self_check_dir | 7 |
| relative_path | 7 |
| roofline | 5 |
| budget | 5 |
| other | 2 |
| bench2 | 2 |
| dce | 2 |
| xctrace | 1 |
| seed_report | 1 |
| max_threads | 1 |

## Valid: measured evidence

60 premises have at least one `[已实测]` line, and the probe file can be found in `agent_work` now. They are mainly algorithm/hardware conclusions, not system defects. Per-row IDs, original text, and line-level counts are in `rows` of the JSON.

## Valid: system suggestions

- **budget**: 7 rows, {'drop_empty': 2, 'policy_decision': 5}; IDs: apple-m4-max/conv2d-feedback-20261021#25:89cf6bce36fa1059, apple-m4-max/conv2d-feedback-20261021#25:ffd8597b65917f4b, apple-m4-max/conv2d-feedback-20261021#24:5dccb2805904ff73, apple-m4-max/conv2d-feedback-20261021#23:5e3aa0e0d88db417, apple-m4-max/conv2d-feedback-20261021#22:6f03fdfc09e1384e, apple-m4-max/conv2d-feedback-20261021#20:70995c95b5645c84 …
- **other**: 7 rows, {'actionable_open': 2, 'drop_empty': 5}; IDs: apple-m4-max/conv2d-feedback-20261021#21:916eddc12af2170f, apple-m4-max/conv2d-feedback-20261021#12:f147c5687fd2c005, apple-m4-max/conv2d-feedback-20261021#10:c250394477600afa, apple-m4-max/conv2d-feedback-20261021#8:cc2c69fe557869fe, apple-m4-max/conv2d-feedback-20261021#4:62f79233fd693413, apple-m4-max/conv2d-feedback-20261021#2:e68ac7488c95f9ce …
- **relative_path**: 7 rows, {'fixed_in_code': 7}; IDs: apple-m4-max/conv2d-feedback-20261021#24:2901139ec6aac107, apple-m4-max/conv2d-feedback-20261021#22:55ad3ee9f619f49d, apple-m4-max/conv2d-feedback-20261021#18:bce47133d04dbb2d, apple-m4-max/conv2d-feedback-20261021#14:552c53eb55120a6c, apple-m4-max/conv2d-feedback-20261021#6:4add830bfa1826f6, apple-m4-max/conv2d-feedback-20261021#4:62d0ed3e7449b4cc …
- **self_check_dir**: 7 rows, {'fixed_in_code': 7}; IDs: apple-m4-max/flash_attention-20261022-2#20:78bb75b3bebf8b5f, apple-m4-max/flash_attention-20261022-2#18:a37b301aa5de3caf, apple-m4-max/flash_attention-20261022-2#16:26972d1cd606d3e0, apple-m4-max/flash_attention-20261022-2#4:f8b72d076e9fcabc, apple-m4-max/flash_attention-20261022-2#1:143203d190784f46, apple-m4-max/flash_attention-20261022#2:fe1fa5ab832605e8 …
- **roofline**: 5 rows, {'policy_decision': 5}; IDs: apple-m4-max/flash_attention-20261022-2#16:2e83b5b0aa3829c5, apple-m4-max/flash_attention-20261022-2#12:6507501743063885, apple-m4-max/flash_attention-20261022-2#10:dbec79230face025, apple-m4-max/flash_attention-20261022-2#6:d479eaeac8205256, apple-m4-max/conv2d-feedback-20261021#13:d199a42c0939be42
- **bench2**: 2 rows, {'actionable_open': 2}; IDs: apple-m4-max/conv2d-feedback-20261021#16:32fec21e08e6b390, apple-m4-max/conv2d-feedback-20261021#12:342d9c1130422251
- **dce**: 2 rows, {'actionable_open': 2}; IDs: apple-m4-max/conv2d-feedback-20261021#8:39fe45c0060e2cff, apple-m4-max/conv2d-feedback-20261021#6:3cecf8498f023aa7
- **max_threads**: 1 row, {'actionable_open': 1}; IDs: apple-m4-max/conv2d-feedback-20261021#6:4832daa0dd6d0503
- **seed_report**: 1 row, {'fixed_in_code': 1}; IDs: apple-m4-max/conv2d-feedback-20261021#10:d5e8ee242c9f5a96
- **xctrace**: 1 row, {'actionable_open': 1}; IDs: apple-m4-max/conv2d-feedback-20261021#17:17bb84ef361401f6

## Drop or downgrade

### Empty placeholders (7 rows; delete them directly; they do not enter pending review)

- `apple-m4-max/conv2d-feedback-20261021#25:89cf6bce36fa1059` request for help r24.p0: none (budget $14.79/$15.00 is exhausted; later rounds can basically only remeasure the seed).
- `apple-m4-max/conv2d-feedback-20261021#14:41fd6fd117d4a301` request for help r13.p0: none. This round can move forward without an external change. The stuck point is that the hardware budget is fixed (see NOTES §3).
- `apple-m4-max/conv2d-feedback-20261021#12:f147c5687fd2c005` request for help r11.p0: nothing blocking. This round does not need a person to step in. The two items below are only for a person to glance at.
- `apple-m4-max/conv2d-feedback-20261021#10:c250394477600afa` request for help r9.p0: none. This round does not need a person to step in. The kernel that was handed back is verified (correct / safe / validated).
- `apple-m4-max/conv2d-feedback-20261021#4:62f79233fd693413` request for help r3.p0: none. The kernel is already qualified and faster than the seed (interleaved A/B agrees at about 1.05×). Two of three `--timed --validate` runs printed "enough to replace the seed."
- `apple-m4-max/conv2d-feedback-20261021#2:e68ac7488c95f9ce` request for help r1.p0: none. The kernel in this directory can already compile, pass six cases, and all three `--timed --validate` runs printed "enough to replace the seed."
- `apple-m4-max/conv2d-feedback-20261021#1:fe2cfc4ca411cd51` suggestion to the system init: none (everything this round could get, it got; what is actually worth changing at the system level is the item under "rejected premises" below
— the claim in `experience.md` that "32 accumulator fragments already spill" was over-generalized on this task; see below).

### Probe missing at capture (39 rows; already marked unverified; they should not be reviewed as `[已实测]`)

The probe files these lines cited did not exist at capture time. The parser has already rewritten them to `[未验证: 探针文件不存在 | … | …]`. They can be kept as "do not try this again" records, but they should not be counted together with the 60 measured rows that have probes.

**A data problem before this audit**: `prune_work` used to archive probe files cited by FEEDBACK.md/NOTES.md together with the rest. A line-level check once found all 83 lines missing their files. Fixed: `prune_work` now keeps cited files. `experiments.restore_feedback_evidence` restored 538 files from `scratch/`. All 83 lines can find a probe now. The index still keeps the `downgraded` text from capture time for 39 rows. Do not treat them as measured until they are reparsed or reviewed by a person.

### Explicitly unverified (35 rows; keep them as open questions)

These are premises the agent itself marked `[未验证]`. They are informative, but they are not evidence. Review only decides "whether to keep chasing." Do not accept them as facts.

## Already fixed / already stale

15 suggestions point at an old TASK.md or an old self-check path:

- `self_check_dir`: `--self-check-dir` was moved to `.selfcheck/` inside the workspace, which the agent sandbox can write. The outer `session_checks` of an old run can still fall back (commit `1fd881d`).
- `relative_path` / `seed_report`: the current `_check_command` uses an absolute path for the kernel and for `report.json`.

## Waiting on a policy decision

10 rows are valid suggestions, but what they change is the budget or the promotion threshold, not a bug:

- `apple-m4-max/flash_attention-20261022-2#16:2e83b5b0aa3829c5` roofline r15.p0: the "calibrated peak 14.766 TFLOP/s" printed on the scorecard is conservative: on this machine, the same launch and the same 4096 mma/SIMD-group mma stream finishes 4.295 GFLOP in 273 µs (15.7 TFLOP/s, `probe_r
- `apple-m4-max/flash_attention-20261022-2#12:6507501743063885` roofline r11.p0: `flash_attention / fp16 / paper` has already hit the ceiling on apple-m4-max: the submitted GPU side 292.5 µs = 14.68 TFLOP/s = 99.4 of the calibrated peak 14.766
- `apple-m4-max/flash_attention-20261022-2#10:dbec79230face025` roofline r9.p0: seed replacement is judged by the wall ratio, and wall includes a fixed overhead that does not move with the candidate: measured `wall − GPU-ts` = 16.9-17.8 µs, from the Python/ of each dispatch in `run_pipeline`
- `apple-m4-max/flash_attention-20261022-2#6:d479eaeac8205256` roofline r5.p0: this task's kernel is already against the hardware floor: measured mma units on the real op count are 14.2-14.5 TFLOP/s (the scorecard's fp16 peak of 14.8), 4.19 M mma instructions correspond to 294 µs, the lower bound is 290.9 µs, and the submitted GPU
- `apple-m4-max/conv2d-feedback-20261021#25:ffd8597b65917f4b` budget r24.p0: the global $15 budget actually locked the search in the last about 10 rounds: each round had only ~$0.2 left, enough for "remeasure the seed + write notes,"
  not enough for one full "change + two eval" cycle. If there is no promotion late, patience is burning a fixed sessio
- `apple-m4-max/conv2d-feedback-20261021#24:5dccb2805904ff73` budget r23.p0: budget: this run opened at $14.77 / $15.00, enough for only one change + one measurement. Through r23, `conv2d` has already had
4 unchanged rounds in a row. What remains are hardware-level questions that "must be measured before true or false can be judged" (register residency, CGRA
- `apple-m4-max/conv2d-feedback-20261021#23:5e3aa0e0d88db417` budget r22.p0: when the remaining budget is below the cost of one session, opening a new session can only produce "remeasure the seed + submit as-is" (r21 and r22
did this for two rounds in a row). The suggestion is to stop the search, or run only confirmation timing, when the remaining budget is below the average price of one session, and leave the remainder for tasks that still have
budget; otherwise every round is burning a confirmation of a session that is destined
- `apple-m4-max/conv2d-feedback-20261021#22:6f03fdfc09e1384e` budget r21.p0: the budget warning should be more visible in the prompt: this round started at $14.55/$15.00, enough for only 1 `--timed` + 1 paired bench,
  so "measure one direction" and "split the three factors apart" can only be one or the other. The suggestion is that when the budget is below 5%
- `apple-m4-max/conv2d-feedback-20261021#20:70995c95b5645c84` budget r19.p0: "candidate vs seed" in the `--timed` self-check is a **cross-session** comparison (this seed anchor is 490.9 µs; this round measured the same kernel at 486.8 µs; the machine was 0.7% slower),
  while the `--min-improvement` threshold uses this difference
- `apple-m4-max/conv2d-feedback-20261021#13:d199a42c0939be42` roofline r12.p0: the suggestion is to widen the forwarding range of teammate pitfall tips to **all** earlier rounds' "rejected premises," not only the most recent two rounds. This round's tip list contains only the r9 and r11 entries. r9 used a simulator measurement to reject the "fp16 operand" number (V fp16 = 6.71 times tolerance) only

## Fix suggestions (by priority)

1. **Delete the 7 empty placeholders**, and make `taic/agent_feedback.py` recognize a whole paragraph of "none / nothing / not needed" as empty, so it no longer enters pending.
2. **Downgrade the 39 probe-missing lines to info** (or keep them, but do not count them in "evidence pending review"). Their probes have already restored 538 files from `scratch`. After a reparse, some of them may be able to upgrade to verified.
3. **Merge the 23 repeated topics of system suggestions**: self-check 7, relative path 7, roofline 5, budget 5, bench2 2, DCE 2, and 1 each for the rest. Keep only one open question per topic.
4. **Close the 15 that are already fixed** (self-check/relative/seed-report), and mark "fixed" on the board.
5. **Keep the unverified premises**, but tag them "unverified." Do not treat them as measured evidence.

## Reproduction

```bash
uv run python -m experiments.feedback_audit
```

Machine-readable: `docs/feedback_audit_20261022.json`. Per-row `verdict`, `measured_lines`, and `text` are all in `rows`.

## Execution record (2026-10-22)

- The parser was raised to `fbv3`: the 7 empty placeholders no longer generate a claim. The matching entries in existing review files are kept as `obsolete`.
- `experiments.apply_feedback_audit --merge-topic` wrote back 174 rows: 60 measured `adopted`, 15 already fixed `done`, 35 unverified `info`, 7 empty placeholders `obsolete`, 10 marked `obsolete` by repeated topic, and the other 47 kept `pending`.
- The index was rebuilt after the probes were restored: most of the pre-downgrade items were upgraded to `verified` (the current index has 31 rows; the original digest and review key are still kept). 8 rows with no recoverable probe stay `downgraded`.
- After review pointed out that merging by topic was too wide, `experiments.revert_topic_merges` changed the 10 `obsolete` rows that were `duplicate of` back to `pending`, and changed the note to "possible same topic." Current pending is 57. The 7 empty placeholders still stay `obsolete`.
- The pending-audit count after write-back includes the 39 premises whose probe was missing at capture. They are now only in the human-review queue. They will not be treated as measured evidence. `--merge-topic` is an explicit choice. A topic is not itself proposition equivalence.

```bash
uv run python -m experiments.apply_feedback_audit --dry-run
uv run python -m experiments.apply_feedback_audit --apply --merge-topic
```
