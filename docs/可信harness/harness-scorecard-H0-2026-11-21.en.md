[English](harness-scorecard-H0-2026-11-21.en.md) | [简体中文](harness-scorecard-H0-2026-11-21.md)

# Harness Benefit Scorecard H0: Data Inventory and Frozen Definitions

Date: 2026-11-21. Plan: [Harness Benefit Scorecard Implementation Plan](harness收益计分卡-plan.md).

## Parent task and boundary

The parent task is to judge whether a harness change can produce a recheckable benefit across tasks and across backends. This phase changes only **data quality and statistical definitions**: a read-only inventory of the existing `runs/`. It does not implement the four H1 score tables, does not analyze H2 effects, does not call a model, does not run a GPU, and does not start H3.

## Reproducible entry

```bash
uv run python -m taic.cli harness audit-scorecard-inventory
uv run python -m taic.cli harness audit-scorecard-inventory --json
```

Implementation: `taic/scorecard_contract.py`, `taic/scorecard_inventory.py`. Tests: `tests/shared/test_scorecard_inventory.py`.

## This inventory

Full snapshot: [harness-scorecard-inventory-2026-11-21.json](harness-scorecard-inventory-2026-11-21.json).

| Dimension | Measured count |
| --- | ---: |
| Legal run roots | 148 |
| finalized (only means a result was written to disk) | 104 |
| incomplete_or_aborted | 44 |
| dry_run / unclassified | 0 / 0 |
| natural / controlled / recovery / unknown | 66 / 8 / 0 / 74 |
| real / simulated / unavailable evidence claims | 63 / 0 / 85 |
| Experiment parent containers (not counted as runs) | 3 |

Field coverage: protocol 91, system prompt 120, spent_usd 143, stop_reason 104, confirmed_status 90. These are coverage counts, not success rates. Missing values were not filled with 0.

The three experiment parent containers only group children. Only child cells count as runs. Overlay files inside historical `agent_work/` no longer manufacture dry-runs. A custom directory with no explicit experiment record stays `unknown`. It is not treated as a natural search or a recovery run because of its name. When an old plan lacks `experiment_id`, null is kept, and the plan-byte SHA-256 is used as `experiment_fingerprint`.

There is currently no dry-run that meets the run-root contract, and there is no natural NPU run. NPU device metrics are `unavailable`. Rows are not filled in from simulation fixtures.

## Frozen definitions

- A run root is recognized only by a root-level run or prepare marker. `agent_work/`, `sessions/`, `candidates/`, `.selfcheck/`, and `__pycache__` are excluded.
- `finalized` does not mean success. `stop_reason`, candidate status, and confirmation status are stored independently.
- `cohort=natural|controlled|recovery|unknown`; `experiment_kind=paid|smoke|paid_smoke|unknown`. paid/smoke is proved only by an explicit record.
- Run cost and model cost are separate. `ledger_cost_per_ok` is not an exact cost. When `cost_may_be_incomplete=true`, `exact_cost_per_ok=null`.
- A six-field identity is a full match only when every field agrees. Partial agreement is partial. A conflict is a mismatch.
- Session retries map back to a logical label. The original label is kept. When feedback conflicts with the outer report, the outer report wins and the conflict is recorded.
- The minimum independent known unit for a run, session, claim, delivery-receipt, or paired-conclusion is 5, and field coverage is at least 0.8. Across tasks there are at least 2 tasks. Across real backends there are at least 2 backends. Static contract omissions must still be 0.

## Tests and next step

H0 focused tests: **19 passed**. Read-only invariants of the real inventory are also in the tests: JSON file mtimes are unchanged before and after the run, natural runs must match the standard generated layout, and the H1 flag is still false.

The next step is H1: implement the four read-only score tables under these frozen definitions. H0 produced no harness-benefit or speedup conclusion. `publication_allowed=false`.
