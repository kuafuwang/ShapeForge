[English](softmax-ledger-sweep-runs-2026-11-10.en.md) | [简体中文](softmax-ledger-sweep-runs-2026-11-10.md)

# Real run evidence for the softmax ledger / sweep switches

This record corrects the overly broad claim that “these mechanisms exist only as CPU tests.” Two real runs already exist under `runs/apple-m4-max/`. **This pass is a read-only registration: no new GPU, paid model, or search.** They show that the corresponding configuration was enabled and that the run finished in a real model and Metal search. They do not prove a long-term gain, and they do not prove that every switch actually changed behavior.

## Shared configuration

- Task: softmax / fp16 / paper / `apple-m4-max`; run_seed=7.
- Both `run_config.json` files record: `plan_ledger=true`, `task_ledger=true`, `plateau_after=2`, `sweep_tool=true`, `diversity_archive=false`.
- The committees are DeepSeek `deepseek-flash` and `kimi-code/k3.1-pro`.
- The read-only lookup found no independent sweep invocation record, so this note **does not claim that sweep was actually used**. The word `diversity` in a name also cannot override `diversity_archive=false` in the configuration.

## Results

| run | Candidate SHA / winner | Actual cost | search best | fresh confirmation | Stop reason |
| --- | --- | ---: | ---: | --- | --- |
| `softmax-ledger-verify-20261110` | `ad1968a4ca6f3429def82e7d85d45e21ac82c1bdc5c6ce0b8e7452dcf53f8e5d` / init | $1.8904313679999998 | 0.9670966595172557 | ok / 0.9559082757127974 | max_rounds |
| `softmax-diversity-verify-20261110` | `205c44412be8d6251822fce922fe8f32d6c2edb798be7cd0dd84392f57ec72b6` / init2 | $1.412710488 | 0.9837530533596897 | ok / 0.9677433041219036 | at_roofline |

Both are single-shot mechanism evidence for a specific task and window. Both confirmed values are below 1, so they do not constitute a speedup publication, and they do not support treating task ledger, plateau, sweep, or diversity as the source of a gain. `publication_allowed=false`.

Answering an effect question later requires single-factor AB/BA, multiple independent pairs, and fresh confirmation. These existing runs cannot be joined with a plan that mixes several switches and then called causal evidence. The real ledger mis-merge / mis-split that G7 needs must still be checked separately. A switch being true is not enough to close that item.
