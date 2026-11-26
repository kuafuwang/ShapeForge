[English](gpu-validation-v1-cleanup-2026-11-25.en.md) | [简体中文](gpu-validation-v1-cleanup-2026-11-25.md)

# Real Metal validation after the v1 cleanup (2026-11-25)

## Scope and authorization

The user explicitly asked to run the GPU. Only real Metal tests were run. There was no paid model, no search, and no real NPU. The final serial run completed on MetalToolchain **27A266a**:

```bash
uv run pytest -q -m gpu -n 0
```

The first 1800-second cap covered only part of the nodes and was not treated as a pass. After the fixes, the full suite ran twice. The final result was **207 passed, 1 skipped, 2 failed**. The only skip is an existing environment boundary from a missing `hmz`. It was not introduced by the v1 cleanup.

## Functional items fixed and rechecked

- Real `MetalSourceBuilder`: using the current `varlen_scale/mixed` candidate and `MetalV2Executor.bind/correctness`, the built artifact executed and passed for real.
- Frozen Track: the test registry keeps the same implemented adapter and changes `track_version`/digest. The worker correctly selects the parent-process frozen identity. An unimplemented build adapter is no longer treated as available.
- Scratch: ping-pong launch declaration, per-stage access, and element-unit padding. The device-pointer `reflects readwrite` counterexample is still rejected. The texture positive path and the Host Program non-zero negative case each pass.
- TileLang: the registry default version is checked against the current `/3`. Explicit `/2` builds and the work-list still pass. The MT4 current-toolchain artifact digest was confirmed against the parent commit as an environment-identity change, not a code regression in this round.
- varlen: a candidate that ignores segments is numerically wrong and depends on the output's initial value. Under the current safety contract it is judged `unsafe`. It is not weakened to an ordinary `incorrect`.
- Fresh identity: the current fresh subject/manifest for bitdelta, gemm_silu, and conv2d were regenerated and rechecked. Old archives were not rewritten.
- After MetalToolchain was installed, the original `test_statement_msl_example_compiles` and the four hardware compile-analysis nodes all passed.

## The final two failures (not accepted as publication or gain)

1. **per-launch paired evaluation**: the median speedup of the new submission method is **0.9934756163**, below 1.0. It did not reach `new_median > 1.0`, and it cannot satisfy being another 3% faster than the old method. Correctness, safety, and identity all passed, but there is no performance basis for adopting this submission method.
2. **shape-portfolio performance**: the current shard has `timing_uncertain=true`. Correctness and dispatch both passed, but the current window cannot be published. In the earlier diagnosis, 6/7 shards were also `timing_uncertain`. Extra samples were not added to force a pass.

These two gates stay as they were. Thresholds were not relaxed, nothing was marked skip/xfail, nothing was retested repeatedly for a lucky value, and failures were not rewritten as environment noise.

## Current fresh evidence

- `docs/可信harness/bitdelta-fresh-20261124-remove-v1.json`
- `docs/可信harness/gemm_silu-fresh-20261124-remove-v1.json`
- `docs/可信harness/conv2d-portfolio-fresh-20261124-remove-v1.json`

These are the fresh subject/manifest of the current code in this round. The old P2 archives keep their original bytes. `publication_allowed=false`. This record does not publish a speedup, and it does not prove real NPU correctness or performance.
