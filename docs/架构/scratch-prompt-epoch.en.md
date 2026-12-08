[English](scratch-prompt-epoch.en.md) | [简体中文](scratch-prompt-epoch.md)

# ScratchSpec prompt-surface epoch (P2-M)

> **Snapshot scope**: this is the historical record of phase P2-M, checked against the archive on 2026-11-26. Its file counts, digests, and test counts belong only to that epoch. For current status see [AGENTS.md](../../AGENTS.md); for live values see `tests/support/live_anchors.json`.

## Read first: what changed is the instructions visible to the model

| Term | Plain-language meaning | Role in this note |
| --- | --- | --- |
| prompt surface | The system prompt, task text, skills, and experience text a kernel-writing agent actually sees | Teaches the agent the ScratchSpec rules already implemented |
| epoch | A prompt-surface version boundary with explicit before/after fingerprints | Old evidence is not silently treated as evidence under a new prompt |
| prompt digest | A digest fingerprint of the prompt-surface content | A later prompt change makes old authorization and overlay grants stale |
| stale | A record remains available but no longer applies to the current prompt or protocol | History is neither deleted nor automatically re-signed |
| same-protocol A/B | Change only one factor while holding task and measurement protocols fixed | Performance examples are ablations, not publication claims |

```mermaid
flowchart LR
  impl["P2-I: ScratchSpec contract implemented"] --> old["the old prompt still has stale descriptions"]
  old --> edit["P2-M: update prompts, the MSL reference, and kernel-writing skills"]
  edit --> digest["register previous/new prompt digests<br/>in prompt-epoch.json"]
  digest --> agent["later kernel-writing sessions see the full scratch lifetime"]
  digest --> stale["when the prompt changes again<br/>old grants become stale instead of carrying over"]
  edit --> evidence["old candidates, evidence, and manifests keep their original bytes"]
```

P2-M puts the ScratchSpec contract already implemented in P2-I onto the prompt surface that kernel-writing agents actually see. Before this, `system_prompt_v2` still described bundle geometry as "only three keys", and `msl_reference` still said the contract had no scratch. Both descriptions were already out of date.

## Surfaces changed

- `taic/prompts.py`: launch-scratch syntax for msl-single, the optional top-level `scratch` and stage uses for msl-bundle, the three init policies, recomputation every round, barriers, fallback, and same-protocol A/B.
- `backends/metal/skills/msl_reference.md`: the full lifecycle, reflected writes, restricted fp32 textures, guard/probe, and the bans on borrowing outputs, caching in prepare, spinning across threadgroups, and unordered floating-point atomics.
- `taic/flows/kernel_once/skills/taic-tools/SKILL.md`: how a kernel-writing session measures and checks correctness.
- `docs/agent-skills.md` and `docs/写核代理读什么.md`: the phrase "the prompt surface does not yet cite this" is replaced by the real landing points.

The prompt stresses one point in particular: **correctness out1/out3 fill poison even for `device_zero` scratch; only out2 fills zeros**. Declaring `zero` only decides the fill inside the timing window. A global flag must not depend on the initial value being zero. Every timed iteration regenerates intermediate results. Caching in prepare is not a legal optimization.

## Digests and the historical boundary

- previous prompt SHA-256: `27e2bd2c2dfe3c009b065e1e83c9e2051bed9381fce79aa36b92618c2ac0fe3c`
- P2-M new prompt SHA-256: `e9d28ff61819a041610d763f5c1464ea860265be2d414f78c15a1f8aea1fdbcf`
- parent HEAD: `2383bae8a3f56c5dec317e819b46c38b755aa737`
- the P2-M pack closure was still 79 files, digest `5512395852ea…`

`prompt-epoch.json` is the authoritative register of the old and new digests. Older tests keep pinning their own historical values. P2-M advanced the live anchor of that time to the new value above. There is no old-to-new hash alias, and `current_prompt_sha1()` was not changed into a dynamic self-proof. Later prompt surfaces have moved again. The two digests above remain the before and after values of this epoch. A prompt change makes an old overlay grant stale. This phase does not re-sign, does not modify `trust.toml`, and does not widen permissions.

Candidates, evidence, and manifests from P2-I/J/K/L keep their original bytes. `experience.md`, the six RPCs, field numbers, HMAC, and BlobChannel are unchanged. No model search was started. The performance examples only show how to run a same-protocol ablation. They do not publish a new speedup. The negative GEMM Split-K result and the negative small two-stage result both enter the guidance.

`tests/support/golden/metal/hw_off.json` is the live off baseline that may be regenerated when the prompt is updated. This phase re-recorded it with `tests.support.hw_golden --record`. The previous file is kept as P2-M `hw_off-previous.json`. The earlier five TileLang staged-install identity failures came from a damaged restored install. The existing complete local clean install has already switched to the `-recovered` path. Nothing was downloaded, and the pinned frontend was not modified. Those five nodes are included in this phase's acceptance. The final complete fast suite was **5203 passed, 13 skipped, 0 failed**. The recovery record is P2-M `frontend-recovery-note.json`.
