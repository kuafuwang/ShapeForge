[English](omission-sample-review-2026-11-21.en.md) | [简体中文](omission-sample-review-2026-11-21.md)

# Sample review of omitted NOTES (2026-11-21)

This is a human sample review of the [content-level duplication audit](omission-content-audit-2026-11-21.json). The selection rule is fixed: the 2 notes with the highest literal-share ratio, the 2 with the lowest, and 2 near the median. Samples are not swapped because their content does or does not support a preset conclusion.

The conclusion applies only to these 6 notes: **each one contains concrete information that would change a later search direction, and none can be treated as filler merely because it is NOTES.** This is not an overall effect proof for all 128 notes, but it is enough to show that literal duplication rate cannot be used to delete them automatically.

| Sample | Literal share | Concrete information in the omitted text | Actual risk of omitting it |
| --- | ---: | --- | --- |
| `20261117-063808_gemm_silu… / r3.p0` | 46.68% (highest) | The first few cold-window readings are 2–4× slower and need warmup with early rounds discarded; the probe and the outer measurement differ by a fixed term of about 1.95 µs; measured rejections, with magnitudes, of several tile, split-K, and threadgroup staging choices | A later session may compare microseconds from different accounting, or retry K splits and staging plans that were already rejected. What is shared is common phrasing; the valuable part is these measurement constraints and negative examples |
| `20261117-151910_conv2d… / r3.p0` | 41.89% (second highest) | Winograd's `inf-inf=NaN` semantic difference on non-finite inputs; the fp16 transform is out of tolerance and fp32 still needs a direct fallback; an invalid ablation is explicitly marked for deletion; cross-session comparison needs same-process alternation | A later session may write a numerically unqualified Winograd again, or treat one wrong ablation as valid evidence. Even with a high share ratio, the body is experience that cannot be replaced by a generic substitute |
| `20261117-091031_conv2d… / r7.p0` | 8.05% (lowest group) | Channel order already fixed, and a correct F(4,3) skeleton at quick 6/6; an explicit "correct but slow, do not use as a performance base"; staging cost inferred in reverse, and vector-to-scalar made it slower; the fragment/writeback pattern verification process | A later session may discard a structure that was already correct, rerun scalar staging that was already shown to be slower, or mistake "correct" for "faster" |
| `20261117-102526_conv2d… / r2.p0` | 9.95% (lowest group) | U for F(4x3) needs 36864 B, which exceeds 32768 B; 36 accumulator fragments hit a register cliff; the probe must use 16 groups and ≥81 reps; do not retry deeper prefetch, channel layout, or grid tweaks | A later session may hit a known memory/register limit again, or keep spending budget on rejected tweaks and on measurements with too few repetitions |
| `20261117-102530_conv2d… / r8.p0` | 20.74% (median) | Time breakdown of U build, U read, window transform, and MMA; spreading U build across more warps measured 5% slower; a dead-accumulator probe once produced a false peak and was corrected to a per-warp supply model; the only remaining lever is fewer MACs | A later session may adopt a spreading plan already measured slower, keep using a known-wrong peak model, or ignore the constraint that only the total multiply-add count can change |
| `20261117-091026_conv2d… / r7.p0` | 20.66% (median) | Adding one more A/B fragment group produced a 7.8× register cliff; reducing fragments had no gain; fp16 precision is insufficient; 16 oc/warp and the threadgroup budget are simultaneously infeasible; several classes of tweaks that should not be re-derived are listed | A later session may add live fragments again, retry an ineffective schedule, or re-derive resource limits and tweak directions that were already rejected |

## Corrections to the previous two analyses

- The new-best rate by round stratum can show association only. It cannot decide whether omission is harmful.
- A literal-share ratio can find repeated wording. It cannot find whether a sentence prevents the next mistake.
- This sample shows that even at 46.68% literal share the body is still a unique measurement constraint, and that even below 10% literal share the text can be the complete experiment chain needed next time.

Therefore, **a low share ratio is not low value, and NOTES is not redundant text that may be deleted by default.** The safest current policy is to keep these concrete negative results, resource bounds, and measurement methods unless each one is shown, item by item, to be obsolete or already stated accurately elsewhere in the TASK.

## A reasonable form for the next step

If context still needs to shrink, run a controlled "retain/delete specified information" experiment rather than deleting the NOTES block as a whole:

- Keep: constraints that are currently valid, resource limits that still apply, rejected premises and their numbers, and the measurement accounting.
- Candidates for deletion: repeated version logs, old conclusions that later evidence overturned and that are explicitly marked `superseded`, and miscellaneous items unrelated to the current task.
- The control group (the side without the change) and the treatment group (the side with the change under test) must share the same task, the same candidate, the same seed, and the same model, and differ only in the specified sections. Compare later behavior, not only the confirmed ratio.

Until then, do not omit the whole "previous NOTES" block just to save bytes.
