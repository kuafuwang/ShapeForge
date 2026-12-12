---
name: taic-tools
description: The kernel-session tool contract inside a TAIC task directory — read the Metal reference, run the check and evaluation commands written in TASK.md, and leave NOTES.md. Use when writing, checking or timing a candidate kernel in a task working directory, or when deciding whether a Metal API, dtype or instruction is available on this chip. Do not use for editing Triton sources, changing harness code, or starting paid searches — those go through the repository's normal contribution path.
---

# taic tools

These are the commands in `TASK.md`. You run them with the tools you already have (`read`, `write`, `bash`).

A practical order is: read `TASK.md` and the Metal notes, write and validate a candidate, then use the probe and measurement sections when a specific question needs them. Keep the submission and `NOTES.md` current throughout rather than waiting until the end.

## Metal notes

`read` the file `msl_reference.md` in the working directory. That file is the Metal reference for this compiler. Do not invent an API that is not in it.

Apple's own PDFs are in the repository named by the eval command's `--directory`, under `backends/metal/wiki/`. `INDEX.md` there says which file answers which question. The shading-language specification is the language. The feature-set tables say what each Apple GPU family has. A number measured on this chip, in `device.md` or on the scorecard, outranks both PDFs. A blog does not.

## Checks

`TASK.md` gives two commands.

- The validation command answers only whether the kernel compiles and matches the reference. It does not time the kernel.
- The evaluation command answers correctness and timing. It prints microseconds, the speedup, cv, and whether this version would replace the seed under the outer rule. That line says the self-check does not count. The search reads the submission file named in `TASK.md` after you exit. It does not read `kernel.metal`.

Run the commands from this directory. Do not change the GPU lock path. Do not delete the lock file.

The timed command in `TASK.md` records `self_checks.jsonl` in the directory that command names. After a timeout or a crash, another timed check in that directory is refused. Leave the kernel as it is and stop.

## Probes

A claim about this machine — an operand dtype runs at half rate in the matrix unit, an instruction does not exist, a limit is such-and-such — is a hypothesis until you measure it. The scorecard prints matrix peaks measured per operand dtype; anything finer (accumulator width, a specific instruction, a specific shape) nobody has measured for you. When such a claim decides whether an algorithm is worth writing, measure that exact combination first with a small kernel through the same runtime the harness uses:

```python
import sys
sys.path.insert(0, "<repo>")  # the --directory of the eval command in TASK.md
from tcenv.backends.metal.runtime import BufferArg, get_context
from tcenv.gpulock import gpu_lock

SRC = r"""#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* out [[buffer(0)]]) { /* the operation under test */ }
"""
ctx = get_context()
k = ctx.compile(SRC, "probe")
out = ctx.new_buffer(4096)
with gpu_lock("probe"):
    tm = ctx.run(k, [[(0, BufferArg(out))]], (8192, 1, 1), (32, 1, 1), iters=4)
print(tm.gpu_per_iter_s)
```

Put the measured number and the probe file name in `NOTES.md`. An unmeasured limit claim is not a reason to drop an algorithm; if you drop one on a claim you did not measure, copy the claim into `NOTES.md` marked unverified, so the next session can re-open it.

## Scratch workspaces

Read the repository's `docs/架构/中间结果复用与Scratch Workspace.md` before splitting a kernel to reuse an intermediate. The legal `msl-single` form is:

```text
/* taic-launch
math fast
scratch uwin fp32 36*C*OC zero
launch producer grid=288,1,1 threads=128,1,1 scratch=uwin:write
launch consumer grid=392,2,1 threads=256,1,1 scratch=uwin:read
*/
```

`zero` is a timed device fill, `host` requires the real Host Program, and no suffix is poison-initialized with a mandatory reflected first write. Correctness out1/out3 poison scratch even with `zero` declared, so do not use an uncleared global flag to choose fast versus direct paths. Every timed iteration must regenerate the intermediate; preparing it once, borrowing `y`, skipping writes after seeing a sentinel, or spinning across threadgroups is invalid.

For `msl-bundle`, use the geometry's optional top-level `scratch` specification and per-stage uses. Empty scratch preserves old identity; non-empty scratch changes it. The constrained fp32 scratch texture is available when an uninitialized producer must reflect `write`; arbitrary textures are not opened up.

Compare the full two-stage path with `recompute-U` (recomputing the intermediate in the consumer) in the same runtime and include fills and barriers. Splitting is not itself an optimization: a second stage can dominate a tiny shape, and Split-K also adds partial traffic and a reduction. Keep the independent fallback, all six cases, IEEE and out1/out2/out3 passing before reading a timing result.

## 测量

Read this section before comparing two versions or deleting a piece to see what it costs.

- Time two versions in one process, alternating, and read the median. One `--timed` number drifts by a few percent. Do not rank two versions by two separate runs.
- After you delete a piece, check that the compiler did not delete or sink the work upstream of it. A sink that lives only in a branch that never runs can take the whole region with it.
- A delete can also change register allocation: dropping output components may free accumulator registers and change unrolling. The measured delta then overstates the deleted logic. Use a **same-instruction-count control that only varies register pressure**, and check the compiler's register/spill evidence when available.
- A never-executed branch is not automatically a safe ablation control. The compiler may still sink the region into it. Make the sink observable in a stored output, or use a same-instruction-count variant instead.
- Treat an ablation delta as untrusted until the control agrees. If the controlled delta is much smaller, report that; do not put the naive delta in `NOTES.md` as the feature's cost.
- If you split the time into parts, the parts have to add up to the total. When they do not, check the measurement before you explain the kernel.

## Typed probes

The repository also registers `metal.time_msl`. It is a host-owned tool, not a Python
plugin loader: a request names the tool and its manifest, one `[[buffer(0)]]` MSL kernel,
grid, threads, buffer bytes and iterations. It never names a module, script or handler.
The worker uses the same heartbeat supervision, process-group cleanup and GPU lock as
an evaluation. The host writes the timing evidence; a timing result does not prove
correctness. Run `python -m tcenv.tools.cli check REQUEST.json` for offline validation.
`invoke` additionally requires `--allow-gpu`; use it only when GPU execution is approved.

For a tool or reporting suggestion, do not invent a hardware probe. In `HARNESS.md`, give
`evidence.reproduction` and `evidence.expected` instead. An optional
`effect_metric_id` selects `first_eligible_cost_usd`, `first_eligible_elapsed_s`,
`tool_success_rate`, `invalid_feedback_rate`, or `confirmed_speedup`. A useful review,
a working patch and an improvement in a paired experiment are separate outcomes.

## Notes

Keep `NOTES.md` current as you go: what each version changed, the self-check microseconds and cv, and whether you kept it. Append a line when you finish a version. Hardware-limit claims need the probe file and the measured number, or the word unverified next to them. The next session reads this file and does not see this conversation.

Keep the submission file named in `TASK.md` equal to the best version so far, and do not wait for the final wrap. As soon as a version passes validation, `cp` it to `<submission>.tmp` and `mv` it onto the submission name before starting another experiment. Whenever a later self-check is correct and faster, replace the submission the same way and append `NOTES.md`. If nothing has passed yet, `cp` the latest version before the final wrap, not the seed. Never write the submission in place: a killed `cp` can leave a partial file. The file is absent until you copy it. Leaving it absent means this session returned no kernel. A checkpoint only limits what a disconnect can lose; the outer search still re-evaluates it. `kernel.metal` is the seed when one was placed. Do not copy an older kernel into the submission file to make a command pass.

Append `FEEDBACK.md` the same way. One line in the matching section when you reject a premise or hit a pitfall. Do not save that file for the end.
