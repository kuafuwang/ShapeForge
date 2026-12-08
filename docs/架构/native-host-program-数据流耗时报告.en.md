[English](native-host-program-数据流耗时报告.en.md) | [简体中文](native-host-program-数据流耗时报告.md)

# Native Host Program data-flow timing report

Status: **optimization is complete. Host wall on the current small fixture is stably under 10 µs**.
The measurement subject is the native64 Host Program + Dyn-0 Metal stages of `varlen_kda / fp16 / mixed`.
This is not a P2 publication result, and it is not a V6 real-scale performance conclusion.

> Every microsecond value, pass count, and ratio in this page is a snapshot of this small-fixture acceptance, not a live result or a published speedup. See [AGENTS.md](../../AGENTS.md) for current project status.

## Keep the timing meanings separate

| Term | Meaning in this report | What not to do with it |
| --- | --- | --- |
| Fixture | A fixed small input and execution configuration used to verify the mechanism | Do not extrapolate it to V6 scales, other shapes, or other operators |
| candidate median | The median timing of the complete candidate path | Do not add Host and Device to it; these are not three disjoint segments |
| Host wall | Wall time of the whole Host path, **including native Host** | Do not add native Host to it |
| native Host | The portion associated with the native call inside the worker | It is not candidate end-to-end time |
| Device | Device-side diagnostic time for the Metal stages | Do not use it in place of the complete E2E publication timing |
| `cv` | A variability measure for timing samples; smaller is steadier | Low variability is neither correctness nor publication eligibility |
| Instrumented / uninstrumented | Whether `SF_NATIVE_PROFILE=1` records internal segments | Do not replace the formal uninstrumented median with an instrumented run |

## Timing waterfall: where the microseconds go

The three groups of numbers below all come from measurements later in this document. They are drawn together so the proportions can be seen. They do not slice one call into three non-overlapping segments. The candidate / Host wall / native Host / Device numbers in section 1 are the medians of the same three uninstrumented full evaluations. The C planner's 0.167 µs comes from a separate `SF_NATIVE_PROFILE=1` instrumented run. The formal median does not use that run.

```text
Uninstrumented medians. Bars share a 240 µs scale; one cell is about 6 µs.
Host and Device are separate wall measurements; do not add them to candidate median.

candidate median   238.994 µs  |########################################|
Device              64.374 µs  |###########                             |
Host wall            7.583 µs  |#                                       |
native Host          4.584 µs  |#                                       |  included in Host wall

Three generations of the Host path on the same small fixture. Bars share a 200 µs scale.

Historical Wasm    ≈200     µs  |########################################|
First native64      62.67   µs  |#############                           |
This Host wall       7.583  µs  |##                                      |
This native Host     4.584  µs  |#                                       |

The instrumented run had Host wall 8.208 µs. It explains Host internals; it does not replace 7.583 above.
Bars share the scale of that run's largest segment, about 3.25 µs.

Python/runtime/profile remainder 3.250 µs |####################|
input_prepare address binding   1.750 µs  |###########         |
capture contract/input snapshot 0.875 µs  |#####               |
validate batched contracts      0.792 µs  |#####               |
collect: validate/commit spans  0.583 µs  |####                |
setup                           0.458 µs  |###                 |
metal_commit adapter remainder  0.333 µs  |##                  |
C planner body                  0.167 µs  |#                   |
```

The candidate algorithm itself occupies only 0.167 µs of the instrumented Host on this small fixture. The drop from about 200 µs to 4.584 µs is the boundary cost of entering and leaving the Host. The candidate median goes from about 443 µs for Wasm, to 299.58 µs for the first native version, to 238.994 µs. The Device median is still 64.374 µs, so the drop in the whole wall is a smaller fraction than the drop in Host alone. Host wall is about 1/8.3 of the first native version and 1/26 of Wasm. These ratios describe only the same small fixture in this report.

```mermaid
flowchart LR
  wasm["Historical Wasm<br/>Host about 200 µs<br/>new Store and fuel per call, multiple Python copies"]
  v1["First native64<br/>Host 62.67 µs<br/>interpreter boundary removed<br/>still field-by-field Python checks and copies"]
  now["This optimization<br/>Host wall 7.583 µs<br/>native Host 4.584 µs<br/>batched C checks, address binding, atomic span commit"]
  wasm --> v1 --> now
```

```mermaid
sequenceDiagram
  participant Py as Python adapter
  participant C as .dylib inside worker
  participant GPU as Metal
  Py->>C: Bind this call's input addresses and capture the contract and fresh-input snapshot
  C->>C: Candidate planner
  C->>C: Batch-check pointers, shapes, guards, and read-only inputs
  C->>GPU: Copy valid bytes once after every span is legal
  Py->>GPU: Dyn-0 stages in the same candidate CommandBuffer
```

What the timed path removes is intermediate objects: it does not construct Python bytes for every input, it does not call dozens of accessors field by field, and it does not compute a digest inside a timing sample. Audit still reads the real input, computes the digest, and writes HostRunEvidence outside the timing sample. Section 4 lists each optimization. Section 1 keeps the original three runs.

## 1. Conclusion

Three independent, uninstrumented, bounded-worker full evaluations are all `ok`:

| Run | candidate median | cv | Host wall | native Host | Device | HostRun E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 238.994 µs | 0.0379 | 7.583 µs | 4.584 µs | 64.374 µs | 239.250 µs |
| 2 | 236.091 µs | 0.0180 | 8.166 µs | 4.750 µs | 60.874 µs | 239.749 µs |
| 3 | 242.587 µs | 0.0219 | 7.542 µs | 4.584 µs | 66.103 µs | 241.041 µs |
| **median** | **238.994 µs** | **0.0219** | **7.583 µs** | **4.584 µs** | **64.374 µs** | **239.749 µs** |

The third run automatically took a second attempt because of measurement noise. The lowest value was not selected, and high values were not deleted. All three candidate cv values are below
0.05.

Compared with the previous implementations:

| Version | Host | candidate/E2E | Note |
| --- | ---: | ---: | --- |
| Historical Wasm fixture | ≈200 µs | ≈443 µs | The Python↔Wasm boundary is the main cost |
| First native64 | 62.67 µs | 299.58 µs | Wasm is already gone, but per-field Python validation/copy remains |
| **This optimization** | **7.583 µs (Host wall)** | **238.994 µs (candidate median)** | C batch validation + address binding + direct C span commit |

On the current fixture, Host wall is about **1/8.3** of the first native version and **1/26** of Wasm.
The candidate median is about **20%** lower than the first native version and about **46%** lower than Wasm. These ratios describe only
the same small fixture in this report. They cannot be extrapolated into a published speedup for every task.

## 2. The full data flow after optimization

```text
Metal shared input buffers
  │  地址按 ArgSet 生命周期缓存；不缓存输入值
  ▼
批量输入地址绑定（每次调用）
  │  fresh input 仍由本次 planner 实际读取
  ▼
C 捕获合同 + 输入快照
  ▼
C candidate planner
  ▼
C 批量校验：shape / target / pointer / metadata / guard / read-only
  ▼
C 先校验全部 workspace span，再直接提交到 Metal shared workspace
  ▼
一个候选 CommandBuffer
  ▼
Dyn-0 Metal device stages
```

The timed path no longer does the following:

- It does not create a `HostInputRead` Python object for every mapped input;
- It does not copy a mapped input into Python bytes first, then copy it into the native region;
- It does not call dozens to hundreds of Python/ctypes accessors field by field;
- It does not create a Python bytes intermediate object for every workspace span;
- It does not compute a digest or generate JSON inside a timed sample.

Audit still reads the real input, computes the digest, collects the valid spans, and forms a complete HostRunEvidence outside the timing sample.
**What is reduced is timed intermediate objects and boundary copies, not correctness checks.**

## 3. Instrumented breakdown

A separate full evaluation was run with `SF_NATIVE_PROFILE=1`. That run is for the breakdown. It is not used for the formal performance
median above, because `perf_counter_ns()` and the profile records themselves add a small overhead.

| Stage | instrumented median | actual work |
| --- | ---: | --- |
| setup | 0.458 µs | identity-reuse check, restore the expected contract, reset span/guard |
| input_prepare | 1.750 µs | batch-bind every Metal input address; no Python bytes copy on the timed path |
| capture | 0.875 µs | C captures the contract and the fresh-input snapshot |
| planner | **0.167 µs** | the candidate C planner itself |
| validate | 0.792 µs | C batch contract/read-only/guard checks |
| collect | 0.583 µs | C checks every span and commits directly to the Metal shared workspace |
| metal_commit (adapter remainder) | 0.333 µs | remaining commit/timing work in the Python adapter |
| Python/runtime/profile remainder | ≈3.250 µs | HostRun/Timing objects, the call boundary, timing, and profiling overhead |
| **Host wall (that instrumented run)** | **8.208 µs** | includes all Host work above |
| native Host (that instrumented run) | 5.291 µs | excludes the remaining Metal-adapter work |
| Device (that instrumented run) | 68.499 µs | Metal stages |
| HostRun E2E (that instrumented run) | 244.541 µs | the full wall path |

The segments in the instrumented breakdown should not be treated as a strictly additive GPU pipeline model: Host/Device/E2E are each an actual wall measurement,
and the Python/profile remainder is the difference between Host wall and the explicitly instrumented segments. The formal conclusion uses the three uninstrumented measurements in section 1.

## 4. Which optimizations were made

### 4.1 Batch contract checks on the C side

Generated code was added to capture the expected contract and the input snapshot. Shape/target are reset only when identity changes. Every call still restores
the contract, captures the fresh input, and checks after the planner:

- input/workspace pointer;
- capacity, elem_nbytes, numel;
- metadata-only inputs;
- shape/target;
- guard sentinel;
- read-only input contents.

These checks were merged from a large number of Python accessor calls into a batch operation inside C.

### 4.2 Metal shared-memory address binding

`GuardedBuffer.mem` obtains the in-worker address through a zero-copy `memoryview`. The address map and the packed arrays are cached only for the real
ArgSet/GuardedBuffer lifetime, **not by input value**. Every call still batch-binds the current addresses, captures the current
input, and runs the planner, so a fresh case does not reuse an old plan.

The NPU/CPU path can still copy inputs into an independent native region. Both paths use the same contract and HostRun semantics.

### 4.3 The timed path does not create audit objects

Audit creates reads, span bytes, and the digest. The timed path keeps only the actual work, the time, and the commit. It does not construct per-input/per-span audit objects that will not enter the final
evidence. The reads/writes/digest of the final timed HostRunEvidence come from an independent audit
run. The time comes from uninstrumented timed samples.

### 4.4 C commits valid spans atomically

The generated `sf_native_commit_spans()` runs in two passes:

1. Check that every workspace is allocated, that offset/count satisfy capacity, and that the destination address is valid;
2. Only after all of them pass, copy the valid spans into the Metal shared workspace.

The negative case shows: when any illegal span appears, every byte of the destination buffer stays unchanged. Audit still takes the Python
bytes/digest path. The timed path no longer constructs Python span bytes first and then copies them once more.

### 4.5 ArgSet address and helper-object cache

Input addresses, workspace addresses, packed arrays, readers, and the zeroed set are reused for the ArgSet lifetime. A cache entry holds
the original object, so id reuse does not create an alias. Input values, planner results, and workspace contents are not cached here.

## 5. Correctness and evidence regression

- Real Metal: native Host Program 10/10, V1 11/11, V2 Dyn-0 19/19, **40/40 passed** in total;
- CPU/protocol/planner/NPU parity/portfolio/minimal Host+Device/negative cases: **128 passed**;
- Direct C commit negative cases: under an illegal span and a `0xFFFFFFFF + 2` overflow attempt, destination bytes are unchanged until every check finishes;
- Native calls and CommandBuffers for the three formal measurements are 170/170, 150/150, and 475/475;
- audit=1, stage_args rebuild=0, read-only input recopy=0. The third run's attempts=2 is a noise retry, not a selected result.

## 6. Boundaries and what follows

- This is a Host optimization result on a small fixture. It is not a P2 published speedup, and it is not a V6 D=128/H=64/96 real-scale result.
- The cost of large-input typed read callbacks, more or larger workspace spans, and a different planner still has to be measured separately.
- Host Program remains inside the required E2E timing boundary. Prepare was not moved outside timing.
- Fresh-input, read-only, guard, span, atomic commit, and the independent correctness checks were not deleted.
- P2 freeze/golden/evidence/manifest were later re-recorded in a quiet window (P2-F, `--write-golden` / `--record-evidence` /
  `--write-manifest`; the restore command is `git checkout 8b648df70cda1d46e725fc0c19f03f31103e2880 -- tests/support/golden/shared/shape-portfolio-阶段验收/P2`). The measurement boundary of this section is unchanged.
