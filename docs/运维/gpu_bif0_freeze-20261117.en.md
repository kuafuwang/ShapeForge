[English](gpu_bif0_freeze-20261117.en.md) | [简体中文](gpu_bif0_freeze-20261117.md)

# A GPU BIF0 page fault repeatedly reset the GPU and finally froze the whole machine

Date: 2026-11-17

> **Snapshot note**: this is the original incident record of 2026-11-17. The added guide does not modify historical numbers; the contradiction around “about 10 minutes” is handled separately in the 2026-11-26 recheck.

## Guide: from a GPU page fault to a frozen desktop

| Term | One-sentence meaning |
| --- | --- |
| BIF0 page fault | A page-access error reported by the GPU bus interface; the key field in this record is a read of `0x0` |
| GPU reset | The driver/hardware resets the GPU to recover from a fault; it affects the shared display path and does not itself prove permanent hardware damage |
| WindowServer | The macOS process responsible for desktop composition and display; watchdog termination appears as graphical-interface failure |
| Spindump | Samples of thread call stacks over a period, used to locate where a thread is stuck |
| CDM Kill timeout | A separate fault class in which a compute queue does not finish on time, booked separately from a BIF0 page fault |
| Metal validation layer | A debugging facility that helps detect Metal API misuse, not the whole guarantee of real-device safety. The original §5's absolute promise that it “will not crash the GPU” is **unverified**; concurrency, time-limit, and stop-after-fault rules still apply |

```mermaid
flowchart LR
  A["Python submits a candidate kernel"] --> B["The GPU reads 0x0 and reports a BIF0 page fault"]
  B --> C["GPU hardware reset"]
  C --> D["The WindowServer main thread blocks on the GPU submit path"]
  D --> E["No watchdog check-in for 80 seconds"]
  E --> F["WindowServer is killed and the desktop freezes"]
  G["20-way concurrency and immediate reruns"] -. "amplify exposure; not the sole proven root cause" .-> C
```

| Time | How to read it in this guide | Where the detailed evidence sits |
| --- | --- | --- |
| 10:03:41 through 14:29:54 | Five GPU faults were recorded that day, rather than one sudden final event | The fault table in §1 and GPU-event fields in §2.3 |
| 14:45:11 / 14:45:21 | WindowServer watchdog timeouts | Watchdog records in §2.1 |
| 14:45:51 | WindowServer crash record, and also the last disk-write anchor | §2 and the 11-26 timeline recheck |
| 14:48 | A reboot was already recorded; “about 10 minutes” can no longer be treated as a reliable observation | The 11-26 timeline recheck |

> Timeline recheck (2026-11-26): [gpu_bif0_freeze-timeline-20261126.md](gpu_bif0_freeze-timeline-20261126.md). The original sentences "waited about 10 minutes" and "restarted at 14:48" cannot both hold. The recheck changes only the reading of that sentence. The causal chain and the handling conclusion are unchanged.

## 1. Symptom

Around 14:45 on 2026-11-17, **the whole graphical interface of this machine froze**: the mouse did not move, the keyboard did not respond, and every local operation other than SSH failed. It did not recover after about 10 minutes. The only option was a forced shutdown by holding the power button.

Before the freeze the machine had been running continuously for 3 days, 15 hours, 41 minutes, and 47 seconds (`Time Awake Since Boot: 315707s`).

Within 4 minutes after the restart (14:48), the load average rose to `85.11 94.73 45.12`, because the same batch of tasks was pulled up again immediately.

Looking back afterward, **the GPU crashed 5 times that day. The machine did not get stuck "suddenly"**:

| Time | restart_reason | signature |
| --- | --- | --- |
| 10:03:41 | BIF0 page fault | 563 |
| 11:55:51 | BIF0 page fault | 563 |
| 12:51:01 | BIF0 page fault | 563 |
| 14:28:07 | BIF0 page fault | 563 |
| 14:29:54 | BIF0 page fault | 563 |
| **14:45:11** | WindowServer watchdog timeout | — |
| **14:45:21** | WindowServer watchdog timeout | — |
| **14:45:51** | WindowServer crash | — |

Going further back there are 3 more (`/Library/Logs/DiagnosticReports/Retired/`), 8 in total, **all triggered by a `Python` process**:

| Time | restart_reason | signature |
| --- | --- | --- |
| 11-14 20:18:30 | CDM Kill timeout | 659 |
| 11-16 07:47:55 | CDM Kill timeout | 659 |
| 11-16 09:25:16 | BIF0 page fault | 563 |

## 2. Evidence

### 2.1 WindowServer was killed by the watchdog. It did not crash on its own

```
/Library/Logs/DiagnosticReports/
  WindowServer-2026-11-17-144511.ips
  WindowServer-2026-11-17-144551.ips
  WindowServer_2026-11-17-144521_<host>.userspace_watchdog_timeout.spin
  WindowServer_2026-11-17-144554_<host>.userspace_watchdog_timeout.spin
```

The original `termination` field of `WindowServer-2026-11-17-144551.ips`:

```
flags: 0
indicator: monitoring timed out for service
code: 1
namespace: WATCHDOG
details:
  (1 monitored services unresponsive): checkin with service: WindowServer
  (1 induced crashes) returned not alive with context:
  unresponsive work processor(s): WindowServer main thread
  80 seconds since last successful checkin,
  31546 total successful checkins since 315544 seconds ago,
  39 seconds since last crashed by watchdogd
```

Reading: **the WindowServer main thread failed to check in with the watchdog for 80 seconds in a row**. It had already been killed once by the watchdog 39 seconds earlier (`1 induced crashes`). This was the second time. The two timeouts correspond to the two spin files at 14:45:11 and 14:45:21 above.

### 2.2 The main thread was stuck inside the GPU driver. It was not waiting on some app

In `WindowServer_2026-11-17-144554_*.userspace_watchdog_timeout.spin`, WindowServer's `ws_main_thread` has **all 12/12 samples on the same stack**:

```
Thread 0x1535  DispatchQueue "com.apple.SkyLight.mtl_submit"  Thread name "ws_main_thread"
  dyld
  WindowServer
  SkyLight → SkyLight → SkyLight → SkyLight → SkyLight → SkyLight
  SkyLight → SkyLight → SkyLight
  Metal → libdispatch → libdispatch → Metal → Metal
  IOGPU → IOGPU → IOKit
  kernel.release.t6041 → kernel.release.t6041 → kernel.release.t6041 → kernel.release.t6041
  IOGPUFamily → IOGPUFamily → IOGPUFamily → IOGPUFamily → IOGPUFamily
  AGXG16X → AGXG16X                    ← Apple GPU 驱动，卡在这里
  IOGPUFamily → kernel.release.t6041 → kernel.release.t6041
```

That is: a Metal command buffer was submitted, **the GPU side did not return**, and the main thread waited in kernel mode for the GPU to finish, for 80 seconds. In the same spindump the other threads (CoreAnimation display / cursor) were normally waiting on mach_msg. Only the main thread was pinned by the GPU.

### 2.3 What actually happened on the GPU side: it read address 0

Key fields of `gpuEvent-Python-2026-11-17-142954.ips` (`bug_type: 284`, a GPU event report):

```json
"process_name": "Python",
"analysis": {
  "restart_reason": 3,
  "restart_reason_desc": "BIF0 page fault",
  "signature": 563,
  "guilty_dm": 3,
  "bif0_fault": {
    "pm_protect": false,
    "is_read": true,
    "sideband": 82,
    "level": 2,
    "requestor": 113,
    "address": 0
  },
  "command_buffer_trace_id": 63160953943
}
```

`BIF0` is the GPU's bus interface (Bus Interface). The meaning of this record is:

> **While the GPU was executing some command, it went to read address `0x0`, triggered a bus page fault, and the GPU hardware layer was reset.**

`address: 0` + `is_read: true` are the two most informative fields in this class of fault. A GPU reading address 0 basically has only a few possibilities:

1. Some `[[buffer(n)]]` argument was never bound on the host side, or was bound as `nil`;
2. The buffer length bound on the host side was computed too small, and a kernel index went out of bounds near 0;
3. In generated MSL, the n of `[[buffer(n)]]` is misaligned with the index of `setBuffer(_:offset:index:)` on the host side — **this is the mistake an auto-generated kernel such as `conv2d-fp16-small-init.metal` is most likely to make**;
4. Under fp16, the offset/length of `device const half*` mixed up element count and byte count.

The other fault class, `CDM Kill timeout` (signature 659, 2 times), is a timeout at the compute-queue level. The kernel itself ran too long or did not exit. The nature is different, but it likewise causes a GPU reset.

## 3. Who triggered it

`gpuEvent` records only `process_name: Python`. It does not record the command line. Checking the process table against the timestamps afterward, what was running at the time was this project's kernel search:

```
uv run python -m taic.cli run conv2d --dtype fp16 --size small --budget 5 \
    --config /tmp/taic-control.toml
```

The parent was an hmz flow:

```
hmz exec -f ai_lowerling/taic/flows/kernel_once \
    -a assistant=pi/deepseek/deepseek-flash:high \
    -p submit_name=conv2d-fp16-small-init.metal \
    -p seed_name=kernel.metal \
    -p budget.duration=30m \
    -p turn_output_tokens=1666666 -p turn_minutes=25
```

At the time of the incident there were **20 concurrent** `taic.cli run conv2d` processes (`ps -Ao command= | grep -c "taic.cli run conv2d"` returned 20), and 21 hmz processes.

## 4. Cause (separating what is established from what is inferred)

**Established:**

1. The GPU had a `BIF0 page fault` (read of address 0), which triggered a GPU hardware reset. 6 of the 8 faults are this class. The fingerprint is identical (signature 563).
2. The guilty process of every fault is `Python`, that is, this project's kernel execution path.
3. During the GPU reset, the WindowServer main thread blocked for 80 seconds on the `IOGPU / AGXG16X` submit path.
4. The watchdog judged WindowServer lost, killed it → the whole GUI froze → the only option was a forced shutdown.
5. `CDM Kill timeout` (2 times) is another fault class, with a different cause (the kernel timed out and did not exit).

**Not established (a reproduction is required to locate it):**

- Which candidate, and which buffer, caused the address-0 access. `command_buffer_trace_id` can be used to reconcile: the last BIF0 is `63160953943`. If the search log has a submission record by trace_id, it can be located to a specific round directly.
- Whether it is related to a macOS upgrade. Before the freeze the system was **macOS 27.2.1 (26B131)**, while the record of 2026-10-28 was still 26.7.1 (25G241). A driver regression cannot be ruled out, but a signature that reproduces stably looks more like a problem in the kernel itself.
- Whether 8 GPU resets caused irreversible hardware damage. There is no evidence of that now, but repeated resets should not be treated as normal.

## 5. Hard constraints on this project

The following are constraints, drawn from this incident, that **must be followed when writing a kernel and when executing on this machine**:

1. **The first time any new candidate kernel is executed on this machine, the Metal validation layer must be on.** The validation layer intercepts an illegal buffer access on the CPU side and reports an error. It will not crash the GPU:

   ```bash
   MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=0 \
   uv run python -m taic.cli run conv2d --dtype fp16 --size small --budget 1
   ```

   The cost is that it is slow. What is gained is "an error report" rather than "the whole machine freezes."

2. **Hold local concurrency to 1–2.** At the time of the incident, 20-way concurrency multiplied the probability of a single fault by 20, and also let one reset hit 20 running processes at once.

3. **Press `budget.duration` down to 1–2 minutes first.** 30 minutes is too long for a kernel that has run away. It can trigger several GPU resets in a row.

4. **After every GPU fault, stop first. Do not rerun immediately.** This machine was pulled back up to load 90 within 4 minutes of the restart, which means it entered the fault window again as soon as it recovered.

5. **On the candidate-kernel side, at least these four things must be checked**, especially the fp16 path:
   - Every `[[buffer(n)]]` has a corresponding `setBuffer(_:offset:index:)`. Nothing is left unbound;
   - n in the MSL corresponds one-to-one with the host-side index. Nothing is misaligned;
   - Buffer length is computed in bytes. Under fp16 the element count is multiplied by 2;
   - An out-of-bounds index is clamped or explicitly rejected, rather than left for the GPU to read.

6. **`CDM Kill timeout` is a separate problem**: the kernel must have a terminable loop condition and a bounds check. It cannot rely on an external timeout as the backstop.

## 6. Self-check commands

```bash
# 有没有新的 GPU 故障
ls -1t /Library/Logs/DiagnosticReports/gpuEvent-*.ips | head -3

# 看某一份的判定原因
python3 -c "
import json,sys
s=open(sys.argv[1],encoding='utf-8').read(); d=json.loads(s[s.index(chr(10)):])
a=d['analysis']
print('process :', d.get('process_name'))
print('reason  :', a.get('restart_reason_desc'), '| signature', a.get('signature'))
print('bif0    :', a.get('bif0_fault'))
" /Library/Logs/DiagnosticReports/gpuEvent-Python-*.ips | tail -20

# 这台机器有没有被看门狗杀过 WindowServer
ls -1 /Library/Logs/DiagnosticReports/*watchdog_timeout.spin 2>/dev/null

# 当前并发
ps -Ao command= | grep -c "[t]aic.cli run"
```

Criterion: **as soon as a new `gpuEvent-*.ips` appears and `process_name` is `Python`, this project's kernel has crashed the GPU again, and the current search should be stopped immediately.**

## 7. Phenomena this incident does not explain

Recorded together, so the next time they are not misjudged:

- **A WeCom IPCHelper thread was stuck for 17.6 hours.** In the spindump (the same 14:45:21 spin), the main thread of `88L2Q4487U.com.tencent.WeWorkMac.IPCHelper [19911]` stopped at
  `ExtensionFoundation → BoardServices → libxpc → xpc reply → mach_msg`,
  with state `last ran 63539.192s ago`, that is, it had not been scheduled for 17.6 hours. It is a synchronous XPC call that does not return. There is no causal relation to this freeze (the times do not match), but WeCom should be restarted.
- **There was one JetsamEvent at 2026-11-17 08:54** (`JetsamEvent-2026-11-17-085414.ips`), a process kill under memory pressure. Jetsam appearing on a 128GB machine is worth a separate look. It was not investigated deeply this time.
- **After the restart, `mds_stores` occupied 90%+ for a long time**: after the macOS upgrade to 27.2.1, Spotlight rebuilt its index. That is expected. It ends on its own. Do not treat it as a fault.
