[English](gpu_bif0_freeze-timeline-20261126.en.md) | [简体中文](gpu_bif0_freeze-timeline-20261126.md)

# Timeline recheck of gpu_bif0_freeze: three clock anchors

Date: 2026-11-26
Nature: a **read-only recheck** of [gpu_bif0_freeze-20261117.md](gpu_bif0_freeze-20261117.md). The original text is not changed. Under this directory’s convention, “one incident, one write-up, body kept as archived,” the original stays as it is.

## Guide: use clock evidence only to narrow the interval

| Term | One-sentence meaning |
| --- | --- |
| Clock anchor | Checkable system-time evidence, rather than a later estimate of “about how long passed” |
| Uptime | Time elapsed since the current boot; adding it to boot time gives the sampling instant |
| mtime | A file's last modification time; it proves a write then, not that the GUI remained usable |
| Load average | The average number of tasks waiting to run or in uninterruptible sleep over a period, not a CPU percentage |
| Read-only recheck | Read existing records and recompute without triggering the GPU incident again |

```mermaid
flowchart LR
  A["last reboot: boot at 11-13 23:04"] --> B["Add uptime of 315707 seconds"]
  B --> C["The system was still running at 11-17 14:45:48"]
  D["Last disk write: 14:45:51"] --> E["A confirmed lower bound of activity"]
  C --> F["Compare with the reboot already recorded at 14:48"]
  E --> F
  F --> G["Shutdown and reboot fit only in an interval of a little over two minutes"]
  G --> H["Withdraw “about 10 minutes” as an observation without changing the incident's causal chain"]
```

| Time | What the evidence shows | What the evidence cannot show |
| --- | --- | --- |
| 14:45:48 | Boot time plus uptime shows the system was still running | It cannot fix the second when the mouse stopped responding |
| 14:45:51 | The last known successful write, alongside the WindowServer crash record | A successful write is not a normal desktop |
| 14:48 | `last reboot` records a new boot | It does not give the exact second the power button was pressed |

## 1. Why recheck

Three sentences in the original cannot all be true at once:

1. “Around 14:45 on 2026-11-17 … the whole graphical interface froze”;
2. “After waiting about 10 minutes with no recovery, the only option was a long press of the power button to force shutdown”;
3. “After reboot (14:48), load average rose to 85.11 94.73 45.12 within 4 minutes.”

If the freeze happened at 14:45 and the wait was 10 minutes, shutdown could not have been earlier than 14:55, so the reboot cannot be recorded as 14:48. At least one of the two is later recollection, not an observation.

## 2. Three anchors that can be rechecked

None of them requires rerunning the incident. They only require reading records already on this machine:

| Anchor | Reading | How to recheck |
| --- | --- | --- |
| Last boot time | 2026-11-13 23:04 (this boot 11-24 01:47) | `last reboot`; `sysctl -n kern.boottime` |
| Uptime before the freeze | `Time Awake Since Boot: 315707s` = 3 days 15 hours 41 minutes 47 seconds | 11-13 23:04 + 315707 s = **11-17 14:45:48** |
| This reboot | **11-17 14:48** | First line of `last reboot`: `reboot time Tue Nov 17 14:48` |
| Last successful write to disk | **14:45:51** | `find runs -newermt "2026-11-17 14:44" ! -newermt "2026-11-17 14:46" -type f -exec stat -f "%Sm %N" -t "%H:%M:%S" {} +`; the last two are `…/20261117-141912_conv2d_fp16_deepseek-flash_v05eo6df/agent_work/r1.p0/{bench_local.py,conv2d-fp16-small-r1.p0.metal}` |

Taken together: **the system was still running at 14:45:48** (uptime was read at that moment), **a process still wrote to disk successfully at 14:45:51**, and **the machine had already booted again at 14:48**. From “last successful disk write” to “boot” is a little over two minutes at most. The power button was pressed during that interval.

The original “about 10 minutes” matches none of these three anchors. It is later recollection. It cannot be true at the same time as “reboot at 14:48.”

## 3. What this recheck changes and what it does not

- **Unchanged**: the causal chain itself. That day the GPU crashed 5 times (`BIF0 page fault`, signature 563), `WindowServer` was killed by the watchdog (timeouts at 14:45:11 / 14:45:21, crash record at 14:45:51), and “all of them were triggered by Python processes” does not depend on those 10 minutes. The disposition (turn on `MTL_DEBUG_LAYER=1`, cap concurrency at 1–2, cap `budget.duration` at 1–2 minutes) is also unchanged.
- **Changed**: the reading that treats “waited about 10 minutes” as an observed value. Existing evidence **cannot fix** the second at which the interface stopped responding. All three `WindowServer` records at 14:45 fall inside the three seconds when the system was still writing to disk. They show that the GUI was judged dead at that moment. They do not show that the user had already been unable to move the mouse earlier.
- **Unaffected**: the write burst starting at 14:53:41 is the trace of tasks being pulled up again after reboot. It roughly matches “load rose to 85 within 4 minutes after reboot” (14:48 + 4 minutes ≈ 14:52). That stretch can stay.

## 4. Does this need “a retest to obtain evidence”

No, and the desired causality cannot be obtained that way:

- This kind of evidence is the timeline of **one past** incident. A rerun only produces a **new** incident and a new set of timestamps. It does not rewrite the record of 11-17.
- The way to reproduce it is to deliberately drive the GPU into a `BIF0 page fault`. The cost is a whole-machine freeze and a forced power-off. The filesystem and runs that are in progress can lose data, and the only gain is “proof that it can be reproduced,” which the original already recorded 8 times.
- What is actually missing is not a reproduction. It is that **the clock was not written down at the time**. The anchors that can be rechecked (`last reboot`, uptime, file mtime) are all there and can be computed afterward. Only “how long I waited” exists solely in human memory.

The right action is to change the recording habit, not to rerun the incident: next time, paste `date`, `sysctl -n kern.boottime`, and `last reboot` into the record on the spot, then `stat` the last file that was written. That convention is already written into [README.md](README.md).

## 5. Commands used for the recheck (read-only)

```bash
last reboot | head -5
sysctl -n kern.boottime
cd <repo> && find runs logs -newermt "2026-11-17 14:40" ! -newermt "2026-11-17 15:00" \
  -type f -exec stat -f "%Sm %N" -t "%H:%M:%S" {} + | sort | tail
```
