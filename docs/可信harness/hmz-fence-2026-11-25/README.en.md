[English](README.en.md) | [简体中文](README.md)

# hmz OS fence and escape recheck (2026-11-25)

## Conclusion and boundary

This round used real hmz **0.2.2**, real Seatbelt and Landlock/seccomp, and a manual canary/loopback listener to fill the gap that previously had only static/CPU mocks:

- **Seatbelt: 18/18 checks passed**, see [seatbelt-result.json](seatbelt-result.json).
- **Landlock: 16/16 substantive checks passed**, see [landlock-result.json](landlock-result.json).

These results prove **the attack surface that was tested**. They do not show that every local IPC path or every possible escape has been eliminated, and they are not a production completion or a speedup publication.

### What was actually measured

- Under the strict attempt profile, reads outside the zone and writes outside the zone were both denied. Allowed writes and the negative-control both held. (Terminology: attempt here is the directory opened for one trusted isolated execution, with a path of the form `…/attempt/build/…`. It is neither a timing measurement attempt nor a remote job's `attempt-N-…`.)
- Host canary environment variables do not enter a strict attempt. HOME/TMPDIR are inside the attempt.
- Non-proxy loopback was denied on both platforms. UDP was measured only on Landlock (`udp_loopback_denied`). A proxy CONNECT against empty hosts returned 403, with no upstream connection.
- A Python child inherits the same fence. An ordinary child is cleaned up by an outer process-group kill (Landlock does not claim a production watchdog timeout). Seatbelt's real `HmzFenceExecutor` timeout passed. An artifact symlink was denied on the Seatbelt path.
- A `start_new_session` descendant's out-of-zone file write was denied under Seatbelt. A Landlock double-fork daemon's out-of-zone file write, non-proxy TCP, and UDP were all denied. Both kinds of detached descendants were SIGKILL'd by the outer layer using the recorded PGID. After the probe, no process or canary directory remained alive. This is an outer kill. Calling a zombie dead is not the same as a production automatic wait/reap.
- The actual hmz version, Python, Landlock ABI 4, seccomp user notification, pidfd supervision, and the hmz source digest were all recorded. The eight hmz sources on the VM match the production pin. The `landlock.py`, `seccomp.py`, and `loopback.py` that were actually used are also bound in the execution result; see [installation.json](installation.json). The out-of-zone read negative case first succeeded as a real read in the outer layer; see [seatbelt-negative-control.json](seatbelt-negative-control.json) and Landlock's `negative_controls`.

### What cannot be claimed from this

1. **`kernel_once` is not a model in which the control host is unreadable.** Its actual permission is `local=ALL,user=READ,system=READ,online=NONE`, which allows reading the repository, history, and the control host. The strict DSL attempt profile is the narrow boundary verified here; see [kernel-once-permission.json](kernel-once-permission.json).
2. **Automatic reaping of detached processes is still not closed.** `detached_process_group_gap_closed=false`. The current evidence is that detached descendants stayed alive and were cleaned up by the outer layer. It is not that the fence or the production supervisor automatically reaps every orphan. If production automatic closure is required, it still needs a separate implementation and acceptance.
3. **Local IPC such as Unix sockets and Mach services is not claimed to have disappeared entirely.** `online=false` does not mean every loopback or local service is unreachable.
4. **This is not a production release.** `production_ready=false`, `publication_allowed=false`. There was no GPU, NPU, paid model, or search.

## Environment and versions

### macOS Seatbelt

The existing MT0 probe was executed directly. The old archive was not rewritten:

```bash
uv run python tests/support/golden/shared/acceptance-epochs/fixtures/mt0-isolation-profile/outer_probe.py \
  --outer-control-ack outside-seatbelt \
  --output docs/可信harness/hmz-fence-2026-11-25/seatbelt-result.json
```

hmz 0.2.2, CPython 3.14.4, protocol `hmz-lower-level-seatbelt-profile-proxy-1`.

### Ubuntu Landlock

The actual preflight on an Ubuntu 22.04.3 ARM VM:

- Landlock ABI 4;
- seccomp `user_notif` available;
- Yama `ptrace_scope=1`;
- `os.pidfd_open` and `pidfd_getfd` available.

The uv standalone Python does not have `os.pidfd_open`, so the network fence was not downgraded to a filesystem fence. Instead, build-essential/libssl-dev/zlib1g-dev/libffi-dev were installed on the VM, and CPython 3.14.4 was built from python.org sources into an isolated `/tmp` prefix. hmz stayed strictly at 0.2.2, and the source hash matches the production pin.

Execution:

```bash
PYTHONPATH=/tmp/shapeforge-hmz-linux/uv-tools/hmz/lib/python3.14/site-packages \
  /tmp/shapeforge-hmz-linux/cpython/bin/python3.14 \
  /tmp/shapeforge-hmz-linux/landlock_probe.py \
  --ack landlock --output /tmp/shapeforge-hmz-linux/landlock-result.json
```

The probe source is `tests/support/landlock_probe.py`. It explicitly requires `--ack=landlock`, uses only a manual canary and loopback, and does not use real credentials or an external network.

## Cleanup

- The detached process group was cleaned up by the outer control. The double-fork daemon is no longer alive.
- The outside canary directories from each run were deleted. The process table has no probe residue. The VM has been stopped.
- Remote staging credentials such as the VM client directory, CA, token, and grant are not present in this evidence directory.
- No production code was added. The old MT0/MT1b evidence and the closed acceptance packages were not rewritten.
- The independent read-only review returned `done=true` ([review.json](review.json)). Cleanup fields are in [cleanup.json](cleanup.json). Installation of the APT build dependencies inside the VM is recorded separately and is not presented as "the system was unchanged."
