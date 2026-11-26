[English](README.en.md) | [简体中文](README.md)

# Joint acceptance of real v2 Metal and a production-hardened container: platform blocked (2026-11-25)

## Conclusion

The user explicitly asked for this joint acceptance. After the actual check, the conclusion is **`blocked_unsupported_platform`**, which is separate from `passed`:

> The current production container execution surface is a Linux Docker worker. Apple Metal/PyObjC, MLX, and the Darwin native Host Program toolchain cannot provide real Apple GPU execution on that Linux container path. The repository also has no complete, deployable production Metal worker image.

This round therefore did not execute a real Metal candidate, produced no real-device correctness or performance evidence, and did not rewrite process-worker or CPU fake-backend results as a production container pass.

## Container probe that was actually run

The local Docker daemon was started, and a real container was run with the same hardened parameters used in production:

- `--init --read-only --network none --cap-drop ALL --no-new-privileges`;
- numeric UID 65534, pid/memory/cpu limits, and `/tmp` and `/scratch` tmpfs;
- image `taic-remote-grpc-sim:local`, image ID `sha256:aa1e7ca5afd9...` (the full value is in the JSON).

The container returned:

```json
{
  "sys_platform": "linux",
  "platform": "Linux-6.12.76-linuxkit-aarch64-with-glibc2.39",
  "metal_module": false,
  "mlx_module": false,
  "metal_library": null,
  "metal_error_type": "ModuleNotFoundError",
  "metal_error": "No module named 'objc'"
}
```

That image is the existing simulation image, which is separate from a production Metal worker image. This probe only shows the current execution surface of a real hardened Linux container. The missing `objc` module is not presented by itself as a complete device proof. The root block is fixed jointly by the platform support range and the contents of the worker image.

## The block at the code level

The current container path is:

```text
job_worker_bridge
  → tcenv.remote.worker
  → ProductionBackend / V2LocalEvaluator
  → MetalSourceBuilder / Metal runtime
  → objc + Metal + MTLCreateSystemDefaultDevice
```

To actually run the current v2 Metal worker, the image still needs at least the current closure of `tcenv`, `taic`, `tasks`, `targets`, and `backends` (closure: the set of files one run actually reads; this repository's task-pack closure anchor is the 78 files in `tests/support/live_anchors.json`), plus the macOS PyObjC/Metal frameworks. A native Host Program also requires Darwin, Clang, `nm`, and `size`. The existing Ubuntu Dockerfile and the simulation image do not meet these conditions. Installing Python packages on Linux also cannot provide the Apple Metal framework.

Official boundaries:

- Docker's GPU documentation describes NVIDIA GPUs, which is separate from Apple Metal: <https://docs.docker.com/engine/containers/gpu/>.
- Apple Containerization runs a Linux VM/container: <https://developer.apple.com/videos/play/wwdc2025/346/>.
- GPU passthrough for Apple `container` is still an open request, with no adoptable Metal path: <https://github.com/apple/container/issues/1511>.

## If device isolation is done later

The current task cannot be silently swapped for another technology and then called a container acceptance. The optional new phases are:

1. Design and accept native macOS Seatbelt / separate-account / VM isolation for Apple Metal, and state explicitly that it is not a Docker container;
2. Implement the driver, device node, and production image separately for a real Linux device backend, then accept that backend's container path;
3. After Apple/Docker provide a supported Metal compute path, build a complete Metal worker image and reopen this joint acceptance.

## Cleanup and evidence

The Docker daemon has been stopped. The probe container used `--rm` and has been removed. No image was added and no worker was left behind. There was no paid model, search, NPU, or speedup publication.

Field-by-field results are in [evidence.json](evidence.json). The raw container output is in [container-probe.json](container-probe.json).
