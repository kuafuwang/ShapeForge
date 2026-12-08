"""sigmoid(x) + 1 with the frozen adversarial input stream and an fp64 oracle."""

import math

import torch


# Keep this task's input stream identical to sigmoid's frozen G0 sampler.  A v2
# reference may not import another task or the harness, so the small sampler is
# intentionally inlined in the task pack.
_FLOAT_MAX = {"fp16": 65504.0, "bf16": 3.3895313892515355e38, "fp32": 3.4028234663852886e38}
_TINY_NORMAL = {"fp16": 2.0**-14, "bf16": 2.0**-126, "fp32": 2.0**-126}
_TINY_SUBNORMAL = {"fp16": 2.0**-24, "bf16": 2.0**-133, "fp32": 2.0**-149}
_SPECIALS = (float("nan"), float("inf"), float("-inf"), -0.0)
_IEEE_SEED_STRIDE = 104_729


def _generator(seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    return generator


def _sample(case, shape, seed, dtype, *, mag=1.0, large=None, spike=100.0):
    """The frozen normal/wide_range/large/tiny/outlier/cancel/const sampler."""
    generator = _generator(seed)
    shape = tuple(int(s) for s in shape)
    dmax = _FLOAT_MAX.get(dtype, 3.0e38)
    if case == "normal":
        return torch.randn(shape, generator=generator) * mag
    if case == "wide_range":
        exponent = torch.rand(shape, generator=generator) * 5 - 3
        sign = torch.where(torch.rand(shape, generator=generator) < 0.5, -1.0, 1.0)
        return sign * torch.pow(10.0, exponent) * mag
    if case == "large":
        top = large if large is not None else min(dmax * 0.25, 1.0e4)
        return (torch.rand(shape, generator=generator) * 2 - 1) * top
    if case == "tiny":
        if dtype == "fp16":
            lo, hi = _TINY_SUBNORMAL["fp16"], _TINY_NORMAL["fp16"] * 4
        else:
            lo = _TINY_NORMAL.get(dtype, 1.2e-38) * 2.0
            hi = lo * 4096.0
        exponent = torch.rand(shape, generator=generator) * (math.log10(hi) - math.log10(lo)) + math.log10(lo)
        sign = torch.where(torch.rand(shape, generator=generator) < 0.5, -1.0, 1.0)
        return sign * torch.pow(10.0, exponent)
    if case == "outlier":
        values = torch.randn(shape, generator=generator) * mag
        mask = torch.rand(shape, generator=generator) < 1e-3
        return torch.where(mask, values * spike, values)
    if case == "cancel":
        values = torch.randn(shape, generator=generator) * mag
        big = (torch.rand(shape, generator=generator) * 0.5 + 0.5) * 512.0
        sign = torch.where(torch.rand(shape, generator=generator) < 0.5, -1.0, 1.0)
        paired = big * sign
        if shape and shape[-1] % 2 == 0:
            view = paired.reshape(*shape[:-1], shape[-1] // 2, 2)
            view[..., 1] = -view[..., 0]
            paired = view.reshape(shape)
        return values + paired
    if case == "const":
        return torch.full(shape, 1.0 * mag if mag != 1.0 else 0.75)
    raise ValueError("unknown case " + repr(case))


def _inject(tensor, seed):
    """Inject NaN, +Inf, -Inf and -0.0 without touching the base stream."""
    flat = tensor.reshape(-1).clone()
    numel = flat.numel()
    last = tensor.shape[-1] if tensor.dim() else 1
    rows = max(1, numel // max(1, last))
    count = int(min(256, max(8, 0.1 * rows, numel / 65536), max(1, numel // 4)))
    permutation = torch.randperm(numel, generator=_generator(seed))
    permutation = permutation[(permutation != 0) & (permutation != numel - 1)]
    positions = torch.cat([torch.tensor([0, numel - 1]), permutation[: count - 2]])[:count]
    kinds = torch.randperm(count, generator=_generator(seed + 1)) % len(_SPECIALS)
    flat[positions] = torch.tensor([_SPECIALS[int(kind)] for kind in kinds], dtype=flat.dtype)
    return flat.reshape(tensor.shape)


_MAGS = {"normal": 3.0}
_DEFAULT_MAG = 1.0
_LARGE = 10000.0
_SPIKE = 100.0
_SEED_STRIDE = 1000003


def gen_inputs(case, seed, instance):
    """Generate each declared adversarial case; IEEE is normal plus specials."""
    base = "normal" if case == "ieee" else case
    shape = tuple(instance.tensor("x").shape)
    x = _sample(
        base,
        shape,
        seed,
        instance.dtype,
        mag=_MAGS.get(base, _DEFAULT_MAG),
        large=_LARGE,
        spike=_SPIKE,
    )
    if case == "ieee":
        x = _inject(x, seed + _IEEE_SEED_STRIDE)
    return {"x": x}


def reference(inputs, attrs):
    """The independent fp64 oracle, with one explicit output conversion."""
    x = inputs["x"].to(torch.float64)
    return {"y": (torch.sigmoid(x) + 1.0).to(torch.float32)}
