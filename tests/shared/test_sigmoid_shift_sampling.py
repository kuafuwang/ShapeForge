"""Production sigmoid_shift adversarial input coverage; CPU only, no Metal backend."""

from pathlib import Path

import torch

from tcenv.taskcontract import load_task_contract


ROOT = Path(__file__).resolve().parents[2]


def _inputs_by_case():
    contract = load_task_contract(ROOT / "tasks" / "sigmoid_shift", dtype="fp16", size="small")
    return {
        case: contract.reference.generate(contract.instance, case, 12345)["x"]
        for case in contract.instance.case_domain.cases
    }


def test_every_adversarial_case_has_its_own_distribution():
    inputs = _inputs_by_case()
    normal = inputs["normal"]
    for case in ("wide_range", "large", "tiny", "outlier", "ieee"):
        assert not torch.equal(inputs[case], normal), case
    assert inputs["large"].abs().max().item() > 1000.0
    tiny = inputs["tiny"].abs()
    assert tiny.max().item() <= 2.0**-12
    assert tiny[tiny != 0].min().item() < 2.0**-14
    assert inputs["outlier"].abs().max().item() > 100.0


def test_ieee_case_contains_nan_both_infinities_and_negative_zero():
    x = _inputs_by_case()["ieee"].reshape(-1)
    assert torch.isnan(x).any()
    assert torch.isposinf(x).any()
    assert torch.isneginf(x).any()
    assert ((x == 0) & torch.signbit(x)).any()


def test_sigmoid_shift_reuses_the_sigmoid_input_stream():
    shifted = load_task_contract(ROOT / "tasks" / "sigmoid_shift", dtype="fp16", size="small")
    sigmoid = load_task_contract(ROOT / "tasks" / "sigmoid", dtype="fp16", size="small")
    for case in shifted.instance.case_domain.cases:
        actual = shifted.reference.generate(shifted.instance, case, 789)["x"]
        expected = sigmoid.reference.generate(sigmoid.instance, case, 789)["x"]
        # Bit comparison covers NaN payloads and the sign of zero as well.
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), case
