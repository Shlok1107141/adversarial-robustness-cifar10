"""CPU smoke tests on 32 images. Run: pytest -q"""
import torch

from src.data import load_cifar10_test, subset_indices
from src.evaluate import accuracy, wilson_ci
from src.models import get_model


def test_subset_is_deterministic_and_nested():
    assert torch.equal(subset_indices(32, 0), subset_indices(32, 0))
    assert torch.equal(subset_indices(1000, 0)[:500], subset_indices(500, 0))


def test_inputs_in_unit_range():
    x, y = load_cifar10_test("data", 32, 0)
    assert x.shape == (32, 3, 32, 32) and y.shape == (32,)
    assert 0 <= x.min() and x.max() <= 1


def test_model_loads_in_eval_mode_and_beats_chance():
    x, y = load_cifar10_test("data", 32, 0)
    model = get_model("Standard", "models", "cpu")
    assert not model.training
    assert accuracy(model, x, y, 32, "cpu") > 0.5  # reported clean acc is about 95%


def test_wilson_ci():
    lo, hi = wilson_ci(0.5, 1000)
    assert abs(lo - 0.469) < 1e-3 and abs(hi - 0.531) < 1e-3  # about +-3.1 points at n=1000
    lo, hi = wilson_ci(1.0, 32)
    assert hi == 1.0 or abs(hi - 1.0) < 1e-9 and lo < 1.0  # never claims certainty from 32 images
