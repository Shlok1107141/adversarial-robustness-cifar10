"""CPU smoke tests on 32 images. Run: pytest -q"""
import torch

from src.data import load_cifar10_test, subset_indices
from src.evaluate import accuracy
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
    model = get_model("Wong2020Fast", "models", "cpu")
    assert not model.training
    assert accuracy(model, x, y, 32, "cpu") > 0.5  # reported clean acc is about 83%
