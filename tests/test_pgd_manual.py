"""Hand-written PGD vs torchattacks on CPU, 16 images, 5 steps."""
import torch

from src.attacks import make_attack
from src.data import load_cifar10_test
from src.models import get_model


def test_manual_pgd_matches_torchattacks_and_respects_budget():
    x, y = load_cifar10_test("data", 16, 0)
    model = get_model("Standard", "models", "cpu")
    eps = 8 / 255
    advs = {}
    for name in ("pgd", "pgd_manual"):
        torch.manual_seed(0)  # same random start for both
        advs[name] = make_attack(name, model, 8, 2, steps=5)(x, y)
    a = advs["pgd_manual"]
    assert (a - x).abs().max() <= eps + 1e-6 and a.min() >= 0 and a.max() <= 1
    assert torch.allclose(a, advs["pgd"], atol=1e-6)  # same algorithm, same RNG draws
    with torch.no_grad():
        assert model(a).argmax(1).eq(y).float().mean() < model(x).argmax(1).eq(y).float().mean()
