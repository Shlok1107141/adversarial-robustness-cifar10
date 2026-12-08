"""GPU augmentation must return a 32x32 window of the zero-padded image, optionally flipped."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train import augment  # noqa: E402


def test_augment_is_a_crop_or_flipped_crop():
    torch.manual_seed(0)
    x = torch.rand(8, 3, 32, 32)
    out = augment(x)
    p = F.pad(x, (4, 4, 4, 4))
    for b in range(8):
        windows = [p[b, :, i:i + 32, j:j + 32] for i in range(9) for j in range(9)]
        assert any(torch.equal(out[b], w) or torch.equal(out[b], w.flip(2)) for w in windows)
