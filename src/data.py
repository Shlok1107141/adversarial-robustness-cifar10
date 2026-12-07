"""CIFAR-10 loading. Images are returned as float tensors in [0, 1], NOT normalized.
RobustBench models normalize internally (or were trained without normalization),
so feeding mean/std-normalized inputs here would silently break clean accuracy and every attack."""
import torch
from torchvision import datasets


def subset_indices(n, seed, total=10000):
    # One fixed permutation per seed: every model sees the same images, and smaller subsets
    # (e.g. AutoAttack's 500) are prefixes of larger ones (the 1000 used for PGD).
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(total, generator=g)[:n]


def load_cifar10_test(data_dir, n, seed):
    ds = datasets.CIFAR10(data_dir, train=False, download=True)
    idx = subset_indices(n, seed)
    x = torch.from_numpy(ds.data[idx.numpy()]).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(ds.targets)[idx]
    assert x.min() >= 0 and x.max() <= 1, "inputs must be in [0, 1]"
    return x, y
