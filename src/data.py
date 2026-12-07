"""CIFAR-10 loading. Images are returned as float tensors in [0, 1], NOT normalized.
RobustBench models normalize internally (or were trained without normalization),
so feeding mean/std-normalized inputs here would silently break clean accuracy and every attack."""
import os

import numpy as np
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


def load_cifar10c(data_dir, corruption, severity, n, seed):
    """Same images as load_cifar10_test, corrupted. Each .npy is (50000, 32, 32, 3) uint8: severity s
    occupies rows (s-1)*10000 to s*10000-1, in the original test-set order (Hendrycks & Dietterich 2019)."""
    root = os.path.join(data_dir, "CIFAR-10-C")
    rows = (severity - 1) * 10000 + subset_indices(n, seed).numpy()
    x = torch.from_numpy(np.load(os.path.join(root, f"{corruption}.npy"), mmap_mode="r")[rows].copy())
    y = torch.from_numpy(np.load(os.path.join(root, "labels.npy"))[rows].astype(np.int64))
    return x.permute(0, 3, 1, 2).float() / 255.0, y
