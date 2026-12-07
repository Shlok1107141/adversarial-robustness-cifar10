import csv
import os

import torch

# Columns that identify an experiment. A row with the same key already in the CSV means "skip".
KEY = ["experiment", "model", "attack", "eps_255", "steps", "severity", "n_samples", "seed"]
COLUMNS = KEY + ["accuracy", "runtime_s"]


@torch.no_grad()
def accuracy(model, x, y, batch_size, device):
    correct = 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(x)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {tuple(row[k] for k in KEY) for row in csv.DictReader(f)}


def row_key(row):
    return tuple(str(row[k]) for k in KEY)


def append_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def wilson_ci(acc, n, z=1.96):
    """95% Wilson score interval for an accuracy measured on n images."""
    denom = 1 + z**2 / n
    centre = (acc + z**2 / (2 * n)) / denom
    half = z * ((acc * (1 - acc) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return centre - half, centre + half


def robust_accuracy(model, attack, x, y, batch_size, device, eps):
    """Accuracy on adversarial examples, crafted batch by batch. Asserts the L-inf budget holds."""
    correct = 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        adv = attack(xb, yb)
        assert (adv - xb).abs().max() <= eps + 1e-6 and adv.min() >= 0 and adv.max() <= 1
        with torch.no_grad():
            correct += (model(adv).argmax(1) == yb).sum().item()
    return correct / len(x)
