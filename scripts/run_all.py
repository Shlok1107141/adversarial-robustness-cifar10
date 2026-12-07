"""Reproduce every experiment from one config. Resume-safe: rows already in the CSV are skipped."""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_cifar10_test  # noqa: E402
from src.evaluate import accuracy, append_row, done_keys, row_key  # noqa: E402
from src.models import get_model  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg["seed"])
    out = cfg["results_csv"]
    done = done_keys(out)

    x, y = load_cifar10_test(cfg["data_dir"], cfg["n_eval"], cfg["seed"])
    for name in cfg["models"]:
        row = dict(experiment="clean", model=name, attack="none", eps_255=0, steps=0,
                   n_samples=len(x), seed=cfg["seed"])
        if row_key(row) in done:
            print(f"skip {row_key(row)}")
            continue
        model = get_model(name, cfg["model_dir"], args.device)
        t = time.time()
        row["accuracy"] = accuracy(model, x, y, cfg["batch_size"], args.device)
        row["runtime_s"] = round(time.time() - t, 2)
        append_row(out, row)
        print(f"{name:28s} clean acc = {row['accuracy']:.4f}  ({row['runtime_s']}s, {args.device})")


if __name__ == "__main__":
    main()
