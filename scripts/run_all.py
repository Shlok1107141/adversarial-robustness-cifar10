"""Reproduce every experiment from one config. Resume-safe: rows already in the CSV are skipped."""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_cifar10_test  # noqa: E402
from src.evaluate import accuracy, append_row, done_keys, row_key, wilson_ci  # noqa: E402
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

    compare_clean_to_reported(cfg, out)


def compare_clean_to_reported(cfg, csv_path):
    if "reported" not in cfg:
        return
    df = pd.read_csv(csv_path)
    df = df[(df.experiment == "clean") & (df.n_samples == cfg["n_eval"]) & (df.seed == cfg["seed"])]
    rows = []
    for r in df.itertuples():
        lo, hi = wilson_ci(r.accuracy, r.n_samples)
        rep = cfg["reported"][r.model]["clean"]
        rows.append(dict(model=r.model, measured=round(100 * r.accuracy, 2), ci_low=round(100 * lo, 2),
                         ci_high=round(100 * hi, 2), reported=rep, diff=round(100 * r.accuracy - rep, 2),
                         reported_in_ci=100 * lo <= rep <= 100 * hi))
    table = pd.DataFrame(rows)
    table.to_csv(Path(csv_path).parent / "clean_vs_reported.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
