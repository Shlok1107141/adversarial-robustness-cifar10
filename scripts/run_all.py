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
from src.attacks import make_attack  # noqa: E402
from src.evaluate import accuracy, append_row, done_keys, robust_accuracy, row_key, wilson_ci  # noqa: E402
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
    bs, dev, pgd = cfg["batch_size"], args.device, cfg["pgd"]

    def run(row, fn):
        row.update(n_samples=len(x), seed=cfg["seed"])
        if row_key(row) in done:
            return
        torch.manual_seed(cfg["seed"])  # same PGD random start for every rerun
        t = time.time()
        row["accuracy"] = fn()
        row["runtime_s"] = round(time.time() - t, 2)
        append_row(out, row)
        print(f"{row['model']:24s} {row['attack']:5s} steps={row['steps']:<3} eps={row['eps_255']:>2}/255 "
              f"acc={row['accuracy']:.4f} ({row['runtime_s']}s)", flush=True)

    for name in cfg["models"]:
        model = get_model(name, cfg["model_dir"], dev)
        run(dict(experiment="clean", model=name, attack="none", eps_255=0, steps=0),
            lambda: accuracy(model, x, y, bs, dev))
        for e in cfg["eps_grid"]:
            for atk, steps in [("fgsm", 1), ("pgd", pgd["steps"]), ("pgd", pgd["steps_sanity"]),
                               ("pgd_manual", pgd["steps"])]:
                attack = make_attack(atk, model, e, pgd["alpha"], steps)
                run(dict(experiment="whitebox", model=name, attack=atk, eps_255=e, steps=steps),
                    lambda: robust_accuracy(model, attack, x, y, bs, dev, e / 255))

    compare_clean_to_reported(cfg, out)
    sanity_checks(cfg, out)


def sanity_checks(cfg, csv_path):
    """Flag the classic symptoms of gradient masking. Tolerance = 1 image of slack plus 1 point."""
    df = pd.read_csv(csv_path)
    df = df[(df.experiment == "whitebox") & (df.n_samples == cfg["n_eval"]) & (df.seed == cfg["seed"])]
    tol = 0.01 + 1 / cfg["n_eval"]
    s, s100 = cfg["pgd"]["steps"], cfg["pgd"]["steps_sanity"]
    problems = []
    for m, g in df.groupby("model"):
        acc = {(r.attack, r.steps, r.eps_255): r.accuracy for r in g.itertuples()}
        for (atk, steps) in [("fgsm", 1), ("pgd", s), ("pgd", s100)]:
            curve = [acc[(atk, steps, e)] for e in cfg["eps_grid"] if (atk, steps, e) in acc]
            if any(b > a + tol for a, b in zip(curve, curve[1:])):
                problems.append(f"{m}: {atk}-{steps} accuracy rises with eps {curve}")
        for e in cfg["eps_grid"]:
            if ("pgd", s100, e) in acc and acc[("pgd", s100, e)] > acc[("pgd", s, e)] + tol:
                problems.append(f"{m}: PGD-{s100} weaker than PGD-{s} at eps={e}/255")
            if ("pgd_manual", s, e) in acc and abs(acc[("pgd_manual", s, e)] - acc[("pgd", s, e)]) > 0.01:
                problems.append(f"{m}: hand-written PGD-{s} differs from torchattacks by >1 point at eps={e}/255")
            if e > 0 and ("fgsm", 1, e) in acc and acc[("pgd", s, e)] > acc[("fgsm", 1, e)] + tol:
                problems.append(f"{m}: FGSM stronger than PGD-{s} at eps={e}/255")
    print("SANITY:", "all checks passed" if not problems else "\n  " + "\n  ".join(problems))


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
