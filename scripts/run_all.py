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
from autoattack import AutoAttack

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_cifar10_test, load_cifar10c  # noqa: E402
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
        row.setdefault("n_samples", len(x))
        row.setdefault("severity", 0)
        row["seed"] = cfg["seed"]
        if row_key(row) in done:
            return
        torch.manual_seed(cfg["seed"])  # same PGD random start for every rerun
        t = time.time()
        row["accuracy"] = fn()
        row["runtime_s"] = round(time.time() - t, 2)
        append_row(out, row)
        print(f"{row['model']:24s} {row['attack']:5s} steps={row['steps']:<3} eps={row['eps_255']:>2}/255 sev={row['severity']} "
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

        # AutoAttack (standard) at 8/255 on the first n_autoattack images; PGD-20 on the same images for a fair gap.
        n, e = cfg["n_autoattack"], 8
        xa, ya = x[:n], y[:n]  # prefix of the same seeded permutation
        aa_log = Path(out).parent / "autoattack" / f"{name}.log"
        aa_log.parent.mkdir(parents=True, exist_ok=True)
        pgd20 = make_attack("pgd", model, e, pgd["alpha"], pgd["steps"])
        run(dict(experiment="autoattack", model=name, attack="pgd", eps_255=e, steps=pgd["steps"], n_samples=n),
            lambda: robust_accuracy(model, pgd20, xa, ya, bs, dev, e / 255))
        run(dict(experiment="autoattack", model=name, attack="autoattack", eps_255=e, steps=0, n_samples=n),
            lambda: robust_accuracy(model, lambda xb, yb: AutoAttack(
                model, norm="Linf", eps=e / 255, version="standard", seed=cfg["seed"], device=dev,
                log_path=str(aa_log)).run_standard_evaluation(xb, yb, bs=bs), xa, ya, n, dev, e / 255))

        # CIFAR-10-C: clean accuracy on the same 1000 images, corrupted.
        for c in cfg.get("corruptions", []):
            for sev in cfg["severities"]:
                def corrupted(c=c, sev=sev):
                    xc, yc = load_cifar10c(cfg["data_dir"], c, sev, cfg["n_eval"], cfg["seed"])
                    assert torch.equal(yc, y), "CIFAR-10-C rows must be the same images as the clean subset"
                    return accuracy(model, xc, yc, bs, dev)
                run(dict(experiment="corruption", model=name, attack=c, eps_255=0, steps=0, severity=sev), corrupted)

    # Transfer: PGD-20 crafted on a source model, evaluated on every target (diagonal = white-box).
    models = {n: get_model(n, cfg["model_dir"], dev) for n in cfg["models"]} if cfg.get("transfer_eps") else {}
    for e in cfg.get("transfer_eps", []):
        for src, src_model in models.items():
            cache = {}

            def craft(src_model=src_model, e=e, cache=cache):  # crafted once per (source, eps), after run()'s seed reset
                if "adv" not in cache:
                    atk = make_attack("pgd", src_model, e, pgd["alpha"], pgd["steps"])
                    cache["adv"] = torch.cat([atk(x[i:i + bs].to(dev), y[i:i + bs].to(dev)).cpu()
                                              for i in range(0, len(x), bs)])
                    assert (cache["adv"] - x).abs().max() <= e / 255 + 1e-6
                return cache["adv"]
            for tgt, tgt_model in models.items():
                run(dict(experiment="transfer", model=tgt, attack=f"pgd_from_{src}", eps_255=e, steps=pgd["steps"]),
                    lambda tgt_model=tgt_model, craft=craft: accuracy(tgt_model, craft(), y, bs, dev))

    compare_clean_to_reported(cfg, out)
    compare_autoattack_to_reported(cfg, out)
    sanity_checks(cfg, out)


def sanity_checks(cfg, csv_path):
    """Flag the classic symptoms of gradient masking. Tolerance = 1 image of slack plus 1 point."""
    df = pd.read_csv(csv_path)
    df = df[(df.experiment == "whitebox") & (df.n_samples == cfg["n_eval"]) & (df.seed == cfg["seed"])]
    tol = 0.01 + 1 / cfg["n_eval"]
    s, s100 = cfg["pgd"]["steps"], cfg["pgd"]["steps_sanity"]
    problems = []
    acc_wb = {(r.model, r.eps_255): r.accuracy for r in df[(df.attack == "pgd") & (df.steps == s)].itertuples()}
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
    aa = pd.read_csv(csv_path)
    aa = aa[(aa.experiment == "autoattack") & (aa.seed == cfg["seed"])]
    for m, g in aa.groupby("model"):
        acc = dict(zip(g.attack, g.accuracy))
        if "autoattack" in acc and acc["autoattack"] > acc["pgd"] + 1 / cfg["n_autoattack"]:
            problems.append(f"{m}: AutoAttack weaker than PGD-{s} on the same images")
    tr = pd.read_csv(csv_path)
    tr = tr[(tr.experiment == "transfer") & (tr.n_samples == cfg["n_eval"]) & (tr.seed == cfg["seed"])]
    for r in tr.itertuples():
        wb = acc_wb.get((r.model, r.eps_255))
        if wb is None:
            continue
        if r.attack == f"pgd_from_{r.model}" and abs(r.accuracy - wb) > tol:
            problems.append(f"{r.model}: transfer diagonal {r.accuracy} != white-box PGD-{s} {wb} at eps={r.eps_255}")
        if r.accuracy < wb - tol:
            problems.append(f"{r.model}: {r.attack} (black-box) beats white-box PGD-{s} at eps={r.eps_255}: masking?")
    print("SANITY:", "all checks passed" if not problems else "\n  " + "\n  ".join(problems))


def compare_autoattack_to_reported(cfg, csv_path):
    if "reported" not in cfg:
        return
    df = pd.read_csv(csv_path)
    df = df[(df.experiment == "autoattack") & (df.n_samples == cfg["n_autoattack"]) & (df.seed == cfg["seed"])]
    rows = []
    for m, g in df.groupby("model", sort=False):
        acc = dict(zip(g.attack, g.accuracy))
        if "autoattack" not in acc or m not in cfg["reported"]:  # own models have no reported numbers
            continue
        lo, hi = wilson_ci(acc["autoattack"], cfg["n_autoattack"])
        rep = cfg["reported"][m]["autoattack"]
        rows.append(dict(model=m, pgd20=round(100 * acc["pgd"], 2), autoattack=round(100 * acc["autoattack"], 2),
                         gap=round(100 * (acc["pgd"] - acc["autoattack"]), 2), ci_low=round(100 * lo, 2),
                         ci_high=round(100 * hi, 2), reported=rep, reported_in_ci=100 * lo <= rep <= 100 * hi))
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(Path(csv_path).parent / "autoattack_vs_reported.csv", index=False)
        print(table.to_string(index=False))


def compare_clean_to_reported(cfg, csv_path):
    if "reported" not in cfg:
        return
    df = pd.read_csv(csv_path)
    df = df[(df.experiment == "clean") & (df.n_samples == cfg["n_eval"]) & (df.seed == cfg["seed"])]
    rows = []
    for r in df[df.model.isin(cfg["reported"])].itertuples():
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
