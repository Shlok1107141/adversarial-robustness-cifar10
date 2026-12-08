"""Train a CIFAR-10 ResNet-18, standard or PGD adversarial training (Madry et al. 2018).

min_theta E_(x,y) [ max_{||delta||_inf <= eps} CE(f_theta(x + delta), y) ]
Inner max: PGD-10, alpha 2/255, random start (src/attacks/pgd_manual.py). Outer min: SGD.

1000 training images are held out for validation; the checkpoint with the best validation score
(PGD-10 accuracy for adversarial training, clean accuracy otherwise) is saved, so the test set is never
used for model selection. Robust overfitting (Rice et al. 2020) makes the last epoch a poor choice.
Resume-safe: a full checkpoint is written every epoch.

  python scripts/train.py --mode standard --epochs 100 --name Ours_ResNet18_Standard
  python scripts/train.py --mode pgd --epochs 100 --name Ours_ResNet18_PGDAT
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.attacks.pgd_manual import PGD  # noqa: E402
from src.models import resnet18_cifar  # noqa: E402


def augment(x):
    """Random crop (zero-pad 4) and horizontal flip, on the GPU, per image."""
    b = x.shape[0]
    p = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=x.device)
    j = torch.randint(0, 9, (b,), device=x.device)
    r = torch.arange(32, device=x.device)
    rows = (i[:, None] + r)[:, None, :, None]
    cols = (j[:, None] + r)[:, None, None, :]
    out = p[torch.arange(b, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None], rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def evaluate(model, x, y, attack=None, bs=500):
    model.eval()
    correct = 0
    for k in range(0, len(x), bs):
        xb, yb = x[k:k + bs], y[k:k + bs]
        if attack is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xb = attack(xb, yb)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["standard", "pgd"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=0, help="debug: stop each epoch early")
    a = p.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    eps, alpha = 8 / 255, 2 / 255

    ds = datasets.CIFAR10("data", train=True, download=True)
    x_all = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255).to(dev)
    y_all = torch.tensor(ds.targets).to(dev)
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(a.seed)).to(dev)
    tr, va = perm[1000:], perm[:1000]
    x_tr, y_tr, x_va, y_va = x_all[tr], y_all[tr], x_all[va], y_all[va]

    model = resnet18_cifar().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps_per_epoch = len(x_tr) // a.bs
    # Piecewise schedule: x0.1 at 50% and 75% of training (Madry et al. / Rice et al. setting).
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, [steps_per_epoch * a.epochs // 2, steps_per_epoch * a.epochs * 3 // 4], 0.1)

    out_dir = Path("models/own")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{a.name}.ckpt"
    log = Path("results/training") / f"{a.name}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    start, best = 0, -1.0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, best = s["epoch"] + 1, s["best"]
        torch.set_rng_state(s["rng"]); torch.cuda.set_rng_state(s["cuda_rng"])
        print(f"resumed at epoch {start}, best {best:.4f}")

    train_attack = PGD(model, eps, alpha, steps=10)
    val_attack = PGD(model, eps, alpha, steps=10)
    for epoch in range(start, a.epochs):
        model.train()
        t, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        order = torch.randperm(len(x_tr), device=dev)
        for k in range(steps_per_epoch):
            if a.max_batches and k >= a.max_batches:
                break
            idx = order[k * a.bs:(k + 1) * a.bs]
            xb, yb = augment(x_tr[idx]), y_tr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.mode == "pgd":
                    xb = train_attack(xb, yb)  # attack crafted in train mode, as in Madry et al.
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(yb); correct += (logits.argmax(1) == yb).sum().item(); seen += len(yb)
        train_s = time.time() - t
        val_clean = evaluate(model, x_va, y_va)
        val_pgd = evaluate(model, x_va, y_va, val_attack)
        score = val_pgd if a.mode == "pgd" else val_clean
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / f"{a.name}.pt")
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=round(loss_sum / seen, 4),
                   train_acc=round(correct / seen, 4), val_clean=val_clean, val_pgd10=val_pgd,
                   best=best, train_s=round(train_s, 1))
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                        best=best, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), ckpt)


if __name__ == "__main__":
    main()
