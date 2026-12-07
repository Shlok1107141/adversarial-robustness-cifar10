# Adversarial Robustness on CIFAR-10: reproduction and extension

**Claim (to be verified):** standard CIFAR-10 classifiers collapse under small L-infinity perturbations, while adversarially trained models keep substantial robust accuracy at ε = 8/255. Extension: does that robustness carry over to natural corruptions (CIFAR-10-C) and to transfer attacks?

Work in progress. Results, figures and full reproduction instructions arrive phase by phase.

## Models (RobustBench, CIFAR-10, Linf)

| Model | Architecture | Training | Reported clean | Reported AutoAttack @ 8/255 | Source |
|---|---|---|---|---|---|
| Standard | WideResNet-28-10 | standard | 94.78 | 0.00 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Standard.json) |
| Wong2020Fast | PreActResNet-18 | FGSM + random start ("fast" AT) | 83.34 | 43.21 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Wong2020Fast.json) |
| Engstrom2019Robustness | ResNet-50 | PGD adversarial training (Madry et al.) | 87.03 | 49.25 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Engstrom2019Robustness.json) |

## Phase 1: clean accuracy vs reported (1000 test images, seed 0)

| Model | Measured | 95% CI (Wilson) | Reported | Diff | Reported inside CI |
|---|---|---|---|---|---|
| Standard | 94.50 | 92.91 to 95.75 | 94.78 | -0.28 | yes |
| Wong2020Fast | 83.50 | 81.07 to 85.67 | 83.34 | +0.16 | yes |
| Engstrom2019Robustness | 87.30 | 85.09 to 89.22 | 87.03 | +0.27 | yes |

Reported numbers are on the full 10,000-image test set, ours are on a fixed random subset of 1000, so differences under about 2 points are sampling noise. Source: `results/clean_vs_reported.csv`.

## Phase 2: white-box FGSM and PGD (1000 images, L-infinity)

![Accuracy vs epsilon](results/figures/accuracy_vs_eps.png)

Accuracy (%) at ε = 8/255:

| Model | Clean | FGSM | PGD-20 | PGD-100 |
|---|---|---|---|---|
| Standard | 94.5 | 28.4 | 0.0 | 0.0 |
| Wong2020Fast | 83.5 | 54.3 | 46.5 | 46.1 |
| Engstrom2019Robustness | 87.3 | 61.9 | 52.9 | 51.9 |

PGD uses step size 2/255 and a random start. Every adversarial batch is asserted to stay inside the ε-ball and in [0, 1]. Automatic gradient-masking checks (accuracy never rises with ε, PGD-100 never weaker than PGD-20, FGSM never stronger than PGD-20, tolerance 1.1 points) all pass. The PGD-20 vs PGD-100 comparison per model is in `results/figures/pgd_steps_sanity.png`. Full grid: `results/results.csv`. GPU time for the whole sweep: 51 minutes on an RTX 4060 Laptop.

## Phase 3: hand-written PGD cross-check

`src/attacks/pgd_manual.py` implements PGD from the update rule in Madry et al. (2018) without torchattacks: random start in the ε-ball, step α·sign(∇ₓ cross-entropy), projection onto the ε-ball, clip to [0, 1]. With the same seed (so the same random start), it gives the same robust accuracy as `torchattacks.PGD` on all 18 settings (3 models × 6 ε, PGD-20, 1000 images): maximum difference 0.0 points, against a 1-point tolerance that `run_all.py` checks automatically. A CPU unit test (`tests/test_pgd_manual.py`) also checks that the adversarial images themselves match to 1e-6.

## Phase 4: AutoAttack (standard, ε = 8/255, 500 images)

AutoAttack ([Croce & Hein 2020](https://arxiv.org/abs/2003.01690)) runs APGD-CE, APGD-T (9 target classes), FAB-T and Square (5000 queries) in sequence and keeps the per-image worst case. PGD-20 is run on the same 500 images so the gap is measured on identical inputs.

| Model | PGD-20 | AutoAttack | Gap | 95% CI (Wilson) | Reported AutoAttack | Reported inside CI |
|---|---|---|---|---|---|---|
| Standard | 0.0 | 0.0 | 0.0 | 0.00 to 0.76 | 0.00 | yes |
| Wong2020Fast | 48.2 | 43.4 | 4.8 | 39.12 to 47.78 | 43.21 | yes |
| Engstrom2019Robustness | 51.2 | 48.0 | 3.2 | 43.65 to 52.38 | 49.25 | yes |

Robust accuracy after each AutoAttack component:

| Model | Clean | after APGD-CE | after APGD-T | after FAB-T | after Square |
|---|---|---|---|---|---|
| Standard | 94.0 | 0.0 | (not needed) | (not needed) | (not needed) |
| Wong2020Fast | 83.6 | 46.6 | 43.4 | 43.4 | 43.4 |
| Engstrom2019Robustness | 86.6 | 50.0 | 48.0 | 48.0 | 48.0 |

Square, the gradient-free attack, breaks no image that the gradient attacks missed, and APGD-T adds 2 to 3 points over APGD-CE. That pattern indicates honest gradients rather than gradient masking. Reported numbers are from the RobustBench model cards linked above. Logs: `results/autoattack/*.log`, table: `results/autoattack_vs_reported.csv`. GPU time: about 37 minutes in total.

## Smoke test (CPU, 32 images)

```
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config configs/smoke.yaml --device cpu
```
