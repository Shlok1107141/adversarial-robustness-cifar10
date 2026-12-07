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

## Smoke test (CPU, 32 images)

```
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config configs/smoke.yaml --device cpu
```
