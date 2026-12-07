# Adversarial Robustness on CIFAR-10: reproduction and extension

**Claim (to be verified):** standard CIFAR-10 classifiers collapse under small L-infinity perturbations, while adversarially trained models keep substantial robust accuracy at ε = 8/255. Extension: does that robustness carry over to natural corruptions (CIFAR-10-C) and to transfer attacks?

Work in progress. Results, figures and full reproduction instructions arrive phase by phase.

## Models (RobustBench, CIFAR-10, Linf)

| Model | Architecture | Training | Reported clean | Reported AutoAttack @ 8/255 | Source |
|---|---|---|---|---|---|
| Standard | WideResNet-28-10 | standard | 94.78 | 0.00 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Standard.json) |
| Wong2020Fast | PreActResNet-18 | FGSM + random start ("fast" AT) | 83.34 | 43.21 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Wong2020Fast.json) |
| Engstrom2019Robustness | ResNet-50 | PGD adversarial training (Madry et al.) | 87.03 | 49.25 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Engstrom2019Robustness.json) |

## Smoke test (CPU, 32 images)

```
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config configs/smoke.yaml --device cpu
```
