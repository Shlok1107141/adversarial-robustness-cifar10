# Adversarial Robustness on CIFAR-10: reproduction and extension

**Adversarially trained CIFAR-10 models keep 43 to 48% accuracy under AutoAttack where a standard model falls to 0%, but that robustness is narrow: they lose 35 to 44 points on fog and contrast, and adversarial examples transfer from them to a standard model while barely transferring the other way. Training my own ResNet-18 both ways, with architecture and recipe fixed, reproduces all three effects.**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shlok1107141/adversarial-robustness-cifar10/blob/main/notebooks/run_all_colab.ipynb)

## Headline results

Accuracy (%), L-infinity, ε = 8/255, fixed random subset of the CIFAR-10 test set (seed 0).

| Model | Clean (1000) | PGD-20 (1000) | AutoAttack (500) | Reported AutoAttack | CIFAR-10-C, severity 5 (1000) | PGD-20 transferred from Standard (1000) |
|---|---|---|---|---|---|---|
| Standard (WRN-28-10, standard training) | 94.5 | 0.0 | 0.0 | 0.00 | 56.3 | 0.0 (white-box) |
| Wong2020Fast (PreActResNet-18, FGSM AT) | 83.5 | 46.5 | 43.4 | 43.21 | 66.0 | 82.8 |
| Engstrom2019Robustness (ResNet-50, PGD AT) | 87.3 | 52.9 | 48.0 | 49.25 | 71.5 | 86.8 |
| Ours ResNet-18, standard training (this repo) | 94.2 | 0.0 | 0.0 | none | 54.0 | 12.8 |
| Ours ResNet-18, PGD-10 AT (this repo) | 82.9 | 51.7 | 46.8 | none | 64.8 | 81.9 |

CIFAR-10-C is the mean over the 15 benchmark corruptions. Every reported number (clean and AutoAttack) falls inside our 95% Wilson interval.

![Accuracy vs epsilon](results/figures/accuracy_vs_eps.png)

## Findings

1. **The reproduction holds.** Standard drops to 0% under PGD by ε = 4/255. The robust models keep 46.5 and 52.9% under PGD-20 at 8/255, and AutoAttack lowers that by a further 3 to 5 points, to 43.4 and 48.0%, matching RobustBench.
2. **No sign of gradient masking.** Accuracy never rises with ε, PGD-100 is never weaker than PGD-20, FGSM is never stronger than PGD, Square (gradient-free) breaks no image the gradient attacks missed, and no transferred attack beats white-box PGD. All of these are checked automatically on every run (`SANITY: all checks passed`).
3. **Robustness to L-infinity attacks is not robustness to everything (Extension A).** Adversarial training gains up to 50 points on noise, blur and pixelation, but costs 35 to 44 points on fog and contrast. The robust models only overtake Standard on average from severity 3.

   ![CIFAR-10-C accuracy](results/figures/corruptions.png)

4. **Transfer is one-way (Extension B).** Perturbations that drive Standard to 0% cost the robust models under 1 point. Perturbations crafted on the robust models cut Standard from 94.5 to 66 to 71% at 8/255, and to 13 to 17% at 16/255.

   ![Transfer matrix](results/figures/transfer.png)

5. **The same effects hold with architecture fixed (Phase 8).** I trained one ResNet-18 recipe twice, once on clean images and once with PGD-10 adversarial training, so the only difference is the training objective. PGD-AT costs 11.3 clean points (94.2 to 82.9) and buys 46.8% AutoAttack accuracy, between the two RobustBench robust models. On CIFAR-10-C at severity 5 it gains 50.7 points on Gaussian noise and loses 42.1 on fog and 13.0 on contrast. Transfer stays one-way: perturbations from our standard model cost our PGD-AT model 2 points, the reverse costs our standard model 20. So the narrowness of robustness is a property of the training objective, not of the RobustBench models' differing architectures.

   ![Training curves](results/figures/training_curves.png)

   The best robust checkpoint is epoch 66 (validation PGD-10 53.9%). After the second learning-rate drop, training accuracy keeps rising (67 to 74%) while validation PGD-10 falls to 51.1% by epoch 99. This is the robust overfitting described by Rice et al. (2020), which is why checkpoints are selected on a held-out validation set. The 2.8-point drop is within the ±3-point interval of 1000 validation images, so it is consistent with robust overfitting rather than proof of it.

6. **A hand-written PGD** (`src/attacks/pgd_manual.py`, about 20 lines) gives the same accuracy as `torchattacks.PGD` on all 18 settings (difference 0.0 points).

### Details per experiment

**Clean accuracy (1000 images).**

| Model | Measured | 95% CI (Wilson) | Reported |
|---|---|---|---|
| Standard | 94.50 | 92.91 to 95.75 | 94.78 |
| Wong2020Fast | 83.50 | 81.07 to 85.67 | 83.34 |
| Engstrom2019Robustness | 87.30 | 85.09 to 89.22 | 87.03 |
| Ours ResNet-18 standard | 94.20 | 92.58 to 95.49 | none |
| Ours ResNet-18 PGD-AT | 82.90 | 80.44 to 85.11 | none |

**FGSM and PGD at ε = 8/255 (1000 images).** PGD uses step size 2/255 and a random start; every adversarial batch is asserted to stay inside the ε-ball and in [0, 1]. Full sweep over ε ∈ {0, 1, 2, 4, 8, 16}/255 in `results/results.csv`; PGD-20 vs PGD-100 in `results/figures/pgd_steps_sanity.png`.

| Model | Clean | FGSM | PGD-20 | PGD-100 |
|---|---|---|---|---|
| Standard | 94.5 | 28.4 | 0.0 | 0.0 |
| Wong2020Fast | 83.5 | 54.3 | 46.5 | 46.1 |
| Engstrom2019Robustness | 87.3 | 61.9 | 52.9 | 51.9 |
| Ours ResNet-18 standard | 94.2 | 8.9 | 0.0 | 0.0 |
| Ours ResNet-18 PGD-AT | 82.9 | 57.3 | 51.7 | 51.5 |

**AutoAttack, standard version (500 images, the first 500 of the same subset).** PGD-20 is rerun on the same 500 images so the gap is measured on identical inputs.

| Model | PGD-20 | after APGD-CE | after APGD-T | after FAB-T | after Square (final) | 95% CI |
|---|---|---|---|---|---|---|
| Standard | 0.0 | 0.0 | (not run) | (not run) | 0.0 | 0.00 to 0.76 |
| Wong2020Fast | 48.2 | 46.6 | 43.4 | 43.4 | 43.4 | 39.12 to 47.78 |
| Engstrom2019Robustness | 51.2 | 50.0 | 48.0 | 48.0 | 48.0 | 43.65 to 52.38 |
| Ours ResNet-18 standard | 0.0 | 0.0 | (not run) | (not run) | 0.0 | 0.00 to 0.76 |
| Ours ResNet-18 PGD-AT | 51.8 | 51.6 | 46.8 | 46.8 | 46.8 | 42.47 to 51.18 |

**CIFAR-10-C, severity 5, selected corruptions.** Same 1000 images; labels are asserted equal to the clean subset's.

| Corruption | Standard | Wong2020Fast | Engstrom2019Robustness | Ours R18 std | Ours R18 PGD-AT |
|---|---|---|---|---|---|
| gaussian noise | 27.2 | 72.3 | 77.5 | 22.4 | 73.1 |
| pixelate | 41.5 | 79.2 | 83.4 | 39.2 | 77.2 |
| glass blur | 46.5 | 74.0 | 79.1 | 44.9 | 71.7 |
| brightness | 90.5 | 73.3 | 82.3 | 90.7 | 72.3 |
| fog | 72.9 | 29.3 | 37.3 | 70.0 | 27.9 |
| contrast | 52.7 | 17.9 | 16.6 | 29.7 | 16.7 |

Mean over 15 corruptions at severities 1 / 3 / 5: Standard 86.6 / 74.6 / 56.3, Wong2020Fast 81.0 / 73.8 / 66.0, Engstrom2019Robustness 85.5 / 80.3 / 71.5, Ours R18 std 85.5 / 73.3 / 54.0, Ours R18 PGD-AT 79.8 / 72.4 / 64.8.

**Transfer, ε = 8/255.** Rows are targets, columns are the model the PGD-20 perturbation was crafted on. The diagonal equals the white-box result. ε = 16/255 is in `results/figures/transfer.png`.

| Target \ Source | Standard | Wong2020Fast | Engstrom2019 | Ours R18 std | Ours R18 PGD-AT |
|---|---|---|---|---|---|
| Standard | 0.0 | 66.4 | 70.8 | 0.6 | 76.6 |
| Wong2020Fast | 82.8 | 46.5 | 62.4 | 81.5 | 62.2 |
| Engstrom2019Robustness | 86.8 | 68.5 | 52.9 | 85.9 | 68.2 |
| Ours R18 std | 12.8 | 62.3 | 66.9 | 0.0 | 74.2 |
| Ours R18 PGD-AT | 81.9 | 62.9 | 63.0 | 80.9 | 51.7 |

## Reproduce

Tested on Windows 11, Python 3.14, PyTorch 2.15 with CUDA, RTX 4060 Laptop (8 GB).

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # see the comment at the top for the CUDA wheel index
pytest -q                         # 6 tests, CPU
python scripts/train.py --mode standard --epochs 100 --name Ours_ResNet18_Standard   # optional, 18 min
python scripts/train.py --mode pgd --epochs 100 --name Ours_ResNet18_PGDAT           # optional, 2 h 15 min
python scripts/run_all.py         # every experiment; resume-safe, rows already in the CSV are skipped
python -m src.plots               # figures in results/figures/
```

The two `Ours_*` models are loaded from `models/own/` (not in git). Without them, remove them from `models` in `configs/default.yaml`. Training recipe: ResNet-18 with a 3×3 stem, 49,000 training images (1000 held out for checkpoint selection), SGD with Nesterov momentum 0.9, weight decay 5e-4, batch 128, learning rate 0.1 divided by 10 at epochs 50 and 75, random crop and flip, bf16 autocast. PGD-AT uses PGD-10 at ε = 8/255, step 2/255, random start; the robust model is the epoch with the best validation PGD-10, the standard model the epoch with the best validation clean accuracy. Training logs: `results/training/`.

Data:
- CIFAR-10 downloads automatically into `data/`.
- RobustBench checkpoints download automatically into `models/` from Google Drive. Drive sometimes answers "Quota exceeded"; it resets within hours.
- CIFAR-10-C (2.9 GB) must be downloaded by hand from [Zenodo record 2535967](https://zenodo.org/records/2535967) (md5 `56bf5dcef84df0e2308c6dcbcbbd8499`) and extracted to `data/CIFAR-10-C/`. Without it, drop `corruptions` from the config.

GPU time on the RTX 4060 Laptop: FGSM/PGD sweep 51 min, hand-written PGD 8 min, AutoAttack 37 min, CIFAR-10-C 2 min, transfer 3 min (about 1 h 40 min in total for the three RobustBench models; about 35 min more for the two own models).

Quick check on a CPU (32 images, AutoAttack on 16, no CIFAR-10-C; about 45 min on a laptop CPU, most of it PGD-100 and AutoAttack): `python scripts/run_all.py --config configs/smoke.yaml --device cpu`.

Colab: `notebooks/run_all_colab.ipynb` runs the same pipeline on a Colab GPU, including the CIFAR-10-C download.

## Comparison with reported numbers

| Model | Clean, ours | Clean, reported | AutoAttack, ours | AutoAttack, reported | Source |
|---|---|---|---|---|---|
| Standard | 94.50 | 94.78 | 0.0 | 0.00 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Standard.json) |
| Wong2020Fast | 83.50 | 83.34 | 43.4 | 43.21 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Wong2020Fast.json) |
| Engstrom2019Robustness | 87.30 | 87.03 | 48.0 | 49.25 | [model card](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/model_info/cifar10/Linf/Engstrom2019Robustness.json) |

Reported numbers are on the full 10,000-image test set (RobustBench, pinned commit `78fcc9e`); The two own models have no reported numbers to compare against. Ours are on 1000 (clean) and 500 (AutoAttack) images, so differences of a few points are sampling noise. All reported values fall inside our 95% intervals (`results/clean_vs_reported.csv`, `results/autoattack_vs_reported.csv`).

## Limitations

- **One seed, subsets of the test set.** 1000 images (500 for AutoAttack) give 95% intervals of about ±3 points (±4.4 for AutoAttack). There are no error bars across seeds or random restarts.
- **Three RobustBench models, three architectures.** Standard is a WRN-28-10, Wong2020Fast a PreActResNet-18, Engstrom2019Robustness a ResNet-50, so comparisons among them mix training method with architecture. The two own ResNet-18 models remove that confound for standard vs PGD-AT, but each was trained once (one seed), so differences of a few points between them are not established.
- **Clean accuracy confounds the corruption comparison.** The robust models start 7 to 11 points lower on clean images; the CIFAR-10-C tables report raw accuracy, not drop relative to clean.
- **Transfer uses plain PGD-20 from a single source.** Attacks built for transfer (momentum, input diversity, source ensembles) could narrow the asymmetry; the finding is about what PGD-20 transfers, not an upper bound.
- **L-infinity only, AutoAttack standard version only.** No L2, no `rand` version for randomized defenses (none of these models is randomized).
- **Interpretations are hypotheses.** The Fourier and "robust features" explanations are consistent with the data; this repo does not test them directly.

## References

- Goodfellow, Shlens, Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
- Athalye, Carlini, Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018. [arXiv:1802.00420](https://arxiv.org/abs/1802.00420)
- Croce, Hein. *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks.* ICML 2020. [arXiv:2003.01690](https://arxiv.org/abs/2003.01690)
- Croce et al. *RobustBench: a standardized adversarial robustness benchmark.* NeurIPS 2021 Datasets and Benchmarks. [arXiv:2010.09670](https://arxiv.org/abs/2010.09670)
- Rice, Wong, Kolter. *Overfitting in adversarially robust deep learning.* ICML 2020. [arXiv:2002.11569](https://arxiv.org/abs/2002.11569)
- Wong, Rice, Kolter. *Fast is better than free: Revisiting adversarial training.* ICLR 2020. [arXiv:2001.03994](https://arxiv.org/abs/2001.03994)
- Engstrom et al. *Robustness (Python library).* 2019. [github.com/MadryLab/robustness](https://github.com/MadryLab/robustness)
- Hendrycks, Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- Yin et al. *A Fourier Perspective on Model Robustness in Computer Vision.* NeurIPS 2019. [arXiv:1906.08988](https://arxiv.org/abs/1906.08988)
- Ilyas et al. *Adversarial Examples Are Not Bugs, They Are Features.* NeurIPS 2019. [arXiv:1905.02175](https://arxiv.org/abs/1905.02175)
- Tsipras et al. *Robustness May Be at Odds with Accuracy.* ICLR 2019. [arXiv:1805.12152](https://arxiv.org/abs/1805.12152)
- Kim. *Torchattacks: A PyTorch Repository for Adversarial Attacks.* 2020. [arXiv:2010.01950](https://arxiv.org/abs/2010.01950)
