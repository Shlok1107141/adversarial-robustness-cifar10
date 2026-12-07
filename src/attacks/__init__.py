"""torchattacks wrappers. All budgets are given in units of 1/255; models take [0, 1] inputs."""
import torchattacks


def make_attack(name, model, eps_255, alpha_255=2, steps=20):
    eps = eps_255 / 255
    if name == "fgsm":
        return torchattacks.FGSM(model, eps=eps)
    if name == "pgd":
        return torchattacks.PGD(model, eps=eps, alpha=alpha_255 / 255, steps=steps, random_start=True)
    raise ValueError(name)
