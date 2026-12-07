"""PGD written from scratch (Madry et al. 2018, https://arxiv.org/abs/1706.06083).

x_0      = clip_[0,1](x + U(-eps, eps))                          random start inside the ball
x_{t+1}  = clip_[0,1]( x + clip_[-eps,eps]( x_t + alpha * sign(grad_x CE(f(x_t), y)) - x ) )

Inputs are in [0, 1]; the model normalizes internally.
"""
import torch
import torch.nn.functional as F


class PGD:
    def __init__(self, model, eps, alpha, steps, random_start=True):
        self.model, self.eps, self.alpha, self.steps, self.random_start = model, eps, alpha, steps, random_start

    def __call__(self, x, y):
        x = x.detach()
        adv = x.clone()
        if self.random_start:
            adv = (adv + torch.empty_like(adv).uniform_(-self.eps, self.eps)).clamp(0, 1)
        for _ in range(self.steps):
            adv.requires_grad_(True)
            loss = F.cross_entropy(self.model(adv), y)  # mean over batch: same sign as per-image sum
            (grad,) = torch.autograd.grad(loss, adv)
            adv = adv.detach() + self.alpha * grad.sign()          # ascend the loss
            adv = x + (adv - x).clamp(-self.eps, self.eps)         # project onto the L-inf ball
            adv = adv.clamp(0, 1).detach()                         # stay a valid image
        return adv
