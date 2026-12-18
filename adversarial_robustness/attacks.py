"""Untargeted attacks on raw [0,1] pixel tensors.

PGD retains a successful candidate per image across all iterations and starts.
These implementations are AI-assisted and have not been empirically validated.
"""

import math
import torch
from torch.nn import functional as F


def _validate(epsilon):
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite and between 0 and 1")


def _gradient(model, candidate, labels):
    logits = model(candidate)
    losses = F.cross_entropy(logits, labels, reduction="none")
    if not torch.isfinite(losses).all():
        raise RuntimeError("Non-finite attack loss")
    gradient = torch.autograd.grad(losses.sum(), candidate, only_inputs=True)[0]
    if not torch.isfinite(gradient).all():
        raise RuntimeError("Non-finite input gradient")
    return gradient


def fgsm(model, pixels, labels, epsilon):
    _validate(epsilon)
    original = pixels.detach()
    if epsilon == 0:
        return original.clone()
    with torch.enable_grad():
        candidate = original.clone().requires_grad_(True)
        gradient = _gradient(model, candidate, labels)
    return (original + epsilon * gradient.sign()).clamp(0, 1).detach()


def random_noise(pixels, epsilon):
    _validate(epsilon)
    if epsilon == 0:
        return pixels.detach().clone()
    noise = torch.empty_like(pixels).uniform_(-epsilon, epsilon)
    return (pixels.detach() + noise).clamp(0, 1)


def pgd(model, pixels, labels, epsilon, iterations=20, step_size=None, random_starts=5):
    _validate(epsilon)
    if iterations < 1 or random_starts < 1:
        raise ValueError("iterations and random_starts must be positive")
    original = pixels.detach()
    if epsilon == 0:
        return original.clone()
    alpha = epsilon / 4 if step_size is None else step_size
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("step_size must be finite and positive")
    lower = (original - epsilon).clamp(0, 1)
    upper = (original + epsilon).clamp(0, 1)
    with torch.no_grad():
        best = original.clone()
        logits = model(best)
        best_loss = F.cross_entropy(logits, labels, reduction="none")
        best_success = logits.argmax(1).ne(labels)

    def retain(candidate):
        nonlocal best, best_loss, best_success
        with torch.no_grad():
            logits = model(candidate)
            loss = F.cross_entropy(logits, labels, reduction="none")
            if not torch.isfinite(loss).all():
                raise RuntimeError("Non-finite candidate loss")
            success = logits.argmax(1).ne(labels)
            take = (success & ~best_success) | (success.eq(best_success) & loss.gt(best_loss))
            best = torch.where(take[:, None, None, None], candidate.detach(), best)
            best_loss = torch.where(take, loss, best_loss)
            best_success = torch.where(take, success, best_success)

    for _ in range(random_starts):
        candidate = original + torch.empty_like(original).uniform_(-epsilon, epsilon)
        candidate = torch.maximum(torch.minimum(candidate, upper), lower).detach()
        retain(candidate)
        for _ in range(iterations):
            with torch.enable_grad():
                candidate = candidate.detach().requires_grad_(True)
                gradient = _gradient(model, candidate, labels)
            candidate = candidate.detach() + alpha * gradient.sign()
            candidate = torch.maximum(torch.minimum(candidate, upper), lower).detach()
            retain(candidate)
    return best.detach()


def bound_record(original, attacked, epsilon, tolerance=1e-6):
    if attacked.shape != original.shape or not torch.isfinite(attacked).all():
        raise RuntimeError("Invalid attack output shape or non-finite pixels")
    linf = (attacked - original).abs().flatten(1).amax(1)
    low, high, maximum = attacked.min().item(), attacked.max().item(), linf.max().item()
    if low < -tolerance or high > 1 + tolerance or maximum > epsilon + tolerance:
        raise RuntimeError(f"Attack exceeded constraints: pixel_min={low}, pixel_max={high}, linf={maximum}, epsilon={epsilon}")
    if epsilon == 0 and not torch.equal(original, attacked):
        raise RuntimeError("Epsilon-zero attack changed its input")
    return linf, {"min_pixel": low, "max_pixel": high, "max_linf": maximum, "passed": True}
