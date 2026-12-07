"""Fast Gradient Sign Method (FGSM) and prediction helpers.

FGSM (Goodfellow et al., 2014) linearises the loss around the input and pushes
every pixel by a fixed amount in the direction that increases the loss:

    x_adv = clip(x + eps * sign(grad_x J(theta, x, y)))

With ``eps = 0.03`` each channel of every pixel moves by at most ~7.6/255 - a
change that is nearly invisible on screen but routinely flips a classifier.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


def fgsm_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Return the FGSM adversarial version of ``images``.

    Args:
        model: classifier in eval mode.
        images: float tensor of shape ``(N, C, H, W)`` in ``[0, 1]``.
        labels: ground-truth class indices with shape ``(N,)``.
        epsilon: L-infinity budget in pixel space (``0.03`` == ~8/255).

    Returns:
        Detached adversarial tensor in ``[0, 1]``, same shape as ``images``.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")

    # ``enable_grad`` keeps FGSM usable from callers that already sit inside
    # ``torch.no_grad`` (evaluation loops, request handlers): the forward pass
    # still needs a graph even when the caller does not.
    with torch.enable_grad():
        x = images.detach().clone().requires_grad_(True)
        logits = model(x)
        loss = F.cross_entropy(logits, labels, reduction="mean")
        (grad,) = torch.autograd.grad(loss, x, retain_graph=False, create_graph=False)
        perturbed = x.detach() + epsilon * grad.sign()
    return perturbed.clamp(0.0, 1.0).detach()


@torch.no_grad()
def predict_proba(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Softmax probabilities for ``images`` with the model in eval mode."""
    model.eval()
    return F.softmax(model(images), dim=1)


@torch.no_grad()
def top_k(
    probabilities: torch.Tensor,
    classes: Iterable[str],
    k: int = 3,
) -> list[dict[str, float | str]]:
    """Return the ``k`` most probable classes for a single-row probability tensor."""
    row = probabilities.reshape(-1, probabilities.shape[-1])[0]
    values, indices = row.topk(min(k, row.numel()))
    classes = list(classes)
    return [
        {"label": classes[int(idx)], "confidence": round(float(value), 6)}
        for value, idx in zip(values, indices)
    ]


@torch.no_grad()
def classification_accuracy(
    model: torch.nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    epsilon: float | None = None,
) -> float:
    """Accuracy of ``model`` over ``loader``, optionally on FGSM inputs."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        inputs = images
        if epsilon is not None:
            inputs = fgsm_attack(model, images, labels, epsilon)
        predictions = model(inputs).argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += int(labels.numel())
    return correct / total if total else 0.0


@torch.no_grad()
def attack_success_rate(
    model: torch.nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    epsilon: float,
) -> float:
    """Share of test images whose prediction changes after a successful FGSM step."""
    model.eval()
    flipped = 0
    total = 0
    for images, labels in loader:
        clean_pred = model(images).argmax(dim=1)
        adv = fgsm_attack(model, images, labels, epsilon)
        adv_pred = model(adv).argmax(dim=1)
        flipped += int((clean_pred != adv_pred).sum().item())
        total += int(labels.numel())
    return flipped / total if total else 0.0
