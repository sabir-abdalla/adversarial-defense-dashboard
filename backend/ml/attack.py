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
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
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
