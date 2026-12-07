"""The attack/defence demonstration pipeline, independent of HTTP.

Kept free of FastAPI imports so it can be exercised directly from a script or a
test: decode -> classify -> FGSM -> re-classify with both models.
"""

from __future__ import annotations

from typing import Any

import torch

from core.model_loader import ModelRegistry
from ml.attack import fgsm_attack, predict_proba
from ml.image_ops import encode_png, linf_distance, perturbation_view


def _describe(probabilities: torch.Tensor, classes: list[str], *, k: int = 3) -> dict[str, Any]:
    """Turn a single-row probability tensor into the API's prediction object."""
    row = probabilities.reshape(-1, probabilities.shape[-1])[0]
    values, indices = row.topk(min(k, row.numel()))
    best = int(row.argmax().item())
    return {
        "label": classes[best],
        "index": best,
        "confidence": round(float(row[best].item()), 6),
        "correct": None,
        "top_k": [
            {"label": classes[int(index)], "confidence": round(float(value), 6)}
            for value, index in zip(values, indices)
        ],
    }


@torch.no_grad()
def analyse(
    registry: ModelRegistry,
    image: torch.Tensor,
    *,
    epsilon: float,
    true_label: str | None = None,
    reference_index: int | None = None,
) -> dict[str, Any]:
    """Run the full demonstration for one image.

    Args:
        registry: loaded model pair.
        image: ``(1, 3, H, W)`` tensor in ``[0, 1]``.
        epsilon: L-infinity perturbation budget.
        true_label: optional dataset label, used to fill the ``correct`` flags.
        reference_index: optional class index used as the FGSM target objective
            when the ground truth is unknown (defaults to the clean prediction).

    Returns:
        Dict with ``images``, ``predictions`` and ``verdict`` ready for JSON.
    """
    assert registry.base is not None and registry.hardened is not None
    base = registry.base
    hardened = registry.hardened
    image = image.to(registry.device)

    clean_probs = predict_proba(base, image)
    clean = _describe(clean_probs, registry.classes)

    objective = reference_index if reference_index is not None else clean["index"]
    labels = torch.tensor([objective], device=registry.device)
    adversarial = fgsm_attack(base, image, labels, epsilon)

    adversarial_probs = predict_proba(base, adversarial)
    attacked = _describe(adversarial_probs, registry.classes)

    hardened_probs = predict_proba(hardened, adversarial)
    defended = _describe(hardened_probs, registry.classes)

    if true_label is not None:
        for prediction in (clean, attacked, defended):
            prediction["correct"] = prediction["label"] == true_label

    perturbation = perturbation_view(adversarial, image, amplify=10.0)

    return {
        "images": {
            "original": {"mime": "image/png", "data": encode_png(image)},
            "adversarial": {"mime": "image/png", "data": encode_png(adversarial)},
            "perturbation": {"mime": "image/png", "data": encode_png(perturbation)},
        },
        "predictions": {"clean": clean, "adversarial": attacked, "hardened": defended},
        "verdict": {
            "true_label": true_label,
            "attack_succeeded": attacked["label"] != clean["label"],
            "defense_recovered": defended["label"] == clean["label"],
            "epsilon": epsilon,
            "linf": round(linf_distance(adversarial, image), 6),
        },
    }
