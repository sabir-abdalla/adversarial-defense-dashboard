"""Recompute the dashboard's headline metrics and export demo samples.

Run this after training (and again any time the checkpoints change)::

    python -m ml.evaluate

It writes two files next to the checkpoints:

``metrics.json``
    Clean accuracy, accuracy under FGSM and attack success rate for both models,
    plus an epsilon sweep the UI turns into a small chart.
``samples.json``
    Hand-picked test images (one per class where possible) that the standard
    model gets right but FGSM flips, so a visitor can try the demo in one click.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.attack import fgsm_attack
from ml.dataset import load_dataset, to_dataset
from ml.image_ops import encode_png
from ml.model import build_model
from ml.train_base import DEFAULT_MODEL_DIR, make_loader

SWEEP = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--epsilon", type=float, default=0.03, help="Reference attack budget.")
    parser.add_argument("--test-limit", type=int, default=2000, help="Evaluation images (0 = all).")
    parser.add_argument("--samples", type=int, default=12, help="Number of demo samples to export.")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


@torch.no_grad()
def score(model: torch.nn.Module, loader: DataLoader, epsilon: float) -> dict[str, float]:
    """Clean accuracy, attacked accuracy and attack success rate for one model."""
    model.eval()
    clean_correct = attacked_correct = flipped = total = 0
    for images, labels in loader:
        clean_pred = model(images).argmax(dim=1)
        adversarial = fgsm_attack(model, images, labels, epsilon) if epsilon > 0 else images
        adv_pred = model(adversarial).argmax(dim=1)

        clean_hits = clean_pred == labels
        clean_correct += int(clean_hits.sum().item())
        attacked_correct += int((adv_pred == labels).sum().item())
        flipped += int(((clean_pred != adv_pred) & clean_hits).sum().item())
        total += int(labels.numel())

    return {
        "clean_accuracy": round(clean_correct / max(total, 1), 4),
        "adversarial_accuracy": round(attacked_correct / max(total, 1), 4),
        "attack_success_rate": round(flipped / max(clean_correct, 1), 4),
    }


def sweep(model: torch.nn.Module, loader: DataLoader) -> list[dict[str, float]]:
    return [{"epsilon": eps, "accuracy": round(score(model, loader, eps)["adversarial_accuracy"], 4)} for eps in SWEEP]


@torch.no_grad()
def export_samples(
    base: torch.nn.Module,
    hardened: torch.nn.Module,
    bundle,
    *,
    epsilon: float,
    count: int,
) -> list[dict[str, str]]:
    """Pick test images the standard model gets right and FGSM flips."""
    selected: list[dict[str, str]] = []
    used_classes: set[int] = set()

    test_images = bundle.test_images
    test_labels = bundle.test_labels
    for index in range(test_images.shape[0]):
        image = test_images[index : index + 1]
        label = int(test_labels[index].item())
        clean_pred = int(base(image).argmax(dim=1).item())
        if clean_pred != label:
            continue
        adversarial = fgsm_attack(base, image, test_labels[index : index + 1], epsilon)
        if int(hardened(adversarial).argmax(dim=1).item()) != label:
            continue
        # Prefer one sample per class so the strip looks varied.
        if label in used_classes and len(selected) < min(len(bundle.classes), count):
            continue
        selected.append(
            {
                "id": f"{bundle.name.lower().replace(' ', '-')}-{index:05d}",
                "label": str(bundle.classes[label]),
                "label_index": str(label),
                "mime": "image/png",
                "data": encode_png(image),
            }
        )
        used_classes.add(label)
        if len(selected) >= count:
            break

    # Fill up with any correctly classified image if the per-class pass ran out.
    if len(selected) < count:
        for index in range(test_images.shape[0]):
            image = test_images[index : index + 1]
            label = int(test_labels[index].item())
            if int(base(image).argmax(dim=1).item()) != label:
                continue
            if any(s["id"].endswith(f"{index:05d}") for s in selected):
                continue
            selected.append(
                {
                    "id": f"{bundle.name.lower().replace(' ', '-')}-{index:05d}",
                    "label": str(bundle.classes[label]),
                    "label_index": str(label),
                    "mime": "image/png",
                    "data": encode_png(image),
                }
            )
            if len(selected) >= count:
                break
    return selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    meta_path = args.model_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}

    bundle = load_dataset(args.data_dir)
    classes = meta.get("classes") or list(bundle.classes)
    base_path = args.model_dir / "base_model.pt"
    hardened_path = args.model_dir / "hardened_model.pt"
    for path in (base_path, hardened_path):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run `python -m ml.train_base` and `python -m ml.defense` first.")

    base = build_model(len(classes))
    base.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True))
    base.eval()
    hardened = build_model(len(classes))
    hardened.load_state_dict(torch.load(hardened_path, map_location="cpu", weights_only=True))
    hardened.eval()

    _, test_set = to_dataset(bundle)
    if args.test_limit and args.test_limit < len(test_set):
        test_set = Subset(test_set, list(range(args.test_limit)))
    loader = make_loader(test_set, 256, shuffle=False)

    print(f"Evaluating on {min(args.test_limit or len(test_set), len(test_set))} {bundle.name} test images", flush=True)
    base_scores = score(base, loader, args.epsilon)
    hardened_scores = score(hardened, loader, args.epsilon)
    print(f"standard  : {base_scores}", flush=True)
    print(f"hardened  : {hardened_scores}", flush=True)

    metrics = {
        "dataset": bundle.name,
        "dataset_source": bundle.source,
        "classes": classes,
        "epsilon": args.epsilon,
        "evaluated_on": min(args.test_limit or len(test_set), len(test_set)),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": base_scores,
        "hardened": hardened_scores,
        "sweep": {
            "epsilons": list(SWEEP),
            "base": [point["accuracy"] for point in sweep(base, loader)],
            "hardened": [point["accuracy"] for point in sweep(hardened, loader)],
        },
    }
    (args.model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    print(f"Wrote {args.model_dir / 'metrics.json'}", flush=True)

    samples = export_samples(base, hardened, bundle, epsilon=args.epsilon, count=args.samples)
    (args.model_dir / "samples.json").write_text(
        json.dumps({"dataset": bundle.name, "classes": classes, "samples": samples}, indent=2) + "\n",
        "utf-8",
    )
    print(f"Wrote {args.model_dir / 'samples.json'} ({len(samples)} samples)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
