"""Harden the classifier with adversarial training (FGSM).

The defended model starts from the standard checkpoint and is fine-tuned on a
50/50 mix of clean and freshly generated FGSM examples, so each batch teaches it
what a perturbed image looks like while it is being produced. This is the
classic Madry-style defence in its cheapest form.

Usage::

    python -m ml.defense --epochs 3
    python -m ml.defense --epochs 1 --subset 12000   # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ml.attack import classification_accuracy, fgsm_attack
from ml.dataset import augment, load_dataset, to_dataset
from ml.model import build_model
from ml.train_base import DEFAULT_MODEL_DIR, evaluate, make_loader


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epsilon", type=float, default=0.03, help="FGSM budget used during training.")
    parser.add_argument("--clean-weight", type=float, default=0.5, help="Loss weight of the clean branch.")
    parser.add_argument("--subset", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=2000, help="Evaluation images (0 = all).")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


def adversarial_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    *,
    epsilon: float,
    clean_weight: float,
    epoch: int,
    epochs: int,
    generator: torch.Generator,
) -> float:
    model.train()
    running = 0.0
    seen = 0
    started = time.perf_counter()
    for step, (images, labels) in enumerate(loader, start=1):
        # Generate the attack against the current weights, then optimise on both
        # branches. The gradient inside fgsm_attack is discarded by autograd.grad.
        model.eval()
        adversarial = fgsm_attack(model, images, labels, epsilon)
        model.train()

        clean_images = augment(images, generator)
        optimiser.zero_grad(set_to_none=True)
        logits_clean = model(clean_images)
        logits_adv = model(adversarial)
        loss = clean_weight * F.cross_entropy(logits_clean, labels) + (1.0 - clean_weight) * F.cross_entropy(
            logits_adv, labels
        )
        loss.backward()
        optimiser.step()

        running += float(loss.item()) * labels.numel()
        seen += labels.numel()
        if step % 50 == 0 or step == len(loader):
            elapsed = time.perf_counter() - started
            print(
                f"  epoch {epoch}/{epochs}  step {step}/{len(loader)}  "
                f"loss {running / max(seen, 1):.4f}  {seen / max(elapsed, 1e-6):.0f} img/s",
                flush=True,
            )
    return running / max(seen, 1)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    base_path = args.model_dir / "base_model.pt"
    if not base_path.exists():
        raise SystemExit(f"Missing {base_path}. Run `python -m ml.train_base` first.")

    meta_path = args.model_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    classes = meta.get("classes")

    bundle = load_dataset(args.data_dir)
    classes = classes or list(bundle.classes)
    train_set, test_set = to_dataset(bundle)

    if args.subset and args.subset < len(train_set):
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(train_set), generator=generator)[: args.subset].tolist()
        train_set = Subset(train_set, indices)
    if args.test_limit and args.test_limit < len(test_set):
        test_set = Subset(test_set, list(range(args.test_limit)))

    train_loader = make_loader(train_set, args.batch_size, shuffle=True)
    test_loader = make_loader(test_set, 256, shuffle=False)

    model = build_model(len(classes))
    state = torch.load(base_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    baseline = evaluate(model, test_loader, epsilon=args.epsilon)
    print(
        f"Starting point: clean {baseline['clean_accuracy']:.2%} | "
        f"under FGSM(eps={args.epsilon}) {baseline['adversarial_accuracy']:.2%}",
        flush=True,
    )

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(args.epochs, 1))
    generator = torch.Generator().manual_seed(args.seed)

    print(f"Adversarial training: {args.epochs} epochs, FGSM eps={args.epsilon}, "
          f"clean weight {args.clean_weight:.1f}", flush=True)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = adversarial_epoch(
            model,
            train_loader,
            optimiser,
            epsilon=args.epsilon,
            clean_weight=args.clean_weight,
            epoch=epoch,
            epochs=args.epochs,
            generator=generator,
        )
        scheduler.step()
        print(f"epoch {epoch} done  mean loss {loss:.4f}", flush=True)

    scores = evaluate(model, test_loader, epsilon=args.epsilon)
    duration = round(time.perf_counter() - started, 1)
    print(
        f"Hardened: clean {scores['clean_accuracy']:.2%} | "
        f"under FGSM(eps={args.epsilon}) {scores['adversarial_accuracy']:.2%} | {duration}s",
        flush=True,
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_dir / "hardened_model.pt")
    meta["hardened"] = {
        "clean_accuracy": scores["clean_accuracy"],
        "adversarial_accuracy": scores["adversarial_accuracy"],
        "epsilon": args.epsilon,
        "epochs": args.epochs,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": duration,
        "checkpoint": "hardened_model.pt",
    }
    meta.setdefault("classes", classes)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"Saved {args.model_dir / 'hardened_model.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
