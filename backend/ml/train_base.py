"""Train the standard, undefended CIFAR-10 classifier.

Usage::

    python -m ml.train_base --epochs 6
    python -m ml.train_base --epochs 2 --subset 12000   # quick smoke run

The checkpoint (``saved_models/base_model.pt``) is the "victim" the dashboard
attacks: it is accurate on clean images and collapses under FGSM, which is the
first half of the story the UI tells.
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

from ml.attack import classification_accuracy
from ml.dataset import augment, load_dataset, to_dataset
from ml.model import INPUT_SIZE, build_model

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "saved_models"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--subset", type=int, default=0, help="Limit the training split (0 = all).")
    parser.add_argument("--test-limit", type=int, default=2000, help="Evaluation images (0 = all).")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default).")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--epsilon", type=float, default=0.03, help="Reference attack budget for the summary.")
    return parser.parse_args(argv)


def make_loader(dataset, batch_size: int, *, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=shuffle,
        pin_memory=False,
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    *,
    epoch: int,
    epochs: int,
    generator: torch.Generator,
) -> float:
    model.train()
    running = 0.0
    seen = 0
    started = time.perf_counter()
    for step, (images, labels) in enumerate(loader, start=1):
        images = augment(images, generator)
        optimiser.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimiser.step()

        running += float(loss.item()) * labels.numel()
        seen += labels.numel()
        if step % 50 == 0 or step == len(loader):
            elapsed = time.perf_counter() - started
            print(
                f"  epoch {epoch}/{epochs}  step {step}/{len(loader)}  "
                f"loss {running / max(seen, 1):.4f}  {seen / elapsed:.0f} img/s",
                flush=True,
            )
    return running / max(seen, 1)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    epsilon: float,
) -> dict[str, float]:
    clean = classification_accuracy(model, loader)
    attacked = classification_accuracy(model, loader, epsilon=epsilon)
    return {"clean_accuracy": round(clean, 4), "adversarial_accuracy": round(attacked, 4)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    bundle = load_dataset(args.data_dir)
    train_set, test_set = to_dataset(bundle)

    if args.subset and args.subset < len(train_set):
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(train_set), generator=generator)[: args.subset].tolist()
        train_set = Subset(train_set, indices)
    if args.test_limit and args.test_limit < len(test_set):
        test_set = Subset(test_set, list(range(args.test_limit)))

    train_loader = make_loader(train_set, args.batch_size, shuffle=True)
    test_loader = make_loader(test_set, 256, shuffle=False)

    print(f"Dataset: {bundle.name} ({bundle.source}) - {len(train_set)} train / {len(test_set)} test, "
          f"{len(bundle.classes)} classes", flush=True)

    model = build_model(len(bundle.classes))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(args.epochs, 1))
    generator = torch.Generator().manual_seed(args.seed)

    print(f"Training {sum(p.numel() for p in model.parameters()):,} parameters for {args.epochs} epochs", flush=True)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimiser, epoch=epoch, epochs=args.epochs, generator=generator)
        scheduler.step()
        print(f"epoch {epoch} done  mean loss {loss:.4f}", flush=True)

    # Persist the weights before evaluating: a failed metric run should never
    # cost the training time.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "base_model.pt")

    scores = evaluate(model, test_loader, epsilon=args.epsilon)
    duration = round(time.perf_counter() - started, 1)
    print(f"Clean accuracy {scores['clean_accuracy']:.2%} | "
          f"accuracy under FGSM(eps={args.epsilon}) {scores['adversarial_accuracy']:.2%} | {duration}s", flush=True)

    meta_path = args.out_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    meta.update(
        {
            "dataset": bundle.name,
            "dataset_source": bundle.source,
            "classes": list(bundle.classes),
            "input_size": INPUT_SIZE,
            "base": {
                "clean_accuracy": scores["clean_accuracy"],
                "adversarial_accuracy": scores["adversarial_accuracy"],
                "epsilon": args.epsilon,
                "epochs": args.epochs,
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "training_seconds": duration,
                "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint": "base_model.pt",
            },
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"Saved {args.out_dir / 'base_model.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
