"""Dataset loading for the dashboard's training pipeline.

CIFAR-10 is downloaded once into ``backend/ml/data`` and parsed straight from
its Python pickle batches, so training has no dependency beyond numpy + torch.
If the download is unavailable (offline machine, blocked mirror), the module
falls back to a deterministic synthetic dataset so the whole pipeline still
runs end to end and the dashboard still demonstrates a real attack.
"""

from __future__ import annotations

import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import TensorDataset

#: Byte-identical copies of the official archive, tried in order. The Google
#: mirror is listed first because the university host throttles aggressively.
CIFAR10_URLS = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
)
CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
MIN_ARCHIVE_BYTES = 100 * 1024 * 1024
CIFAR10_DIR = "cifar-10-batches-py"

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

SYNTHETIC_CLASSES = (
    "red-ring",
    "green-ring",
    "blue-ring",
    "red-square",
    "green-square",
    "blue-square",
    "red-triangle",
    "green-triangle",
    "blue-triangle",
    "mixed-cross",
)


@dataclass(frozen=True)
class DatasetBundle:
    """Train/test tensors plus the metadata the API needs to describe them."""

    train_images: torch.Tensor
    train_labels: torch.Tensor
    test_images: torch.Tensor
    test_labels: torch.Tensor
    classes: tuple[str, ...]
    name: str
    source: str


def _normalise(images: np.ndarray) -> torch.Tensor:
    """``uint8 (N, H, W, 3)`` -> ``float32 (N, 3, H, W)`` in ``[0, 1]``."""
    tensor = torch.from_numpy(np.ascontiguousarray(images)).float() / 255.0
    return tensor.permute(0, 3, 1, 2).contiguous()


def _load_pickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="bytes")


def _parse_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = _load_pickle(path)
    images = payload[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(payload[b"labels"], dtype=np.int64)
    return images, labels


def _download_archive(url: str, destination: Path, *, log: Callable[[str], None]) -> None:
    """Stream ``url`` to ``destination``, logging progress and failing fast."""
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as handle:  # noqa: S310
        written = 0
        next_report = 25 * 1024 * 1024
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            if written >= next_report:
                log(f"  ... {written // (1024 * 1024)} MB downloaded")
                next_report += 25 * 1024 * 1024
    if written < MIN_ARCHIVE_BYTES:
        raise OSError(f"Truncated download from {url} ({written} bytes)")


def _download_cifar(data_dir: Path, *, log: Callable[[str], None]) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / CIFAR10_ARCHIVE
    extracted = data_dir / CIFAR10_DIR
    if (extracted / "test_batch").exists():
        return extracted

    if not archive.exists() or archive.stat().st_size < MIN_ARCHIVE_BYTES:
        errors: list[str] = []
        for url in CIFAR10_URLS:
            try:
                log(f"Downloading CIFAR-10 from {url} ...")
                _download_archive(url, archive, log=log)
                break
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                errors.append(f"{url}: {exc}")
                archive.unlink(missing_ok=True)
        else:
            raise OSError("Could not download CIFAR-10 from any mirror: " + "; ".join(errors))

    log("Extracting CIFAR-10 ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(data_dir)  # noqa: S202 - archive comes from the known CIFAR-10 mirror
    return extracted


def load_cifar10(data_dir: Path, *, log: Callable[[str], None] = print) -> DatasetBundle:
    """Load CIFAR-10 from ``data_dir``, downloading it on first use."""
    extracted = _download_cifar(data_dir, log=log)

    images: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for index in range(1, 6):
        batch_images, batch_labels = _parse_batch(extracted / f"data_batch_{index}")
        images.append(batch_images)
        labels.append(batch_labels)
    test_images, test_labels = _parse_batch(extracted / "test_batch")

    return DatasetBundle(
        train_images=_normalise(np.concatenate(images)),
        train_labels=torch.from_numpy(np.concatenate(labels)),
        test_images=_normalise(test_images),
        test_labels=torch.from_numpy(test_labels),
        classes=CIFAR10_CLASSES,
        name="CIFAR-10",
        source="official archive",
    )


# --------------------------------------------------------------------------- #
# Synthetic fallback
# --------------------------------------------------------------------------- #

_SHAPE_COLOURS = (
    (220, 60, 60),
    (60, 190, 90),
    (70, 120, 230),
    (220, 60, 60),
    (60, 190, 90),
    (70, 120, 230),
    (220, 60, 60),
    (60, 190, 90),
    (70, 120, 230),
    (235, 200, 70),
)
_SHAPES = ("ring", "square", "triangle", "square", "triangle", "ring", "ring", "square", "triangle", "cross")


def _draw_synthetic_sample(rng: np.random.Generator, index: int) -> np.ndarray:
    """Draw one 32x32 RGB image containing the class ``index``'s shape."""
    canvas = np.zeros((32, 32, 3), dtype=np.float32)
    canvas[:] = rng.uniform(10, 45)

    colour = np.array(_SHAPE_COLOURS[index], dtype=np.float32)
    shape = _SHAPES[index]
    centre_y, centre_x = rng.integers(10, 22, size=2)
    radius = int(rng.integers(5, 9))
    thickness = int(rng.integers(2, 4))

    yy, xx = np.mgrid[0:32, 0:32]
    dy = np.abs(yy - centre_y)
    dx = np.abs(xx - centre_x)
    if shape == "ring":
        dist = np.sqrt(dy**2 + dx**2)
        mask = (dist <= radius) & (dist >= radius - thickness)
    elif shape == "square":
        mask = (dy <= radius) & (dx <= radius) & ((dy >= radius - thickness) | (dx >= radius - thickness))
    elif shape == "triangle":
        mask = (dy + dx <= radius) & (dy + dx >= radius - thickness)
    else:  # cross
        mask = ((dx <= thickness) & (dy <= radius)) | ((dy <= thickness) & (dx <= radius))

    noise = rng.normal(0, 8, size=(32, 32, 3))
    canvas[mask] = colour + noise[mask]
    canvas += rng.normal(0, 6, size=(32, 32, 3))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def load_synthetic(*, samples: int = 4000, seed: int = 7) -> DatasetBundle:
    """Build a deterministic fallback dataset of coloured shapes."""
    rng = np.random.default_rng(seed)
    train_images = np.zeros((samples, 32, 32, 3), dtype=np.uint8)
    train_labels = np.zeros(samples, dtype=np.int64)
    for i in range(samples):
        label = int(i % len(SYNTHETIC_CLASSES))
        train_images[i] = _draw_synthetic_sample(rng, label)
        train_labels[i] = label

    test_size = max(500, samples // 5)
    test_images = np.zeros((test_size, 32, 32, 3), dtype=np.uint8)
    test_labels = np.zeros(test_size, dtype=np.int64)
    for i in range(test_size):
        label = int(i % len(SYNTHETIC_CLASSES))
        test_images[i] = _draw_synthetic_sample(rng, label)
        test_labels[i] = label

    return DatasetBundle(
        train_images=_normalise(train_images),
        train_labels=torch.from_numpy(train_labels),
        test_images=_normalise(test_images),
        test_labels=torch.from_numpy(test_labels),
        classes=SYNTHETIC_CLASSES,
        name="Synthetic Shapes",
        source="generated",
    )


def load_dataset(data_dir: Path, *, log: Callable[[str], None] = print) -> DatasetBundle:
    """Load CIFAR-10, falling back to the synthetic set when offline."""
    try:
        return load_cifar10(data_dir, log=log)
    except Exception as exc:  # noqa: BLE001 - any download/parse failure gets the fallback
        log(f"CIFAR-10 unavailable ({exc}); falling back to the synthetic dataset.")
        return load_synthetic()


def augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random horizontal flips plus a 2-pixel pad-and-crop, on a batch."""
    batch, _, height, width = images.shape
    flip_mask = torch.rand(batch, generator=generator) < 0.5
    if flip_mask.any():
        images = images.clone()
        images[flip_mask] = images[flip_mask].flip(-1)

    padded = torch.nn.functional.pad(images, (2, 2, 2, 2), mode="reflect")
    offsets = torch.randint(0, 5, (batch, 2), generator=generator)
    augmented = torch.empty_like(images)
    for index in range(batch):
        row = int(offsets[index, 0])
        column = int(offsets[index, 1])
        augmented[index] = padded[index, :, row : row + height, column : column + width]
    return augmented


def to_dataset(bundle: DatasetBundle) -> tuple[TensorDataset, TensorDataset]:
    """Wrap the bundle's tensors into torch datasets."""
    train = TensorDataset(bundle.train_images, bundle.train_labels)
    test = TensorDataset(bundle.test_images, bundle.test_labels)
    return train, test
