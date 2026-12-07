"""Image decoding, encoding and perturbation visualisation helpers.

Everything that crosses the API boundary is a PNG; everything inside the model
is a float tensor in ``[0, 1]``. Keeping that boundary in one module means the
training scripts and the request handlers can never disagree about it.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from ml.model import INPUT_SIZE

#: Guard against decompression bombs coming through the upload endpoint.
Image.MAX_IMAGE_PIXELS = 40_000_000

PNG_MIME = "image/png"


class ImageDecodeError(ValueError):
    """Raised when an uploaded payload is not a usable image."""


def decode_image(raw: bytes, *, size: int = INPUT_SIZE) -> Image.Image:
    """Decode raw image bytes into a square RGB image of ``size`` x ``size``.

    The image is scaled so its shorter edge covers ``size`` and then centre
    cropped, which keeps the subject centred without distorting its aspect
    ratio (a plain squash would change the shapes the classifier looks at).
    """
    if not raw:
        raise ImageDecodeError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw)) as source:
            source = source.convert("RGB")
            source.load()
            width, height = source.size
            if width == 0 or height == 0:
                raise ImageDecodeError("The uploaded image has zero size.")

            scale = size / min(width, height)
            if scale != 1.0:
                resized = source.resize(
                    (max(size, round(width * scale)), max(size, round(height * scale))),
                    Image.Resampling.LANCZOS,
                )
            else:
                resized = source.copy()

            left = (resized.width - size) // 2
            top = (resized.height - size) // 2
            return resized.crop((left, top, left + size, top + size))
    except ImageDecodeError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError("That file could not be read as an image (PNG, JPEG or WebP).") from exc


def to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL RGB image to a ``(1, 3, H, W)`` float tensor in ``[0, 1]``."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim != 3 or array.shape[2] != 3:
        raise ImageDecodeError("Expected an RGB image.")
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor.contiguous()


def from_tensor(tensor: torch.Tensor) -> Image.Image:
    """Convert a ``(1 or 3, H, W)`` tensor in ``[0, 1]`` back to a PIL RGB image."""
    array = tensor.detach().clamp(0.0, 1.0).cpu()
    if array.ndim == 4:
        array = array[0]
    if array.shape[0] == 1:
        array = array.repeat(3, 1, 1)
    array = (array.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def encode_png(tensor: torch.Tensor) -> str:
    """Encode a tensor as base64 PNG (no ``data:`` prefix)."""
    buffer = io.BytesIO()
    from_tensor(tensor).save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def perturbation_view(
    adversarial: torch.Tensor,
    clean: torch.Tensor,
    *,
    amplify: float = 10.0,
) -> torch.Tensor:
    """Render the adversarial noise as a visible two-tone map.

    The map uses the dashboard's palette instead of a generic red/blue heatmap:
    positive deltas (the direction FGSM pushed) glow amber, negative deltas glow
    teal, both on the blue-ink background. Magnitudes are multiplied by
    ``amplify`` because a raw 3% perturbation is invisible.
    """
    diff = (adversarial - clean).clamp(-1.0, 1.0) * amplify
    # Net signed push per pixel: one direction wins, so the map stays warm/cool
    # rather than blending both hues into olive where channels disagree.
    signed = diff.mean(dim=1, keepdim=True)
    positive = signed.clamp(min=0.0)
    negative = (-signed).clamp(min=0.0)

    base = torch.full_like(positive, 0.07)
    red = (base + positive * 1.45).clamp(0.0, 1.0)
    green = (base + positive * 0.95 + negative * 1.05).clamp(0.0, 1.0)
    blue = (base + negative * 1.00).clamp(0.0, 1.0)
    return torch.cat([red, green, blue], dim=1)


def linf_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Maximum absolute per-channel difference between two image tensors."""
    return float((a - b).abs().max().item())
