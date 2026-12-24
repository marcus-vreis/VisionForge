"""Deterministic image corruptions for the robustness suite (ADR-286).

Each function takes one image as a float tensor ``(C, H, W)`` in ``[0, 1]`` --
what ``ToTensor`` gives, before ``Normalize`` -- and returns a new tensor of the
same shape and dtype, clipped to ``[0, 1]``. ``corrupt`` maps a severity from 1
to 5 to a fixed parameter; severity 0 is the identity. The only random one is
Gaussian noise, and it draws from a generator seeded by the caller, so the same
image, severity and seed always give the same pixels.

The five levels follow the layout of ImageNet-C (Hendrycks & Dietterich, 2019)
for the corruptions it shares, applied at the model's input size: the images
are already resized and cropped when they get here. Brightness is a plain shift
of every channel, not a shift of HSV value.

Torch, torchvision, numpy and Pillow are imported inside the functions: the
request model of the robustness route reads the names and levels from here, and
the GUI starts without torch (#258, #260).
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    import torch

MAX_SEVERITY = 5

CorruptionName = Literal[
    "gaussian_noise", "gaussian_blur", "brightness", "contrast", "jpeg"
]
CORRUPTION_NAMES: tuple[CorruptionName, ...] = get_args(CorruptionName)

# The parameter of each corruption at severities 1..5, mildest first.
LEVELS: dict[str, tuple[float, ...]] = {
    "gaussian_noise": (0.08, 0.12, 0.18, 0.26, 0.38),  # standard deviation
    "gaussian_blur": (1.0, 2.0, 3.0, 4.0, 6.0),  # sigma, in pixels
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),  # added to every channel
    "contrast": (0.4, 0.3, 0.2, 0.1, 0.05),  # distance kept from the mean
    "jpeg": (25, 18, 15, 10, 7),  # encoder quality
}


def gaussian_noise(image: torch.Tensor, sigma: float, *, seed: int) -> torch.Tensor:
    """Add zero-mean Gaussian noise of standard deviation ``sigma``."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(image.shape, generator=generator, dtype=image.dtype)
    return (image + sigma * noise).clamp(0.0, 1.0)


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur with a Gaussian kernel of ``sigma`` pixels."""
    import torchvision.transforms.functional as F

    # Three sigmas each side, capped so the reflect padding stays inside the
    # image: torchvision refuses a pad as large as the side it pads.
    side = min(image.shape[-2], image.shape[-1])
    radius = min(math.ceil(3 * sigma), side - 1)
    kernel = 2 * radius + 1
    blurred: torch.Tensor = F.gaussian_blur(image, [kernel, kernel], [sigma, sigma])
    return blurred.clamp(0.0, 1.0)


def brightness(image: torch.Tensor, delta: float) -> torch.Tensor:
    """Add ``delta`` to every channel."""
    return (image + delta).clamp(0.0, 1.0)


def contrast(image: torch.Tensor, factor: float) -> torch.Tensor:
    """Scale each channel's distance from its own mean by ``factor``."""
    means = image.mean(dim=(-2, -1), keepdim=True)
    return ((image - means) * factor + means).clamp(0.0, 1.0)


def jpeg(image: torch.Tensor, quality: int) -> torch.Tensor:
    """Encode as JPEG at ``quality`` and decode back.

    Raises:
        ValueError: the image has neither 1 nor 3 channels.
    """
    import torch
    import torchvision.transforms.functional as F
    from PIL import Image

    channels = image.shape[0]
    if channels not in (1, 3):
        raise ValueError(f"JPEG needs 1 or 3 channels, got {channels}.")
    pixels = (image.clamp(0.0, 1.0) * 255).round().to(torch.uint8)
    mode = "L" if channels == 1 else "RGB"
    buffer = io.BytesIO()
    F.to_pil_image(pixels, mode=mode).save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        out: torch.Tensor = F.pil_to_tensor(decoded.convert(mode))
    return (out.to(image.dtype) / 255).clamp(0.0, 1.0)


_APPLY: dict[str, Callable[[torch.Tensor, float, int], torch.Tensor]] = {
    "gaussian_noise": lambda image, value, seed: gaussian_noise(
        image, value, seed=seed
    ),
    "gaussian_blur": lambda image, value, _seed: gaussian_blur(image, value),
    "brightness": lambda image, value, _seed: brightness(image, value),
    "contrast": lambda image, value, _seed: contrast(image, value),
    "jpeg": lambda image, value, _seed: jpeg(image, int(value)),
}


def corrupt(
    image: torch.Tensor, name: str, severity: int, *, seed: int = 0
) -> torch.Tensor:
    """``image`` under corruption ``name`` at ``severity`` (0 returns a copy).

    Raises:
        ValueError: an unknown name, or a severity outside 0..5.
    """
    if name not in LEVELS:
        raise ValueError(
            f"Unknown corruption {name!r}; known: {', '.join(CORRUPTION_NAMES)}."
        )
    if not 0 <= severity <= MAX_SEVERITY:
        raise ValueError(
            f"severity must be between 0 and {MAX_SEVERITY}, got {severity}."
        )
    if severity == 0:
        return image.clone()
    return _APPLY[name](image, LEVELS[name][severity - 1], seed)


def image_seed(seed: int, index: int) -> int:
    """The noise seed of the image at ``index`` of a split, from the suite's seed.

    Keyed by position, so an image gets the same noise whatever the batch size
    or the number of loader workers.
    """
    import numpy as np

    return int(np.random.SeedSequence([seed, index]).generate_state(1)[0])


def apply_corruption(
    batch: torch.Tensor, name: str, severity: int, *, seed: int, first_index: int
) -> torch.Tensor:
    """Corrupt a batch ``(B, C, H, W)`` whose first image is ``first_index`` of the split."""
    import torch

    return torch.stack(
        [
            corrupt(image, name, severity, seed=image_seed(seed, first_index + offset))
            for offset, image in enumerate(batch)
        ]
    )


__all__ = [
    "CORRUPTION_NAMES",
    "LEVELS",
    "MAX_SEVERITY",
    "CorruptionName",
    "apply_corruption",
    "brightness",
    "contrast",
    "corrupt",
    "gaussian_blur",
    "gaussian_noise",
    "image_seed",
    "jpeg",
]
