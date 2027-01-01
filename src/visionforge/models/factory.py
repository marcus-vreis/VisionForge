from __future__ import annotations

from collections.abc import Callable
from copy import copy
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torchvision.models as tv_models
from loguru import logger

from visionforge.models.registry import build_custom_model
from visionforge.models.timm_source import build_timm_model
from visionforge.utils.config import ModelConfig
from visionforge.utils.messages import tr


def build_backbone(name: str, *, use_imagenet: bool) -> nn.Module:
    """Load a backbone architecture, optionally with ImageNet weights.

    Shared by every CNN-headed task (classification + regression). Builders are
    resolved at call time (not module import) so tests can patch the underlying
    ``torchvision.models.*`` constructors.
    """
    builders: dict[str, Callable[..., nn.Module]] = {
        "resnet18": tv_models.resnet18,
        "resnet34": tv_models.resnet34,
        "resnet50": tv_models.resnet50,
        "resnet101": tv_models.resnet101,
        "efficientnet_b1": tv_models.efficientnet_b1,
        "efficientnet_b7": tv_models.efficientnet_b7,
        "vgg16": tv_models.vgg16,
        "vgg19": tv_models.vgg19,
        "alexnet": tv_models.alexnet,
        # Attention-based and modern-convolutional families, from torchvision —
        # no new dependency (ADR-100). They expect the input size they were
        # trained at (224); `timm` remains the door to everything else.
        "vit_b_16": tv_models.vit_b_16,
        "swin_t": tv_models.swin_t,
        "convnext_tiny": tv_models.convnext_tiny,
    }
    weights = "DEFAULT" if use_imagenet else None
    return builders[name](weights=weights)


def replace_final_layer(model: nn.Module, name: str, num_outputs: int) -> None:
    """Swap the final linear layer to emit ``num_outputs`` values.

    Works for both classification (``num_classes`` logits) and regression
    (``num_targets`` continuous outputs) — the layer is identical; only the
    downstream loss differs. No activation is appended.
    """
    if name.startswith("resnet"):
        resnet = cast(tv_models.ResNet, model)
        resnet.fc = nn.Linear(resnet.fc.in_features, num_outputs)
    elif name.startswith("efficientnet"):
        eff = cast(
            nn.Sequential,
            model.classifier if hasattr(model, "classifier") else model,
        )  # type: ignore[union-attr]
        old = cast(nn.Linear, eff[1])
        eff[1] = nn.Linear(old.in_features, num_outputs)
    elif name.startswith("vit"):
        # ViT keeps its classifier under `heads.head`.
        vit = cast(nn.Module, model)
        old_head = cast(nn.Linear, vit.heads.head)  # type: ignore[union-attr]
        vit.heads.head = nn.Linear(old_head.in_features, num_outputs)  # type: ignore[union-attr]
    elif name.startswith("swin"):
        swin = cast(nn.Module, model)
        old_swin = cast(nn.Linear, swin.head)  # type: ignore[union-attr]
        swin.head = nn.Linear(old_swin.in_features, num_outputs)  # type: ignore[union-attr]
    elif name.startswith("convnext"):
        # classifier is [LayerNorm2d, Flatten, Linear]; only the last moves.
        conv_clf = cast(nn.Sequential, model.classifier)  # type: ignore[union-attr]
        old_conv = cast(nn.Linear, conv_clf[-1])
        conv_clf[-1] = nn.Linear(old_conv.in_features, num_outputs)
    elif name.startswith("vgg") or name == "alexnet":
        clf = cast(
            nn.Sequential,
            model.classifier if hasattr(model, "classifier") else model,
        )  # type: ignore[union-attr]
        old = cast(nn.Linear, clf[6])
        clf[6] = nn.Linear(old.in_features, num_outputs)


def final_linear(model: nn.Module) -> nn.Module | None:
    """The last ``nn.Linear`` in the model — the head `replace_final_layer` made.

    `named_modules()` walks in definition order, so the last Linear is the one
    producing the outputs, wherever it sits: `fc` (ResNet), `heads.head` (ViT),
    `head` (Swin), `classifier[-1]` (VGG, AlexNet, EfficientNet, ConvNeXt).

    Feature extraction needs this rather than "the last named child", because on
    VGG and AlexNet that child is a `classifier` block of three Linear layers —
    freezing around it left 89% and 96% of the network trainable under a mode
    that promises the backbone stays put (ADR-101).
    """
    last: nn.Module | None = None
    for _name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last = module
    return last


def _without_other_outputs(
    model: nn.Module, weights: dict[str, Any], weights_path: Path
) -> dict[str, Any]:
    """``weights`` without the output layers sized for another number of classes.

    An output layer is told by its shape: a Linear or a convolution that differs
    only in how many values it emits. Inside the network the next layer reads
    those values, so its own shape differs elsewhere too.

    Raises:
        ValueError: a tensor inside the network has another shape.
    """
    own = model.state_dict()
    other = [
        name
        for name, value in weights.items()
        if name in own
        and isinstance(value, torch.Tensor)
        and value.shape != own[name].shape
    ]
    if not other:
        return weights
    modules = dict(model.named_modules())
    inside = [
        name
        for name in other
        if weights[name].shape[1:] != own[name].shape[1:]
        or not isinstance(
            modules.get(name.rpartition(".")[0]), nn.Linear | nn.modules.conv._ConvNd
        )
    ]
    if inside:
        raise ValueError(
            tr(
                "model.checkpoint_other_shapes",
                path=weights_path,
                names=", ".join(inside[:3]),
                n=len(inside),
            )
        )
    logger.warning(
        "{}: the output layer starts untrained, its size is another ({}).",
        weights_path,
        other,
    )
    # A copy of the same type: torch keeps layer versions as an attribute of it.
    fitting = copy(weights)
    for name in other:
        del fitting[name]
    return fitting


def load_local_weights(
    model: nn.Module, weights_path: Path, run_checkpoint: str = "best_model.pth"
) -> None:
    """Load weights from a local .pth file into the model (non-strict).

    The output layer of a run with another number of classes or targets is left
    out, so the rest can be fine-tuned (ADR-027).

    Args:
        run_checkpoint: the file, inside a run of this task, that a refusal
            tells the user to choose.

    Raises:
        ValueError: the file is not one ``torch.load`` reads as weights (damaged,
            or a pickled module), holds no weight of this model, which would leave
            the whole network random (a ``resume.pt``, another architecture), or
            a layer inside the network has another shape.
        OSError: the system does not open the file.
    """
    try:
        state_dict = torch.load(
            str(weights_path), map_location="cpu", weights_only=True
        )
    except (OSError, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - the damage decides what torch raises
        raise ValueError(tr("model.checkpoint_unreadable", path=weights_path)) from exc
    loads_nothing = tr(
        "model.checkpoint_loads_nothing",
        path=weights_path,
        run_checkpoint=run_checkpoint,
    )
    if not isinstance(state_dict, dict):
        raise ValueError(loads_nothing)
    fitting = _without_other_outputs(model, state_dict, weights_path)
    result = model.load_state_dict(fitting, strict=False)
    if set(fitting) <= set(result.unexpected_keys):
        raise ValueError(loads_nothing)
    if result.missing_keys:
        logger.warning("Local weights missing keys: {}", result.missing_keys)
    if result.unexpected_keys:
        logger.warning("Local weights unexpected keys: {}", result.unexpected_keys)


class ModelFactory:
    """Instantiates a CNN from a ModelConfig."""

    @staticmethod
    def create(config: ModelConfig) -> nn.Module:
        """Build and return a model ready for training.

        Args:
            config: model configuration.

        Returns:
            nn.Module emitting ``num_classes`` logits — either a torchvision
            backbone with a swapped head, or a user-registered custom model when
            ``config.custom_model`` is set (ADR-048).
        """
        if config.custom_model is not None:
            model = build_custom_model(
                config.custom_model, num_outputs=config.num_classes
            )
            if config.weights_path is not None:
                load_local_weights(model, config.weights_path)
            return model

        if config.timm_model is not None:
            model = build_timm_model(
                config.timm_model,
                num_outputs=config.num_classes,
                pretrained=config.pretrained,
            )
            if config.weights_path is not None:
                load_local_weights(model, config.weights_path)
            return model

        # Use ImageNet weights only when pretrained=True and no local path is given.
        use_imagenet = config.pretrained and config.weights_path is None
        model = build_backbone(config.name, use_imagenet=use_imagenet)
        replace_final_layer(model, config.name, config.num_classes)

        if config.weights_path is not None:
            load_local_weights(model, config.weights_path)

        return model


__all__ = [
    "ModelFactory",
    "build_backbone",
    "replace_final_layer",
    "load_local_weights",
]
