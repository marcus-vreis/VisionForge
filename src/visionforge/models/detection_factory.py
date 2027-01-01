"""Build torchvision detection models with the classification head resized.

This is the torchvision backend's model source (hybrid plan, ADR-033/034).
Supported families: Faster R-CNN, SSD / SSDLite, RetinaNet.

Every torchvision detector reserves label 0 for background, so each head is
sized to ``num_classes + 1`` — consistent with `DetectionDataset`, which emits
labels ``yolo_class + 1``. When ``pretrained`` is False we also pass
``weights_backbone=None`` so construction never downloads weights (CPU CI / tests).
"""

from __future__ import annotations

from functools import partial

import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    RetinaNet_ResNet50_FPN_Weights,
    SSD300_VGG16_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
    retinanet_resnet50_fpn,
    ssd300_vgg16,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.backbone_utils import (
    mobilenet_backbone,
    resnet_fpn_backbone,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

_FRCNN_BUILDERS = {
    "fasterrcnn_resnet50_fpn": (
        fasterrcnn_resnet50_fpn,
        FasterRCNN_ResNet50_FPN_Weights,
    ),
    "fasterrcnn_mobilenet_v3_large_fpn": (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    ),
}

# SSD family: builder, weights enum, canonical input size, head class, norm_layer.
_SSD_BUILDERS = {
    "ssd300_vgg16": (
        ssd300_vgg16,
        SSD300_VGG16_Weights,
        (300, 300),
        SSDClassificationHead,
        None,
    ),
    "ssdlite320_mobilenet_v3_large": (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
        (320, 320),
        SSDLiteClassificationHead,
        partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
    ),
}


def _build_faster_rcnn(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    builder, weights_enum = _FRCNN_BUILDERS[name]
    if pretrained:
        model = builder(weights=weights_enum.DEFAULT)
    else:
        model = builder(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    detector: nn.Module = model
    return detector


def _build_ssd(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    builder, weights_enum, size, head_cls, norm_layer = _SSD_BUILDERS[name]
    if pretrained:
        model = builder(weights=weights_enum.DEFAULT)
    else:
        model = builder(weights=None, weights_backbone=None)
    in_channels = det_utils.retrieve_out_channels(model.backbone, size)
    num_anchors = model.anchor_generator.num_anchors_per_location()
    if norm_layer is None:
        model.head.classification_head = head_cls(
            in_channels, num_anchors, num_classes + 1
        )
    else:
        model.head.classification_head = head_cls(
            in_channels, num_anchors, num_classes + 1, norm_layer
        )
    detector: nn.Module = model
    return detector


def _build_retinanet(num_classes: int, pretrained: bool) -> nn.Module:
    if pretrained:
        model = retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT)
    else:
        model = retinanet_resnet50_fpn(weights=None, weights_backbone=None)
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=model.backbone.out_channels,
        num_anchors=num_anchors,
        num_classes=num_classes + 1,
        norm_layer=partial(nn.GroupNorm, 32),
    )
    detector: nn.Module = model
    return detector


def build_torchvision_detector(
    name: str, num_classes: int, pretrained: bool
) -> nn.Module:
    """Return a torchvision detector with its head sized for ``num_classes``.

    Args:
        name: a torchvision detector name (see DetectionModelConfig).
        num_classes: number of foreground classes; background is added internally.
        pretrained: load COCO weights when True; random init (no download) when False.

    Raises:
        ValueError: for an unknown name.
    """
    if name in _FRCNN_BUILDERS:
        return _build_faster_rcnn(name, num_classes, pretrained)
    if name in _SSD_BUILDERS:
        return _build_ssd(name, num_classes, pretrained)
    if name == "retinanet_resnet50_fpn":
        return _build_retinanet(num_classes, pretrained)
    raise ValueError(f"Unknown torchvision detector: {name}")


def freeze_like_pretrained(model: nn.Module, name: str) -> None:
    """Give a detector built without weights the layout of the COCO one.

    torchvision ties the layout to the download: with weights, the first stages
    of the backbone are frozen and, in Faster R-CNN and RetinaNet, so is every
    BatchNorm of it; without them, everything trains. A detector that starts
    from a local checkpoint, or is rebuilt to test a saved run, needs the first
    layout without the download. Load the checkpoint after this call: the
    backbone may be a new, random one.

    Args:
        model: what `build_torchvision_detector` returned with
            ``pretrained=False``.
        name: the name it was built with.
    """
    if name == "fasterrcnn_mobilenet_v3_large_fpn":
        model.backbone = mobilenet_backbone(
            backbone_name="mobilenet_v3_large",
            weights=None,
            fpn=True,
            trainable_layers=3,
        )
    elif name == "fasterrcnn_resnet50_fpn":
        model.backbone = resnet_fpn_backbone(
            backbone_name="resnet50", weights=None, trainable_layers=3
        )
        det_utils.overwrite_eps(model, 0.0)
    elif name == "retinanet_resnet50_fpn":
        model.backbone = resnet_fpn_backbone(
            backbone_name="resnet50",
            weights=None,
            trainable_layers=3,
            returned_layers=[2, 3, 4],
            extra_blocks=LastLevelP6P7(256, 256),
        )
        det_utils.overwrite_eps(model, 0.0)
    elif name == "ssd300_vgg16":
        # No BatchNorm here: only the stage before the first pooling is frozen.
        for layer in model.get_submodule("backbone.features").children():
            if isinstance(layer, nn.MaxPool2d):
                break
            layer.requires_grad_(False)
    # SSDLite trains its whole backbone either way.


__all__ = ["build_torchvision_detector", "freeze_like_pretrained"]
