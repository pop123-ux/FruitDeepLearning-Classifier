"""Backbones with a new classifier head, and checkpoint loading."""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tvm

BACKBONES = {
    "mobilenet_v2": ("mobilenet_v2", "MobileNet_V2_Weights"),
    "efficientnet_v2_s": ("efficientnet_v2_s", "EfficientNet_V2_S_Weights"),
}


def build_model(backbone, num_classes, pretrained=True):
    """Backbone with frozen features and a fresh Linear head."""
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone: {backbone}. Choose from {', '.join(BACKBONES)}")
    builder, weights_name = BACKBONES[backbone]
    weights = getattr(tvm, weights_name).DEFAULT if pretrained else None
    model = getattr(tvm, builder)(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def info_path(checkpoint):
    return Path(f"{checkpoint}.json")


def read_info(checkpoint):
    """Metadata written next to a checkpoint by `train`; None for older checkpoints."""
    path = info_path(checkpoint)
    return json.loads(path.read_text()) if path.exists() else None


def load_model(checkpoint, backbone=None, device="cpu"):
    """Return (model, classes, info). Works with checkpoints from the old scripts."""
    from .data import CLASSES

    info = read_info(checkpoint)
    if info:
        if backbone and backbone != info["backbone"]:
            raise ValueError(f"{checkpoint} was trained with {info['backbone']}, not {backbone}")
        backbone, classes = info["backbone"], info["classes"]
    else:
        if not backbone:
            raise ValueError(f"No {info_path(checkpoint)} found: pass --backbone")
        classes = CLASSES
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model(backbone, len(classes), pretrained=False)
    model.load_state_dict(state)
    return model.to(device).eval(), classes, info
