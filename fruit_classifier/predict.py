"""Classify one image."""
import torch
from PIL import Image

from .data import EVAL_TRANSFORM
from .models import load_model


def predict(image_path, checkpoint="best_model.pth", backbone=None, topk=3, device="cpu"):
    """Return the top-k (class name, probability) pairs for an image."""
    if topk < 1:
        raise ValueError("topk must be at least 1")
    model, classes, _ = load_model(checkpoint, backbone, device)
    with Image.open(image_path) as image:
        batch = EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(batch), dim=1)[0]
    top = torch.topk(probabilities, k=min(topk, len(classes)))
    return [(classes[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]
