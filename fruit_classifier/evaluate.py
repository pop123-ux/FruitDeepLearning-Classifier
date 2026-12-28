"""Loss, accuracy and macro F1 of a model on a set of images."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .data import load_folder, relative_paths
from .models import load_model


@torch.no_grad()
def score(model, loader, device, num_classes):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss = 0.0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for images, labels in loader:
        outputs = model(images.to(device))
        loss += criterion(outputs, labels.to(device)).item()
        pairs = labels * num_classes + outputs.argmax(1).cpu()
        confusion += torch.bincount(pairs, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    total = confusion.sum().item()
    hits = confusion.diag().float()
    support = confusion.sum(1)
    f1 = 2 * hits / (support + confusion.sum(0)).clamp(min=1)
    return {
        "images": total,
        "loss": loss / total,
        "accuracy": hits.sum().item() / total,
        "macro_f1": f1[support > 0].mean().item(),
    }


def evaluate(checkpoint, data_dir, split="test", backbone=None, batch_size=32, workers=2, device="cpu"):
    model, classes, info = load_model(checkpoint, backbone, device)
    dataset = load_folder(data_dir)
    if dataset.classes != classes:
        raise ValueError("Class folders in --data-dir do not match the classes of the checkpoint")
    if split != "all":
        if not info:
            raise ValueError("This checkpoint has no record of its split; use --split all")
        index = {path: i for i, path in enumerate(relative_paths(dataset))}
        wanted = info["split_files"][split]
        missing = [path for path in wanted if path not in index]
        if missing:
            raise ValueError(f"{len(missing)} images of the {split} split are missing, e.g. {missing[0]}")
        dataset = Subset(dataset, [index[path] for path in wanted])
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    return score(model, loader, device, len(classes))
