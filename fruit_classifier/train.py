"""Train the classifier head of a frozen backbone."""
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .data import TRAIN_TRANSFORM, load_folder, relative_paths, split_indices
from .evaluate import score
from .models import build_model, info_path


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


def train(data_dir, backbone, checkpoint="best_model.pth", epochs=3, batch_size=32, lr=1e-3,
          val_split=0.15, test_split=0.15, seed=42, workers=2, device="cpu", pretrained=True):
    """Train, keeping the epoch with the best validation accuracy. The test split is not used."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    seed_everything(seed)
    train_data = load_folder(data_dir, TRAIN_TRANSFORM)
    eval_data = load_folder(data_dir)
    classes = train_data.classes
    split = split_indices(len(train_data), val_split, test_split, seed)
    train_loader = DataLoader(
        Subset(train_data, split["train"]), batch_size=batch_size, shuffle=True,
        num_workers=workers, generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(Subset(eval_data, split["val"]), batch_size=batch_size, num_workers=workers)

    model = build_model(backbone, len(classes), pretrained).to(device)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)

    paths = relative_paths(train_data)
    info = {
        "backbone": backbone,
        "classes": classes,
        "seed": seed,
        "split_files": {name: [paths[i] for i in ids] for name, ids in split.items()},
    }
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val = score(model, val_loader, device, len(classes))
        print(f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val['loss']:.4f} acc {val['accuracy']:.4f}")
        if val["accuracy"] > best:
            best = val["accuracy"]
            torch.save(model.state_dict(), checkpoint)
            info_path(checkpoint).write_text(json.dumps(info))
    return best
