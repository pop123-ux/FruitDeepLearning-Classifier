"""Class names, image transforms, dataset discovery and the train/val/test split."""
from pathlib import Path

import torch
from torchvision import datasets, transforms

PRODUCE = [
    "Apple", "Banana", "Bellpepper", "Carrot", "Cucumber", "Grape", "Guava",
    "Jujube", "Mango", "Orange", "Pomegranate", "Potato", "Strawberry", "Tomato",
]
CLASSES = [f"{p}__{state}" for p in PRODUCE for state in ("Healthy", "Rotten")]

_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    _NORMALIZE,
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    _NORMALIZE,
])

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def find_image_root(root):
    """Return the folder that holds the class folders, skipping wrapper folders."""
    root = Path(root)
    while True:
        subdirs = sorted(p for p in root.iterdir() if p.is_dir())
        holds_images = any(
            f.suffix.lower() in _IMAGE_SUFFIXES for d in subdirs for f in d.iterdir()
        )
        if holds_images or len(subdirs) != 1:
            return root
        root = subdirs[0]


def load_folder(data_dir, transform=EVAL_TRANSFORM):
    return datasets.ImageFolder(find_image_root(data_dir), transform=transform)


def relative_paths(dataset):
    return [Path(path).relative_to(dataset.root).as_posix() for path, _ in dataset.samples]


def split_indices(n, val_split, test_split, seed):
    """Seeded random split of range(n) into train, val and test index lists."""
    if val_split <= 0 or test_split <= 0 or val_split + test_split >= 1:
        raise ValueError("val and test splits must be positive and sum to less than 1")
    n_val, n_test = int(n * val_split), int(n * test_split)
    if n_val == 0 or n_test == 0:
        raise ValueError(f"{n} images are too few for these split sizes")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return {
        "val": order[:n_val],
        "test": order[n_val:n_val + n_test],
        "train": order[n_val + n_test:],
    }
