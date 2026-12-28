"""Copy a fixed number of images per class for quick trials."""
import random
import shutil
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff"}


def reduce_dataset(source="dataset", destination="reduced_data", per_class=500, seed=42):
    source, destination = Path(source), Path(destination)
    if per_class < 1:
        raise ValueError("per_class must be at least 1")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"{destination} is not empty")
    rng = random.Random(seed)
    for folder in sorted(p for p in source.iterdir() if p.is_dir()):
        images = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        chosen = images if len(images) <= per_class else rng.sample(images, per_class)
        target = destination / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for image in chosen:
            shutil.copy2(image, target / image.name)
        print(f"{folder.name}: copied {len(chosen)} of {len(images)}")
