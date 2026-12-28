import pytest
import torchvision.models as tvm
from PIL import Image


@pytest.fixture(autouse=True)
def no_pretrained_download(monkeypatch):
    """Build backbones with random weights so tests run offline and fast."""
    for name in ("mobilenet_v2", "efficientnet_v2_s"):
        real = getattr(tvm, name)
        monkeypatch.setattr(tvm, name, lambda *a, _real=real, **k: _real(weights=None))


def write_images(root, classes, per_class):
    colours = [(200, 30, 30), (30, 160, 60), (40, 60, 200), (220, 200, 40)]
    for c, name in enumerate(classes):
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            r, g, b = colours[c % len(colours)]
            Image.new("RGB", (80, 64), (r, g, (b + i * 7) % 256)).save(root / name / f"{i}.jpg")
