"""What the original scripts do, recorded before they are merged into a package."""
import runpy
from pathlib import Path

import pytest
import torch

from conftest import write_images

REPO = Path(__file__).resolve().parents[1]
TEST_IMAGE = {
    "MobileNetV2": "testing/healthy_mango_test.jpeg",
    # The original EfficientNet script uses a Windows path.
    "EfficientNetV2": r"testing\healthy_mango_test.jpeg",
}


@pytest.mark.parametrize("folder", ["MobileNetV2", "EfficientNetV2"])
def test_train_then_predict(folder, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    classes = [f"Class{i:02d}" for i in range(28)]
    write_images(tmp_path / "data", classes, 1)

    runpy.run_path(str(REPO / folder / "main.py"))
    state = torch.load("best_model.pth", weights_only=True)
    assert state["classifier.1.weight"].shape == (28, 1280)

    image = tmp_path / TEST_IMAGE[folder]
    image.parent.mkdir(exist_ok=True)
    image.write_bytes((tmp_path / "data" / "Class00" / "0.jpg").read_bytes())
    runpy.run_path(str(REPO / folder / "predict.py"))

    out = capsys.readouterr().out
    assert "Epoch 3/3" in out
    assert "Prediction: " in out and "confidence:" in out
