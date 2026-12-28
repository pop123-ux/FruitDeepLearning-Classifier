import json

import pytest
import torch

from conftest import write_images
from fruit_classifier.cli import main
from fruit_classifier.data import CLASSES, find_image_root, split_indices
from fruit_classifier.models import BACKBONES, build_model

FAST = ["--device", "cpu", "--workers", "0"]


@pytest.mark.parametrize("backbone", BACKBONES)
def test_build_model_freezes_features_and_sizes_the_head(backbone):
    model = build_model(backbone, len(CLASSES), pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 28)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_split_is_reproducible_and_disjoint():
    split = split_indices(100, 0.15, 0.15, seed=1)
    assert split == split_indices(100, 0.15, 0.15, seed=1)
    assert sorted(split["train"] + split["val"] + split["test"]) == list(range(100))
    assert (len(split["val"]), len(split["test"])) == (15, 15)


def test_find_image_root_skips_wrapper_folders(tmp_path):
    write_images(tmp_path / "wrapper" / "inner", CLASSES[:2], 1)
    assert find_image_root(tmp_path) == tmp_path / "wrapper" / "inner"


@pytest.mark.parametrize("backbone", BACKBONES)
def test_train_evaluate_predict(backbone, tmp_path, capsys):
    write_images(tmp_path / "data", CLASSES, 2)
    checkpoint = str(tmp_path / "out" / "model.pth")
    data = ["--data-dir", str(tmp_path / "data")]

    main(["train", "--backbone", backbone, *data, "--checkpoint", checkpoint, "--epochs", "1", *FAST])
    capsys.readouterr()
    main(["evaluate", *data, "--checkpoint", checkpoint, *FAST])
    result = json.loads(capsys.readouterr().out)
    assert result["images"] == 8 and 0 <= result["accuracy"] <= 1

    image = str(tmp_path / "data" / CLASSES[0] / "0.jpg")
    main(["predict", "--image", image, "--checkpoint", checkpoint, "--device", "cpu"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all(line.split(":")[0] in CLASSES for line in lines)


def test_same_seed_gives_same_weights(tmp_path):
    write_images(tmp_path / "data", CLASSES, 1)
    weights = []
    for name in ("a.pth", "b.pth"):
        main(["train", "--backbone", "mobilenet_v2", "--data-dir", str(tmp_path / "data"),
              "--checkpoint", str(tmp_path / name), "--epochs", "1", *FAST])
        weights.append(torch.load(tmp_path / name, weights_only=True))
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])


def test_checkpoint_from_old_scripts_still_loads(tmp_path, capsys):
    """The old scripts saved a plain state_dict with no .json file beside it."""
    write_images(tmp_path / "data", CLASSES, 1)
    checkpoint = str(tmp_path / "old.pth")
    torch.save(build_model("mobilenet_v2", 28, pretrained=False).state_dict(), checkpoint)
    image = str(tmp_path / "data" / CLASSES[0] / "0.jpg")
    options = ["--checkpoint", checkpoint, "--backbone", "mobilenet_v2", "--device", "cpu"]

    main(["predict", "--image", image, *options])
    assert len(capsys.readouterr().out.splitlines()) == 3
    main(["evaluate", "--data-dir", str(tmp_path / "data"), "--split", "all", "--workers", "0", *options])
    assert json.loads(capsys.readouterr().out)["images"] == 28
    with pytest.raises(SystemExit):
        main(["evaluate", "--data-dir", str(tmp_path / "data"), "--workers", "0", *options])


def test_reduce(tmp_path):
    write_images(tmp_path / "dataset", CLASSES[:2], 4)
    main(["reduce", "--source", str(tmp_path / "dataset"),
          "--destination", str(tmp_path / "small"), "--per-class", "2"])
    assert [len(list((tmp_path / "small" / c).iterdir())) for c in CLASSES[:2]] == [2, 2]
