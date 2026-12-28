# Fruit Deep Learning Classifier 🍎🍌🥕

A deep learning classifier that tells apart **healthy vs rotten** produce across 14 fruits and vegetables — **28 classes** in total — built with **PyTorch** using transfer learning on ImageNet-pretrained backbones.

One command, `fruit-classifier`, trains, evaluates and predicts with either backbone:

| `--backbone` | Model |
|---|---|
| `mobilenet_v2` | [MobileNet-V2](https://pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v2.html), lightweight |
| `efficientnet_v2_s` | [EfficientNet-V2-S](https://pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_v2_s.html), larger |

## Quick start

```bash
pip install -e .
fruit-classifier train    --backbone mobilenet_v2 --data-dir data --checkpoint mobilenet.pth
fruit-classifier evaluate --data-dir data --checkpoint mobilenet.pth
fruit-classifier predict  --image photo.jpg --checkpoint mobilenet.pth
```

`predict` prints the three most likely classes with their probabilities. A CUDA GPU is used when available; training on CPU is much slower. Pretrained ImageNet weights are downloaded on the first training run.

## Classes

Apple · Banana · Bellpepper · Carrot · Cucumber · Grape · Guava · Jujube · Mango · Orange · Pomegranate · Potato · Strawberry · Tomato — each in **Healthy** and **Rotten** variants.

## Approach

1. Load an ImageNet-pretrained backbone from `torchvision.models`.
2. Freeze the feature extractor's weights (batch-norm running statistics still update during training).
3. Replace the classifier head with `nn.Linear(..., number_of_classes)`.
4. Train the head with `Adam` (`lr = 0.001`) and `CrossEntropyLoss`.
5. Keep the epoch with the best validation accuracy.

Images are split 70% train, 15% validation and 15% test with a fixed seed (`--seed`, default 42). The test images are never used in training or to pick the checkpoint. Training images are randomly cropped and flipped; all other images are resized to 256 and center-cropped to 224.

`train` writes a `<checkpoint>.json` file next to the weights, recording the backbone, classes and split. Keep the two together: `evaluate` uses it to score exactly the held-out images.

For a checkpoint without that file (made by earlier versions of this project), pass `--backbone`, and use `evaluate --split all`.

## Dataset

Use the [Fruit and Vegetable Disease (Healthy vs Rotten)](https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten) dataset from Kaggle, with one folder per class:

```
data/
├── Apple__Healthy/
├── Apple__Rotten/
└── ...
```

For quicker trials, copy 500 images per class into a smaller folder:

```bash
fruit-classifier reduce --source data --destination reduced_data --per-class 500
```

[`train_and_evaluate.ipynb`](./train_and_evaluate.ipynb) downloads the dataset and runs both backbones, for example on a Colab GPU.

## Results

No measured results are published yet.

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests use small generated images and untrained backbones, so they check that the code works, not how accurate the model is.

## 🔗 More

- Author: [@pop123-ux](https://github.com/pop123-ux)
- Medium write-ups: [medium.com/@Pop123](https://medium.com/@Pop123)
