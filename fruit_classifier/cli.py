"""The `fruit-classifier` command."""
import argparse
import json

import torch

from .evaluate import evaluate
from .models import BACKBONES
from .predict import predict
from .reduce_dataset import reduce_dataset
from .train import train


def build_parser():
    parser = argparse.ArgumentParser(prog="fruit-classifier", description="Healthy vs rotten produce classifier")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--checkpoint", default="best_model.pth")
    shared.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p = commands.add_parser("train", parents=[shared], help="train a classifier head")
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)

    p = commands.add_parser("evaluate", parents=[shared], help="score a checkpoint")
    p.add_argument("--backbone", choices=BACKBONES, help="only needed for checkpoints without a .json file")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", choices=["test", "val", "all"], default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)

    p = commands.add_parser("predict", parents=[shared], help="classify one image")
    p.add_argument("--backbone", choices=BACKBONES, help="only needed for checkpoints without a .json file")
    p.add_argument("--image", required=True)
    p.add_argument("--topk", type=int, default=3)

    p = commands.add_parser("reduce", help="copy a small subset of a dataset")
    p.add_argument("--source", default="dataset")
    p.add_argument("--destination", default="reduced_data")
    p.add_argument("--per-class", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None):
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "train":
            train(**args)
        elif command == "evaluate":
            print(json.dumps(evaluate(**args), indent=2))
        elif command == "predict":
            for name, probability in predict(args.pop("image"), **args):
                print(f"{name}: {probability:.3f}")
        else:
            reduce_dataset(**args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
