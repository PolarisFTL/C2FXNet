"""C2FXNet training and evaluation."""

import argparse
from pathlib import Path

import torch

import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--batch-size", type=int, default=config.Unfreeze_batch_size, help="Global batch size"
    )
    shared.add_argument("--workers", type=int, default=config.num_workers)
    shared.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    shared.add_argument("--minilm-dir", type=Path, help="Local all-MiniLM-L6-v2 directory")

    test = commands.add_parser("test", parents=[shared], help="Evaluate an EMA checkpoint")
    test.add_argument("--weights", type=Path, required=True)
    test.add_argument("--val", type=Path, nargs="+", required=True, metavar="MANIFEST")
    test.add_argument("--out", type=Path, default=Path("runs/test"))

    train = commands.add_parser("train", parents=[shared], help="Train C2FXNet")
    train.add_argument("--train-jsonl", type=Path, required=True)
    train.add_argument("--val", type=Path, nargs="+", default=[], metavar="MANIFEST")
    train.add_argument(
        "--backbone", dest="backbone_weights", type=Path, help="Optional Tiny backbone state dict"
    )
    train.add_argument("--resume", type=Path, help="Resume from a trusted training state")
    train.add_argument("--out", type=Path, default=Path("runs/train"))
    train.add_argument("--epochs", type=int, default=config.UnFreeze_Epoch)
    train.add_argument("--freeze-epochs", type=int, default=config.Freeze_Epoch)
    train.add_argument("--no-amp", action="store_true")

    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count.")
    if args.command == "train":
        if args.epochs < 1 or args.freeze_epochs < 0:
            parser.error("Epochs must be positive and freeze epochs nonnegative.")
        if args.resume and args.backbone_weights:
            parser.error(
                "Use --resume without --backbone. The training state includes the backbone."
            )
    if args.val and len({p.stem for p in args.val}) != len(args.val):
        parser.error("Give each validation manifest a unique file stem.")
    if args.command == "test":
        from evaluate import main as run
    else:
        from train import main as run
    run(args)


if __name__ == "__main__":
    main()
