"""Train and evaluate an audio-only model using the shared train_and_evaluate loop.

Usage (from the repository root, with .venv active):
    python src/train_audio.py --model audio_models:audio_cnn --exp audio_cnn_scratch --folds actor --channels 1 --augment --preload
    python src/train_audio.py --model audio_models:audio_resnet18 --exp audio_resnet18_pretrained --folds actor --channels 3 --lr 3e-4 --augment --preload
"""

import argparse
from pathlib import Path

import pandas as pd

from audio_dataset import RavdessAudio
from train import REPO_ROOT, expand_folds, load_model, set_seed, train_and_evaluate


def main():
    p = argparse.ArgumentParser(description="Train and evaluate an audio model on one or more folds.")
    p.add_argument("--model", required=True, help='"module:function", e.g. audio_models:audio_cnn')
    p.add_argument("--exp", required=True, help="experiment name, used for the results folder")
    p.add_argument("--folds", default="actor", help="actor | random | comma separated fold names")
    p.add_argument("--channels", type=int, default=1, choices=(1, 3), help="1 for scratch CNN, 3 for pretrained")
    p.add_argument("--augment", action="store_true", help="SpecAugment on training clips")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--preload", action="store_true", help="keep spectrograms in RAM (~128 KB each)")
    p.add_argument("--data-root", default=None, help="folder with mel_specs/ or audio_speech/")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--checkpoint-dir", default=str(REPO_ROOT / "checkpoints"))
    args = p.parse_args()

    summary = []
    for fold in expand_folds(args.folds):
        print(f"\n=== {args.exp} | {fold} ===")
        common = {
            "fold": fold,
            "data_root": args.data_root,
            "channels": args.channels,
            "preload": args.preload,
        }
        train_ds = RavdessAudio(role="train", augment=args.augment, **common)
        val_ds = RavdessAudio(role="val", **common)
        test_ds = RavdessAudio(role="test", **common)

        set_seed(args.seed)
        model = load_model(args.model)
        config = {k: v for k, v in vars(args).items() if k not in ("results_dir", "checkpoint_dir")}
        config["fold"] = fold

        metrics = train_and_evaluate(
            model,
            train_ds,
            val_ds,
            test_ds,
            out_dir=Path(args.results_dir) / args.exp / fold,
            checkpoint_path=Path(args.checkpoint_dir) / args.exp / f"{fold}.pt",
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            patience=args.patience,
            num_workers=args.num_workers,
            seed=args.seed,
            config=config,
        )
        summary.append({
            "fold": fold,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "best_epoch": metrics["best_epoch"],
            "minutes": metrics["train_seconds"] / 60,
        })

    table = pd.DataFrame(summary)
    print(f"\n=== {args.exp} summary ===\n{table.round(3).to_string(index=False)}")
    if len(table) > 1:
        print(
            f"mean accuracy {table.accuracy.mean():.3f} +- {table.accuracy.std():.3f}, "
            f"mean macro-F1 {table.macro_f1.mean():.3f} +- {table.macro_f1.std():.3f}"
        )


if __name__ == "__main__":
    main()