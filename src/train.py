"""Shared training and evaluation loop (used by every track).

What it does for one fold:
  1. trains the model on the fold's training clips,
  2. after every epoch measures it on the validation actors and keeps the best epoch
     (highest validation accuracy; ties -> lower validation loss), stops early if there is no improvement,
  3. evaluates the best epoch on the test clips and saves:
       results/<exp>/<fold>/predictions.csv  one row per test clip: performance_id, true, pred, p_<emotion> x 8
       results/<exp>/<fold>/metrics.json     accuracy, macro-F1, per-class F1, confusion matrix, best epoch, timing
       results/<exp>/<fold>/history.csv      per epoch: train/val loss and accuracy, learning rate, seconds
       results/<exp>/<fold>/config.json      every setting of the run (+ git commit), for reproducibility
     and the best weights in checkpoints/<exp>/<fold>.pt (not committed: too large).

Fixed choices (agreed 2026-12-18): AdamW, cross-entropy (no class weights), cosine learning-rate decay,
mixed precision on GPU, fixed seed. Learning rate, epochs, batch size etc. are given per experiment.

Models are given as "module:function", e.g. --model models_scratch:early_fusion. The function is called as
function(num_classes=8) and must return a torch.nn.Module that maps a batch (B, 16, 3, H, W) to logits (B, 8).
Each track keeps its models in its own file, so nobody edits a shared model file.

Command line (frame models; from the repository root, with .venv active):
    python src/train.py --model models_scratch:early_fusion --exp scratch_early_fusion --folds actor --size 112
    --folds accepts: actor (= actor_fold1..4), random (= random_fold1..4), or names like actor_fold1,actor_fold2

Other data (e.g. audio, audio-visual): import train_and_evaluate() and pass your own datasets. Each dataset item
must be (input, label 0..7, performance_id). The input may be a tensor or a tuple/list of tensors (e.g. (frames, spec));
tuples are moved to the device element by element and passed to the model as ONE argument: model((frames, spec)).
"""

import argparse
import importlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so "import dataset" and "models_xxx" work from anywhere
from dataset import EMOTIONS, RavdessFrames  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
NUM_CLASSES = len(EMOTIONS)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(spec, num_classes=NUM_CLASSES):
    """'models_scratch:early_fusion' -> models_scratch.early_fusion(num_classes=8)"""
    module_name, function_name = spec.split(":")
    module = importlib.import_module(module_name)
    return getattr(module, function_name)(num_classes=num_classes)


def classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    confusion = np.zeros((num_classes, num_classes), dtype=int)  # rows = true class, columns = predicted class
    np.add.at(confusion, (y_true, y_pred), 1)
    tp = np.diag(confusion).astype(float)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1.mean()),
        "per_class_f1": {EMOTIONS[i]: round(float(f1[i]), 4) for i in range(num_classes)},
        "confusion_matrix": confusion.tolist(),
    }


def to_device(x, device):
    """Move a tensor, or a tuple/list/dict of tensors, to the device."""
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    """One pass over loader. Trains if an optimizer is given. Returns loss, accuracy, probabilities, labels, ids."""
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total_loss, n_correct, n_seen = 0.0, 0, 0
    all_probs, all_labels, all_ids = [], [], []
    for x, y, ids in loader:
        x, y = to_device(x, device), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * len(y)
        n_correct += (logits.argmax(dim=1) == y).sum().item()
        n_seen += len(y)
        if not training:
            all_probs.append(torch.softmax(logits.float(), dim=1).cpu())
            all_labels.append(y.cpu())
            all_ids.extend(ids)
    result = {"loss": total_loss / n_seen, "accuracy": n_correct / n_seen}
    if not training:
        result["probs"] = torch.cat(all_probs).numpy()
        result["labels"] = torch.cat(all_labels).numpy()
        result["ids"] = list(all_ids)
    return result


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def train_and_evaluate(model, train_ds, val_ds, test_ds, out_dir, checkpoint_path, *, epochs=30, lr=1e-3,
                       weight_decay=1e-2, batch_size=8, patience=8, num_workers=2, seed=0, config=None):
    """Train with early stopping on validation accuracy, then evaluate the best epoch on the test set."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir, checkpoint_path = Path(out_dir), Path(checkpoint_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    loader_args = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": device.type == "cuda",
                   "persistent_workers": num_workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | "
          f"trainable parameters: {n_params:,} | train/val/test clips: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    history, best, best_epoch, waited = [], None, 0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        va = run_epoch(model, val_loader, device, criterion)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        seconds = time.time() - t0
        history.append({"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["accuracy"],
                        "val_loss": va["loss"], "val_acc": va["accuracy"], "lr": lr_now, "seconds": round(seconds, 1)})
        score = (va["accuracy"], -va["loss"])
        improved = best is None or score > best
        if improved:
            best, best_epoch, waited = score, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            waited += 1
        print(f"  epoch {epoch:3d} | train loss {tr['loss']:.3f} acc {tr['accuracy']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['accuracy']:.3f} | {seconds:.0f}s{'  *best' if improved else ''}")
        if waited >= patience:
            print(f"  early stop: no validation improvement for {patience} epochs")
            break
    train_seconds = time.time() - start

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    te = run_epoch(model, test_loader, device, criterion)
    preds = te["probs"].argmax(axis=1)
    metrics = classification_metrics(te["labels"], preds)
    metrics.update({"test_loss": te["loss"], "best_epoch": best_epoch, "epochs_run": len(history),
                    "best_val_acc": best[0], "best_val_loss": -best[1], "train_seconds": round(train_seconds, 1),
                    "n_test": len(te["labels"])})

    table = pd.DataFrame({"performance_id": te["ids"], "true": te["labels"], "pred": preds})
    for k, name in enumerate(EMOTIONS):
        table[f"p_{name}"] = te["probs"][:, k].round(5)
    table.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    run_config = dict(config or {})
    run_config.update({"epochs": epochs, "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                       "patience": patience, "seed": seed, "git_commit": git_commit(), "trainable_params": n_params,
                       "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2))

    print(f"  TEST: accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f} "
          f"(best epoch {best_epoch}, {train_seconds / 60:.1f} min) -> {out_dir.relative_to(REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir}")
    return metrics


def expand_folds(text):
    if text == "actor":
        return [f"actor_fold{k}" for k in range(1, 5)]
    if text == "random":
        return [f"random_fold{k}" for k in range(1, 5)]
    return [f.strip() for f in text.split(",")]


def main():
    p = argparse.ArgumentParser(description="Train and evaluate a frame model on one or more folds.")
    p.add_argument("--model", required=True, help='"module:function", e.g. models_scratch:early_fusion')
    p.add_argument("--exp", required=True, help="experiment name, used for the results folder")
    p.add_argument("--folds", default="actor", help="actor | random | comma separated fold names")
    p.add_argument("--size", type=int, default=112, help="frame size given to the model (cached frames are 224)")
    p.add_argument("--augment", action="store_true", help="random flip + mild crop on training clips")
    p.add_argument("--mean", type=float, nargs=3, default=None, help="own normalization mean (default: fold stats)")
    p.add_argument("--std", type=float, nargs=3, default=None, help="own normalization std (default: fold stats)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--preload", action="store_true", help="keep clips in memory (~2.4 MB each)")
    p.add_argument("--data-root", default=None, help="folder with frames_full_224/ (default: data/processed or $RAVDESS_DATA_ROOT)")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--checkpoint-dir", default=str(REPO_ROOT / "checkpoints"))
    args = p.parse_args()

    summary = []
    for fold in expand_folds(args.folds):
        print(f"\n=== {args.exp} | {fold} ===")
        common = {"fold": fold, "data_root": args.data_root, "size": args.size, "mean": args.mean,
                  "std": args.std, "preload": args.preload}
        train_ds = RavdessFrames(role="train", augment=args.augment, **common)
        val_ds = RavdessFrames(role="val", **common)
        test_ds = RavdessFrames(role="test", **common)
        set_seed(args.seed)  # same initial weights for every fold
        model = load_model(args.model)
        config = {k: v for k, v in vars(args).items() if k not in ("results_dir", "checkpoint_dir")}
        config["fold"] = fold
        metrics = train_and_evaluate(
            model, train_ds, val_ds, test_ds,
            out_dir=Path(args.results_dir) / args.exp / fold,
            checkpoint_path=Path(args.checkpoint_dir) / args.exp / f"{fold}.pt",
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
            patience=args.patience, num_workers=args.num_workers, seed=args.seed, config=config)
        summary.append({"fold": fold, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                        "best_epoch": metrics["best_epoch"], "minutes": metrics["train_seconds"] / 60})

    table = pd.DataFrame(summary)
    print(f"\n=== {args.exp} summary ===\n{table.round(3).to_string(index=False)}")
    if len(table) > 1:
        print(f"mean accuracy {table.accuracy.mean():.3f} +- {table.accuracy.std():.3f}, "
              f"mean macro-F1 {table.macro_f1.mean():.3f} +- {table.macro_f1.std():.3f}")


if __name__ == "__main__":
    main()
