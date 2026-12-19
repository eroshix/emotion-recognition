"""Evaluation analysis for CS 466: 8-class summary, 7-class (neutral+calm) analysis, and McNemar's test.

Reads results/<exp>/<fold>/predictions.csv produced by src/train.py.

Usage (from the repository root, with .venv active):
    # Summarize one experiment (8-class + 7-class neutral+calm merged):
    python src/eval_analysis.py --exp audio_cnn_scratch --scheme actor

    # Compare two experiments with McNemar's test on the same 1,440 clips:
    python src/eval_analysis.py --compare audio_cnn_scratch audio_resnet18_pretrained --scheme actor
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from dataset import EMOTIONS, REPO_ROOT

PROB_COLS = [f"p_{e}" for e in EMOTIONS]
EMOTIONS_7 = ["neutral_calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def load_experiment_predictions(exp_name, scheme="actor", results_dir=REPO_ROOT / "results"):
    """Load and concatenate predictions.csv across the 4 folds of `scheme` ('actor' or 'random')."""
    folds = [f"{scheme}_fold{k}" for k in range(1, 5)]
    dfs = []
    for fold in folds:
        path = Path(results_dir) / exp_name / fold / "predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions file: {path}")
        df = pd.read_csv(path)
        df["fold"] = fold
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    if full["performance_id"].nunique() != len(full):
        raise ValueError(f"{exp_name}: duplicate performance_id found across folds.")
    return full


def compute_metrics(y_true, y_pred, class_names):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1.mean()),
        "per_class_f1": {class_names[i]: float(f1[i]) for i in range(n_classes)},
        "confusion_matrix": cm,
    }


def map_to_7_classes(df):
    """Merge neutral (0) and calm (1) into class 0 by summing their predicted probabilities."""
    probs8 = df[PROB_COLS].to_numpy()
    p_nc = probs8[:, 0:1] + probs8[:, 1:2]
    probs7 = np.hstack([p_nc, probs8[:, 2:]])
    y_pred7 = probs7.argmax(axis=1)
    y_true7 = np.where(df["true"].to_numpy() <= 1, 0, df["true"].to_numpy() - 1)
    return y_true7, y_pred7


def summarize_experiment(exp_name, scheme="actor", results_dir=REPO_ROOT / "results"):
    df = load_experiment_predictions(exp_name, scheme=scheme, results_dir=results_dir)
    folds = [f"{scheme}_fold{k}" for k in range(1, 5)]

    # Per-fold 8-class metrics
    fold_accs, fold_f1s = [], []
    for fold in folds:
        sub = df[df["fold"] == fold]
        m = compute_metrics(sub["true"], sub["pred"], EMOTIONS)
        fold_accs.append(m["accuracy"])
        fold_f1s.append(m["macro_f1"])

    overall8 = compute_metrics(df["true"], df["pred"], EMOTIONS)
    y_true7, y_pred7 = map_to_7_classes(df)
    overall7 = compute_metrics(y_true7, y_pred7, EMOTIONS_7)

    print(f"\n=== {exp_name} ({scheme}, n={len(df)}) ===")
    print(f"8-class fold mean : acc {np.mean(fold_accs):.4f} +- {np.std(fold_accs, ddof=1):.4f} | "
          f"macro-F1 {np.mean(fold_f1s):.4f} +- {np.std(fold_f1s, ddof=1):.4f}")
    print(f"8-class pooled    : acc {overall8['accuracy']:.4f} | macro-F1 {overall8['macro_f1']:.4f}")
    print("  per-class F1    :", ", ".join(f"{k}={v:.3f}" for k, v in overall8["per_class_f1"].items()))
    print(f"7-class (N+C)     : acc {overall7['accuracy']:.4f} | macro-F1 {overall7['macro_f1']:.4f}")
    print("  per-class F1    :", ", ".join(f"{k}={v:.3f}" for k, v in overall7["per_class_f1"].items()))


def mcnemar_test(exp_a, exp_b, scheme="actor", results_dir=REPO_ROOT / "results"):
    """Run McNemar's test comparing two experiments on the exact same clips."""
    df_a = load_experiment_predictions(exp_a, scheme=scheme, results_dir=results_dir)
    df_b = load_experiment_predictions(exp_b, scheme=scheme, results_dir=results_dir)

    merged = df_a[["performance_id", "true", "pred"]].merge(
        df_b[["performance_id", "true", "pred"]],
        on="performance_id",
        suffixes=("_a", "_b"),
    )
    assert len(merged) == len(df_a) == len(df_b), "Experiments do not cover the same clips."
    assert (merged["true_a"] == merged["true_b"]).all(), "True labels mismatch between experiments."

    correct_a = merged["pred_a"] == merged["true_a"]
    correct_b = merged["pred_b"] == merged["true_b"]

    both_right = int((correct_a & correct_b).sum())
    a_only = int((correct_a & ~correct_b).sum())   # b
    b_only = int((~correct_a & correct_b).sum())   # c
    both_wrong = int((~correct_a & ~correct_b).sum())

    n_discordant = a_only + b_only
    if n_discordant == 0:
        stat, p_val, method = 0.0, 1.0, "exact (no discordant pairs)"
    elif n_discordant < 25:
        p_val = float(binomtest(min(a_only, b_only), n_discordant, 0.5).pvalue)
        stat, method = float(min(a_only, b_only)), "exact binomial"
    else:
        stat = float((abs(a_only - b_only) - 1) ** 2 / n_discordant)
        p_val = float(chi2.sf(stat, df=1))
        method = "chi2 (continuity-corrected)"

    acc_a = float(correct_a.mean())
    acc_b = float(correct_b.mean())
    print(f"\n=== McNemar's Test ({scheme}, n={len(merged)}) ===")
    print(f"  Model A ({exp_a}): acc = {acc_a:.4f}")
    print(f"  Model B ({exp_b}): acc = {acc_b:.4f}  (diff B - A = {acc_b - acc_a:+.4f})")
    print(f"  Contingency: both_right={both_right}, A_only={a_only}, B_only={b_only}, both_wrong={both_wrong}")
    print(f"  Method: {method} | stat={stat:.4f} | p-value={p_val:.6g} "
          f"({'SIGNIFICANT p<0.05' if p_val < 0.05 else 'not significant'})")


def main():
    p = argparse.ArgumentParser(description="Analyze predictions and run McNemar's test.")
    p.add_argument("--exp", default=None, help="experiment name to summarize")
    p.add_argument("--compare", nargs=2, metavar=("EXP_A", "EXP_B"), default=None,
                   help="compare two experiments with McNemar's test")
    p.add_argument("--scheme", default="actor", choices=("actor", "random"))
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    if args.exp:
        summarize_experiment(args.exp, scheme=args.scheme, results_dir=args.results_dir)
    if args.compare:
        summarize_experiment(args.compare[0], scheme=args.scheme, results_dir=args.results_dir)
        summarize_experiment(args.compare[1], scheme=args.scheme, results_dir=args.results_dir)
        mcnemar_test(args.compare[0], args.compare[1], scheme=args.scheme, results_dir=args.results_dir)
    if not args.exp and not args.compare:
        p.print_help()


if __name__ == "__main__":
    main()