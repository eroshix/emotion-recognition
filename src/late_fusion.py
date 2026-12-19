"""Late fusion (probability averaging) of a video-only and an audio-only experiment.

Combines per-clip softmax probabilities from results/<video_exp>/<fold>/predictions.csv
and results/<audio_exp>/<fold>/predictions.csv and saves the fused predictions and metrics
in the exact same results/<out_exp>/<fold>/ format used by src/train.py.

Usage (from the repository root, with .venv active):
    python src/late_fusion.py --video-exp pretrained_r2plus1d18_112_aug --audio-exp audio_resnet18_pretrained --out-exp av_late_fusion_r2plus1d_audio
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import EMOTIONS, REPO_ROOT
from train import classification_metrics, expand_folds, git_commit

PROB_COLS = [f"p_{e}" for e in EMOTIONS]


def fuse_fold(video_dir, audio_dir, out_dir, alpha, config):
    v_df = pd.read_csv(video_dir / "predictions.csv")
    a_df = pd.read_csv(audio_dir / "predictions.csv")

    merged = v_df.merge(a_df, on="performance_id", suffixes=("_v", "_a"))
    assert len(merged) == len(v_df) == len(a_df), "Clip count mismatch between video and audio."
    assert (merged["true_v"] == merged["true_a"]).all(), "True labels mismatch."

    p_v = merged[[f"{c}_v" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    p_a = merged[[f"{c}_a" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    probs = alpha * p_v + (1.0 - alpha) * p_a
    probs = probs / probs.sum(axis=1, keepdims=True)

    y_true = merged["true_v"].to_numpy(dtype=int)
    y_pred = probs.argmax(axis=1)

    metrics = classification_metrics(y_true, y_pred)
    metrics["n_test"] = int(len(y_true))

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"performance_id": merged["performance_id"], "true": y_true, "pred": y_pred})
    for k, name in enumerate(EMOTIONS):
        table[f"p_{name}"] = probs[:, k].round(5)
    table.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser(description="Probability-level late fusion of video and audio models.")
    p.add_argument("--video-exp", required=True)
    p.add_argument("--audio-exp", required=True)
    p.add_argument("--out-exp", required=True)
    p.add_argument("--folds", default="actor", help="actor | random | comma separated fold names")
    p.add_argument("--alpha", type=float, default=0.5, help="weight for video probs (audio gets 1 - alpha)")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    summary = []
    for fold in expand_folds(args.folds):
        config = {
            "method": "late_fusion_prob_average",
            "video_exp": args.video_exp,
            "audio_exp": args.audio_exp,
            "alpha_video": args.alpha,
            "alpha_audio": round(1.0 - args.alpha, 6),
            "fold": fold,
            "git_commit": git_commit(),
        }
        metrics = fuse_fold(
            results_dir / args.video_exp / fold,
            results_dir / args.audio_exp / fold,
            results_dir / args.out_exp / fold,
            alpha=args.alpha,
            config=config,
        )
        summary.append({"fold": fold, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})

    table = pd.DataFrame(summary)
    print(f"\n=== {args.out_exp} summary ===\n{table.round(4).to_string(index=False)}")
    if len(table) > 1:
        print(
            f"mean accuracy {table.accuracy.mean():.4f} +- {table.accuracy.std():.4f}, "
            f"mean macro-F1 {table.macro_f1.mean():.4f} +- {table.macro_f1.std():.4f}"
        )


if __name__ == "__main__":
    main()