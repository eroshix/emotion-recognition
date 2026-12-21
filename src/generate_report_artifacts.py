"""Generate all final report tables (summary, McNemar) and 300-DPI figures.

Reads all completed experiments from results/<exp>/<scheme>_fold1..4/predictions.csv
and writes outputs to results/analysis/.

Usage (from the repository root, with .venv active):
    python src/generate_report_artifacts.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from dataset import EMOTIONS, REPO_ROOT
from eval_analysis import EMOTIONS_7, compute_metrics, load_experiment_predictions, map_to_7_classes

RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = RESULTS_DIR / "analysis"
FIG_DIR = OUT_DIR / "figures"

# Pretty display names for figures
DISPLAY_NAMES = {
    "scratch_late_fusion_aug": "Late Fusion (Scratch, Aug)",
    "scratch_c3d_aug": "3D CNN (Scratch, Aug)",
    "scratch_early_fusion": "Early Fusion (Scratch)",
    "scratch_cnn_lstm_aug": "CNN-LSTM (Scratch, Aug)",
    "scratch_early_fusion_aug": "Early Fusion (Scratch, Aug)",
    "pretrained_resnet18_mean_112_aug": "ResNet18+Mean (112, Aug)",
    "pretrained_resnet18_mean_224": "ResNet18+Mean (224, No-Aug)",
    "pretrained_resnet18_mean_224_aug": "ResNet18+Mean (224, Aug)",
    "pretrained_resnet18_gru_224_aug": "ResNet18+BiGRU (224, Aug)",
    "pretrained_r2plus1d18_112_aug": "R(2+1)D-18 (112, Aug)",
    "audio_cnn_scratch": "Audio 2D CNN (Scratch)",
    "audio_resnet18_pretrained": "Audio ResNet18 (Pretrained)",
    "av_late_fusion_r2plus1d_audio": "AV Late Fusion (R(2+1)D+Audio)",
    "av_resnet18_fusion": "AV Feature Fusion (ResNet18)",
}

# Pairs for McNemar's test: (label, exp_a, scheme_a, exp_b, scheme_b)
MCNEMAR_PAIRS = [
    # 1. Actor-independent vs. Random clip split
    ("Split: Early Fusion (actor vs random)", "scratch_early_fusion", "actor", "scratch_early_fusion", "random"),
    ("Split: Early Fusion Aug (actor vs random)", "scratch_early_fusion_aug", "actor", "scratch_early_fusion_aug", "random"),
    ("Split: R(2+1)D-18 (actor vs random)", "pretrained_r2plus1d18_112_aug", "actor", "pretrained_r2plus1d18_112_aug", "random"),
    # 2. Scratch augmentation effect
    ("Scratch Aug (actor): Early Fusion", "scratch_early_fusion", "actor", "scratch_early_fusion_aug", "actor"),
    ("Scratch Aug (random): Early Fusion", "scratch_early_fusion", "random", "scratch_early_fusion_aug", "random"),
    # 3. Scratch vs. Pretrained Video
    ("Scratch vs Pretrained: EarlyFusion vs ResNet18", "scratch_early_fusion_aug", "actor", "pretrained_resnet18_mean_224_aug", "actor"),
    ("Scratch vs Pretrained: EarlyFusion vs R(2+1)D", "scratch_early_fusion_aug", "actor", "pretrained_r2plus1d18_112_aug", "actor"),
    # 4. Pretrained Video Ablations
    ("Video Aug: ResNet18 224 (no-aug vs aug)", "pretrained_resnet18_mean_224", "actor", "pretrained_resnet18_mean_224_aug", "actor"),
    ("Video Res: ResNet18 (112 vs 224)", "pretrained_resnet18_mean_112_aug", "actor", "pretrained_resnet18_mean_224_aug", "actor"),
    ("Video Backbone: ResNet18-224 vs R(2+1)D-112", "pretrained_resnet18_mean_224_aug", "actor", "pretrained_r2plus1d18_112_aug", "actor"),
    # 5. Audio Scratch vs. Pretrained
    ("Audio: Scratch CNN vs Pretrained ResNet18", "audio_cnn_scratch", "actor", "audio_resnet18_pretrained", "actor"),
    # 6. Modalities & Audio-Visual Fusion
    ("Modality: Best Video vs Best Audio", "pretrained_r2plus1d18_112_aug", "actor", "audio_resnet18_pretrained", "actor"),
    ("Fusion: Best Video vs AV Late Fusion", "pretrained_r2plus1d18_112_aug", "actor", "av_late_fusion_r2plus1d_audio", "actor"),
    ("Fusion: Best Audio vs AV Late Fusion", "audio_resnet18_pretrained", "actor", "av_late_fusion_r2plus1d_audio", "actor"),
    ("Fusion: Best Video vs AV Feature Fusion", "pretrained_r2plus1d18_112_aug", "actor", "av_resnet18_fusion", "actor"),
    ("Fusion: Best Audio vs AV Feature Fusion", "audio_resnet18_pretrained", "actor", "av_resnet18_fusion", "actor"),
    ("Fusion: AV Late vs AV Feature Fusion", "av_late_fusion_r2plus1d_audio", "actor", "av_resnet18_fusion", "actor"),
]


def discover_experiments():
    """Find all (exp, scheme) pairs that have all 4 fold predictions.csv files."""
    found = []
    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir() or d.name == "analysis":
            continue
        for scheme in ("actor", "random"):
            if all((d / f"{scheme}_fold{k}" / "predictions.csv").exists() for k in range(1, 5)):
                found.append((d.name, scheme))
    return found


def build_summary_table(experiments):
    rows = []
    for exp, scheme in experiments:
        df = load_experiment_predictions(exp, scheme=scheme, results_dir=RESULTS_DIR)
        fold_accs, fold_f1s = [], []
        for k in range(1, 5):
            sub = df[df["fold"] == f"{scheme}_fold{k}"]
            m = compute_metrics(sub["true"], sub["pred"], EMOTIONS)
            fold_accs.append(m["accuracy"])
            fold_f1s.append(m["macro_f1"])

        m8 = compute_metrics(df["true"], df["pred"], EMOTIONS)
        y7_true, y7_pred = map_to_7_classes(df)
        m7 = compute_metrics(y7_true, y7_pred, EMOTIONS_7)

        row = {
            "exp": exp,
            "scheme": scheme,
            "acc_mean": round(float(np.mean(fold_accs)), 4),
            "acc_std": round(float(np.std(fold_accs, ddof=1)), 4),
            "f1_mean": round(float(np.mean(fold_f1s)), 4),
            "f1_std": round(float(np.std(fold_f1s, ddof=1)), 4),
            "acc_7class": round(m7["accuracy"], 4),
            "f1_7class": round(m7["macro_f1"], 4),
        }
        for emo in EMOTIONS:
            row[f"f1_{emo}"] = round(m8["per_class_f1"][emo], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def run_mcnemar_pair(exp_a, scheme_a, exp_b, scheme_b):
    df_a = load_experiment_predictions(exp_a, scheme=scheme_a, results_dir=RESULTS_DIR)
    df_b = load_experiment_predictions(exp_b, scheme=scheme_b, results_dir=RESULTS_DIR)
    merged = df_a[["performance_id", "true", "pred"]].merge(
        df_b[["performance_id", "true", "pred"]], on="performance_id", suffixes=("_a", "_b")
    )
    assert len(merged) == 1440 and (merged["true_a"] == merged["true_b"]).all()

    ca = merged["pred_a"] == merged["true_a"]
    cb = merged["pred_b"] == merged["true_b"]
    both_right = int((ca & cb).sum())
    a_only = int((ca & ~cb).sum())
    b_only = int((~ca & cb).sum())
    both_wrong = int((~ca & ~cb).sum())

    n_disc = a_only + b_only
    if n_disc == 0:
        stat, p_val = 0.0, 1.0
    elif n_disc < 25:
        stat = float(min(a_only, b_only))
        p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue)
    else:
        stat = float((abs(a_only - b_only) - 1) ** 2 / n_disc)
        p_val = float(chi2.sf(stat, df=1))

    return {
        "acc_a": round(float(ca.mean()), 4),
        "acc_b": round(float(cb.mean()), 4),
        "diff_b_minus_a": round(float(cb.mean() - ca.mean()), 4),
        "both_right": both_right,
        "a_only": a_only,
        "b_only": b_only,
        "both_wrong": both_wrong,
        "chi2_stat": round(stat, 4),
        "p_value": p_val,
        "significant_005": p_val < 0.05,
    }


def build_mcnemar_table(available):
    avail_set = set(available)
    rows = []
    for label, exp_a, sch_a, exp_b, sch_b in MCNEMAR_PAIRS:
        if (exp_a, sch_a) not in avail_set or (exp_b, sch_b) not in avail_set:
            print(f"  [skip] {label}: missing ({exp_a}, {sch_a}) or ({exp_b}, {sch_b})")
            continue
        res = run_mcnemar_pair(exp_a, sch_a, exp_b, sch_b)
        rows.append({
            "comparison": label,
            "model_a": f"{exp_a} ({sch_a})",
            "model_b": f"{exp_b} ({sch_b})",
            **res,
        })
    return pd.DataFrame(rows)


def plot_actor_vs_random(summary_df):
    exps = ["scratch_early_fusion", "scratch_early_fusion_aug", "pretrained_r2plus1d18_112_aug"]
    exps = [e for e in exps if ((summary_df["exp"] == e) & (summary_df["scheme"] == "random")).any()]
    if not exps:
        return

    actor_vals, actor_errs, rand_vals, rand_errs, labels = [], [], [], [], []
    for e in exps:
        ra = summary_df[(summary_df["exp"] == e) & (summary_df["scheme"] == "actor")].iloc[0]
        rr = summary_df[(summary_df["exp"] == e) & (summary_df["scheme"] == "random")].iloc[0]
        actor_vals.append(ra["acc_mean"] * 100)
        actor_errs.append(ra["acc_std"] * 100)
        rand_vals.append(rr["acc_mean"] * 100)
        rand_errs.append(rr["acc_std"] * 100)
        labels.append(DISPLAY_NAMES.get(e, e))

    x = np.arange(len(exps))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - w / 2, actor_vals, w, yerr=actor_errs, capsize=4, label="Actor-Independent", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, rand_vals, w, yerr=rand_errs, capsize=4, label="Random Clip Split", color="#dd6b20")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Actor-Independent vs. Random Clip Split (4-Fold Mean ± SD)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 108)
    ax.axhline(12.5, color="gray", linestyle="--", linewidth=1, label="Chance (12.5%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_actor_vs_random.png", dpi=300)
    plt.close(fig)


def plot_all_actor_models(summary_df):
    df = summary_df[summary_df["scheme"] == "actor"].copy()
    df = df.sort_values("acc_mean", ascending=True)

    def color_for(exp):
        if exp.startswith("scratch_"):
            return "#718096"
        if exp.startswith("pretrained_"):
            return "#2b6cb0"
        if exp.startswith("audio_"):
            return "#2f855a"
        return "#b83280"

    colors = [color_for(e) for e in df["exp"]]
    labels = [DISPLAY_NAMES.get(e, e) for e in df["exp"]]
    vals = df["acc_mean"].to_numpy() * 100
    errs = df["acc_std"].to_numpy() * 100

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    y = np.arange(len(df))
    ax.barh(y, vals, xerr=errs, capsize=3, color=colors, alpha=0.9)
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 1.0, i, f"{v:.1f}%", va="center", fontsize=8.5)

    ax.axvline(12.5, color="black", linestyle="--", linewidth=1, label="Chance (12.5%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("8-Class Accuracy (%) — 4-Fold Actor-Independent Mean ± SD")
    ax.set_title("Actor-Independent Emotion Recognition Across All Models")
    ax.set_xlim(0, 90)
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    handles = [
        Patch(color="#718096", label="Video (Scratch)"),
        Patch(color="#2b6cb0", label="Video (Pretrained)"),
        Patch(color="#2f855a", label="Audio-Only"),
        Patch(color="#b83280", label="Audio-Visual Fusion"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_model_comparison.png", dpi=300)
    plt.close(fig)


def plot_per_class_f1(summary_df):
    targets = [
        ("pretrained_r2plus1d18_112_aug", "Video: R(2+1)D-18", "#2b6cb0"),
        ("audio_resnet18_pretrained", "Audio: ResNet18", "#2f855a"),
        ("av_late_fusion_r2plus1d_audio", "AV Late Fusion", "#dd6b20"),
        ("av_resnet18_fusion", "AV Feature Fusion", "#b83280"),
    ]
    x = np.arange(len(EMOTIONS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for idx, (exp, label, color) in enumerate(targets):
        sub = summary_df[(summary_df["exp"] == exp) & (summary_df["scheme"] == "actor")]
        if sub.empty:
            continue
        vals = [sub.iloc[0][f"f1_{e}"] * 100 for e in EMOTIONS]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=label, color=color)

    ax.set_ylabel("Per-Class F1 (%)")
    ax.set_title("Per-Class F1 Comparison Across Modalities (Actor-Independent, n=1440)")
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in EMOTIONS], fontsize=9)
    ax.set_ylim(0, 95)
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_per_class_f1.png", dpi=300)
    plt.close(fig)


def plot_confusion_matrices():
    models = [
        ("pretrained_r2plus1d18_112_aug", "Video-Only: R(2+1)D-18 (62.1%)"),
        ("audio_resnet18_pretrained", "Audio-Only: ResNet18 (61.5%)"),
        ("av_resnet18_fusion", "AV Feature Fusion (74.2%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    short = ["Neu", "Cal", "Hap", "Sad", "Ang", "Fea", "Dis", "Sur"]

    for ax, (exp, title) in zip(axes, models):
        df = load_experiment_predictions(exp, scheme="actor", results_dir=RESULTS_DIR)
        cm = compute_metrics(df["true"], df["pred"], EMOTIONS)["confusion_matrix"].astype(float)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(short, fontsize=8, rotation=45)
        ax.set_yticklabels(short, fontsize=8)
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True")

        for i in range(8):
            for j in range(8):
                val = cm_pct[i, j]
                color = "white" if val > 50 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_confusion_matrices.png", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    experiments = discover_experiments()
    print(f"Found {len(experiments)} completed 4-fold experiments.")

    summary_df = build_summary_table(experiments)
    summary_df.to_csv(OUT_DIR / "summary_all_models.csv", index=False)
    print("\n=== ALL MODELS SUMMARY ===")
    print(summary_df[["exp", "scheme", "acc_mean", "acc_std", "f1_mean", "acc_7class"]].to_string(index=False))

    mcnemar_df = build_mcnemar_table(experiments)
    mcnemar_df.to_csv(OUT_DIR / "mcnemar_table.csv", index=False)
    print("\n=== MCNEMAR'S TEST TABLE ===")
    print(mcnemar_df[["comparison", "acc_a", "acc_b", "diff_b_minus_a", "chi2_stat", "p_value", "significant_005"]].to_string(index=False))

    plot_actor_vs_random(summary_df)
    plot_all_actor_models(summary_df)
    plot_per_class_f1(summary_df)
    plot_confusion_matrices()
    print(f"\nSaved tables and 4 figures to {OUT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()