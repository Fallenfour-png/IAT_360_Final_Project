"""Shared helpers for the skincare review outcome classifier."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"

LABELS = ["worked_well", "no_effect", "caused_reaction", "mixed", "no_outcome"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def load_splits():
    """Return (train, val, test) DataFrames with text, label and label_id columns."""
    out = []
    for name in ("train", "val", "test"):
        df = pd.read_csv(SPLITS / f"{name}.csv")
        df["label_id"] = df["label"].map(LABEL2ID)
        out.append(df)
    return tuple(out)


def scores(y_true, y_pred):
    """Accuracy, macro-F1 and per-class F1 for integer label ids."""
    per_class = f1_score(y_true, y_pred, labels=range(len(LABELS)), average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        **{f"f1_{label}": float(f) for label, f in zip(LABELS, per_class)},
    }


def report(y_true, y_pred):
    return classification_report(y_true, y_pred, labels=range(len(LABELS)),
                                 target_names=LABELS, digits=3, zero_division=0)


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def confidence_sweep(y_true, probs, thresholds=None):
    """Macro-F1 and coverage when the model abstains below each confidence threshold.

    Coverage is the share of reviews the model keeps (max softmax prob >= threshold);
    macro-F1 is computed on the kept reviews only.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 0.96, 0.05), 2)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    rows = []
    for t in thresholds:
        keep = conf >= t
        f1 = f1_score(y_true[keep], pred[keep], average="macro", zero_division=0) if keep.any() else np.nan
        rows.append({"threshold": float(t), "coverage": keep.mean(), "macro_f1": f1, "n_kept": int(keep.sum())})
    return pd.DataFrame(rows)


def pick_threshold(sweep, min_coverage=0.8):
    """Highest-F1 threshold that still keeps at least `min_coverage` of reviews."""
    ok = sweep[sweep["coverage"] >= min_coverage]
    return float(ok.loc[ok["macro_f1"].idxmax(), "threshold"])


def plot_confidence_curve(sweeps, chosen, path):
    """sweeps: {"val": df, "test": df}; plots macro-F1 and coverage against threshold."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {"val": "--", "test": "-"}
    for name, df in sweeps.items():
        ax.plot(df["threshold"], df["macro_f1"], styles.get(name, "-"), color="C0", label=f"macro-F1 ({name})")
        ax.plot(df["threshold"], df["coverage"], styles.get(name, "-"), color="C1", label=f"coverage ({name})")
    ax.axvline(chosen, color="grey", lw=1)
    ax.text(chosen, 0.02, f" chosen on val = {chosen:.2f}", color="grey")
    ax.set_xlabel("confidence threshold (max softmax probability)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.set_title("F1-confidence curve: abstain below threshold")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig
