"""Visualization functions for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_metric_comparison(metrics: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a bar chart comparing key model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = metrics.set_index("model")[["roc_auc", "average_precision", "precision_at_budget", "recall_at_budget"]]
    ax = selected.T.plot(kind="bar", figsize=(9, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Evidence-Fusion Fraud Auditor")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_curves(y_true, baseline_scores, improved_scores, output_dir: str | Path) -> list[Path]:
    """Save ROC and precision-recall curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    roc_path = output_dir / "roc_curve.png"
    pr_path = output_dir / "precision_recall_curve.png"

    ax = plt.gca()
    RocCurveDisplay.from_predictions(y_true, baseline_scores, name="Baseline", ax=ax)
    RocCurveDisplay.from_predictions(y_true, improved_scores, name="Evidence fusion", ax=ax)
    ax.set_title("ROC Curve")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=160)
    plt.close()

    ax = plt.gca()
    PrecisionRecallDisplay.from_predictions(y_true, baseline_scores, name="Baseline", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_true, improved_scores, name="Evidence fusion", ax=ax)
    ax.set_title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(pr_path, dpi=160)
    plt.close()
    return [roc_path, pr_path]
