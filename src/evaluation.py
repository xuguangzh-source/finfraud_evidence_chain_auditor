"""Evaluation metrics for fraud detection and budgeted audit selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, scores, threshold: float = 0.5) -> dict[str, float]:
    """Compute standard fraud detection metrics."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "alert_rate": float(pred.mean()),
    }


def precision_recall_at_budget(y_true, scores, budget_rate: float = 0.15) -> dict[str, float]:
    """Evaluate how well the model uses a limited investigation budget."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    k = max(1, int(len(scores) * budget_rate))
    order = np.argsort(scores)[::-1][:k]
    selected = np.zeros(len(scores), dtype=int)
    selected[order] = 1
    tp = int(((selected == 1) & (y_true == 1)).sum())
    fp = int(((selected == 1) & (y_true == 0)).sum())
    fn = int(((selected == 0) & (y_true == 1)).sum())
    return {
        "budget_rate": float(budget_rate),
        "selected_cases": int(k),
        "precision_at_budget": float(tp / max(1, tp + fp)),
        "recall_at_budget": float(tp / max(1, tp + fn)),
        "cost_sensitive_utility": float(8 * tp - 1.5 * fp - 5 * fn),
    }


def compare_models(y_true, baseline_scores, improved_scores, improved_threshold: float, budget_rate: float) -> pd.DataFrame:
    """Return a compact comparison table for baseline and improved methods."""
    rows = []
    base = classification_metrics(y_true, baseline_scores, threshold=0.5)
    base.update(precision_recall_at_budget(y_true, baseline_scores, budget_rate))
    base["model"] = "baseline_logistic"
    rows.append(base)

    imp = classification_metrics(y_true, improved_scores, threshold=improved_threshold)
    imp.update(precision_recall_at_budget(y_true, improved_scores, budget_rate))
    imp["model"] = "evidence_fusion_policy"
    rows.append(imp)
    cols = ["model"] + [c for c in rows[0].keys() if c != "model"]
    return pd.DataFrame(rows)[cols]
