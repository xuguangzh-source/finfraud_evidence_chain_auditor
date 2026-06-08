"""Improved model: multimodal evidence fusion with budget-aware policy search.

The model is intentionally lightweight. It avoids deep learning frameworks while
capturing the spirit of graph-aware, interpretable, adaptive fraud detection:
- separate learners for financial, network, and disclosure modalities,
- validation-based fusion weights,
- cost-sensitive threshold optimization for audit budget decisions,
- evidence-chain explanations showing which modality drove each alert.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split


@dataclass
class AuditPolicy:
    threshold: float
    expected_utility: float
    precision_at_budget: float
    recall_at_budget: float


class EvidenceFusionFraudAuditor:
    """Multimodal, cost-sensitive fraud risk scorer and audit selector."""

    def __init__(self, random_state: int = 42, audit_budget_rate: float = 0.15):
        self.random_state = random_state
        self.audit_budget_rate = audit_budget_rate
        self.models: dict[str, object] = {}
        self.weights_: dict[str, float] = {}
        self.policy_: AuditPolicy | None = None
        self.modality_columns_: dict[str, list[str]] | None = None

    def _new_model(self, modality: str):
        if modality == "financial":
            return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state)
        if modality == "network":
            return RandomForestClassifier(
                n_estimators=25, max_depth=4, min_samples_leaf=8,
                class_weight="balanced_subsample", random_state=self.random_state, n_jobs=1
            )
        if modality == "disclosure":
            return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state)
        raise ValueError(f"Unknown modality: {modality}")

    @staticmethod
    def _safe_ap(y_true, scores) -> float:
        try:
            return float(average_precision_score(y_true, scores))
        except ValueError:
            return 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series, modality_columns: dict[str, list[str]]):
        """Train modality-specific learners and compute validation fusion weights."""
        self.modality_columns_ = modality_columns
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.random_state
        )

        scores = {}
        for modality in ["financial", "network", "disclosure"]:
            cols = modality_columns[modality]
            model = self._new_model(modality)
            model.fit(X_fit[cols], y_fit)
            self.models[modality] = model
            pred = model.predict_proba(X_val[cols])[:, 1]
            scores[modality] = self._safe_ap(y_val, pred)

        # Convert validation AP to stable weights. A small floor avoids dropping a
        # modality entirely when synthetic validation splits are noisy.
        floor = 0.05
        total = sum(max(v, floor) for v in scores.values())
        self.weights_ = {k: max(v, floor) / total for k, v in scores.items()}
        val_scores = self.predict_proba(X_val)
        self.policy_ = self.optimize_audit_policy(y_val.to_numpy(), val_scores, self.audit_budget_rate)
        return self

    def modality_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return per-modality probabilities for each firm."""
        if self.modality_columns_ is None:
            raise RuntimeError("Model must be fitted first.")
        out = {}
        for modality, model in self.models.items():
            cols = self.modality_columns_[modality]
            out[modality] = model.predict_proba(X[cols])[:, 1]
        return pd.DataFrame(out, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted fusion risk score."""
        scores = self.modality_scores(X)
        fused = np.zeros(len(scores))
        for modality, weight in self.weights_.items():
            fused += weight * scores[modality].to_numpy()
        return fused

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Classify firms using optimized or supplied threshold."""
        if threshold is None:
            threshold = self.policy_.threshold if self.policy_ else 0.5
        return (self.predict_proba(X) >= threshold).astype(int)

    @staticmethod
    def optimize_audit_policy(y_true: np.ndarray, scores: np.ndarray, budget_rate: float = 0.15) -> AuditPolicy:
        """Search thresholds under a limited audit budget.

        Utility rewards true positives and penalizes false positives/false
        negatives. The selected threshold cannot exceed the audit budget rate.
        """
        thresholds = np.linspace(0.05, 0.95, 91)
        best = AuditPolicy(threshold=0.5, expected_utility=-np.inf, precision_at_budget=0.0, recall_at_budget=0.0)
        max_alerts = max(1, int(len(y_true) * budget_rate))
        for t in thresholds:
            alert = (scores >= t).astype(int)
            if alert.sum() == 0 or alert.sum() > max_alerts:
                continue
            tp = int(((alert == 1) & (y_true == 1)).sum())
            fp = int(((alert == 1) & (y_true == 0)).sum())
            fn = int(((alert == 0) & (y_true == 1)).sum())
            utility = 8 * tp - 1.5 * fp - 5 * fn
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            if utility > best.expected_utility:
                best = AuditPolicy(float(t), float(utility), float(precision), float(recall))
        return best

    def evidence_chain(self, X: pd.DataFrame, firm_ids: pd.Series | None = None, top_k: int = 10) -> pd.DataFrame:
        """Create an interpretable evidence chain for top-risk firms."""
        scores = self.modality_scores(X)
        fused = self.predict_proba(X)
        contributions = scores.copy()
        for m in contributions.columns:
            contributions[m] = contributions[m] * self.weights_[m]
        dominant = contributions.idxmax(axis=1)
        result = pd.DataFrame(
            {
                "firm_id": firm_ids.to_numpy() if firm_ids is not None else X.index.astype(str),
                "fused_risk_score": fused,
                "financial_evidence": scores["financial"],
                "network_evidence": scores["network"],
                "disclosure_evidence": scores["disclosure"],
                "dominant_evidence_channel": dominant,
                "audit_alert": self.predict(X),
            },
            index=X.index,
        )
        return result.sort_values("fused_risk_score", ascending=False).head(top_k).reset_index(drop=True)
