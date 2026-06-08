"""Baseline fraud detection model."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class BaselineLogisticFraudDetector:
    """A transparent baseline using all features in one logistic regression."""

    def __init__(self, random_state: int = 42):
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)
