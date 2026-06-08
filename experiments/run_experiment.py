"""Run the full reproducible experiment.

Usage from repository root:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_generator import GenerationConfig, generate_dataset
from src.preprocessing import load_and_merge, prepare_train_test
from src.baseline import BaselineLogisticFraudDetector
from src.model import EvidenceFusionFraudAuditor
from src.evaluation import compare_models
from src.visualization import plot_metric_comparison, plot_curves


def main() -> None:
    output_dir = ROOT / "outputs"
    data_dir = output_dir / "data"
    figure_dir = output_dir / "figures"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic multimodal fraud dataset...")
    generate_dataset(data_dir, GenerationConfig(n_firms=700, n_partners=220, fraud_rate=0.12, random_state=42))

    print("Preparing features...")
    df = load_and_merge(data_dir)
    X_train, X_test, y_train, y_test, id_train, id_test, scaler, cols = prepare_train_test(df)

    print("Training baseline logistic regression...")
    baseline = BaselineLogisticFraudDetector(random_state=42).fit(X_train[cols["financial"]], y_train)
    baseline_scores = baseline.predict_proba(X_test[cols["financial"]])

    print("Training improved evidence-fusion fraud auditor...")
    improved = EvidenceFusionFraudAuditor(random_state=42, audit_budget_rate=0.15).fit(X_train, y_train, cols)
    improved_scores = improved.predict_proba(X_test)
    threshold = improved.policy_.threshold

    print("Evaluating models...")
    metrics = compare_models(y_test, baseline_scores, improved_scores, threshold, budget_rate=0.15)
    metrics_path = output_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    evidence = improved.evidence_chain(X_test, firm_ids=id_test, top_k=15)
    evidence_path = output_dir / "top_risk_evidence_chain.csv"
    evidence.to_csv(evidence_path, index=False)

    plot_metric_comparison(metrics, figure_dir / "metric_comparison.png")
    plot_curves(y_test, baseline_scores, improved_scores, figure_dir)

    print("\n=== Model comparison ===")
    print(metrics.round(4).to_string(index=False))
    print("\n=== Fusion weights ===")
    print({k: round(v, 4) for k, v in improved.weights_.items()})
    print("\n=== Optimized audit policy ===")
    print(improved.policy_)
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved top-risk evidence chain to: {evidence_path}")
    print(f"Saved figures under: {figure_dir}")


if __name__ == "__main__":
    main()
