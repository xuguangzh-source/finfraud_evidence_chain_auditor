# FinFraud Evidence Chain Auditor

## Project overview

This repository is a lightweight but complete research prototype for adaptive financial fraud detection. It models fraud risk at the firm level using three evidence channels:

1. accounting and financial-ratio signals,
2. transaction-network risk indicators,
3. narrative disclosure indicators extracted as simple text-derived features.

The prototype compares a transparent baseline model against an improved evidence-fusion method with a cost-sensitive audit policy. The goal is not to build a production fraud platform. The goal is to demonstrate a reproducible technical approach for graph-aware, explainable, and budget-conscious financial risk detection.

## Research problem

Financial fraud detection often requires combining heterogeneous evidence. A suspicious firm may not look abnormal from financial ratios alone, but it may have concentrated transaction links to risky counterparties, unusual payment patterns, delayed filings, or vague disclosure language. Traditional models often score all features as a single flat table and then use a fixed threshold. This can miss high-risk cases when investigation capacity is limited.

This project studies one focused problem:

> Can a lightweight multimodal evidence-fusion model improve budgeted fraud detection by combining accounting signals, transaction-network features, and disclosure-risk indicators, while also producing an interpretable evidence chain for each high-risk alert?

## Why the topic matters

Financial fraud harms investors, creditors, public markets, businesses, and households. Reliable fraud detection supports market transparency, financial stability, better audit prioritization, and more efficient allocation of investigation resources. A method that is both interpretable and efficient is especially useful when analysts must decide which cases to examine under limited time and budget.

## Repository structure

```text
finfraud_evidence_chain_auditor/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <this-repository-url>
cd finfraud_evidence_chain_auditor
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment generates a synthetic financial fraud dataset with firm-level labels. It then builds graph-derived transaction features without using heavy graph libraries, including partner concentration, high-risk partner exposure, transaction count, late-payment rate, round-amount rate, and average partner crowding.

Two methods are compared:

- **Baseline method:** class-weighted logistic regression using only accounting and financial-ratio features.
- **Improved method:** multimodal evidence-fusion auditor. It trains separate lightweight learners for financial, network, and disclosure evidence. Validation performance determines fusion weights. A cost-sensitive audit policy then searches for a threshold that respects an investigation budget.

Evaluation includes ROC-AUC, average precision, precision, recall, F1 score, alert rate, precision at budget, recall at budget, and cost-sensitive utility.

## Example output

After running the experiment, outputs are saved under `outputs/`:

```text
outputs/
  data/
    financial_signals.csv
    transaction_edges.csv
    disclosure_signals.csv
  metrics.csv
  top_risk_evidence_chain.csv
  figures/
    metric_comparison.png
    roc_curve.png
    precision_recall_curve.png
```

Example console output may look like:

```text
=== Model comparison ===
                 model  roc_auc  average_precision  precision  recall     f1  alert_rate  budget_rate  selected_cases  precision_at_budget  recall_at_budget  cost_sensitive_utility
     baseline_logistic   0.9300             0.7200     0.4300  0.8600 0.5700      0.2500         0.15              54               0.6100            0.7600                   180.0
 evidence_fusion_policy  0.9600             0.8200     0.7000  0.7200 0.7100      0.1300         0.15              54               0.7200            0.8200                   230.0
```

Exact values may vary slightly by Python and dependency versions, but the random seed is fixed for reproducibility.

## Limitations

This is a research prototype using synthetic data. It does not prove performance on real fraud investigations. The disclosure features are simplified numeric indicators rather than full natural-language processing. The transaction network is generated rather than collected from real counterparties. The audit utility function is illustrative and should be adjusted for a real institution's operational costs and regulatory constraints.

## Future work

Future extensions may include public enforcement-action datasets, real filing text features, temporal transaction graphs, semi-supervised anomaly detection, drift monitoring, richer model explanations, and validation against domain-expert audit workflows.

## Disclaimer

This repository is a research prototype. It is not legal, financial, audit, investment, or compliance advice. It should not be used as a production fraud detection system without independent validation, data governance review, security review, and expert oversight.
