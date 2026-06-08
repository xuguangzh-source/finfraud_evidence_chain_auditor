# Methodology

## Objective

The objective is to evaluate whether a lightweight evidence-fusion approach can improve financial fraud detection under a limited investigation budget. The project focuses on firm-level fraud risk rather than building a broad financial compliance platform.

## Data design

The prototype uses synthetic data generated from hidden risk mechanisms. Each firm receives three categories of signals.

### Financial and accounting signals

Examples include revenue growth, accrual ratio, margin volatility, cash conversion gap, related-party ratio, restatement history, filing delay days, and audit fee change. These variables represent accounting-quality and reporting-risk patterns often considered in financial risk analytics.

### Transaction-network signals

The synthetic transaction table links firms to counterparties. Aggregated graph-derived indicators include:

- transaction count,
- total and average transaction amount,
- late-payment rate,
- round-amount rate,
- exposure to high-risk partners,
- top-partner concentration,
- average partner crowding.

The project deliberately computes these features using pandas rather than heavy graph frameworks so the experiment remains easy to run.

### Disclosure-risk signals

The disclosure channel contains simplified counts and scores representing narrative risk indicators, such as internal-control terms, unusual-transaction terms, management-estimate terms, positive tone ratio, and specificity score. These are synthetic stand-ins for text-derived features.

## Baseline method

The baseline model is a class-weighted logistic regression using only accounting and financial-ratio features. This baseline is transparent, fast, and represents a common single-channel tabular risk-scoring approach.

## Improved method

The improved model is an evidence-fusion fraud auditor.

1. Train separate lightweight learners for financial, network, and disclosure evidence.
2. Estimate each modality's validation average precision.
3. Convert validation performance into stable fusion weights.
4. Generate a fused fraud risk score.
5. Search for a cost-sensitive threshold under a fixed audit budget.
6. Produce an evidence chain showing which channel contributed most to each high-risk alert.

This design is inspired by graph-aware and explainable fraud detection research while remaining lightweight enough for a laptop.

## Evaluation

The experiment reports:

- ROC-AUC,
- average precision,
- precision,
- recall,
- F1 score,
- alert rate,
- precision at budget,
- recall at budget,
- cost-sensitive utility.

Budgeted metrics are important because real analysts cannot investigate every flagged case. A model that improves ranking quality under a fixed budget can be more useful than a model that only improves a generic classification metric.

## Reproducibility

The experiment uses fixed random seeds. Running `python experiments/run_experiment.py` regenerates data, trains both models, evaluates results, and saves metrics, evidence-chain outputs, and figures under `outputs/`.
