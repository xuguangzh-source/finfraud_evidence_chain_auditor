"""Synthetic multimodal financial fraud data generator.

The generator creates a firm-level audit dataset with three evidence channels:
1. financial ratios and accounting quality indicators,
2. transaction-network behavior summarized by customer/supplier links,
3. narrative-disclosure risk phrases represented as lightweight text features.

No real company or user data is used. Labels are generated from hidden risk
mechanisms so the repository can be run and tested on a laptop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class GenerationConfig:
    n_firms: int = 1200
    n_partners: int = 350
    fraud_rate: float = 0.12
    random_state: int = 42


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_financial_table(config: GenerationConfig) -> pd.DataFrame:
    """Generate firm-level financial and accounting quality signals."""
    rng = _rng(config.random_state)
    n = config.n_firms
    latent = rng.normal(0, 1, size=n)
    fraud = (latent + rng.normal(0, 0.65, size=n) > np.quantile(latent, 1 - config.fraud_rate)).astype(int)

    revenue_growth = rng.normal(0.06, 0.12, n) + fraud * rng.normal(0.09, 0.08, n)
    accrual_ratio = rng.normal(0.08, 0.06, n) + fraud * rng.normal(0.055, 0.05, n)
    margin_volatility = rng.gamma(2.2, 0.035, n) + fraud * rng.gamma(1.2, 0.025, n)
    cash_conversion_gap = rng.normal(0.0, 0.12, n) + fraud * rng.normal(0.10, 0.08, n)
    related_party_ratio = np.clip(rng.beta(1.5, 8, n) + fraud * rng.beta(1.1, 9, n), 0, 1)
    restatement_history = rng.binomial(1, np.clip(0.06 + fraud * 0.12, 0, 0.95), n)
    filing_delay_days = rng.poisson(5 + fraud * 4, n)
    audit_fee_change = rng.normal(0.02, 0.15, n) + fraud * rng.normal(0.05, 0.12, n)

    return pd.DataFrame(
        {
            "firm_id": [f"F{i:05d}" for i in range(n)],
            "revenue_growth": revenue_growth,
            "accrual_ratio": accrual_ratio,
            "margin_volatility": margin_volatility,
            "cash_conversion_gap": cash_conversion_gap,
            "related_party_ratio": related_party_ratio,
            "restatement_history": restatement_history,
            "filing_delay_days": filing_delay_days,
            "audit_fee_change": audit_fee_change,
            "is_fraud": fraud,
        }
    )


def generate_transaction_edges(financial: pd.DataFrame, config: GenerationConfig) -> pd.DataFrame:
    """Create synthetic transaction edges between firms and counterparties."""
    rng = _rng(config.random_state + 7)
    rows = []
    partner_ids = [f"P{i:04d}" for i in range(config.n_partners)]
    risky_partners = set(rng.choice(partner_ids, size=max(20, config.n_partners // 12), replace=False))

    for row in financial.itertuples(index=False):
        fraud = int(row.is_fraud)
        degree = int(rng.poisson(10 + fraud * 3) + 2)
        concentration = 0.30 + 0.12 * fraud
        for _ in range(degree):
            if rng.random() < concentration:
                partner = rng.choice(list(risky_partners))
            else:
                partner = rng.choice(partner_ids)
            amount = rng.lognormal(mean=10.2 + 0.15 * fraud, sigma=0.75)
            late_payment = rng.binomial(1, min(0.08 + fraud * 0.09, 0.85))
            round_amount = rng.binomial(1, min(0.04 + fraud * 0.08, 0.70))
            rows.append(
                {
                    "firm_id": row.firm_id,
                    "partner_id": partner,
                    "amount": amount,
                    "late_payment": late_payment,
                    "round_amount": round_amount,
                    "partner_is_high_risk": int(partner in risky_partners),
                }
            )
    return pd.DataFrame(rows)


def generate_disclosure_signals(financial: pd.DataFrame, config: GenerationConfig) -> pd.DataFrame:
    """Generate simple narrative-disclosure risk indicators.

    These are not real filings. They mimic counts of phrases that analysts might
    extract from public filings or management discussion sections.
    """
    rng = _rng(config.random_state + 13)
    rows = []
    for row in financial.itertuples(index=False):
        fraud = int(row.is_fraud)
        rows.append(
            {
                "firm_id": row.firm_id,
                "going_concern_terms": rng.poisson(0.35 + fraud * 0.45),
                "internal_control_terms": rng.poisson(0.6 + fraud * 0.7),
                "unusual_transaction_terms": rng.poisson(0.5 + fraud * 0.85),
                "management_estimate_terms": rng.poisson(1.0 + fraud * 0.35),
                "positive_tone_ratio": np.clip(rng.normal(0.55 - fraud * 0.06, 0.12), 0, 1),
                "specificity_score": np.clip(rng.normal(0.62 - fraud * 0.08, 0.15), 0, 1),
            }
        )
    return pd.DataFrame(rows)


def generate_dataset(output_dir: str | Path = "data", config: GenerationConfig | None = None) -> dict[str, Path]:
    """Generate and save all synthetic data files."""
    config = config or GenerationConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    financial = generate_financial_table(config)
    edges = generate_transaction_edges(financial, config)
    disclosure = generate_disclosure_signals(financial, config)

    paths = {
        "financial": output_dir / "financial_signals.csv",
        "edges": output_dir / "transaction_edges.csv",
        "disclosure": output_dir / "disclosure_signals.csv",
    }
    financial.to_csv(paths["financial"], index=False)
    edges.to_csv(paths["edges"], index=False)
    disclosure.to_csv(paths["disclosure"], index=False)
    return paths


if __name__ == "__main__":
    generate_dataset()
