"""Preprocessing utilities for financial, network, and disclosure signals."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def build_network_features(edges: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction edges into graph-derived firm-level features."""
    if edges.empty:
        raise ValueError("Transaction edge table is empty.")

    grouped = edges.groupby("firm_id")
    features = grouped.agg(
        transaction_count=("amount", "size"),
        total_transaction_amount=("amount", "sum"),
        avg_transaction_amount=("amount", "mean"),
        max_transaction_amount=("amount", "max"),
        late_payment_rate=("late_payment", "mean"),
        round_amount_rate=("round_amount", "mean"),
        high_risk_partner_rate=("partner_is_high_risk", "mean"),
        unique_partner_count=("partner_id", "nunique"),
    ).reset_index()

    # Concentration: share of total value flowing to the largest counterparty.
    partner_amount = edges.groupby(["firm_id", "partner_id"], as_index=False)["amount"].sum()
    top_partner = partner_amount.groupby("firm_id")["amount"].max()
    total = partner_amount.groupby("firm_id")["amount"].sum()
    concentration = (top_partner / total).rename("top_partner_concentration").reset_index()
    features = features.merge(concentration, on="firm_id", how="left")

    # Partner crowding approximates local network exposure without networkx.
    partner_degree = edges.groupby("partner_id")["firm_id"].nunique().rename("partner_degree")
    e2 = edges.merge(partner_degree, on="partner_id", how="left")
    crowding = e2.groupby("firm_id")["partner_degree"].mean().rename("avg_partner_crowding").reset_index()
    features = features.merge(crowding, on="firm_id", how="left")
    return features


def load_and_merge(data_dir: str | Path) -> pd.DataFrame:
    """Load the three evidence channels and merge into one modeling table."""
    data_dir = Path(data_dir)
    financial = pd.read_csv(data_dir / "financial_signals.csv")
    edges = pd.read_csv(data_dir / "transaction_edges.csv")
    disclosure = pd.read_csv(data_dir / "disclosure_signals.csv")
    network = build_network_features(edges)
    df = financial.merge(network, on="firm_id", how="left").merge(disclosure, on="firm_id", how="left")
    return df.fillna(0)


def modality_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return feature groups used by the evidence-fusion model."""
    label_cols = {"firm_id", "is_fraud"}
    financial_cols = [
        "revenue_growth", "accrual_ratio", "margin_volatility", "cash_conversion_gap",
        "related_party_ratio", "restatement_history", "filing_delay_days", "audit_fee_change",
    ]
    network_cols = [c for c in df.columns if c not in label_cols and c not in financial_cols and not c.endswith("terms")]
    disclosure_cols = [c for c in df.columns if c.endswith("terms") or c in {"positive_tone_ratio", "specificity_score"}]
    return {
        "financial": financial_cols,
        "network": network_cols,
        "disclosure": disclosure_cols,
        "all": financial_cols + network_cols + disclosure_cols,
    }


def prepare_train_test(df: pd.DataFrame, test_size: float = 0.30, random_state: int = 42):
    """Split, scale, and return train/test matrices and metadata."""
    cols = modality_columns(df)
    X = df[cols["all"]]
    y = df["is_fraud"].astype(int)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["firm_id"], test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, y_train, y_test, id_train, id_test, scaler, cols


def get_modality_matrix(X: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Safely select feature columns for a modality."""
    return X[columns].to_numpy(dtype=float)
