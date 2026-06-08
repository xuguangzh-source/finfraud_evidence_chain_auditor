from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_generator import GenerationConfig, generate_financial_table, generate_transaction_edges, generate_disclosure_signals
from src.preprocessing import build_network_features, modality_columns
from src.model import EvidenceFusionFraudAuditor


def test_generator_shapes():
    config = GenerationConfig(n_firms=80, n_partners=30, fraud_rate=0.15, random_state=123)
    financial = generate_financial_table(config)
    edges = generate_transaction_edges(financial, config)
    disclosure = generate_disclosure_signals(financial, config)
    assert len(financial) == 80
    assert len(disclosure) == 80
    assert edges["firm_id"].nunique() == 80
    assert set(financial["is_fraud"].unique()).issubset({0, 1})


def test_network_features_have_expected_columns():
    config = GenerationConfig(n_firms=50, n_partners=20, random_state=8)
    financial = generate_financial_table(config)
    edges = generate_transaction_edges(financial, config)
    network = build_network_features(edges)
    assert "top_partner_concentration" in network.columns
    assert "avg_partner_crowding" in network.columns
    assert network["firm_id"].nunique() == 50


def test_policy_optimizer_returns_valid_threshold():
    y = [0, 1, 0, 1, 1, 0]
    scores = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3]
    policy = EvidenceFusionFraudAuditor.optimize_audit_policy(y, scores, budget_rate=0.5)
    assert 0.05 <= policy.threshold <= 0.95
    assert policy.precision_at_budget >= 0
