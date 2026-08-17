"""Shared test fixtures for the investigation system.

Provides mock model components, a fake transaction repository, and
helper factories so tests never need real artifacts or LLM calls.
"""

from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# Fake model components

def _make_fake_features(n_transactions: int = 5, n_features: int = 3):
    """Create a small repeatable feature matrix."""
    rng = np.random.RandomState(42)
    return pd.DataFrame(
        rng.rand(n_transactions, n_features).astype("float32"),
        columns=[f"feat_{i}" for i in range(n_features)],
    )


def _make_fake_predictions(n_transactions: int = 5):
    """Create test_predictions with pre-computed scores."""
    return pd.DataFrame({
        "From_Account": ["ACCT_001"] * n_transactions,
        "score": [0.1, 0.2, 0.85, 0.3, 0.15],
        "sar_label": [0, 0, 1, 0, 0],
    })


@dataclass
class FakeModelComponents:
    model: object
    feature_names: list
    metadata: dict
    explainer: object
    threshold: float
    predictions: pd.DataFrame
    features: pd.DataFrame


@pytest.fixture
def fake_components():
    """Return a FakeModelComponents with a mock model and explainer."""
    n_txns = 5
    n_feats = 3
    features = _make_fake_features(n_txns, n_feats)
    predictions = _make_fake_predictions(n_txns)

    # Mock model
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.15, 0.85],
        [0.7, 0.3],
        [0.85, 0.15],
    ])

    # Mock SHAP explainer
    mock_explainer = MagicMock()

    class FakeShapExplanation:
        def __init__(self, n, n_feats):
            self.values = np.array([[0.2, -0.1, 0.05]] * n)
            self.data = np.array([[1.0, 2.0, 3.0]] * n)
            self.base_values = np.array([0.3] * n)

        def __getitem__(self, idx):
            obj = MagicMock()
            obj.values = self.values[idx]
            obj.data = self.data[idx]
            obj.base_values = float(self.base_values[idx])
            return obj

    mock_explainer.return_value = FakeShapExplanation(n_txns, n_feats)

    return FakeModelComponents(
        model=mock_model,
        feature_names=[f"feat_{i}" for i in range(n_feats)],
        metadata={"model_name": "TestModel"},
        explainer=mock_explainer,
        threshold=0.5,
        predictions=predictions,
        features=features,
    )


# Fake transaction data

@pytest.fixture
def fake_transactions():
    """Return a DataFrame resembling the interim parquet format."""
    base_time = pd.Timestamp("2023-06-15 10:00:00")
    return pd.DataFrame({
        "Timestamp": [
            base_time,
            base_time + pd.Timedelta(hours=1),
            base_time + pd.Timedelta(hours=5),
            base_time + pd.Timedelta(days=1),
            base_time + pd.Timedelta(days=2),
        ],
        "From_Account": ["ACCT_001", "ACCT_002", "ACCT_001", "ACCT_001", "ACCT_003"],
        "To_Account": ["ACCT_002", "ACCT_001", "ACCT_003", "ACCT_004", "ACCT_001"],
        "From_Bank": [100, 200, 100, 100, 300],
        "To_Bank": [200, 100, 300, 400, 100],
        "Amount_Paid": [5000.0, 3000.0, 2000.0, 8000.0, 1500.0],
        "Amount_Received": [5000.0, 3000.0, 2000.0, 8000.0, 1500.0],
        "Payment_Currency": ["USD", "USD", "EUR", "USD", "USD"],
        "Receiving_Currency": ["USD", "USD", "USD", "USD", "USD"],
        "Payment_Format": ["Wire", "ACH", "Wire", "Wire", "ACH"],
        "Is_Laundering": [0, 0, 1, 0, 0],
    })
