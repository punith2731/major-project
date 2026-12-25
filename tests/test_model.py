"""
Unit and Integration Tests for Transformer Model and Workload Predictor
"""

import os
import sys
import torch
import numpy as np
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ml.transformer_model import TransformerForecaster, PositionalEncoding
from ml.lstm_model import LSTMForecaster
from ml.baselines import PersistenceBaseline, MovingAverageBaseline
from ml.predict import MECWorkloadPredictor

def test_positional_encoding_shape():
    """Validates that sinusoidal positional encoding preserves input tensor dimensions."""
    d_model = 64
    pe = PositionalEncoding(d_model=d_model, dropout=0.0, max_len=100)
    x = torch.zeros(4, 24, d_model)
    out = pe(x)
    assert out.shape == (4, 24, d_model), f"Expected (4, 24, {d_model}), got {out.shape}"
    assert not torch.isnan(out).any(), "Positional encoding produced NaN values"

def test_transformer_input_output_dimensions():
    """Validates that Transformer forecaster maps [B, seq_len, num_features] -> [B, pred_len, num_targets]."""
    B, seq_len, num_features = 8, 24, 11
    pred_len, num_targets = 6, 3
    
    model = TransformerForecaster(
        num_features=num_features,
        num_targets=num_targets,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=32,
        nhead=2,
        num_encoder_layers=1,
        dim_feedforward=64
    )
    
    x = torch.randn(B, seq_len, num_features)
    out = model(x)
    assert out.shape == (B, pred_len, num_targets), f"Expected ({B}, {pred_len}, {num_targets}), got {out.shape}"
    assert torch.isfinite(out).all(), "Transformer output contains non-finite values (inf or nan)"

def test_model_loading_and_finite_inference():
    """Verifies that trained Transformer model weights load and produce finite predictions."""
    model_path = os.path.join(project_root, "models", "best_transformer.pt")
    scaler_dir = os.path.join(project_root, "data", "processed")
    
    if not os.path.exists(model_path) or not os.path.exists(os.path.join(scaler_dir, "feature_scaler.pkl")):
        pytest.skip("Trained weights not found; run training first")
        
    predictor = MECWorkloadPredictor(model_path=model_path, scaler_dir=scaler_dir)
    assert predictor.model is not None
    
    # Create valid synthetic dummy history
    import pandas as pd
    dummy_data = {
        col: np.random.uniform(10.0, 50.0, 24) for col in predictor.feature_cols
    }
    dummy_df = pd.DataFrame(dummy_data)
    
    forecast = predictor.predict_future_workload(dummy_df)
    assert forecast["pred_len"] == 6
    assert len(forecast["forecast_steps"]) == 6
    assert 0.0 <= forecast["avg_predicted_cpu"] <= 100.0
    assert 0.0 <= forecast["avg_predicted_memory"] <= 100.0
    assert forecast["avg_predicted_bandwidth"] >= 0.0

def test_baseline_predictions():
    """Tests statistical baseline forecasters produce expected dimensions."""
    X = np.random.uniform(0.0, 1.0, (5, 24, 11))
    pers = PersistenceBaseline(target_indices=[0, 1, 2], pred_len=6)
    preds = pers.predict(X)
    assert preds.shape == (5, 6, 3)
    # Check that persistence strictly equals the last step
    np.testing.assert_allclose(preds[:, 0, :], X[:, -1, [0, 1, 2]])
    
    ma = MovingAverageBaseline(window_k=4, target_indices=[0, 1, 2], pred_len=6)
    ma_preds = ma.predict(X)
    assert ma_preds.shape == (5, 6, 3)


def test_predictor_handles_insufficient_or_missing_timestamp():
    """Predictor rejects insufficient history length and handles missing Timestamp cleanly."""
    model_path = os.path.join(project_root, "models", "best_transformer.pt")
    scaler_dir = os.path.join(project_root, "data", "processed")
    if not os.path.exists(model_path) or not os.path.exists(os.path.join(scaler_dir, "feature_scaler.pkl")):
        pytest.skip("Trained weights not found; run training first")

    import pandas as pd
    predictor = MECWorkloadPredictor(model_path=model_path, scaler_dir=scaler_dir)

    # Empty / too short DataFrame raises ValueError
    short_df = pd.DataFrame({col: [10.0] * 5 for col in predictor.feature_cols})
    with pytest.raises(ValueError):
        predictor.predict_future_workload(short_df)

    # Missing Timestamp column still produces finite predictions via fallback cyclical features
    base_cols = [c for c in predictor.feature_cols if c not in ["hour_sin", "hour_cos", "day_sin", "day_cos"]]
    no_ts_df = pd.DataFrame({col: np.random.uniform(15.0, 45.0, 24) for col in base_cols})
    res = predictor.predict_future_workload(no_ts_df)
    assert res["pred_len"] == 6
    assert np.isfinite(res["avg_predicted_cpu"])
