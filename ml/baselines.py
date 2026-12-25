"""
Statistical Baseline Models for Workload Forecasting
1. Persistence / Last-Value Baseline
2. Moving Average Baseline
"""

import numpy as np

class PersistenceBaseline:
    """Repeats the last observed target values forward across the prediction horizon."""
    def __init__(self, target_indices: list = [0, 1, 2], pred_len: int = 6):
        self.target_indices = target_indices
        self.pred_len = pred_len

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: [N, seq_len, num_features]
        Returns: [N, pred_len, num_targets]
        """
        last_step = X[:, -1, self.target_indices] # [N, num_targets]
        # Repeat across pred_len
        preds = np.repeat(last_step[:, np.newaxis, :], self.pred_len, axis=1)
        return preds

class MovingAverageBaseline:
    """Calculates the moving average of the last k time steps and repeats it."""
    def __init__(self, window_k: int = 6, target_indices: list = [0, 1, 2], pred_len: int = 6):
        self.window_k = window_k
        self.target_indices = target_indices
        self.pred_len = pred_len

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: [N, seq_len, num_features]
        Returns: [N, pred_len, num_targets]
        """
        # Average the last window_k steps
        recent_window = X[:, -self.window_k:, self.target_indices] # [N, k, num_targets]
        ma = np.mean(recent_window, axis=1) # [N, num_targets]
        preds = np.repeat(ma[:, np.newaxis, :], self.pred_len, axis=1)
        return preds
