"""
PyTorch LSTM Architecture for Baseline Comparison
"""

import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    def __init__(
        self,
        num_features: int = 11,
        num_targets: int = 3,
        seq_len: int = 24,
        pred_len: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super(LSTMForecaster, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_targets = num_targets
        
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, pred_len * num_targets)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, num_features]
        lstm_out, _ = self.lstm(x)
        # Take the last hidden state of the sequence
        last_hidden = lstm_out[:, -1, :] # [batch_size, hidden_dim]
        out = self.head(last_hidden) # [batch_size, pred_len * num_targets]
        return out.reshape(-1, self.pred_len, self.num_targets)
