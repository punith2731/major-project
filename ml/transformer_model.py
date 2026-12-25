"""
PyTorch Transformer Architecture for Multi-Access Edge Computing Workload Forecasting
Implements input embedding, sinusoidal positional encoding, pre-norm multi-head
self-attention encoder layers, temporal attention pooling, and residual multi-step
output projection head.
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        num_features: int = 11,
        num_targets: int = 3,
        seq_len: int = 24,
        pred_len: int = 6,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1
    ):
        super(TransformerForecaster, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_targets = num_targets
        self.d_model = d_model

        # 1. Input feature embedding + normalization
        self.feature_embedding = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
        )

        # 2. Sinusoidal positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # 3. Pre-norm Transformer encoder layers with multi-head self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
        )

        # 4. Temporal attention pooling over encoder sequence
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        # 5. Residual horizon projection head (combines attention-pooled context + last token)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, pred_len * num_targets),
        )

        # Learnable residual gate balancing last observed state vs predicted delta
        self.residual_gate = nn.Parameter(torch.ones(1, pred_len, num_targets))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        x: [batch_size, seq_len, num_features]
        Returns:
        [batch_size, pred_len, num_targets]
        """
        batch_size = x.size(0)

        # Feature projection: [batch_size, seq_len, d_model]
        out = self.feature_embedding(x)

        # Positional encoding: [batch_size, seq_len, d_model]
        out = self.pos_encoder(out)

        # Multi-head self-attention encoder: [batch_size, seq_len, d_model]
        encoded = self.transformer_encoder(out)

        # Attention pooling across time steps + final step context
        weights = torch.softmax(self.attn_pool(encoded), dim=1)  # [B, seq_len, 1]
        pooled_ctx = torch.sum(weights * encoded, dim=1)        # [B, d_model]
        last_ctx = encoded[:, -1, :]                            # [B, d_model]
        combined_ctx = torch.cat([pooled_ctx, last_ctx], dim=-1)

        # Predict residual delta over horizon: [batch_size, pred_len, num_targets]
        delta = self.head(combined_ctx).reshape(batch_size, self.pred_len, self.num_targets)

        # Anchor to last observed normalized target features (indices 0..num_targets-1)
        last_obs = x[:, -1, :self.num_targets].unsqueeze(1)
        preds = self.residual_gate * last_obs + delta
        return preds
