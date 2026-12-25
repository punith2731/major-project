"""
Online Workload Predictor Service
Provides real-time inference for a single edge server given its recent history.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import torch

from ml.transformer_model import TransformerForecaster

class MECWorkloadPredictor:
    def __init__(
        self,
        model_path: str = "models/best_transformer.pt",
        scaler_dir: str = "data/processed",
        device: str = None
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # Load scalers and metadata
        self.feature_scaler = joblib.load(os.path.join(scaler_dir, "feature_scaler.pkl"))
        self.target_scaler = joblib.load(os.path.join(scaler_dir, "target_scaler.pkl"))
        with open(os.path.join(scaler_dir, "metadata.json")) as f:
            self.metadata = json.load(f)
            
        self.seq_len = self.metadata["seq_len"]
        self.pred_len = self.metadata["pred_len"]
        self.feature_cols = self.metadata["feature_cols"]
        self.target_cols = self.metadata["target_cols"]
        
        # Load trained Transformer
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = TransformerForecaster(
            num_features=len(self.feature_cols),
            num_targets=len(self.target_cols),
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            **{k: v for k, v in checkpoint["config"].items() if k not in ["num_features", "num_targets", "seq_len", "pred_len"]}
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        print(f"[Predictor] Loaded Transformer model from {model_path} onto {self.device}")
        
    def predict_future_workload(self, historical_df: pd.DataFrame) -> dict:
        """
        Accepts historical DataFrame containing at least seq_len rows with required columns.
        Returns predicted future CPU, Memory, and Bandwidth utilization across pred_len steps.
        """
        if len(historical_df) < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} historical observations, got {len(historical_df)}")
            
        df = historical_df.tail(self.seq_len).copy()
        
        # Calculate cyclical time features if not present
        if "hour_sin" not in df.columns:
            if "Timestamp" in df.columns:
                dt = pd.to_datetime(df["Timestamp"])
                hours = dt.dt.hour + dt.dt.minute / 60.0
                days = dt.dt.dayofweek
            else:
                hours = np.linspace(12, 14, self.seq_len)
                days = np.zeros(self.seq_len)
                
            df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
            df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
            df["day_sin"] = np.sin(2 * np.pi * days / 7.0)
            df["day_cos"] = np.cos(2 * np.pi * days / 7.0)
            
        # Extract features and scale
        X_raw = df[self.feature_cols]
        X_scaled = self.feature_scaler.transform(X_raw) # [seq_len, num_features]
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0).to(self.device) # [1, seq_len, num_features]
        
        with torch.no_grad():
            preds_scaled = self.model(X_tensor).cpu().numpy() # [1, pred_len, num_targets]
            
        preds_denorm = self.target_scaler.inverse_transform(preds_scaled.reshape(-1, len(self.target_cols))).reshape(self.pred_len, -1)
        
        # Format response
        forecast = {
            "pred_len": self.pred_len,
            "forecast_steps": []
        }
        for step in range(self.pred_len):
            forecast["forecast_steps"].append({
                "horizon_step": step + 1,
                "predicted_cpu": round(float(np.clip(preds_denorm[step, 0], 0.0, 100.0)), 2),
                "predicted_memory": round(float(np.clip(preds_denorm[step, 1], 0.0, 100.0)), 2),
                "predicted_bandwidth": round(float(np.clip(preds_denorm[step, 2], 0.0, 10000.0)), 2)
            })
            
        # Summary averaged over immediate horizon
        forecast["avg_predicted_cpu"] = round(float(np.mean([s["predicted_cpu"] for s in forecast["forecast_steps"]])), 2)
        forecast["avg_predicted_memory"] = round(float(np.mean([s["predicted_memory"] for s in forecast["forecast_steps"]])), 2)
        forecast["avg_predicted_bandwidth"] = round(float(np.mean([s["predicted_bandwidth"] for s in forecast["forecast_steps"]])), 2)
        
        return forecast
