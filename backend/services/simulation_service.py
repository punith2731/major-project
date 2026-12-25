"""
Simulation and Machine Learning Backend Service
Manages simulator lifecycle, real Transformer predictions, benchmark data caching,
and workload history retrieval for the prediction page.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simulation.mec_simulator import MECSimulator
from scheduler.task_generator import Task


class SimulationService:
    def __init__(self):
        self.project_root = project_root
        self.simulator = MECSimulator(random_seed=42)

        # Load Predictor separately for the /predict API (simulator uses its own lazy load)
        model_path  = os.path.join(self.project_root, "models", "best_transformer.pt")
        scaler_dir  = os.path.join(self.project_root, "data", "processed")
        self.predictor = None

        if os.path.exists(model_path) and os.path.exists(os.path.join(scaler_dir, "feature_scaler.pkl")):
            try:
                from ml.predict import MECWorkloadPredictor
                self.predictor = MECWorkloadPredictor(model_path=model_path, scaler_dir=scaler_dir)
                print("[SimulationService] Transformer inference engine loaded.")
            except Exception as e:
                print(f"[SimulationService] WARNING: Could not init predictor: {e}")

        # Cache historical dataset
        self.dataset_path = os.path.join(self.project_root, "data", "synthetic_mec_dataset.csv")
        self.cached_df: Optional[pd.DataFrame] = None
        if os.path.exists(self.dataset_path):
            try:
                self.cached_df = pd.read_csv(self.dataset_path)
                print(f"[SimulationService] Loaded {len(self.cached_df)} historical records.")
            except Exception as e:
                print(f"[SimulationService] WARNING loading dataset: {e}")

    # ------------------------------------------------------------------
    # Server info
    # ------------------------------------------------------------------

    def get_servers(self) -> List[dict]:
        return [s.to_dict() for s in self.simulator.resource_manager.get_all_servers()]

    # ------------------------------------------------------------------
    # Workload history & prediction chart
    # ------------------------------------------------------------------

    def get_workload_history(self, server_id: Optional[str] = None, limit: int = 50) -> List[dict]:
        if self.cached_df is not None:
            df = self.cached_df
            if server_id:
                df = df[df["Edge_Server_ID"] == server_id]
            return df.tail(limit).copy().to_dict(orient="records")
        return []

    def get_prediction_chart_data(self, server_id: str = "ES_1", history_limit: int = 48) -> dict:
        """
        Returns historical actual values, rolling PyTorch Transformer backtest
        predictions (overlapping actual vs predicted + error), live slice metrics
        (MAE, RMSE, MAPE), and the 6-step future forecast.
        """
        if self.cached_df is None:
            return {"server_id": server_id, "historical": [], "forecast": [], "live_metrics": {}}

        df = self.cached_df[self.cached_df["Edge_Server_ID"] == server_id].copy().reset_index(drop=True)
        seq_len = self.predictor.seq_len if self.predictor is not None else 24
        df = df.tail(history_limit + seq_len).reset_index(drop=True)

        historical = []
        actual_cpus, pred_cpus = [], []
        actual_mems, pred_mems = [], []

        start_idx = max(0, len(df) - history_limit)
        for idx in range(start_idx, len(df)):
            row = df.iloc[idx]
            act_cpu = round(float(row["CPU_Utilization"]), 2)
            act_mem = round(float(row["Memory_Utilization"]), 2)
            act_bw = round(float(row["Network_Bandwidth_Usage"]), 2)

            p_cpu, p_mem, p_bw = None, None, None
            err_cpu = None

            # Genuine Transformer t+1 backtest prediction using strictly prior seq_len rows
            if self.predictor is not None and idx >= seq_len:
                try:
                    window_df = df.iloc[idx - seq_len:idx]
                    res = self.predictor.predict_future_workload(window_df)
                    fs = res.get("forecast_steps", [])
                    if fs:
                        p_cpu = fs[0]["predicted_cpu"]
                        p_mem = fs[0]["predicted_memory"]
                        p_bw = fs[0]["predicted_bandwidth"]
                        err_cpu = round(abs(act_cpu - p_cpu), 2)
                        actual_cpus.append(act_cpu)
                        pred_cpus.append(p_cpu)
                        actual_mems.append(act_mem)
                        pred_mems.append(p_mem)
                except Exception:
                    pass

            historical.append({
                "index": idx - start_idx,
                "timestamp": str(row.get("Timestamp", "")),
                "actual_cpu": act_cpu,
                "predicted_cpu": p_cpu,
                "error_cpu": err_cpu,
                "actual_memory": act_mem,
                "predicted_memory": p_mem,
                "actual_bandwidth": act_bw,
                "predicted_bandwidth": p_bw,
            })

        # Future 6-step horizon from latest seq_len window
        forecast = []
        if self.predictor is not None and len(df) >= seq_len:
            try:
                result = self.predictor.predict_future_workload(df.tail(seq_len))
                forecast = result.get("forecast_steps", [])
            except Exception as e:
                print(f"[SimulationService] Prediction chart error: {e}")

        live_metrics = {}
        if actual_cpus:
            a_c = np.array(actual_cpus)
            p_c = np.array(pred_cpus)
            mae = float(np.mean(np.abs(a_c - p_c)))
            rmse = float(np.sqrt(np.mean((a_c - p_c) ** 2)))
            mape = float(np.mean(np.abs((a_c - p_c) / np.maximum(1.0, a_c))) * 100.0)
            live_metrics = {
                "cpu_mae": round(mae, 2),
                "cpu_rmse": round(rmse, 2),
                "cpu_mape": round(mape, 2),
                "evaluated_points": len(actual_cpus),
            }

        return {
            "server_id": server_id,
            "historical": historical,
            "forecast": forecast,
            "live_metrics": live_metrics,
        }

    # ------------------------------------------------------------------
    # On-demand prediction (for /api/predict endpoint)
    # ------------------------------------------------------------------

    def predict_workload(self, server_id: str, history_window: Optional[list] = None) -> dict:
        if self.predictor is not None:
            if history_window and len(history_window) >= self.predictor.seq_len:
                df = pd.DataFrame(history_window)
            elif self.cached_df is not None:
                df = self.cached_df[self.cached_df["Edge_Server_ID"] == server_id].tail(
                    self.predictor.seq_len + 10
                )
            else:
                server = self.simulator.resource_manager.get_server(server_id)
                return self._fallback_prediction(server_id, server)

            try:
                res = self.predictor.predict_future_workload(df)
                res["server_id"] = server_id
                res["model_used"] = "Transformer"
                return res
            except Exception as e:
                print(f"[SimulationService] Prediction error: {e}")

        # Fallback when no model loaded
        server = self.simulator.resource_manager.get_server(server_id)
        return self._fallback_prediction(server_id, server)

    def _fallback_prediction(self, server_id: str, server) -> dict:
        cpu  = server.predicted_cpu if server else 45.0
        mem  = server.predicted_mem if server else 40.0
        bw   = server.predicted_bw  if server else 500.0
        return {
            "server_id": server_id,
            "pred_len": 6,
            "forecast_steps": [
                {"horizon_step": i + 1, "predicted_cpu": cpu, "predicted_memory": mem, "predicted_bandwidth": bw}
                for i in range(6)
            ],
            "avg_predicted_cpu": cpu,
            "avg_predicted_memory": mem,
            "avg_predicted_bandwidth": bw,
            "model_used": "Fallback",
        }

    # ------------------------------------------------------------------
    # Metrics files
    # ------------------------------------------------------------------

    def get_model_metrics(self) -> Dict[str, Any]:
        path = os.path.join(self.project_root, "results", "metrics", "forecasting_metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"error": "Forecasting metrics not yet evaluated. Run ml/evaluate.py first."}

    def get_scheduling_benchmark(self) -> Dict[str, Any]:
        path = os.path.join(self.project_root, "results", "metrics", "scheduling_benchmark.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"error": "Scheduling benchmark not yet executed. Run scheduler/scheduling_engine.py first."}

    def get_publication_experiments(self) -> Dict[str, Any]:
        path = os.path.join(self.project_root, "results", "metrics", "publication_experiments.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"error": "Publication experiments not yet executed. Run ml/publication_experiments.py first."}


# ---- Singleton accessor ----
_service_instance: Optional[SimulationService] = None


def get_simulation_service() -> SimulationService:
    global _service_instance
    if _service_instance is None:
        _service_instance = SimulationService()
    return _service_instance
