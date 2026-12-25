"""
Forecasting Evaluation and Baseline Comparison Script
Calculates MAE, RMSE, MAPE, and R2 across all models on held-out test data.
Generates academic comparison figures and writes metrics JSON.
"""

import os
import time
import json
import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from transformer_model import TransformerForecaster
from lstm_model import LSTMForecaster
from baselines import PersistenceBaseline, MovingAverageBaseline

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> float:
    """Calculates Mean Absolute Percentage Error (MAPE) with safe floor."""
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), epsilon))) * 100.0)

def evaluate_models(
    data_dir: str = "data/processed",
    models_dir: str = "models",
    graphs_dir: str = "results/graphs",
    metrics_dir: str = "results/metrics"
):
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load test data, scalers, and metadata
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    target_scaler = joblib.load(os.path.join(data_dir, "target_scaler.pkl"))
    with open(os.path.join(data_dir, "metadata.json")) as f:
        meta = json.load(f)
        
    num_features = X_test.shape[2]
    num_targets = y_test.shape[2]
    seq_len = X_test.shape[1]
    pred_len = y_test.shape[1]
    target_names = meta["target_cols"] # ['CPU_Utilization', 'Memory_Utilization', 'Network_Bandwidth_Usage']
    
    # 2. Denormalize y_test to real physical units
    # y_test shape: [N, pred_len, num_targets]
    N, P, T = y_test.shape
    y_test_denorm = target_scaler.inverse_transform(y_test.reshape(-1, T)).reshape(N, P, T)
    
    # 3. Predict with Transformer
    transformer_ckpt = torch.load(os.path.join(models_dir, "best_transformer.pt"), map_location=device)
    transformer = TransformerForecaster(
        num_features=num_features,
        num_targets=num_targets,
        seq_len=seq_len,
        pred_len=pred_len,
        **{k: v for k, v in transformer_ckpt["config"].items() if k not in ["num_features", "num_targets", "seq_len", "pred_len"]}
    ).to(device)
    transformer.load_state_dict(transformer_ckpt["model_state_dict"])
    transformer.eval()
    
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        t0 = time.perf_counter()
        trans_preds = transformer(X_test_tensor).cpu().numpy()
        trans_infer_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, N)
    trans_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    trans_preds_denorm = target_scaler.inverse_transform(trans_preds.reshape(-1, T)).reshape(N, P, T)
    
    # 4. Predict with LSTM
    lstm_ckpt = torch.load(os.path.join(models_dir, "best_lstm.pt"), map_location=device)
    lstm_model = LSTMForecaster(
        num_features=num_features,
        num_targets=num_targets,
        seq_len=seq_len,
        pred_len=pred_len,
        hidden_dim=lstm_ckpt["config"]["hidden_dim"],
        num_layers=lstm_ckpt["config"]["num_layers"]
    ).to(device)
    lstm_model.load_state_dict(lstm_ckpt["model_state_dict"])
    lstm_model.eval()
    
    with torch.no_grad():
        t0 = time.perf_counter()
        lstm_preds = lstm_model(X_test_tensor).cpu().numpy()
        lstm_infer_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, N)
    lstm_params = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
    lstm_preds_denorm = target_scaler.inverse_transform(lstm_preds.reshape(-1, T)).reshape(N, P, T)
    
    # 5. Predict with Baselines
    persistence = PersistenceBaseline(target_indices=[0, 1, 2], pred_len=pred_len)
    pers_preds = persistence.predict(X_test)
    pers_preds_denorm = target_scaler.inverse_transform(pers_preds.reshape(-1, T)).reshape(N, P, T)
    
    ma = MovingAverageBaseline(window_k=6, target_indices=[0, 1, 2], pred_len=pred_len)
    ma_preds = ma.predict(X_test)
    ma_preds_denorm = target_scaler.inverse_transform(ma_preds.reshape(-1, T)).reshape(N, P, T)
    
    # 6. Compute Evaluation Metrics (Denormalized + Scale-Invariant Normalized + Horizon Breakdown)
    models_dict = {
        "Transformer": {"denorm": trans_preds_denorm, "norm": trans_preds, "params": trans_params, "infer_ms": trans_infer_ms},
        "LSTM": {"denorm": lstm_preds_denorm, "norm": lstm_preds, "params": lstm_params, "infer_ms": lstm_infer_ms},
        "Moving_Average": {"denorm": ma_preds_denorm, "norm": ma_preds, "params": 0, "infer_ms": 0.001},
        "Persistence": {"denorm": pers_preds_denorm, "norm": pers_preds, "params": 0, "infer_ms": 0.001},
    }
    
    metrics_results = {}
    print("\n================ FORECASTING MODEL BENCHMARK (TEST SET) ================")
    print(f"{'Model':<16} | {'Target':<24} | {'MAE':<8} | {'RMSE':<8} | {'MAPE (%)':<10} | {'R²':<8}")
    print("-" * 84)
    
    for m_name, m_bundle in models_dict.items():
        preds_denorm = m_bundle["denorm"]
        preds_norm = m_bundle["norm"]
        metrics_results[m_name] = {
            "targets": {},
            "overall": {},
            "normalized": {},
            "horizon_cpu_mae": {},
            "complexity": {
                "trainable_params": int(m_bundle["params"]),
                "batch_infer_ms_per_sample": round(float(m_bundle["infer_ms"]), 5),
            },
        }
        overall_maes, overall_rmses, overall_mapes, overall_r2s = [], [], [], []
        
        for t_idx, t_name in enumerate(target_names):
            y_t = y_test_denorm[:, :, t_idx].flatten()
            p_t = preds_denorm[:, :, t_idx].flatten()
            
            mae = float(mean_absolute_error(y_t, p_t))
            rmse = float(np.sqrt(mean_squared_error(y_t, p_t)))
            mape = calculate_mape(y_t, p_t)
            r2 = float(r2_score(y_t, p_t))
            
            metrics_results[m_name]["targets"][t_name] = {
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "MAPE": round(mape, 2),
                "R2": round(r2, 4)
            }
            overall_maes.append(mae)
            overall_rmses.append(rmse)
            overall_mapes.append(mape)
            overall_r2s.append(r2)
            
            print(f"{m_name:<16} | {t_name:<24} | {mae:<8.2f} | {rmse:<8.2f} | {mape:<10.2f} | {r2:<8.4f}")

        # Scale-invariant normalized metrics on [0, 1]
        y_n = y_test.flatten()
        p_n = preds_norm.flatten()
        metrics_results[m_name]["normalized"] = {
            "MAE": round(float(mean_absolute_error(y_n, p_n)), 5),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_n, p_n))), 5),
            "R2": round(float(r2_score(y_n, p_n)), 4),
        }

        # Horizon-wise CPU MAE (t+1 .. t+6)
        for h in range(P):
            h_mae = float(mean_absolute_error(y_test_denorm[:, h, 0], preds_denorm[:, h, 0]))
            metrics_results[m_name]["horizon_cpu_mae"][f"t+{h+1}"] = round(h_mae, 4)
            
        metrics_results[m_name]["overall"] = {
            "MAE": round(float(np.mean(overall_maes)), 4),
            "RMSE": round(float(np.mean(overall_rmses)), 4),
            "MAPE": round(float(np.mean(overall_mapes)), 2),
            "R2": round(float(np.mean(overall_r2s)), 4)
        }
        print("-" * 84)
        print(f"{m_name:<16} | {'OVERALL / NORM':<24} | {np.mean(overall_maes):<8.2f} | NormMAE={metrics_results[m_name]['normalized']['MAE']:.4f} | NormRMSE={metrics_results[m_name]['normalized']['RMSE']:.4f} | R2={np.mean(overall_r2s):.4f}")
        print("=" * 84)
        
    # Save metrics JSON
    metrics_path = os.path.join(metrics_dir, "forecasting_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_results, f, indent=4)
    print(f"\n[Evaluation] Detailed metrics saved to: {metrics_path}")
    
    # 7. Generate Actual vs Predicted Visualization
    plt.figure(figsize=(15, 10))
    sample_steps = 120 # Display 120 consecutive time-steps from test set
    
    # Step 1: CPU Utilization
    plt.subplot(3, 1, 1)
    y_actual_cpu = y_test_denorm[:sample_steps, 0, 0]
    plt.plot(y_actual_cpu, "k-", linewidth=2.0, label="Ground Truth (Actual)")
    plt.plot(trans_preds_denorm[:sample_steps, 0, 0], "b--", linewidth=1.8, label="Transformer (Proposed)")
    plt.plot(lstm_preds_denorm[:sample_steps, 0, 0], "g-.", linewidth=1.4, alpha=0.8, label="LSTM Baseline")
    plt.plot(ma_preds_denorm[:sample_steps, 0, 0], "orange", linestyle=":", linewidth=1.2, label="Moving Average")
    plt.title("CPU Utilization Forecast Comparison (Horizon t+1)")
    plt.ylabel("CPU Utilization (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    
    # Step 2: Memory Utilization
    plt.subplot(3, 1, 2)
    y_actual_mem = y_test_denorm[:sample_steps, 0, 1]
    plt.plot(y_actual_mem, "k-", linewidth=2.0, label="Ground Truth (Actual)")
    plt.plot(trans_preds_denorm[:sample_steps, 0, 1], "b--", linewidth=1.8, label="Transformer")
    plt.plot(lstm_preds_denorm[:sample_steps, 0, 1], "g-.", linewidth=1.4, alpha=0.8, label="LSTM")
    plt.title("Memory Utilization Forecast Comparison (Horizon t+1)")
    plt.ylabel("Memory Utilization (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    
    # Step 3: Network Bandwidth Usage
    plt.subplot(3, 1, 3)
    y_actual_bw = y_test_denorm[:sample_steps, 0, 2]
    plt.plot(y_actual_bw, "k-", linewidth=2.0, label="Ground Truth (Actual)")
    plt.plot(trans_preds_denorm[:sample_steps, 0, 2], "b--", linewidth=1.8, label="Transformer")
    plt.plot(lstm_preds_denorm[:sample_steps, 0, 2], "g-.", linewidth=1.4, alpha=0.8, label="LSTM")
    plt.title("Network Bandwidth Usage Forecast Comparison (Horizon t+1)")
    plt.ylabel("Bandwidth (Mbps)")
    plt.xlabel("Test Time Step (5-Minute Intervals)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    
    plt.tight_layout()
    act_pred_path = os.path.join(graphs_dir, "actual_vs_predicted.png")
    plt.savefig(act_pred_path, dpi=300)
    plt.close()
    
    # 8. Generate Scale-Invariant Normalized Error Comparison Plot
    plt.figure(figsize=(10, 5))
    model_labels = list(models_dict.keys())
    norm_maes = [metrics_results[m]["normalized"]["MAE"] for m in model_labels]
    norm_rmses = [metrics_results[m]["normalized"]["RMSE"] for m in model_labels]
    
    x = np.arange(len(model_labels))
    width = 0.35
    
    plt.bar(x - width/2, norm_maes, width, label="Normalized MAE", color="#2563eb")
    plt.bar(x + width/2, norm_rmses, width, label="Normalized RMSE", color="#f97316")
    plt.xlabel("Forecasting Architecture")
    plt.ylabel("Normalized Error ([0, 1] Scale)")
    plt.title("Scale-Invariant Workload Prediction Error: Transformer vs Baselines")
    plt.xticks(x, [m.replace("_", " ") for m in model_labels])
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    bar_path = os.path.join(graphs_dir, "model_comparison_mae.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()

    # 9. Horizon Error Decay Plot (t+1 .. t+6 CPU MAE)
    plt.figure(figsize=(9, 4.8))
    horizons = [f"t+{h+1}" for h in range(P)]
    styles = {
        "Transformer": ("#2563eb", "-o"),
        "LSTM": ("#10b981", "--s"),
        "Moving_Average": ("#f59e0b", ":^"),
        "Persistence": ("#ef4444", "-.d"),
    }
    for m_name in model_labels:
        vals = [metrics_results[m_name]["horizon_cpu_mae"][h] for h in horizons]
        col, fmt = styles[m_name]
        plt.plot(horizons, vals, fmt, color=col, linewidth=2.0, markersize=5, label=m_name.replace("_", " "))
    plt.title("Multi-Step Horizon Forecasting Error (CPU Utilization MAE across t+1 to t+6)")
    plt.xlabel("Forecast Horizon Step (5-Minute Intervals)")
    plt.ylabel("CPU Utilization MAE (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    horizon_path = os.path.join(graphs_dir, "horizon_error_decay.png")
    plt.savefig(horizon_path, dpi=300)
    plt.close()
    
    print(f"[Evaluation] Figures saved: {act_pred_path}, {bar_path}, and {horizon_path}")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    graphs_dir = os.path.join(base_dir, "results", "graphs")
    metrics_dir = os.path.join(base_dir, "results", "metrics")
    
    evaluate_models(data_dir=data_dir, models_dir=models_dir, graphs_dir=graphs_dir, metrics_dir=metrics_dir)
