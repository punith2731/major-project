"""
Model Training Script for Transformer and LSTM Forecasters
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from transformer_model import TransformerForecaster
from lstm_model import LSTMForecaster

def train_models(
    data_dir: str = "data/processed",
    models_dir: str = "models",
    graphs_dir: str = "results/graphs",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 0.001
):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training] Using compute device: {device}")
    
    # 1. Load preprocessed tensors
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_val = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val = np.load(os.path.join(data_dir, "y_val.npy"))
    
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    num_features = X_train.shape[2]
    num_targets = y_train.shape[2]
    seq_len = X_train.shape[1]
    pred_len = y_train.shape[1]
    
    # 2. Instantiate and train Transformer Model
    print("\n--- Training Transformer Forecaster ---")
    transformer = TransformerForecaster(
        num_features=num_features,
        num_targets=num_targets,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=128,
        dropout=0.1
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    
    best_val_loss = float("inf")
    transformer_train_losses = []
    transformer_val_losses = []
    
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        transformer.train()
        total_train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = transformer(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * X_b.size(0)
            
        avg_train_loss = total_train_loss / len(train_dataset)
        
        # Validation
        transformer.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds = transformer(X_b)
                loss = criterion(preds, y_b)
                total_val_loss += loss.item() * X_b.size(0)
                
        avg_val_loss = total_val_loss / len(val_dataset)
        scheduler.step(avg_val_loss)
        
        transformer_train_losses.append(avg_train_loss)
        transformer_val_losses.append(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": transformer.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "config": {
                    "num_features": num_features,
                    "num_targets": num_targets,
                    "seq_len": seq_len,
                    "pred_len": pred_len,
                    "d_model": 64,
                    "nhead": 4,
                    "num_encoder_layers": 2,
                    "dim_feedforward": 128
                }
            }, os.path.join(models_dir, "best_transformer.pt"))
            
        if epoch % 3 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train MSE: {avg_train_loss:.6f} | Val MSE: {avg_val_loss:.6f}")
            
    print(f"Transformer training complete in {time.time() - start_time:.2f}s. Best Val Loss: {best_val_loss:.6f}")
    
    # 3. Instantiate and train LSTM Baseline
    print("\n--- Training LSTM Forecaster Baseline ---")
    lstm_model = LSTMForecaster(
        num_features=num_features,
        num_targets=num_targets,
        seq_len=seq_len,
        pred_len=pred_len,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1
    ).to(device)
    
    lstm_optimizer = torch.optim.AdamW(lstm_model.parameters(), lr=lr, weight_decay=1e-4)
    lstm_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(lstm_optimizer, mode="min", factor=0.5, patience=3)
    best_lstm_val = float("inf")
    lstm_train_losses = []
    lstm_val_losses = []
    
    for epoch in range(1, epochs + 1):
        lstm_model.train()
        total_train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            lstm_optimizer.zero_grad()
            preds = lstm_model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(lstm_model.parameters(), max_norm=1.0)
            lstm_optimizer.step()
            total_train_loss += loss.item() * X_b.size(0)
            
        avg_train_loss = total_train_loss / len(train_dataset)
        
        lstm_model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                preds = lstm_model(X_b)
                loss = criterion(preds, y_b)
                total_val_loss += loss.item() * X_b.size(0)
                
        avg_val_loss = total_val_loss / len(val_dataset)
        lstm_scheduler.step(avg_val_loss)
        lstm_train_losses.append(avg_train_loss)
        lstm_val_losses.append(avg_val_loss)
        
        if avg_val_loss < best_lstm_val:
            best_lstm_val = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": lstm_model.state_dict(),
                "val_loss": avg_val_loss,
                "config": {
                    "num_features": num_features,
                    "num_targets": num_targets,
                    "seq_len": seq_len,
                    "pred_len": pred_len,
                    "hidden_dim": 64,
                    "num_layers": 2
                }
            }, os.path.join(models_dir, "best_lstm.pt"))
            
        if epoch % 3 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - LSTM Train MSE: {avg_train_loss:.6f} | Val MSE: {avg_val_loss:.6f}")
            
    # 4. Save Training Loss Curves
    plt.figure(figsize=(12, 5))
    epochs_range = range(1, epochs + 1)
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, transformer_train_losses, "b-o", label="Train Loss", markersize=4)
    plt.plot(epochs_range, transformer_val_losses, "r--s", label="Val Loss", markersize=4)
    plt.title("Transformer Workload Model Convergence")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, lstm_train_losses, "g-o", label="Train Loss", markersize=4)
    plt.plot(epochs_range, lstm_val_losses, "m--s", label="Val Loss", markersize=4)
    plt.title("LSTM Baseline Convergence")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    loss_fig_path = os.path.join(graphs_dir, "training_loss.png")
    plt.savefig(loss_fig_path, dpi=300)
    plt.close()
    print(f"\n[Training] Loss curves saved to: {loss_fig_path}")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    graphs_dir = os.path.join(base_dir, "results", "graphs")
    
    train_models(data_dir=data_dir, models_dir=models_dir, graphs_dir=graphs_dir, epochs=25)
