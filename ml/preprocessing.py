"""
Data Preprocessing and Time-Series Windowing for MEC Workload Forecasting
Handles data validation, feature engineering, chronological splits,
leak-free scaling, and sliding window generation.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

class MECDataPreprocessor:
    def __init__(
        self,
        seq_len: int = 24,
        pred_len: int = 6,
        target_cols: list = None,
        feature_cols: list = None
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target_cols = target_cols or [
            "CPU_Utilization",
            "Memory_Utilization",
            "Network_Bandwidth_Usage"
        ]
        self.feature_cols = feature_cols or [
            "CPU_Utilization",
            "Memory_Utilization",
            "Network_Bandwidth_Usage",
            "Incoming_Task_Count",
            "Average_Task_Processing_Time",
            "Queue_Length",
            "Network_Latency",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos"
        ]
        self.scalers = {} # Scaler per server or global feature scaler
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
    def load_and_clean_data(self, csv_path: str) -> pd.DataFrame:
        """Loads dataset, checks for missing/duplicate records, and validates types."""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
            
        df = pd.read_csv(csv_path)
        print(f"[Preprocessor] Loaded {len(df)} records from {csv_path}")
        
        # Missing values check
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            print(f"[Preprocessor] Warning: {missing_count} missing values found. Imputing...")
            df = df.ffill().bfill()
        else:
            print("[Preprocessor] Missing value check: 0 missing values detected. Passed.")
            
        # Duplicate records check
        duplicates = df.duplicated(subset=["Timestamp", "Edge_Server_ID"]).sum()
        if duplicates > 0:
            print(f"[Preprocessor] Found {duplicates} duplicates. Dropping duplicates...")
            df = df.drop_duplicates(subset=["Timestamp", "Edge_Server_ID"])
        else:
            print("[Preprocessor] Duplicate check: 0 duplicate timestamps detected. Passed.")
            
        # Convert timestamp and sort
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values(by=["Timestamp", "Edge_Server_ID"]).reset_index(drop=True)
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds cyclical temporal features (sine/cosine transformations)."""
        df = df.copy()
        hours = df["Timestamp"].dt.hour + df["Timestamp"].dt.minute / 60.0
        days = df["Timestamp"].dt.dayofweek
        
        df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
        df["day_sin"] = np.sin(2 * np.pi * days / 7.0)
        df["day_cos"] = np.cos(2 * np.pi * days / 7.0)
        
        return df

    def generate_eda_visualizations(self, df: pd.DataFrame, output_dir: str):
        """Generates academic-quality EDA figures for the project report."""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Resource Distributions Plot
        plt.figure(figsize=(14, 5))
        plt.subplot(1, 3, 1)
        sns.histplot(df["CPU_Utilization"], kde=True, color="#2563eb", bins=30)
        plt.title("CPU Utilization Distribution")
        plt.xlabel("Utilization (%)")
        
        plt.subplot(1, 3, 2)
        sns.histplot(df["Memory_Utilization"], kde=True, color="#10b981", bins=30)
        plt.title("Memory Utilization Distribution")
        plt.xlabel("Utilization (%)")
        
        plt.subplot(1, 3, 3)
        sns.histplot(df["Network_Bandwidth_Usage"], kde=True, color="#8b5cf6", bins=30)
        plt.title("Bandwidth Usage Distribution")
        plt.xlabel("Bandwidth (Mbps)")
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "eda_distributions.png"), dpi=200)
        plt.close()
        
        # 2. Correlation Matrix
        plt.figure(figsize=(10, 8))
        numeric_cols = [
            "CPU_Utilization", "Memory_Utilization", "Network_Bandwidth_Usage",
            "Incoming_Task_Count", "Average_Task_Processing_Time",
            "Queue_Length", "Network_Latency"
        ]
        corr = df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
        plt.title("Feature Correlation Matrix in 6G MEC Environment")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=200)
        plt.close()
        
        # 3. Server Workload Time-Series
        plt.figure(figsize=(14, 6))
        for server_id in df["Edge_Server_ID"].unique():
            server_data = df[df["Edge_Server_ID"] == server_id].head(288) # 24 hours of 5-min intervals
            plt.plot(server_data["Timestamp"], server_data["CPU_Utilization"], label=f"{server_id} CPU %", alpha=0.85)
        plt.title("24-Hour Diurnal Workload Patterns Across Heterogeneous Edge Servers")
        plt.xlabel("Timestamp")
        plt.ylabel("CPU Utilization (%)")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "diurnal_patterns.png"), dpi=200)
        plt.close()
        
        print(f"[Preprocessor] EDA visualizations saved to {output_dir}")

    def create_sliding_windows(self, X_data: np.ndarray, y_data: np.ndarray):
        """Creates sliding time-series windows [N, seq_len, num_features] -> [N, pred_len, num_targets]."""
        X_windows, y_windows = [], []
        total_len = len(X_data)
        window_size = self.seq_len + self.pred_len
        
        for i in range(total_len - window_size + 1):
            x_win = X_data[i : i + self.seq_len]
            y_win = y_data[i + self.seq_len : i + window_size]
            X_windows.append(x_win)
            y_windows.append(y_win)
            
        return np.array(X_windows), np.array(y_windows)

    def prepare_datasets(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15
    ):
        """
        Chronologically splits data per server, fits scalers ONLY on training portions,
        and generates sliding window tensors to strictly prevent future-data leakage.
        """
        df_feat = self.engineer_features(df)
        servers = df_feat["Edge_Server_ID"].unique()
        
        # Collect raw train, val, test subsets chronologically per server
        train_dfs, val_dfs, test_dfs = [], [], []
        
        for s in servers:
            s_df = df_feat[df_feat["Edge_Server_ID"] == s].sort_values("Timestamp").reset_index(drop=True)
            n = len(s_df)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))
            
            train_dfs.append(s_df.iloc[:train_end])
            val_dfs.append(s_df.iloc[train_end:val_end])
            test_dfs.append(s_df.iloc[val_end:])
            
        full_train_df = pd.concat(train_dfs, axis=0)
        
        # Fit scalers STRICTLY on training set
        self.feature_scaler.fit(full_train_df[self.feature_cols])
        self.target_scaler.fit(full_train_df[self.target_cols])
        
        X_train_list, y_train_list = [], []
        X_val_list, y_val_list = [], []
        X_test_list, y_test_list = [], []
        
        for i, s in enumerate(servers):
            # Scale each split independently using the train-fitted scaler
            train_feat_scaled = self.feature_scaler.transform(train_dfs[i][self.feature_cols])
            train_targ_scaled = self.target_scaler.transform(train_dfs[i][self.target_cols])
            X_tr, y_tr = self.create_sliding_windows(train_feat_scaled, train_targ_scaled)
            X_train_list.append(X_tr)
            y_train_list.append(y_tr)
            
            val_feat_scaled = self.feature_scaler.transform(val_dfs[i][self.feature_cols])
            val_targ_scaled = self.target_scaler.transform(val_dfs[i][self.target_cols])
            X_va, y_va = self.create_sliding_windows(val_feat_scaled, val_targ_scaled)
            X_val_list.append(X_va)
            y_val_list.append(y_va)
            
            test_feat_scaled = self.feature_scaler.transform(test_dfs[i][self.feature_cols])
            test_targ_scaled = self.target_scaler.transform(test_dfs[i][self.target_cols])
            X_te, y_te = self.create_sliding_windows(test_feat_scaled, test_targ_scaled)
            X_test_list.append(X_te)
            y_test_list.append(y_te)
            
        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)
        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)
        X_test = np.concatenate(X_test_list, axis=0)
        y_test = np.concatenate(y_test_list, axis=0)
        
        print("\n[Preprocessor] Window Generation & Chronological Split Summary:")
        print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        print(f"X_val shape:   {X_val.shape},   y_val shape:   {y_val.shape}")
        print(f"X_test shape:  {X_test.shape},  y_test shape:  {y_test.shape}")
        print(f"Lookback Sequence Length: {self.seq_len} steps ({self.seq_len * 5} mins)")
        print(f"Forecast Horizon Length:  {self.pred_len} steps ({self.pred_len * 5} mins)")
        print(f"Feature Dimension: {len(self.feature_cols)}")
        print(f"Target Dimension:  {len(self.target_cols)}")
        
        return {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_cols": self.feature_cols,
            "target_cols": self.target_cols
        }

    def save_processed_data(self, data_dict: dict, processed_dir: str):
        """Saves preprocessed arrays and scalers for model training and deployment."""
        os.makedirs(processed_dir, exist_ok=True)
        
        # Save numpy arrays
        np.save(os.path.join(processed_dir, "X_train.npy"), data_dict["X_train"])
        np.save(os.path.join(processed_dir, "y_train.npy"), data_dict["y_train"])
        np.save(os.path.join(processed_dir, "X_val.npy"), data_dict["X_val"])
        np.save(os.path.join(processed_dir, "y_val.npy"), data_dict["y_val"])
        np.save(os.path.join(processed_dir, "X_test.npy"), data_dict["X_test"])
        np.save(os.path.join(processed_dir, "y_test.npy"), data_dict["y_test"])
        
        # Save scalers
        joblib.dump(self.feature_scaler, os.path.join(processed_dir, "feature_scaler.pkl"))
        joblib.dump(self.target_scaler, os.path.join(processed_dir, "target_scaler.pkl"))
        
        # Save metadata
        meta = {
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "feature_cols": data_dict["feature_cols"],
            "target_cols": data_dict["target_cols"],
            "target_min": self.target_scaler.data_min_.tolist(),
            "target_max": self.target_scaler.data_max_.tolist()
        }
        with open(os.path.join(processed_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)
            
        print(f"[Preprocessor] Processed artifacts successfully saved to: {processed_dir}")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_file = os.path.join(base_dir, "data", "synthetic_mec_dataset.csv")
    graphs_dir = os.path.join(base_dir, "results", "graphs")
    proc_dir = os.path.join(base_dir, "data", "processed")
    
    preprocessor = MECDataPreprocessor(seq_len=24, pred_len=6)
    df = preprocessor.load_and_clean_data(csv_file)
    preprocessor.generate_eda_visualizations(df, graphs_dir)
    data_dict = preprocessor.prepare_datasets(df, train_ratio=0.70, val_ratio=0.15)
    preprocessor.save_processed_data(data_dict, proc_dir)
