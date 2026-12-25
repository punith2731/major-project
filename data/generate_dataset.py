"""
Synthetic MEC Dataset Generator for 6G Networks
Generates realistic multi-server time-series data with diurnal cycles,
stochastic bursts, M/M/c queuing dynamics, and heterogeneous capacities.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_mec_dataset(
    output_path: str = "data/synthetic_mec_dataset.csv",
    num_timesteps_per_server: int = 2500,
    interval_minutes: int = 5,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate at least 10,000 records of heterogeneous edge computing workload data.
    
    Heterogeneous Server Profiles:
    - ES_1: Micro Edge Base Station (16 Cores, 32 GB RAM, 1000 Mbps)
    - ES_2: Macro MEC Core Server (64 Cores, 128 GB RAM, 5000 Mbps)
    - ES_3: Vehicular Edge RSU (32 Cores, 64 GB RAM, 2500 Mbps)
    - ES_4: Industrial 6G Subnet Edge (48 Cores, 96 GB RAM, 4000 Mbps)
    - ES_5: Femto-Edge Small Cell (8 Cores, 16 GB RAM, 500 Mbps)
    """
    np.random.seed(random_seed)
    
    server_profiles = {
        "ES_1": {
            "name": "Micro-Edge Base Station",
            "cpu_cores": 16.0,
            "memory_gb": 32.0,
            "bandwidth_mbps": 1000.0,
            "base_latency_ms": 4.5,
            "base_load": 0.40,
            "diurnal_amplitude": 0.25,
            "burst_prob": 0.04,
            "burst_scale": 1.8
        },
        "ES_2": {
            "name": "Macro-MEC Core Host",
            "cpu_cores": 64.0,
            "memory_gb": 128.0,
            "bandwidth_mbps": 5000.0,
            "base_latency_ms": 7.5,
            "base_load": 0.50,
            "diurnal_amplitude": 0.20,
            "burst_prob": 0.03,
            "burst_scale": 1.5
        },
        "ES_3": {
            "name": "Vehicular Edge RSU",
            "cpu_cores": 32.0,
            "memory_gb": 64.0,
            "bandwidth_mbps": 2500.0,
            "base_latency_ms": 3.8,
            "base_load": 0.35,
            "diurnal_amplitude": 0.30, # Heavy rush hour fluctuation
            "burst_prob": 0.06,
            "burst_scale": 2.2
        },
        "ES_4": {
            "name": "Industrial 6G Subnet Edge",
            "cpu_cores": 48.0,
            "memory_gb": 96.0,
            "bandwidth_mbps": 4000.0,
            "base_latency_ms": 2.2, # URLLC targeted low latency
            "base_load": 0.55,
            "diurnal_amplitude": 0.15, # Shift-based steady workload
            "burst_prob": 0.02,
            "burst_scale": 1.4
        },
        "ES_5": {
            "name": "Femto-Edge Small Cell",
            "cpu_cores": 8.0,
            "memory_gb": 16.0,
            "bandwidth_mbps": 500.0,
            "base_latency_ms": 9.0,
            "base_load": 0.30,
            "diurnal_amplitude": 0.35,
            "burst_prob": 0.08, # Highly bursty user presence
            "burst_scale": 2.5
        }
    }
    
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=i * interval_minutes) for i in range(num_timesteps_per_server)]
    
    all_records = []
    
    for server_id, profile in server_profiles.items():
        total_cores = profile["cpu_cores"]
        total_mem = profile["memory_gb"]
        total_bw = profile["bandwidth_mbps"]
        base_lat = profile["base_latency_ms"]
        
        # Autoregressive state initialization
        cpu_util = profile["base_load"]
        mem_util = profile["base_load"] * 0.95
        
        for step, ts in enumerate(timestamps):
            # Diurnal 24-hour cycle (t in hours)
            t_hour = ts.hour + (ts.minute / 60.0)
            # Dual-harmonic diurnal wave (peak at 14:00 and 20:00, trough at 04:00)
            diurnal = profile["diurnal_amplitude"] * (
                0.7 * np.sin(2 * np.pi * (t_hour - 8) / 24.0) +
                0.3 * np.sin(4 * np.pi * (t_hour - 12) / 24.0)
            )
            
            # Weekend attenuation
            is_weekend = ts.weekday() >= 5
            weekend_factor = 0.82 if is_weekend and server_id != "ES_3" else (1.15 if is_weekend and server_id == "ES_3" else 1.0)
            
            # Stochastic burst simulation (Poisson / Pareto flash crowd event)
            is_burst = np.random.rand() < profile["burst_prob"]
            burst_multiplier = profile["burst_scale"] * (1.0 + np.random.pareto(a=3.0)) if is_burst else 1.0
            
            # AR(1) state evolution for CPU utilization
            target_load = (profile["base_load"] + diurnal) * weekend_factor
            target_load = np.clip(target_load, 0.10, 0.85)
            
            noise = np.random.normal(0, 0.03)
            cpu_util = 0.75 * cpu_util + 0.25 * target_load + noise
            if is_burst:
                cpu_util *= burst_multiplier
            cpu_util = np.clip(cpu_util, 0.05, 0.98) # Percent [5%, 98%]
            
            # Memory utilization has higher persistence and slight lag
            mem_noise = np.random.normal(0, 0.015)
            mem_util = 0.90 * mem_util + 0.10 * cpu_util + mem_noise
            mem_util = np.clip(mem_util, 0.08, 0.96)
            
            # Bandwidth usage correlates with CPU utilization and burstiness
            bw_ratio = np.clip(0.6 * cpu_util + 0.4 * mem_util + np.random.normal(0, 0.04), 0.05, 0.99)
            bw_usage_mbps = round(float(bw_ratio * total_bw), 2)
            
            # Task generation model: Poisson arrivals proportional to CPU load & server capacity
            arrival_rate = cpu_util * (total_cores * 3.5) * (1.5 if is_burst else 1.0)
            incoming_tasks = int(np.random.poisson(max(1.0, arrival_rate)))
            
            # Task processing time (ms) based on load: degradation as utilization exceeds 75%
            congestion_factor = 1.0 / max(0.05, (1.0 - cpu_util))
            avg_proc_time = round(float(12.0 + 8.0 * congestion_factor + np.random.normal(0, 2.0)), 2)
            avg_proc_time = max(10.0, avg_proc_time)
            
            # Queue length via M/M/c approximation
            raw_queue = incoming_tasks * (avg_proc_time / 1000.0) * (cpu_util / (1.001 - cpu_util))
            queue_len = int(np.clip(raw_queue + np.random.poisson(1), 0, 150))
            
            # Latency (ms): baseline transmission + queuing propagation
            queuing_delay = (queue_len * 0.4) + (cpu_util ** 3) * 15.0
            latency_ms = round(float(base_lat + queuing_delay + np.random.exponential(scale=1.0)), 2)
            
            # Available capacities
            cpu_percent = round(float(cpu_util * 100.0), 2)
            mem_percent = round(float(mem_util * 100.0), 2)
            avail_cpu = round(float(total_cores * (1.0 - cpu_util)), 2)
            avail_mem = round(float(total_mem * (1.0 - mem_util)), 2)
            
            # Workload Level classification
            # Based on composite resource pressure and queue length
            if cpu_percent >= 85.0 or mem_percent >= 88.0 or queue_len >= 45:
                workload_level = "Critical"
            elif cpu_percent >= 65.0 or mem_percent >= 70.0 or queue_len >= 20:
                workload_level = "High"
            elif cpu_percent >= 35.0:
                workload_level = "Normal"
            else:
                workload_level = "Low"
                
            record = {
                "Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Edge_Server_ID": server_id,
                "CPU_Utilization": cpu_percent,
                "Memory_Utilization": mem_percent,
                "Network_Bandwidth_Usage": bw_usage_mbps,
                "Incoming_Task_Count": incoming_tasks,
                "Average_Task_Processing_Time": avg_proc_time,
                "Queue_Length": queue_len,
                "Available_CPU_Capacity": avail_cpu,
                "Available_Memory_Capacity": avail_mem,
                "Network_Latency": latency_ms,
                "Workload_Level": workload_level
            }
            all_records.append(record)
            
    df = pd.DataFrame(all_records)
    
    # Sort chronologically by Timestamp and Edge_Server_ID
    df["dt"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values(by=["dt", "Edge_Server_ID"]).reset_index(drop=True)
    df = df.drop(columns=["dt"])
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at: {output_path}")
    print(f"Total records generated: {len(df)}")
    print(f"Number of servers: {df['Edge_Server_ID'].nunique()}")
    print("\nWorkload Level Distribution:")
    print(df["Workload_Level"].value_counts(normalize=True).round(4) * 100)
    print("\nSummary Statistics of Core Resources:")
    print(df[["CPU_Utilization", "Memory_Utilization", "Network_Bandwidth_Usage", "Queue_Length", "Network_Latency"]].describe().round(2))
    
    return df

if __name__ == "__main__":
    import sys
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_file = os.path.join(base_dir, "data", "synthetic_mec_dataset.csv")
    generate_mec_dataset(output_path=out_file, num_timesteps_per_server=2500)
