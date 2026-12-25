# Decoupled Transformer-Based Predictive Resource Scheduling for Multi-Access Edge Computing in 6G Networks

## Abstract
Next-generation 6G Multi-Access Edge Computing (MEC) networks must jointly orchestrate heterogeneous service slices—Ultra-Reliable Low-Latency Communications (URLLC), Enhanced Mobile Broadband (eMBB), and Massive Machine-Type Communications (mMTC)—across capacity-constrained edge servers. Traditional reactive heuristics (Round Robin, First Fit, Least Loaded) overlook impending workload surges and slice-specific latency budgets, causing severe Service Level Agreement (SLA) degradation. This paper presents an implemented, reproducible two-plane framework decoupling: (1) a **Pre-Norm Residual Transformer** workload forecaster ($88,933$ parameters) with learned temporal attention pooling predicting 6-step ($30\text{ min}$) CPU, memory, and bandwidth demand, and (2) an $\mathcal{O}(S)$ **explainable multi-objective scheduler (TPS)** integrating predicted surge risk, millisecond delay estimation ($T_{\text{comm}} + T_{\text{queue}} + T_{\text{exec}}$), priority awareness, and a calibrated quadratic overload barrier. Evaluated chronologically without future-data leakage over $12,500$ synthetic MEC records ($N = 1,730$ test windows), the Transformer achieves scale-invariant normalized MAE $= 0.0494$ and normalized $R^2 = 0.8777$, outperforming LSTM ($0.0506$), Persistence ($0.0592$), and Moving Average ($0.0655$). Across 5 random seeds on held-out trace-driven MEC simulations, TPS achieves **$57.64\% \pm 3.63\%$** SLA completion (**$65.27\%$** URLLC) and **$23.65\% \pm 2.39\%$** overload rate, significantly outperforming Round Robin ($46.32\%, p = 1.2 \times 10^{-5}$), First Fit ($42.08\%, p = 2.2 \times 10^{-5}$), and Least Loaded ($40.84\%, p = 1.5 \times 10^{-4}$) at $0.11\text{ ms}$ scheduling delay.

---

## 1. Key Publication-Grade Empirical Results

### 1.1 Forecasting Benchmark ($N = 1,730$ Chronological Test Sequences)
| Model | CPU MAE (%) | CPU $R^2$ | Mem MAE (%) | Mem $R^2$ | BW MAE (Mbps) | Norm MAE | Norm RMSE | Norm $R^2$ | Avg MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Norm Residual Transformer** | **7.17** | **0.6349** | **2.83** | **0.9439** | 169.18 | **0.0494** | **0.0854** | **0.8777** | **13.29%** |
| LSTM Baseline | 7.41 | 0.6314 | 3.12 | 0.9353 | **157.14** | 0.0506 | 0.0860 | 0.8758 | 13.49% |
| Persistence | 9.01 | 0.4495 | 3.27 | 0.9236 | 188.60 | 0.0592 | 0.1032 | 0.8212 | 14.65% |
| Moving Average | 9.64 | 0.4451 | 4.38 | 0.8747 | 181.81 | 0.0655 | 0.1064 | 0.8101 | 16.36% |

### 1.2 5-Seed Trace-Driven Scheduling & Ablation (`seeds = 42, 101, 202, 303, 404`)
| Scheduler Variant | SLA Completion % | Overload % | Avg Latency (ms) | URLLC Completion % | Paired $t$-Test $p$ vs TPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer Predictive (TPS)** | **57.64 ± 3.63%** | **23.65 ± 2.39%** | **73.17 ms** | **65.27%** | — |
| Reactive Multi-Objective (No Forecast) | 57.48 ± 3.48% | 23.96 ± 2.31% | 73.51 ms | 64.91% | $p = 0.1778$ |
| Round Robin | 46.32 ± 4.13% | 35.74 ± 1.55% | 89.59 ms | 38.02% | $p = 1.2 \times 10^{-5}$ |
| First Fit | 42.08 ± 2.72% | 44.44 ± 4.08% | 96.22 ms | 24.70% | $p = 2.2 \times 10^{-5}$ |
| Least Loaded | 40.84 ± 1.93% | 35.91 ± 3.18% | 101.30 ms | 19.65% | $p = 1.5 \times 10^{-4}$ |

### 1.3 Visual Artifacts (300 DPI in `results/graphs/`)
- [training_loss.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/training_loss.png)
- [actual_vs_predicted.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/actual_vs_predicted.png)
- [model_comparison_mae.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/model_comparison_mae.png)
- [horizon_error_decay.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/horizon_error_decay.png)
- [scheduling_comparison.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/scheduling_comparison.png)
- [ablation_and_traffic.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/ablation_and_traffic.png)
- [load_stress_scaling.png](file:///C:/Users/Rakshith/.gemini/antigravity/scratch/mec_6g_resource_scheduler/results/graphs/load_stress_scaling.png)
