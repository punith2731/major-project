# Academic Major Project Evaluation Report
## Transformer-Based Predictive Resource Scheduling for Multi-Access Edge Computing in 6G Networks

**Domain:** Deep Learning, Multi-Access Edge Computing (MEC), 6G Network Slicing, Distributed Systems  
**Implementation Stack:** PyTorch, FastAPI, React.js, Pandas, NumPy, Scikit-learn, SciPy, Recharts

---

### 1. Dataset & Leakage-Free Preprocessing

- **Source Script:** `data/generate_dataset.py` → `data/synthetic_mec_dataset.csv`
- **Total Records:** 12,500 multivariate observations (2,500 5-minute time steps across 5 heterogeneous edge servers: `ES_1` Micro-Edge BS, `ES_2` Macro-MEC Core, `ES_3` Vehicular RSU, `ES_4` Industrial 6G Subnet Edge, `ES_5` Femto-Edge Small Cell).
- **Splitting & Scaling:** Chronological per-server split (`70%` train: 8,605 windows, `15%` validation: 1,730 windows, `15%` held-out test: 1,730 windows). `MinMaxScaler` fitted strictly on the training split.
- **Window Configuration:** Lookback `seq_len = 24` steps (120 min), horizon `pred_len = 6` steps (30 min), 11 input features, 3 forecast targets (`CPU_Utilization`, `Memory_Utilization`, `Network_Bandwidth_Usage`).

---

### 2. Upgraded Transformer Architecture & Training

Implemented in `ml/transformer_model.py` and trained in `ml/train.py`:

- **Pre-Norm Residual Transformer (`TransformerForecaster`, 88,933 trainable parameters):**
  - Input projection (`Linear(11, 64)` + `LayerNorm`) + Sinusoidal `PositionalEncoding`
  - 2-layer Pre-Norm `TransformerEncoderLayer` (`d_model=64`, `nhead=4`, `dim_feedforward=128`, `GELU`, `dropout=0.1`)
  - Learned **Temporal Attention Pooling** concatenated with final encoder state (`[B, 128]`)
  - Residual horizon projection head predicting normalized deltas $\Delta \hat{y}_{t+1:t+H}$ anchored via a learnable gate $g \odot x_{t} + \Delta \hat{y}$
- **Training Configuration:** 25 epochs, `MSELoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=3`), gradient clipping (`1.0`). Best validation MSE: **0.008235** (vs LSTM baseline **0.008521**).

---

### 3. Held-Out Test Set Forecasting Evaluation ($N = 1,730$ Windows)

Computed via `ml/evaluate.py` (`results/metrics/forecasting_metrics.json`):

| Model | CPU MAE (%) | CPU $R^2$ | Mem MAE (%) | Mem $R^2$ | BW MAE (Mbps) | BW $R^2$ | Norm MAE | Norm RMSE | Norm $R^2$ | Avg MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer (Proposed)** | **7.1744** | **0.6349** | **2.8278** | **0.9439** | 169.1825 | 0.9477 | **0.04936** | **0.08536** | **0.8777** | **13.29%** |
| **LSTM Baseline** | 7.4055 | 0.6314 | 3.1232 | 0.9353 | **157.1400** | **0.9509** | 0.05057 | 0.08602 | 0.8758 | 13.49% |
| **Moving Average** | 9.6408 | 0.4451 | 4.3799 | 0.8747 | 181.8134 | 0.9380 | 0.06555 | 0.10636 | 0.8101 | 16.36% |
| **Persistence** | 9.0136 | 0.4495 | 3.2742 | 0.9236 | 188.6047 | 0.9332 | 0.05917 | 0.10318 | 0.8212 | 14.65% |

**Multi-Step Horizon CPU MAE (`t+1` to `t+6`):**
- Transformer: `4.34% → 6.20% → 7.57% → 7.94% → 8.34% → 8.66%`
- LSTM: `4.49% → 6.25% → 7.38% → 8.36% → 8.81% → 9.15%`
- Persistence: `4.79% → 7.37% → 9.10% → 10.17% → 11.00% → 11.66%`

Transformer inference latency on CPU averages **0.1059 ms/sample** (batched evaluation) and remains completely decoupled from the $\mathcal{O}(S)$ online scheduling decision loop.

---

### 4. Trace-Driven Scheduling Benchmark & 5-Seed Ablation Study

Executed via `scheduler/scheduling_engine.py` and `ml/publication_experiments.py` using **50 contiguous held-out test trace frames paired with genuine PyTorch Transformer inference** (zero future leakage) and physical contention slowdown on frame transitions:

#### A. Single-Seed Trace Benchmark (Seed = 42, 500 Tasks, `scheduling_benchmark.json`)
| Algorithm | Completion Rate (%) | Deadline Miss (%) | Avg Latency (ms) | Overload Rate (%) | Load Balance (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer Predictive (Proposed)** | **53.20%** | **38.71%** | **76.66 ms** | **27.65%** | 80.57% |
| **Round Robin (Baseline)** | 40.60% | 53.76% | 94.49 ms | 34.17% | **98.48%** |
| **First Fit (Baseline)** | 38.40% | 55.76% | 107.52 ms | 46.77% | 62.38% |
| **Least Loaded (Baseline)** | 37.60% | 56.28% | 110.25 ms | 35.58% | 80.94% |

#### B. 5-Seed Statistical Validation & Ablation (`seeds = 42, 101, 202, 303, 404`, `publication_experiments.json`)
| Scheduler Variant | SLA Completion % (Mean ± SD) | Overload % (Mean ± SD) | Avg Latency (ms) | Throughput (tasks/s) | Paired $p$ vs TPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer Predictive (TPS)** | **57.64 ± 3.63%** | **23.65 ± 2.39%** | **73.17 ms** | **57.59** | — |
| **TPS w/o Forecast (Reactive Ablation)** | 57.48 ± 3.48% | 23.96 ± 2.31% | 73.51 ms | 57.43 | $p = 0.1778$ |
| **Round Robin** | 46.32 ± 4.13% | 35.74 ± 1.55% | 89.59 ms | 46.29 | $p = 1.2\times 10^{-5}$ |
| **First Fit** | 42.08 ± 2.72% | 44.44 ± 4.08% | 96.22 ms | 42.05 | $p = 2.2\times 10^{-5}$ |
| **Least Loaded** | 40.84 ± 1.93% | 35.91 ± 3.18% | 101.30 ms | 40.81 | $p = 1.5\times 10^{-4}$ |

#### C. 6G Slice Completion Breakdown (5-Seed Mean)
- **URLLC:** TPS **65.27%** (`25.55 ms`) vs Reactive Ablation `64.91%`, Round Robin `38.02%`, First Fit `24.70%`, Least Loaded `19.65%`
- **eMBB:** TPS **11.44%** (`218.74 ms`) vs Reactive Ablation `11.32%`, Least Loaded `9.49%`, First Fit `8.59%`, Round Robin `8.24%`
- **mMTC:** TPS **100.00%** (`20.17 ms`) vs Least Loaded `98.69%`, First Fit `98.06%`, Round Robin `97.20%`

#### D. Load Stress Scaling (Seed = 42, 250 → 1000 Tasks)
- **Low (250 tasks):** TPS `64.4%` vs LL `37.6%`, RR `51.2%`, FF `42.0%`
- **Nominal (500 tasks):** TPS `53.2%` vs LL `37.8%`, RR `40.6%`, FF `38.4%`
- **High (750 tasks):** TPS `46.0%` vs LL `33.33%`, RR `37.33%`, FF `35.2%`
- **Burst (1000 tasks):** TPS `40.8%` vs Reactive `42.4%`, RR `35.0%`, LL `34.1%`, FF `32.6%`

---

### 5. Figures Generated (`results/graphs/` at 300 DPI)
- `training_loss.png` — Transformer & LSTM training/validation MSE convergence
- `actual_vs_predicted.png` — Multi-metric test trajectory comparison
- `model_comparison_mae.png` — Scale-invariant normalized MAE & RMSE benchmark
- `horizon_error_decay.png` — Multi-step CPU MAE decay across `t+1` to `t+6`
- `scheduling_comparison.png` — 4-panel trace-driven scheduling comparison
- `ablation_and_traffic.png` — 5-seed ablation error bars & 6G slice breakdown
- `load_stress_scaling.png` — Performance scaling across Low/Nominal/High/Burst regimes
