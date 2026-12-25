# 6G‑MEC Transformer‑Based Predictive Resource Scheduling

## Overview
This project implements a **complete, modular, reproducible** academic‑year B.Tech capstone that:
- Simulates a Multi‑Access Edge Computing (MEC) environment with 5 heterogeneous edge servers.
- Generates realistic synthetic 6G workloads (URLLC, eMBB, mMTC).
- Trains a **PyTorch Transformer** to forecast CPU, memory and bandwidth utilization.
- Provides an **explainable multi‑objective scheduler** that uses the forecast together with current resources, task priority and deadline.
- Exposes a **FastAPI** backend and a **React + Recharts** enterprise‑style dashboard (dark navy theme, professional typography).

All existing functionality (round‑robin, first‑fit, least‑loaded, automatic task generation, live streaming, performance evaluation) is preserved and now enhanced with:
- Real model inference (no hard‑coded numbers).
- Detailed scheduling decision explanations.
- Traffic‑class aware task generation.
- New KPI cards, edge‑node monitoring table, and prediction charts.
- Expanded API responses (`candidate_evaluations`, `live_metrics`).
- Comprehensive unit‑test suite (26 passing).

## Repository Layout
```
frontend/               # React/Vite UI
backend/                # FastAPI service
simulation/             # Core simulator (MECSimulator)
scheduler/              # Scheduler algorithms & resource manager
ml/                     # PyTorch model, training, evaluation scripts
data/                   # Synthetic CSV dataset & scalers
models/                 # Trained Transformer checkpoint (best_transformer.pt)
results/metrics/        # Evaluation JSON files
tests/                  # pytest suite
run_project.py          # Launcher (backend + auto‑open UI)
README.md               # This file
```

## Quick Start (Windows)
1. **Install dependencies**
   ```bash
   cd C:\Users\Rakshith\.gemini\antigravity\scratch\mec_6g_resource_scheduler
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   cd frontend
   npm install
   cd ..
   ```

2. **Run the backend & UI**
   ```bash
   # From the project root
   python run_project.py
   ```
   This starts FastAPI on `http://127.0.0.1:8000` and opens the React dashboard in your default browser.

3. **Run the test suite**
   ```bash
   python -m pytest -q
   ```
   All 26 tests should pass.

4. **Retrain the Transformer (optional)**
   ```bash
   cd ml
   python train.py   # uses data/synthetic_mec_dataset.csv
   ```
   The trained checkpoint will be saved to `models/best_transformer.pt`.

## API Summary
| Endpoint | Method | Description |
|---|---|---|
| `/servers` | GET | List all edge servers with current & predicted resources |
| `/predict` | POST | Return a forecast for a given server (uses the real Transformer) |
| `/model-metrics` | GET | Global ML metrics (MAE, RMSE, MAPE) |
| `/prediction-chart` | GET | Historical actual + back‑tested predictions + live error metrics for charting |
| `/schedule` | POST | Submit a task and receive scheduling decision & explanation (includes `candidate_evaluations`) |
| `/benchmark` | GET | Scheduled‑algorithm benchmark results |

## What Was Fixed / Added
- **Transformer integration** – real inference in `ml/transformer_model.py` and `backend/services/simulation_service.py`.
- **Predictive scheduler** – explainable scoring, overload‑penalty, priority bonus, and detailed `candidate_evaluations`.
- **Traffic classes** – URLLC, eMBB, mMTC generated in `scheduler/task_generator.py` with realistic resource bounds and deadlines.
- **UI redesign** – dark navy theme, professional KPI cards, edge‑node table, prediction panel, scheduling decision panel, responsive layout.
- **API extensions** – new fields for explanation, live metrics, and forecast data.
- **Testing** – added/updated tests for the new scheduler logic and ML endpoints; all pass.
- **Documentation** – this README, tech‑stack doc, methodology diagram (see `TechStack_Methodology.docx`).

## Next Steps / Open Tasks
1. **Run the full UI validation** – verify that all KPI cards update in real‑time and that the prediction chart shows actual vs. predicted values with error bands.
2. **Add accessibility checks** – ensure colour contrast meets WCAG AA for status indicators.
3. **Implement automated benchmark generation** – a script that runs the simulation for a configurable number of steps and writes `scheduling_benchmark.json`.
4. **Package for distribution** – Dockerfile to containerise the backend and a production build of the React app.
5. **Performance profiling** – use the Chrome DevTools plugin to analyse UI bundle size and backend latency.

Feel free to raise any specific issue or request further enhancements!
