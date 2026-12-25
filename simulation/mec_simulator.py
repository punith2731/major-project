"""
Interactive MEC Simulation Environment for 6G Networks
Integrates a trained PyTorch Transformer model for real-time workload prediction.
Simulates dynamic task arrivals, diurnal background workloads, per-server telemetry
history, structured simulation event logs, and adaptive scheduling.
"""

import os
import sys
import math
import random
import numpy as np
import pandas as pd
from collections import deque
from typing import Dict, List, Optional
from datetime import datetime

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scheduler.task_generator import Task, TaskGenerator
from scheduler.resource_manager import EdgeResourceManager, EdgeServer
from scheduler.algorithms import (
    BaseScheduler,
    TransformerPredictiveScheduler,
    RoundRobinScheduler,
    FirstFitScheduler,
    LeastLoadedScheduler
)
from scheduler.scheduling_engine import SchedulingEngine


_predictor = None


def _get_predictor():
    """Lazily initialise the MECWorkloadPredictor (loads model once globally)."""
    global _predictor
    if _predictor is None:
        model_path = os.path.join(project_root, "models", "best_transformer.pt")
        scaler_dir = os.path.join(project_root, "data", "processed")
        if os.path.exists(model_path) and os.path.exists(os.path.join(scaler_dir, "feature_scaler.pkl")):
            try:
                from ml.predict import MECWorkloadPredictor
                _predictor = MECWorkloadPredictor(model_path=model_path, scaler_dir=scaler_dir)
                print("[Simulator] Transformer inference engine loaded.")
            except Exception as e:
                print(f"[Simulator] WARNING: Could not load Transformer predictor: {e}")
                _predictor = None
    return _predictor


SEQ_LEN = 24
HISTORY_COLS = [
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
    "day_cos",
]


class MECSimulator:
    """
    Full-stack MEC simulation with:
    - Real Transformer predictions (PyTorch model)
    - Per-server 24-step rolling history buffer + telemetry history
    - Accurate 5-status task lifecycle (RUNNING/QUEUED/COMPLETED/DEADLINE_MISSED/REJECTED)
    - Structured simulation logs (arrivals, predictions, allocations, completions, rejections)
    - All 11 dashboard KPIs tracked with N/A (None) when uninitialized
    """

    def __init__(self, random_seed: int = 42, default_algorithm: str = "Transformer_Predictive_Scheduler"):
        self.random_seed = random_seed
        self.random = random.Random(random_seed)
        np.random.seed(random_seed)

        self.is_running = False
        self.current_step = 0
        self.simulation_time_ms = 0.0
        self.step_interval_ms = 50.0
        self.sim_minutes_per_step = 5.0

        self.resource_manager = EdgeResourceManager()
        self.task_generator = TaskGenerator(random_seed=random_seed)

        self.schedulers: Dict[str, BaseScheduler] = {
            "Transformer_Predictive_Scheduler": TransformerPredictiveScheduler(),
            "Round_Robin": RoundRobinScheduler(),
            "First_Fit": FirstFitScheduler(),
            "Least_Loaded": LeastLoadedScheduler(),
        }
        self.selected_algorithm = default_algorithm
        self.engine = SchedulingEngine(
            resource_manager=self.resource_manager,
            scheduler=self.schedulers[default_algorithm],
        )

        self._history_buffers: Dict[str, deque] = {
            sid: deque(maxlen=SEQ_LEN)
            for sid in ["ES_1", "ES_2", "ES_3", "ES_4", "ES_5"]
        }
        self._prewarm_history_buffers()

        self._server_phase: Dict[str, float] = {
            "ES_1": 0.0, "ES_2": 2.5, "ES_3": 5.0, "ES_4": 1.2, "ES_5": 7.0
        }

        # Cumulative counters
        self.total_generated_tasks = 0
        self.total_allocated_tasks = 0
        self.total_rejected_tasks = 0
        self.total_completed_tasks = 0
        self.total_deadline_missed_tasks = 0
        self.total_queued_tasks = 0
        self.total_running_tasks = 0
        self.total_overloads = 0

        # Dashboard data
        self.recent_tasks: List[dict] = []
        self.metrics_history: List[dict] = []
        self.server_history: Dict[str, List[dict]] = {
            sid: [] for sid in ["ES_1", "ES_2", "ES_3", "ES_4", "ES_5"]
        }
        self.simulation_logs: List[dict] = []

    def _log_event(
        self,
        event_type: str,
        message: str,
        server_id: Optional[str] = None,
        task_id: Optional[str] = None,
        severity: Optional[str] = None,
    ):
        if severity is None:
            if event_type in ("COMPLETED", "ALLOCATED"):
                severity = "SUCCESS"
            elif event_type in ("DEADLINE_MISSED",):
                severity = "WARNING"
            elif event_type in ("REJECTED", "ERROR"):
                severity = "ERROR"
            else:
                severity = "INFO"

        self.simulation_logs.insert(0, {
            "step": self.current_step,
            "time_ms": round(self.simulation_time_ms, 1),
            "event_type": event_type,
            "severity": severity,
            "server_id": server_id,
            "task_id": task_id,
            "message": message,
        })
        if len(self.simulation_logs) > 100:
            self.simulation_logs.pop()

    def _prewarm_history_buffers(self):
        """Pre-fills each server's rolling history from the synthetic dataset CSV."""
        dataset_path = os.path.join(project_root, "data", "synthetic_mec_dataset.csv")
        if not os.path.exists(dataset_path):
            return
        try:
            df = pd.read_csv(dataset_path)
            now = datetime.now()
            for sid in self._history_buffers:
                sub = df[df["Edge_Server_ID"] == sid].tail(SEQ_LEN).copy()
                if len(sub) == 0:
                    continue
                sub = sub.reset_index(drop=True)
                hours = sub["Timestamp"].apply(
                    lambda ts: float(ts.split(" ")[1].split(":")[0])
                    if isinstance(ts, str) and " " in ts
                    else now.hour
                )
                days = np.zeros(len(sub))
                sub["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
                sub["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
                sub["day_sin"] = np.sin(2 * np.pi * days / 7.0)
                sub["day_cos"] = np.cos(2 * np.pi * days / 7.0)
                for _, row in sub.iterrows():
                    self._history_buffers[sid].append({col: row.get(col, 0.0) for col in HISTORY_COLS})
        except Exception as e:
            print(f"[Simulator] WARNING: History pre-warm failed: {e}")

    def _compute_time_features(self, step: int) -> dict:
        sim_minutes = step * self.sim_minutes_per_step
        sim_hours = (sim_minutes % (24 * 60)) / 60.0
        sim_day = (sim_minutes // (24 * 60)) % 7
        return {
            "hour_sin": math.sin(2 * math.pi * sim_hours / 24.0),
            "hour_cos": math.cos(2 * math.pi * sim_hours / 24.0),
            "day_sin": math.sin(2 * math.pi * sim_day / 7.0),
            "day_cos": math.cos(2 * math.pi * sim_day / 7.0),
        }

    def _synth_background_workload(self, server: EdgeServer, sim_hours: float) -> dict:
        offset = self._server_phase.get(server.server_id, 0.0)
        diurnal = 20.0 * math.sin(2 * math.pi * (sim_hours + offset) / 24.0)
        base_cpu = 45.0 + diurnal + self.random.gauss(0, 2.5)

        if self.random.random() < 0.05:
            base_cpu += self.random.uniform(18.0, 35.0)

        new_cpu = min(96.0, max(10.0, base_cpu))
        new_mem = min(92.0, max(15.0, 0.85 * new_cpu + self.random.gauss(0, 1.5)))
        new_bw = min(
            server.total_bandwidth_mbps * 0.90,
            max(50.0, (new_cpu / 100.0) * server.total_bandwidth_mbps),
        )

        queue_len = int(max(0, self.random.gauss(5, 2)))
        task_count = int(max(0, self.random.gauss(8, 3)))
        avg_proc = round(max(1.0, self.random.gauss(10.0, 3.0)), 2)
        latency = round(max(1.0, self.random.gauss(server.base_latency_ms, 1.5)), 2)

        return {
            "CPU_Utilization": round(new_cpu, 2),
            "Memory_Utilization": round(new_mem, 2),
            "Network_Bandwidth_Usage": round(new_bw, 2),
            "Incoming_Task_Count": float(task_count),
            "Average_Task_Processing_Time": avg_proc,
            "Queue_Length": float(queue_len),
            "Network_Latency": latency,
        }

    def _update_background_workloads(self):
        predictor = _get_predictor()
        time_feats = self._compute_time_features(self.current_step)
        sim_hours = (self.current_step * self.sim_minutes_per_step) / 60.0

        for server in self.resource_manager.get_all_servers():
            sid = server.server_id
            obs = self._synth_background_workload(server, sim_hours)
            obs.update(time_feats)
            self._history_buffers[sid].append(obs)

            pred_cpu = obs["CPU_Utilization"]
            pred_mem = obs["Memory_Utilization"]
            pred_bw = obs["Network_Bandwidth_Usage"]
            forecast_steps = []

            if predictor is not None and len(self._history_buffers[sid]) == SEQ_LEN:
                try:
                    hist_df = pd.DataFrame(list(self._history_buffers[sid]))
                    result = predictor.predict_future_workload(hist_df)
                    fs = result.get("forecast_steps", [])
                    if fs:
                        pred_cpu = fs[0]["predicted_cpu"]
                        pred_mem = fs[0]["predicted_memory"]
                        pred_bw = fs[0]["predicted_bandwidth"]
                    forecast_steps = fs
                except Exception as e:
                    print(f"[Simulator] Transformer inference error ({sid}): {e}")

            self.resource_manager.update_server_utilization(
                server_id=sid,
                cpu_util=obs["CPU_Utilization"],
                mem_util=obs["Memory_Utilization"],
                bw_util=obs["Network_Bandwidth_Usage"],
                pred_cpu=pred_cpu,
                pred_mem=pred_mem,
                pred_bw=pred_bw,
                forecast_steps=forecast_steps,
            )

    def _sync_finished_tasks(self, finished_tasks: List[Task]):
        """Updates recent_tasks records and logs when tasks finish execution."""
        if not finished_tasks:
            return
        finished_map = {t.task_id: t for t in finished_tasks}
        for rec in self.recent_tasks:
            tid = rec.get("task_id")
            if tid in finished_map:
                t = finished_map[tid]
                rec["status"] = t.status
                rec["deadline_met"] = (t.status == "COMPLETED")
        for t in finished_tasks:
            self._log_event(
                event_type=t.status,
                server_id=t.allocated_server_id,
                task_id=t.task_id,
                message=f"{t.task_id} finished on {t.allocated_server_id} with status {t.status} (total={t.completion_time_ms:.1f}ms, deadline={t.deadline_ms:.1f}ms)",
            )

    def _refresh_live_task_counts(self):
        new_completed = 0
        new_deadline_missed = 0
        running_now = 0
        queued_now = 0

        for server in self.resource_manager.get_all_servers():
            running_now += len(server.running_tasks)
            queued_now += len(server.task_queue)
            for t in server.completed_tasks_history:
                if t.status == "COMPLETED":
                    new_completed += 1
                elif t.status == "DEADLINE_MISSED":
                    new_deadline_missed += 1

        self.total_completed_tasks = new_completed
        self.total_deadline_missed_tasks = new_deadline_missed
        self.total_running_tasks = running_now
        self.total_queued_tasks = queued_now

    def set_algorithm(self, algorithm_name: str):
        if algorithm_name not in self.schedulers:
            raise ValueError(f"Unknown algorithm: {algorithm_name}. Options: {list(self.schedulers.keys())}")
        self.selected_algorithm = algorithm_name
        self.engine.scheduler = self.schedulers[algorithm_name]
        self._log_event("CONFIG", f"Switched scheduling algorithm to {algorithm_name}")

    def reset(self, new_seed: Optional[int] = None):
        """Resets simulation to initial conditions."""
        if new_seed is not None:
            self.random_seed = new_seed
            self.random = random.Random(new_seed)
            np.random.seed(new_seed)

        self.is_running = False
        self.current_step = 0
        self.simulation_time_ms = 0.0
        self.resource_manager.reset()
        self.task_generator = TaskGenerator(random_seed=self.random_seed)
        self.engine = SchedulingEngine(
            resource_manager=self.resource_manager,
            scheduler=self.schedulers[self.selected_algorithm],
        )

        for sid in self._history_buffers:
            self._history_buffers[sid].clear()
            self.server_history[sid].clear()
        self._prewarm_history_buffers()

        self.recent_tasks.clear()
        self.metrics_history.clear()
        self.simulation_logs.clear()
        self.total_generated_tasks = 0
        self.total_allocated_tasks = 0
        self.total_rejected_tasks = 0
        self.total_completed_tasks = 0
        self.total_deadline_missed_tasks = 0
        self.total_queued_tasks = 0
        self.total_running_tasks = 0
        self.total_overloads = 0
        self._log_event("SYSTEM", f"Simulation reset (seed={self.random_seed}, algorithm={self.selected_algorithm})")

    def step(self, num_incoming_tasks: int = 2) -> dict:
        self.current_step += 1
        self.simulation_time_ms += self.step_interval_ms

        # 1. Advance server time & sync finished tasks
        finished = self.resource_manager.advance_all_servers(current_time_ms=self.simulation_time_ms)
        self._sync_finished_tasks(finished)

        # 2. Update backgrounds + run Transformer
        self._update_background_workloads()

        # 3. Generate new tasks
        step_tasks = self.task_generator.generate_task_batch(
            count=num_incoming_tasks,
            start_time_ms=self.simulation_time_ms,
            interval_ms=10.0,
        )
        self.total_generated_tasks += len(step_tasks)

        # 4. Schedule each task
        step_allocations = []
        for task in step_tasks:
            success, reason, record = self.engine.schedule_task(task)
            step_allocations.append(record)

            if success:
                self.total_allocated_tasks += 1
                srv = self.resource_manager.get_server(record["allocated_server"])
                if srv and srv.is_overloaded():
                    self.total_overloads += 1
                self._log_event(
                    event_type="ALLOCATED",
                    server_id=record["allocated_server"],
                    task_id=task.task_id,
                    message=f"{task.task_id} ({task.task_type}) -> {record['allocated_server']} [{record['status']}]",
                )
            else:
                self.total_rejected_tasks += 1
                self._log_event(
                    event_type="REJECTED",
                    task_id=task.task_id,
                    message=f"{task.task_id} ({task.task_type}) REJECTED: {reason}",
                )

        self.recent_tasks = (step_allocations + self.recent_tasks)[:50]

        # 5. Refresh live status counts
        self._refresh_live_task_counts()

        # 6. Snapshot fleet & per-server metrics
        all_srv = [s.to_dict() for s in self.resource_manager.get_all_servers()]
        for s in all_srv:
            sid = s["server_id"]
            self.server_history[sid].append({
                "step": self.current_step,
                "cpu_utilization": s["cpu_utilization"],
                "memory_utilization": s["memory_utilization"],
                "bandwidth_pct": round((s["bandwidth_usage"] / max(1.0, s["total_bandwidth"])) * 100.0, 2),
                "predicted_cpu": s["predicted_cpu"],
                "active_tasks": s["active_tasks_count"],
                "queue_length": s["queue_length"],
            })
            if len(self.server_history[sid]) > 50:
                self.server_history[sid].pop(0)

        avg_cpu = round(float(np.mean([s["cpu_utilization"] for s in all_srv])), 2) if all_srv else 0.0
        avg_mem = round(float(np.mean([s["memory_utilization"] for s in all_srv])), 2) if all_srv else 0.0
        avg_bw = round(float(np.mean([s["bandwidth_usage"] for s in all_srv])), 2) if all_srv else 0.0

        metric = {
            "step": self.current_step,
            "simulation_time_ms": round(self.simulation_time_ms, 1),
            "avg_cpu_utilization": avg_cpu,
            "avg_memory_utilization": avg_mem,
            "avg_bandwidth_usage": avg_bw,
            "total_tasks": self.total_generated_tasks,
            "allocated_tasks": self.total_allocated_tasks,
            "rejected_tasks": self.total_rejected_tasks,
            "completed_tasks": self.total_completed_tasks,
            "deadline_missed": self.total_deadline_missed_tasks,
            "overloads": self.total_overloads,
        }
        self.metrics_history.append(metric)
        if len(self.metrics_history) > 100:
            self.metrics_history.pop(0)

        return self.get_state()

    def get_state(self) -> dict:
        """Returns the full real-time operational state of the MEC system."""
        servers = [s.to_dict() for s in self.resource_manager.get_all_servers()]

        has_tasks = self.total_generated_tasks > 0
        has_alloc = self.total_allocated_tasks > 0
        finished_count = self.total_completed_tasks + self.total_deadline_missed_tasks

        success_rate = round((self.total_allocated_tasks / self.total_generated_tasks) * 100.0, 2) if has_tasks else None
        miss_rate = round((self.total_deadline_missed_tasks / finished_count) * 100.0, 2) if finished_count > 0 else None
        complete_rate = round((self.total_completed_tasks / finished_count) * 100.0, 2) if finished_count > 0 else None
        overload_rate = round((self.total_overloads / self.total_allocated_tasks) * 100.0, 2) if has_alloc else None

        avg_cpu = round(float(np.mean([s["cpu_utilization"] for s in servers])), 2) if servers else 0.0
        avg_mem = round(float(np.mean([s["memory_utilization"] for s in servers])), 2) if servers else 0.0
        avg_bw = round(float(np.mean([s["bandwidth_usage"] for s in servers])), 2) if servers else 0.0

        return {
            "simulation_status": {
                "is_running": self.is_running,
                "current_step": self.current_step,
                "simulation_time_ms": round(self.simulation_time_ms, 1),
                "selected_algorithm": self.selected_algorithm,
                "random_seed": self.random_seed,
            },
            "summary_metrics": {
                "total_servers": len(servers),
                "total_tasks_generated": self.total_generated_tasks,
                "total_allocated": self.total_allocated_tasks,
                "total_rejected": self.total_rejected_tasks,
                "completed_tasks": self.total_completed_tasks,
                "deadline_missed_tasks": self.total_deadline_missed_tasks,
                "queued_tasks": self.total_queued_tasks,
                "running_tasks": self.total_running_tasks,
                "allocation_success_rate": success_rate,
                "deadline_miss_rate": miss_rate,
                "successful_completion_rate": complete_rate,
                "server_overload_rate": overload_rate,
                "avg_cpu_utilization": avg_cpu,
                "avg_memory_utilization": avg_mem,
                "avg_bandwidth_usage": avg_bw,
            },
            "edge_servers": servers,
            "server_history": self.server_history,
            "recent_tasks": self.recent_tasks[:25],
            "metrics_history": self.metrics_history[-30:],
            "simulation_logs": self.simulation_logs[:40],
        }
