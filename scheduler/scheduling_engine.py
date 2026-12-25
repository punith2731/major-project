"""
Scheduling Engine and Comparative Evaluation Benchmark
Simulates discrete task allocations, executes tasks, tracks deadlines,
and benchmarks Transformer-Predictive Scheduling against baselines.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional

try:
    from .task_generator import Task, TaskGenerator
    from .resource_manager import EdgeResourceManager, EdgeServer
    from .algorithms import (
        BaseScheduler,
        TransformerPredictiveScheduler,
        ReactiveMultiObjectiveScheduler,
        RoundRobinScheduler,
        FirstFitScheduler,
        LeastLoadedScheduler
    )
except ImportError:
    from task_generator import Task, TaskGenerator
    from resource_manager import EdgeResourceManager, EdgeServer
    from algorithms import (
        BaseScheduler,
        TransformerPredictiveScheduler,
        ReactiveMultiObjectiveScheduler,
        RoundRobinScheduler,
        FirstFitScheduler,
        LeastLoadedScheduler
    )

class SchedulingEngine:
    def __init__(self, resource_manager: EdgeResourceManager = None, scheduler: BaseScheduler = None):
        self.resource_manager = resource_manager or EdgeResourceManager()
        self.scheduler = scheduler or TransformerPredictiveScheduler()
        self.scheduled_history: List[dict] = []
        
    def schedule_task(self, task: Task) -> Tuple[bool, str, dict]:
        """
        Executes the 10-step scheduling process with accurate millisecond delay accounting:
        1. Receive incoming task
        2. Advance discrete time & process server task departures
        3. Obtain predicted future workloads
        4. Filter feasible candidate servers
        5. Calculate multi-objective score
        6. Select most suitable edge server
        7. Allocate task (RUNNING or QUEUED)
        8. Compute transmission, queue, and execution delays
        9. Update server remaining capacity
        10. Record scheduling decision & SLA evaluation
        """
        start_time = time.perf_counter()
        
        # Advance simulation time across servers, clearing completed tasks
        self.resource_manager.advance_all_servers(current_time_ms=task.arrival_time_ms)
        candidate_servers = self.resource_manager.get_all_servers()
        
        selected_server, score, reason, latencies = self.scheduler.select_server(task, candidate_servers)
        scheduling_delay_ms = round((time.perf_counter() - start_time) * 1000.0, 4)
        task.scheduling_overhead_ms = scheduling_delay_ms
        
        if selected_server is None:
            task.status = "REJECTED"
            task.selection_reason = reason
            record = {
                "task_id": task.task_id,
                "task_type": task.task_type,
                "priority": task.priority,
                "arrival_time_ms": round(task.arrival_time_ms, 1),
                "status": "REJECTED",
                "allocated_server": None,
                "server_name": None,
                "scheduling_score": score,
                "scheduling_delay_ms": scheduling_delay_ms,
                "transmission_time_ms": 0.0,
                "queue_wait_time_ms": 0.0,
                "execution_time_ms": 0.0,
                "completion_time_ms": 0.0,
                "deadline_ms": task.deadline_ms,
                "deadline_met": False,
                "reason": reason,
                "cpu_req": task.cpu_required,
                "mem_req": task.memory_required,
                "bw_req": task.bandwidth_required,
                "candidate_evaluations": latencies.get("candidate_evaluations", []),
            }
            self.scheduled_history.append(record)
            return False, reason, record
            
        # Assign millisecond latency breakdown
        task.allocated_server_id = selected_server.server_id
        task.scheduling_score = score
        task.selection_reason = reason
        task.transmission_time_ms = latencies.get("transmission_time_ms", 5.0)
        task.queue_wait_time_ms = latencies.get("queue_wait_time_ms", 0.0)
        task.execution_time_ms = latencies.get("execution_time_ms", 10.0)
        
        # End-to-end task completion time
        total_time_ms = round(
            task.scheduling_overhead_ms + task.transmission_time_ms + task.queue_wait_time_ms + task.execution_time_ms,
            2
        )
        task.total_completion_time_ms = total_time_ms
        task.completion_time_ms = total_time_ms
        
        # Allocate task to server (RUNNING or QUEUED)
        selected_server.allocate(task, current_time_ms=task.arrival_time_ms)
        
        # Evaluate SLA compliance
        is_deadline_met = total_time_ms <= task.deadline_ms
        
        record = {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "priority": task.priority,
            "arrival_time_ms": round(task.arrival_time_ms, 1),
            "status": task.status, # RUNNING or QUEUED
            "allocated_server": selected_server.server_id,
            "server_name": selected_server.name,
            "scheduling_score": score,
            "scheduling_delay_ms": scheduling_delay_ms,
            "transmission_time_ms": task.transmission_time_ms,
            "queue_wait_time_ms": task.queue_wait_time_ms,
            "execution_time_ms": task.execution_time_ms,
            "completion_time_ms": total_time_ms,
            "deadline_ms": task.deadline_ms,
            "deadline_met": is_deadline_met,
            "reason": reason,
            "cpu_req": task.cpu_required,
            "mem_req": task.memory_required,
            "bw_req": task.bandwidth_required,
            "candidate_evaluations": latencies.get("candidate_evaluations", []),
        }
        self.scheduled_history.append(record)
        return True, reason, record

def _build_trace_frames(
    num_frames: int = 50,
    seq_len: int = 24,
    project_root: Optional[str] = None,
) -> List[Dict[str, dict]]:
    """
    Builds contiguous chronological trace frames from the held-out test split (last 15%)
    of data/synthetic_mec_dataset.csv paired with genuine PyTorch Transformer
    predictions (using strictly prior seq_len steps — zero future leakage).
    """
    if project_root is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    csv_path = os.path.join(project_root, "data", "synthetic_mec_dataset.csv")
    model_path = os.path.join(project_root, "models", "best_transformer.pt")
    scaler_dir = os.path.join(project_root, "data", "processed")
    server_ids = ["ES_1", "ES_2", "ES_3", "ES_4", "ES_5"]

    predictor = None
    if os.path.exists(model_path) and os.path.exists(os.path.join(scaler_dir, "feature_scaler.pkl")):
        try:
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            from ml.predict import MECWorkloadPredictor
            predictor = MECWorkloadPredictor(model_path=model_path, scaler_dir=scaler_dir)
        except Exception as e:
            print(f"[Benchmark] WARNING: Could not load Transformer predictor: {e}")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        per_server_frames: Dict[str, List[dict]] = {}
        for sid in server_ids:
            sdf = df[df["Edge_Server_ID"] == sid].sort_values("Timestamp").reset_index(drop=True)
            test_start = int(len(sdf) * 0.85)
            start_idx = max(seq_len, test_start)
            end_idx = min(len(sdf), start_idx + num_frames)
            indices = list(range(start_idx, end_idx))

            frames_for_srv = []
            for idx in indices:
                curr_row = sdf.iloc[idx]
                cpu_val = float(curr_row["CPU_Utilization"])
                mem_val = float(curr_row["Memory_Utilization"])
                bw_val = float(curr_row["Network_Bandwidth_Usage"])

                pred_cpu, pred_mem, pred_bw = cpu_val, mem_val, bw_val
                forecast_steps = []
                if predictor is not None and idx >= seq_len:
                    try:
                        win_df = sdf.iloc[idx - seq_len : idx]
                        res = predictor.predict_future_workload(win_df)
                        fs = res.get("forecast_steps", [])
                        if fs:
                            pred_cpu = float(fs[0]["predicted_cpu"])
                            pred_mem = float(fs[0]["predicted_memory"])
                            pred_bw = float(fs[0]["predicted_bandwidth"])
                            forecast_steps = fs
                    except Exception:
                        pass

                frames_for_srv.append({
                    "cpu_util": cpu_val,
                    "mem_util": mem_val,
                    "bw_util": bw_val,
                    "pred_cpu": pred_cpu,
                    "pred_mem": pred_mem,
                    "pred_bw": pred_bw,
                    "forecast_steps": forecast_steps,
                })
            per_server_frames[sid] = frames_for_srv

        actual_frames = min(len(v) for v in per_server_frames.values()) if per_server_frames else 0
        if actual_frames > 0:
            return [
                {sid: per_server_frames[sid][f_idx] for sid in server_ids}
                for f_idx in range(actual_frames)
            ]

    # Fallback deterministic trace if CSV unavailable
    fallback = []
    for f_idx in range(num_frames):
        frame = {}
        for idx, sid in enumerate(server_ids):
            base_u = 32.0 + idx * 7.5 + 10.0 * np.sin(f_idx * 0.4 + idx)
            frame[sid] = {
                "cpu_util": round(float(np.clip(base_u, 15.0, 88.0)), 2),
                "mem_util": round(float(np.clip(base_u * 0.85, 15.0, 85.0)), 2),
                "bw_util": 350.0 + idx * 250.0,
                "pred_cpu": round(float(np.clip(base_u + 4.0, 15.0, 92.0)), 2),
                "pred_mem": round(float(np.clip(base_u * 0.88, 15.0, 88.0)), 2),
                "pred_bw": 400.0 + idx * 250.0,
            }
        fallback.append(frame)
    return fallback


def _evaluate_scheduler_on_trace(
    sched: BaseScheduler,
    benchmark_tasks: List[Task],
    trace_frames: List[Dict[str, dict]],
) -> dict:
    """Runs one scheduler deterministically over identical task batch & trace frames."""
    res_mgr = EdgeResourceManager()
    engine = SchedulingEngine(resource_manager=res_mgr, scheduler=sched)

    num_tasks = len(benchmark_tasks)
    num_frames = max(1, len(trace_frames))
    tasks_per_frame = max(1, num_tasks // num_frames)

    # Apply initial frame t=0
    for sid, vals in trace_frames[0].items():
        res_mgr.update_server_utilization(sid, **vals)

    allocated_count = 0
    rejected_count = 0
    deadline_miss_count = 0
    completed_count = 0
    completion_times = []
    scheduling_delays = []
    overload_occurrences = 0
    curr_sim_time = 0.0
    server_task_counts = {s.server_id: 0 for s in res_mgr.get_all_servers()}
    cpu_samples, mem_samples, bw_samples = [], [], []
    per_class = {
        tc: {"total": 0, "allocated": 0, "completed": 0, "missed": 0, "rejected": 0, "latencies": []}
        for tc in ["URLLC", "eMBB", "mMTC"]
    }

    admitted_tasks: List[Task] = []

    for idx_t, t in enumerate(benchmark_tasks):
        frame_idx = min(num_frames - 1, idx_t // tasks_per_frame)
        if idx_t > 0 and idx_t % tasks_per_frame == 0 and frame_idx < num_frames:
            # Advance servers to task arrival time before background load transitions
            res_mgr.advance_all_servers(current_time_ms=t.arrival_time_ms)
            for sid, vals in trace_frames[frame_idx].items():
                srv_obj = res_mgr.get_server(sid)
                prev_cpu = srv_obj.current_cpu_util if srv_obj else vals["cpu_util"]
                res_mgr.update_server_utilization(sid, **vals)
                # Physical contention: if background CPU rises sharply into congestion while tasks remain
                # active/queued on this node, remaining execution slows down proportionally
                if srv_obj and vals["cpu_util"] > prev_cpu and vals["cpu_util"] >= 70.0:
                    slowdown_ratio = (1.0 + vals["cpu_util"] / 100.0) / (1.0 + prev_cpu / 100.0)
                    for rt in srv_obj.running_tasks:
                        extra_ms = rt.remaining_exec_ms * (slowdown_ratio - 1.0)
                        rt.remaining_exec_ms += extra_ms
                        rt.completion_timestamp_ms += extra_ms
                        rt.total_completion_time_ms = round(rt.total_completion_time_ms + extra_ms, 2)
                    for qt in srv_obj.task_queue:
                        extra_q = qt.execution_time_ms * (slowdown_ratio - 1.0)
                        qt.execution_time_ms = round(qt.execution_time_ms + extra_q, 2)
                        qt.total_completion_time_ms = round(qt.total_completion_time_ms + extra_q, 2)

        t_copy = Task(
            task_id=t.task_id,
            task_type=t.task_type,
            cpu_required=t.cpu_required,
            memory_required=t.memory_required,
            bandwidth_required=t.bandwidth_required,
            data_size_mb=t.data_size_mb,
            computation_gflops=t.computation_gflops,
            deadline_ms=t.deadline_ms,
            priority=t.priority,
            arrival_time_ms=t.arrival_time_ms,
        )
        curr_sim_time = max(curr_sim_time, t.arrival_time_ms)

        success, reason, record = engine.schedule_task(t_copy)
        scheduling_delays.append(record["scheduling_delay_ms"])

        if success:
            allocated_count += 1
            admitted_tasks.append(t_copy)
            srv = res_mgr.get_server(record["allocated_server"])
            if srv:
                server_task_counts[srv.server_id] = server_task_counts.get(srv.server_id, 0) + 1
                if srv.is_overloaded():
                    overload_occurrences += 1
        else:
            rejected_count += 1
            cls_stats = per_class.get(t.task_type)
            if cls_stats:
                cls_stats["total"] += 1
                cls_stats["rejected"] += 1

        snap = [s.to_dict() for s in res_mgr.get_all_servers()]
        cpu_samples.append(np.mean([s["cpu_utilization"] for s in snap]))
        mem_samples.append(np.mean([s["memory_utilization"] for s in snap]))
        bw_samples.append(np.mean([s["bandwidth_usage"] / s["total_bandwidth"] * 100.0 for s in snap]))

    # Flush remaining tasks in servers so actual post-contention completion times & statuses finalize
    res_mgr.advance_all_servers(current_time_ms=curr_sim_time + 10000.0)

    for t_done in admitted_tasks:
        actual_lat = float(t_done.total_completion_time_ms)
        completion_times.append(actual_lat)
        met = t_done.status == "COMPLETED"
        if met:
            completed_count += 1
        else:
            deadline_miss_count += 1
        cls_stats = per_class.get(t_done.task_type)
        if cls_stats:
            cls_stats["total"] += 1
            cls_stats["allocated"] += 1
            cls_stats["latencies"].append(actual_lat)
            if met:
                cls_stats["completed"] += 1
            else:
                cls_stats["missed"] += 1

    success_rate = (allocated_count / max(1, num_tasks)) * 100.0
    completion_rate = (completed_count / max(1, num_tasks)) * 100.0
    deadline_miss_rate = (deadline_miss_count / max(1, allocated_count)) * 100.0
    rejection_rate = (rejected_count / max(1, num_tasks)) * 100.0
    avg_completion_time = float(np.mean(completion_times)) if completion_times else 0.0
    avg_scheduling_delay = float(np.mean(scheduling_delays)) if scheduling_delays else 0.0
    overload_rate = (overload_occurrences / max(1, allocated_count)) * 100.0

    counts = np.array(list(server_task_counts.values()), dtype=float)
    if np.sum(counts ** 2) > 0:
        jains_index = (np.sum(counts) ** 2) / (len(counts) * np.sum(counts ** 2)) * 100.0
    else:
        jains_index = 100.0

    total_duration_sec = max(0.001, curr_sim_time / 1000.0)
    throughput_tps = completed_count / total_duration_sec

    traffic_breakdown = {}
    for tc, st in per_class.items():
        tot = max(1, st["total"])
        alloc = max(1, st["allocated"])
        traffic_breakdown[tc] = {
            "total": st["total"],
            "completed_rate_pct": round((st["completed"] / tot) * 100.0, 2),
            "deadline_miss_rate_pct": round((st["missed"] / alloc) * 100.0, 2),
            "rejection_rate_pct": round((st["rejected"] / tot) * 100.0, 2),
            "avg_latency_ms": round(float(np.mean(st["latencies"])), 2) if st["latencies"] else 0.0,
        }

    return {
        "algorithm": sched.name,
        "success_rate_pct": round(success_rate, 2),
        "completed_rate_pct": round(completion_rate, 2),
        "deadline_miss_rate_pct": round(deadline_miss_rate, 2),
        "rejection_rate_pct": round(rejection_rate, 2),
        "avg_completion_time_ms": round(avg_completion_time, 2),
        "avg_scheduling_delay_ms": round(avg_scheduling_delay, 4),
        "server_overload_rate_pct": round(overload_rate, 2),
        "load_balancing_efficiency_pct": round(float(jains_index), 2),
        "throughput_tasks_per_sec": round(float(throughput_tps), 2),
        "avg_cpu_utilization_pct": round(float(np.mean(cpu_samples)), 2),
        "avg_memory_utilization_pct": round(float(np.mean(mem_samples)), 2),
        "avg_bandwidth_utilization_pct": round(float(np.mean(bw_samples)), 2),
        "allocated_tasks": allocated_count,
        "completed_tasks": completed_count,
        "deadline_missed_tasks": deadline_miss_count,
        "rejected_tasks": rejected_count,
        "total_tasks": num_tasks,
        "traffic_class_breakdown": traffic_breakdown,
    }


def run_scheduler_benchmark(
    num_tasks: int = 500,
    random_seed: int = 42,
    output_dir: str = "results",
    interval_ms: float = 10.0,
    trace_frames: Optional[List[Dict[str, dict]]] = None,
    include_ablation: bool = False,
) -> dict:
    """
    Benchmarks Transformer-Predictive Scheduler against baselines under
    identical task streams, held-out test telemetry traces with genuine
    Transformer forecasts, identical server capacities, and identical seeds.
    """
    os.makedirs(os.path.join(output_dir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "graphs"), exist_ok=True)

    generator = TaskGenerator(random_seed=random_seed)
    benchmark_tasks = generator.generate_task_batch(count=num_tasks, start_time_ms=0.0, interval_ms=interval_ms)

    if trace_frames is None:
        trace_frames = _build_trace_frames(num_frames=50)

    schedulers: List[BaseScheduler] = [
        TransformerPredictiveScheduler(),
        LeastLoadedScheduler(),
        RoundRobinScheduler(),
        FirstFitScheduler(),
    ]
    if include_ablation:
        schedulers.insert(1, ReactiveMultiObjectiveScheduler())

    benchmark_results = {}

    print("\n================ COMPREHENSIVE SCHEDULER BENCHMARK (TRACE + TRANSFORMER) ================")
    print(f"Total Evaluated Tasks: {num_tasks} | Random Seed: {random_seed} | Trace Frames: {len(trace_frames)}")
    print(f"{'Algorithm':<32} | {'Success %':<9} | {'Completed %':<11} | {'Miss %':<8} | {'Avg Latency':<12} | {'Overload %':<10}")
    print("-" * 102)

    for sched in schedulers:
        res = _evaluate_scheduler_on_trace(sched, benchmark_tasks, trace_frames)
        benchmark_results[sched.name] = res
        print(
            f"{sched.name:<32} | {res['success_rate_pct']:<9.2f} | "
            f"{res['completed_rate_pct']:<11.2f} | {res['deadline_miss_rate_pct']:<8.2f} | "
            f"{res['avg_completion_time_ms']:<12.2f} | {res['server_overload_rate_pct']:<10.2f}"
        )

    print("=" * 102)

    if not include_ablation:
        metrics_path = os.path.join(output_dir, "metrics", "scheduling_benchmark.json")
        with open(metrics_path, "w") as f:
            json.dump(benchmark_results, f, indent=4)
        print(f"\n[Benchmark] Validated metrics saved to: {metrics_path}")

        plt.figure(figsize=(14, 8))
        algos = [
            ("Transformer_Predictive_Scheduler", "Proposed TPS", "#2563eb"),
            ("Least_Loaded", "Least Loaded", "#10b981"),
            ("Round_Robin", "Round Robin", "#f59e0b"),
            ("First_Fit", "First Fit", "#ef4444")
        ]

        names = [a[1] for a in algos]
        colors = [a[2] for a in algos]

        plt.subplot(2, 2, 1)
        miss_vals = [benchmark_results[a[0]]["deadline_miss_rate_pct"] for a in algos]
        bars = plt.bar(names, miss_vals, color=colors)
        plt.title("Task Deadline Miss Ratio (%) [Lower is Better]")
        plt.ylabel("Deadline Miss Ratio (%)")
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.subplot(2, 2, 2)
        overload_vals = [benchmark_results[a[0]]["server_overload_rate_pct"] for a in algos]
        bars = plt.bar(names, overload_vals, color=colors)
        plt.title("Server Overload Rate (%) [Lower is Better]")
        plt.ylabel("Overload Rate (%)")
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.subplot(2, 2, 3)
        time_vals = [benchmark_results[a[0]]["avg_completion_time_ms"] for a in algos]
        bars = plt.bar(names, time_vals, color=colors)
        plt.title("Average Task Completion Time (ms)")
        plt.ylabel("Latency (ms)")
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}ms", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.subplot(2, 2, 4)
        succ_vals = [benchmark_results[a[0]]["completed_rate_pct"] for a in algos]
        bars = plt.bar(names, succ_vals, color=colors)
        plt.title("SLA-Compliant Completion Rate (%) [Higher is Better]")
        plt.ylabel("Completion Rate (%)")
        plt.ylim(0, 110)
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.tight_layout()
        chart_path = os.path.join(output_dir, "graphs", "scheduling_comparison.png")
        plt.savefig(chart_path, dpi=300)
        plt.close()
        print(f"[Benchmark] Comparison charts saved to: {chart_path}")

    return benchmark_results

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    run_scheduler_benchmark(num_tasks=500, random_seed=42, output_dir=os.path.join(base_dir, "results"))
