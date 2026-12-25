"""
Publication-Grade Experimental Suite for 6G MEC Resource Scheduling
Executes:
1. 5-Seed Statistical Significance & Ablation Study (TPS vs Reactive-NoPred vs Baselines)
2. 6G Traffic-Class Breakdown (URLLC, eMBB, mMTC)
3. Load Stress Scaling Experiment (Low, Nominal, High, Burst regimes)
Generates validated metrics JSON and 300-DPI publication figures.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scheduler.task_generator import TaskGenerator
from scheduler.algorithms import (
    TransformerPredictiveScheduler,
    ReactiveMultiObjectiveScheduler,
    LeastLoadedScheduler,
    RoundRobinScheduler,
    FirstFitScheduler,
)
from scheduler.scheduling_engine import _build_trace_frames, _evaluate_scheduler_on_trace


ALGO_ORDER = [
    ("Transformer_Predictive_Scheduler", "Proposed TPS", "#2563eb"),
    ("Reactive_NoPred", "TPS w/o Forecast (Ablation)", "#8b5cf6"),
    ("Least_Loaded", "Least Loaded", "#10b981"),
    ("Round_Robin", "Round Robin", "#f59e0b"),
    ("First_Fit", "First Fit", "#ef4444"),
]


def _make_schedulers():
    return [
        TransformerPredictiveScheduler(),
        ReactiveMultiObjectiveScheduler(),
        LeastLoadedScheduler(),
        RoundRobinScheduler(),
        FirstFitScheduler(),
    ]


def run_publication_experiments(
    seeds=(42, 101, 202, 303, 404),
    num_tasks: int = 500,
    output_dir: str = None,
) -> dict:
    if output_dir is None:
        output_dir = os.path.join(project_root, "results")
    metrics_dir = os.path.join(output_dir, "metrics")
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    print("[Publication] Building held-out test trace frames with PyTorch Transformer...")
    trace_frames = _build_trace_frames(num_frames=50, project_root=project_root)

    # 1. Multi-seed benchmark + ablation + traffic class breakdown
    raw_runs = {name: [] for name, _, _ in ALGO_ORDER}

    for seed in seeds:
        gen = TaskGenerator(random_seed=seed)
        tasks = gen.generate_task_batch(count=num_tasks, start_time_ms=0.0, interval_ms=10.0)
        for sched in _make_schedulers():
            res = _evaluate_scheduler_on_trace(sched, tasks, trace_frames)
            raw_runs[sched.name].append(res)

    multi_seed_summary = {}
    traffic_summary = {}
    metric_keys = [
        "completed_rate_pct",
        "deadline_miss_rate_pct",
        "rejection_rate_pct",
        "avg_completion_time_ms",
        "avg_scheduling_delay_ms",
        "server_overload_rate_pct",
        "load_balancing_efficiency_pct",
        "throughput_tasks_per_sec",
        "avg_cpu_utilization_pct",
        "avg_memory_utilization_pct",
        "avg_bandwidth_utilization_pct",
    ]

    tps_runs = raw_runs["Transformer_Predictive_Scheduler"]

    for name, label, _ in ALGO_ORDER:
        runs = raw_runs[name]
        summary_entry = {"label": label, "seeds": list(seeds), "metrics": {}}
        for mk in metric_keys:
            vals = [r[mk] for r in runs]
            summary_entry["metrics"][mk] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "values": vals,
            }

        # Paired t-test vs Proposed TPS
        if name != "Transformer_Predictive_Scheduler":
            p_vals = {}
            for mk in ("completed_rate_pct", "deadline_miss_rate_pct", "server_overload_rate_pct", "avg_completion_time_ms"):
                a = np.array([r[mk] for r in tps_runs], dtype=float)
                b = np.array([r[mk] for r in runs], dtype=float)
                if np.allclose(a, b):
                    p_val = 1.0
                else:
                    _, p_val = stats.ttest_rel(a, b)
                p_vals[mk] = round(float(p_val), 6)
            summary_entry["paired_ttest_p_vs_tps"] = p_vals

        multi_seed_summary[name] = summary_entry

        # Traffic-class mean across seeds
        tc_entry = {}
        for tc in ("URLLC", "eMBB", "mMTC"):
            comp_vals = [r["traffic_class_breakdown"][tc]["completed_rate_pct"] for r in runs]
            miss_vals = [r["traffic_class_breakdown"][tc]["deadline_miss_rate_pct"] for r in runs]
            lat_vals = [r["traffic_class_breakdown"][tc]["avg_latency_ms"] for r in runs]
            tc_entry[tc] = {
                "completed_rate_mean": round(float(np.mean(comp_vals)), 2),
                "completed_rate_std": round(float(np.std(comp_vals, ddof=1)), 2),
                "deadline_miss_mean": round(float(np.mean(miss_vals)), 2),
                "avg_latency_ms_mean": round(float(np.mean(lat_vals)), 2),
            }
        traffic_summary[name] = tc_entry

    # 2. Load Stress Scaling Experiment
    load_regimes = [
        ("Low", 250, 20.0),
        ("Nominal", 500, 10.0),
        ("High", 750, 6.0),
        ("Burst", 1000, 4.0),
    ]
    stress_results = {}
    for regime_name, n_tasks, interval_ms in load_regimes:
        gen = TaskGenerator(random_seed=42)
        tasks = gen.generate_task_batch(count=n_tasks, start_time_ms=0.0, interval_ms=interval_ms)
        stress_results[regime_name] = {
            "num_tasks": n_tasks,
            "interval_ms": interval_ms,
            "algorithms": {},
        }
        for sched in _make_schedulers():
            res = _evaluate_scheduler_on_trace(sched, tasks, trace_frames)
            stress_results[regime_name]["algorithms"][sched.name] = {
                "completed_rate_pct": res["completed_rate_pct"],
                "deadline_miss_rate_pct": res["deadline_miss_rate_pct"],
                "server_overload_rate_pct": res["server_overload_rate_pct"],
                "avg_completion_time_ms": res["avg_completion_time_ms"],
                "rejection_rate_pct": res["rejection_rate_pct"],
            }

    payload = {
        "multi_seed_ablation": multi_seed_summary,
        "traffic_class_breakdown": traffic_summary,
        "load_stress_scaling": stress_results,
    }

    out_json = os.path.join(metrics_dir, "publication_experiments.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=4)
    print(f"[Publication] Results saved to: {out_json}")

    # 3. Plot Figure A: Ablation + 6G Traffic Class Comparison (300 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: 5-seed Completion vs Overload with error bars (Ablation + Baselines)
    ax = axes[0]
    labels = [lbl for _, lbl, _ in ALGO_ORDER]
    x = np.arange(len(ALGO_ORDER))
    w = 0.36
    comp_means = [multi_seed_summary[k]["metrics"]["completed_rate_pct"]["mean"] for k, _, _ in ALGO_ORDER]
    comp_stds = [multi_seed_summary[k]["metrics"]["completed_rate_pct"]["std"] for k, _, _ in ALGO_ORDER]
    ovl_means = [multi_seed_summary[k]["metrics"]["server_overload_rate_pct"]["mean"] for k, _, _ in ALGO_ORDER]
    ovl_stds = [multi_seed_summary[k]["metrics"]["server_overload_rate_pct"]["std"] for k, _, _ in ALGO_ORDER]

    ax.bar(x - w/2, comp_means, w, yerr=comp_stds, capsize=4, label="SLA Completion % (↑)", color="#2563eb")
    ax.bar(x + w/2, ovl_means, w, yerr=ovl_stds, capsize=4, label="Server Overload % (↓)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Ablation & Multi-Seed Evaluation (5 Seeds, Mean ± SD)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=9)

    # Right: Per-Traffic-Class Completion Rate
    ax2 = axes[1]
    tcs = ["URLLC", "eMBB", "mMTC"]
    tx = np.arange(len(tcs))
    tw = 0.15
    for idx, (k, lbl, col) in enumerate(ALGO_ORDER):
        vals = [traffic_summary[k][tc]["completed_rate_mean"] for tc in tcs]
        ax2.bar(tx + (idx - 2) * tw, vals, tw, label=lbl, color=col)
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tcs, fontsize=10)
    ax2.set_ylabel("SLA Completion Rate (%)")
    ax2.set_title("6G Slice SLA Completion Breakdown (URLLC / eMBB / mMTC)")
    ax2.set_ylim(0, 110)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig_a = os.path.join(graphs_dir, "ablation_and_traffic.png")
    plt.savefig(fig_a, dpi=300)
    plt.close()

    # 4. Plot Figure B: Load Stress Scaling (300 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    regime_names = [r[0] for r in load_regimes]
    rx = np.arange(len(regime_names))
    markers = ["-o", "--s", "-.^", ":d", "-v"]

    for idx, (k, lbl, col) in enumerate(ALGO_ORDER):
        c_vals = [stress_results[rn]["algorithms"][k]["completed_rate_pct"] for rn in regime_names]
        m_vals = [stress_results[rn]["algorithms"][k]["deadline_miss_rate_pct"] for rn in regime_names]
        axes[0].plot(rx, c_vals, markers[idx], color=col, linewidth=2.0, label=lbl)
        axes[1].plot(rx, m_vals, markers[idx], color=col, linewidth=2.0, label=lbl)

    axes[0].set_xticks(rx)
    axes[0].set_xticklabels([f"{r[0]}\n({r[1]} tasks)" for r in load_regimes], fontsize=9)
    axes[0].set_ylabel("SLA Completion Rate (%)")
    axes[0].set_title("SLA Completion Rate under Escalating 6G Traffic Load")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(rx)
    axes[1].set_xticklabels([f"{r[0]}\n({r[1]} tasks)" for r in load_regimes], fontsize=9)
    axes[1].set_ylabel("Deadline Miss Ratio (%)")
    axes[1].set_title("Deadline Miss Ratio under Escalating 6G Traffic Load")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig_b = os.path.join(graphs_dir, "load_stress_scaling.png")
    plt.savefig(fig_b, dpi=300)
    plt.close()

    print(f"[Publication] Figures saved: {fig_a} and {fig_b}")
    return payload


if __name__ == "__main__":
    run_publication_experiments()
