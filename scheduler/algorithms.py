"""
Resource Scheduling Algorithms for 6G Multi-Access Edge Computing
1. Proposed Transformer-Predictive Scheduler (TPS) - Explainable Multi-Objective Scoring
2. Round Robin Scheduler (RR)
3. First Fit Scheduler (FF)
4. Least Loaded Scheduler (LL)
"""

import math
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
try:
    from .task_generator import Task
    from .resource_manager import EdgeServer
except ImportError:
    from task_generator import Task
    from resource_manager import EdgeServer


def _estimate_server_latencies(task: Task, server: EdgeServer) -> Tuple[float, float, float, float]:
    """Computes transmission, queue wait, execution, and total estimated delay (ms)."""
    avail_bw = max(20.0, server.available_bandwidth)
    t_comm = server.base_latency_ms + (task.data_size_mb * 8.0 / avail_bw) * 1000.0
    t_queue = server.get_estimated_queue_delay_ms(task)
    congestion_mult = 1.0 + (server.current_cpu_util / 100.0)
    core_power = max(0.5, task.cpu_required) * server.core_frequency_ghz
    t_exec = (task.computation_gflops / core_power) * 2.0 * congestion_mult
    t_total = round(t_comm + t_queue + t_exec, 2)
    return round(t_comm, 2), round(t_queue, 2), round(t_exec, 2), t_total


class BaseScheduler(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def select_server(
        self,
        task: Task,
        candidate_servers: List[EdgeServer]
    ) -> Tuple[Optional[EdgeServer], float, str, dict]:
        """
        Returns:
            (selected_server, scheduling_score, selection_reason, latency_and_eval_breakdown)
        """
        pass


class TransformerPredictiveScheduler(BaseScheduler):
    """
    Proposed Explainable Multi-Objective Scoring Scheduler.
    Integrates future multi-resource workload predictions (CPU, Memory, Bandwidth)
    from the PyTorch Transformer model to prevent bottlenecks, avoid impending
    server overload, and satisfy strict 6G URLLC/eMBB deadlines.

    Computational Complexity: O(S) where S is the number of edge servers.
    """
    def __init__(
        self,
        w_workload: float = 0.35,
        w_latency: float = 0.35,
        w_memory: float = 0.20,
        w_priority: float = 0.10,
        use_predictions: bool = True,
        name: str = "Transformer_Predictive_Scheduler",
    ):
        super().__init__(name=name)
        self.w_workload = w_workload
        self.w_latency = w_latency
        self.w_memory = w_memory
        self.w_priority = w_priority
        self.use_predictions = use_predictions

    def select_server(
        self,
        task: Task,
        candidate_servers: List[EdgeServer]
    ) -> Tuple[Optional[EdgeServer], float, str, dict]:
        best_server = None
        min_score = float("inf")
        best_reason = ""
        best_latencies: Dict[str, Any] = {}
        candidate_evaluations: List[Dict[str, Any]] = []

        for server in candidate_servers:
            feasible = server.can_accommodate(task)
            t_comm, t_queue, t_exec, t_total_est = _estimate_server_latencies(task, server)
            deadline_feasible = t_total_est <= task.deadline_ms

            eval_entry: Dict[str, Any] = {
                "server_id": server.server_id,
                "server_name": server.name,
                "feasible": feasible,
                "remaining_cpu": round(server.available_cpu, 2),
                "remaining_memory": round(server.available_memory, 2),
                "available_bandwidth": round(server.available_bandwidth, 2),
                "current_cpu_util": round(server.current_cpu_util, 2),
                "predicted_cpu": round(server.predicted_cpu, 2),
                "predicted_memory": round(server.predicted_mem, 2),
                "predicted_bandwidth": round(server.predicted_bw, 2),
                "estimated_delay_ms": t_total_est,
                "deadline_feasible": deadline_feasible,
                "score": None,
                "selected": False,
                "rejection_cause": None,
            }

            if not feasible:
                causes = []
                if server.available_memory < task.memory_required:
                    causes.append("Insufficient Memory")
                if server.available_bandwidth < task.bandwidth_required:
                    causes.append("Insufficient Bandwidth")
                if server.available_cpu < task.cpu_required and len(server.task_queue) >= server.max_queue_capacity:
                    causes.append("CPU & Queue Full")
                eval_entry["rejection_cause"] = ", ".join(causes) or "Capacity Constraint"
                candidate_evaluations.append(eval_entry)
                continue

            # 1. Projected Immediate Resource Pressures
            delta_cpu_pct = (task.cpu_required / server.total_cpu_cores) * 100.0
            proj_cpu = server.current_cpu_util + delta_cpu_pct

            delta_mem_pct = (task.memory_required / server.total_memory_gb) * 100.0
            proj_mem = server.current_mem_util + delta_mem_pct

            # 2. Predicted Future Workload from PyTorch Transformer (or reactive-only ablation)
            if server.forecast_steps:
                h_cpus = [float(step.get("predicted_cpu", server.predicted_cpu)) for step in server.forecast_steps[:3]]
                pred_cpu = 0.50 * h_cpus[0] + 0.50 * max(h_cpus)
            else:
                pred_cpu = server.predicted_cpu
            pred_mem = server.predicted_mem
            pred_bw_pct = (server.predicted_bw / server.total_bandwidth_mbps) * 100.0

            pred_workload_factor = (0.45 * pred_cpu + 0.30 * pred_mem + 0.25 * pred_bw_pct) / 100.0
            immediate_workload_factor = (0.60 * proj_cpu + 0.40 * proj_mem) / 100.0
            if self.use_predictions:
                # Penalize impending upward surges into high-load regimes without handicapping safe fast nodes
                surge_risk = (max(0.0, pred_cpu - proj_cpu) / 100.0) if pred_cpu >= 70.0 else 0.0
                combined_workload = (
                    0.75 * immediate_workload_factor
                    + 0.25 * pred_workload_factor
                    + 0.35 * surge_risk
                )
                max_anticipated_load = max(proj_cpu, pred_cpu)
                anticipated_mem = max(proj_mem, pred_mem)
            else:
                combined_workload = immediate_workload_factor
                max_anticipated_load = proj_cpu
                anticipated_mem = proj_mem

            # 3. End-to-End Latency Ratio
            latency_ratio = t_total_est / max(1.0, task.deadline_ms)

            # 4. Memory pressure factor
            mem_pressure = proj_mem / 100.0

            # 5. Calibrated Smooth Overload Risk Barrier (prevents saturation without breaking URLLC latency)
            overload_penalty = 0.0
            if max_anticipated_load >= 78.0:
                excess = (max_anticipated_load - 78.0) / 15.0
                overload_penalty = min(2.5, 0.90 * (excess ** 2))
            if anticipated_mem >= 85.0:
                overload_penalty += 1.0

            # 6. Priority & Urgency bonus
            priority_bonus = (task.priority / 4.0) * (1.2 if server.base_latency_ms <= 4.0 else 0.6)

            score = (
                self.w_workload * combined_workload +
                self.w_latency * latency_ratio +
                self.w_memory * mem_pressure +
                overload_penalty -
                self.w_priority * priority_bonus
            )
            eval_entry["score"] = round(score, 4)
            candidate_evaluations.append(eval_entry)

            if score < min_score:
                min_score = score
                best_server = server
                overload_risk = "CRITICAL" if max_anticipated_load >= 85.0 else ("MODERATE" if max_anticipated_load >= 70.0 else "LOW")
                best_reason = (
                    f"Selected {server.server_id} ({server.name}): Score={score:.3f} | "
                    f"Pred CPU={pred_cpu:.1f}%, Est Delay={t_total_est:.1f}ms vs Deadline {task.deadline_ms:.1f}ms "
                    f"(Comm={t_comm:.1f}ms, Queue={t_queue:.1f}ms, Exec={t_exec:.1f}ms) | "
                    f"Overload Risk={overload_risk}"
                )
                best_latencies = {
                    "transmission_time_ms": t_comm,
                    "queue_wait_time_ms": t_queue,
                    "execution_time_ms": t_exec,
                    "total_est_delay_ms": t_total_est,
                }

        if best_server is None:
            return None, 999.0, "REJECTED: No edge server satisfies strict CPU, Memory, or Bandwidth requirements.", {
                "candidate_evaluations": candidate_evaluations
            }

        for entry in candidate_evaluations:
            if entry["server_id"] == best_server.server_id:
                entry["selected"] = True

        best_latencies["candidate_evaluations"] = candidate_evaluations
        return best_server, round(min_score, 4), best_reason, best_latencies


class RoundRobinScheduler(BaseScheduler):
    """
    Standard Round Robin Scheduler.
    Cycles sequentially through the edge server pool.
    Computational Complexity: O(S)
    """
    def __init__(self):
        super().__init__(name="Round_Robin")
        self.current_index = 0

    def select_server(
        self,
        task: Task,
        candidate_servers: List[EdgeServer]
    ) -> Tuple[Optional[EdgeServer], float, str, dict]:
        n = len(candidate_servers)
        if n == 0:
            return None, 999.0, "REJECTED: No servers available.", {"candidate_evaluations": []}

        candidate_evaluations = [
            {
                "server_id": s.server_id,
                "server_name": s.name,
                "feasible": s.can_accommodate(task),
                "remaining_cpu": round(s.available_cpu, 2),
                "remaining_memory": round(s.available_memory, 2),
                "available_bandwidth": round(s.available_bandwidth, 2),
                "current_cpu_util": round(s.current_cpu_util, 2),
                "predicted_cpu": round(s.predicted_cpu, 2),
                "predicted_memory": round(s.predicted_mem, 2),
                "predicted_bandwidth": round(s.predicted_bw, 2),
                "estimated_delay_ms": _estimate_server_latencies(task, s)[3],
                "deadline_feasible": _estimate_server_latencies(task, s)[3] <= task.deadline_ms,
                "score": None,
                "selected": False,
            }
            for s in candidate_servers
        ]

        for i in range(n):
            idx = (self.current_index + i) % n
            server = candidate_servers[idx]
            if server.can_accommodate(task):
                self.current_index = (idx + 1) % n
                t_comm, t_queue, t_exec, t_total = _estimate_server_latencies(task, server)
                candidate_evaluations[idx]["selected"] = True
                candidate_evaluations[idx]["score"] = 1.0
                return server, 1.0, f"Selected {server.server_id} via Round Robin cycling (Pointer: {idx}).", {
                    "transmission_time_ms": t_comm,
                    "queue_wait_time_ms": t_queue,
                    "execution_time_ms": t_exec,
                    "total_est_delay_ms": t_total,
                    "candidate_evaluations": candidate_evaluations,
                }

        return None, 999.0, "REJECTED: Round Robin found no server satisfying capacity constraints.", {
            "candidate_evaluations": candidate_evaluations
        }


class FirstFitScheduler(BaseScheduler):
    """
    First Fit Scheduler.
    Selects the first server in the list that satisfies resource constraints.
    Computational Complexity: O(S)
    """
    def __init__(self):
        super().__init__(name="First_Fit")

    def select_server(
        self,
        task: Task,
        candidate_servers: List[EdgeServer]
    ) -> Tuple[Optional[EdgeServer], float, str, dict]:
        candidate_evaluations = [
            {
                "server_id": s.server_id,
                "server_name": s.name,
                "feasible": s.can_accommodate(task),
                "remaining_cpu": round(s.available_cpu, 2),
                "remaining_memory": round(s.available_memory, 2),
                "available_bandwidth": round(s.available_bandwidth, 2),
                "current_cpu_util": round(s.current_cpu_util, 2),
                "predicted_cpu": round(s.predicted_cpu, 2),
                "predicted_memory": round(s.predicted_mem, 2),
                "predicted_bandwidth": round(s.predicted_bw, 2),
                "estimated_delay_ms": _estimate_server_latencies(task, s)[3],
                "deadline_feasible": _estimate_server_latencies(task, s)[3] <= task.deadline_ms,
                "score": None,
                "selected": False,
            }
            for s in candidate_servers
        ]

        for idx, server in enumerate(candidate_servers):
            if server.can_accommodate(task):
                t_comm, t_queue, t_exec, t_total = _estimate_server_latencies(task, server)
                candidate_evaluations[idx]["selected"] = True
                candidate_evaluations[idx]["score"] = 1.0
                return server, 1.0, f"Selected {server.server_id} as the first server satisfying capacity constraints.", {
                    "transmission_time_ms": t_comm,
                    "queue_wait_time_ms": t_queue,
                    "execution_time_ms": t_exec,
                    "total_est_delay_ms": t_total,
                    "candidate_evaluations": candidate_evaluations,
                }

        return None, 999.0, "REJECTED: First Fit found no server satisfying capacity constraints.", {
            "candidate_evaluations": candidate_evaluations
        }


class LeastLoadedScheduler(BaseScheduler):
    """
    Least Loaded Scheduler (Greedy Heuristic).
    Selects the server with minimum CURRENT instantaneous CPU utilization,
    blind to future workload surges or deadline constraints.
    Computational Complexity: O(S)
    """
    def __init__(self):
        super().__init__(name="Least_Loaded")

    def select_server(
        self,
        task: Task,
        candidate_servers: List[EdgeServer]
    ) -> Tuple[Optional[EdgeServer], float, str, dict]:
        candidate_evaluations = [
            {
                "server_id": s.server_id,
                "server_name": s.name,
                "feasible": s.can_accommodate(task),
                "remaining_cpu": round(s.available_cpu, 2),
                "remaining_memory": round(s.available_memory, 2),
                "available_bandwidth": round(s.available_bandwidth, 2),
                "current_cpu_util": round(s.current_cpu_util, 2),
                "predicted_cpu": round(s.predicted_cpu, 2),
                "predicted_memory": round(s.predicted_mem, 2),
                "predicted_bandwidth": round(s.predicted_bw, 2),
                "estimated_delay_ms": _estimate_server_latencies(task, s)[3],
                "deadline_feasible": _estimate_server_latencies(task, s)[3] <= task.deadline_ms,
                "score": round(s.current_cpu_util, 2) if s.can_accommodate(task) else None,
                "selected": False,
            }
            for s in candidate_servers
        ]

        feasible_servers = [s for s in candidate_servers if s.can_accommodate(task)]
        if not feasible_servers:
            return None, 999.0, "REJECTED: No server satisfies capacity constraints.", {
                "candidate_evaluations": candidate_evaluations
            }

        best_server = min(feasible_servers, key=lambda s: s.current_cpu_util)
        t_comm, t_queue, t_exec, t_total = _estimate_server_latencies(task, best_server)

        for entry in candidate_evaluations:
            if entry["server_id"] == best_server.server_id:
                entry["selected"] = True

        return best_server, round(best_server.current_cpu_util, 2), (
            f"Selected {best_server.server_id} with minimum instantaneous CPU: {best_server.current_cpu_util:.1f}%."
        ), {
            "transmission_time_ms": t_comm,
            "queue_wait_time_ms": t_queue,
            "execution_time_ms": t_exec,
            "total_est_delay_ms": t_total,
            "candidate_evaluations": candidate_evaluations,
        }


class ReactiveMultiObjectiveScheduler(TransformerPredictiveScheduler):
    """
    Ablation Baseline: Identical multi-objective latency, memory, and priority scoring
    as TransformerPredictiveScheduler, but WITHOUT future Transformer workload forecasts
    (relies strictly on instantaneous current server utilization).
    """
    def __init__(
        self,
        w_workload: float = 0.35,
        w_latency: float = 0.35,
        w_memory: float = 0.20,
        w_priority: float = 0.10,
    ):
        super().__init__(
            w_workload=w_workload,
            w_latency=w_latency,
            w_memory=w_memory,
            w_priority=w_priority,
            use_predictions=False,
            name="Reactive_NoPred",
        )
