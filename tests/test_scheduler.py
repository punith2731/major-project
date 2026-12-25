"""
Unit and Integration Tests for Resource Manager, Schedulers, and Engine
"""

import os
import sys
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scheduler.task_generator import Task, TaskGenerator
from scheduler.resource_manager import EdgeServer, EdgeResourceManager
from scheduler.algorithms import (
    TransformerPredictiveScheduler,
    RoundRobinScheduler,
    FirstFitScheduler,
    LeastLoadedScheduler
)
from scheduler.scheduling_engine import SchedulingEngine
from simulation.mec_simulator import MECSimulator


def test_server_with_sufficient_capacity():
    """Server can accommodate task that requires within its capacity."""
    server = EdgeServer(
        "ES_TEST", "Test Server", "Micro-Edge",
        total_cpu_cores=16.0, total_memory_gb=32.0,
        total_bandwidth_mbps=1000.0, base_latency_ms=5.0
    )
    server.current_cpu_util = 20.0

    task = Task("T1", "URLLC", cpu_required=2.0, memory_required=4.0, bandwidth_required=100.0, computation_gflops=5.0, deadline_ms=50.0, priority=3)
    assert server.can_accommodate(task) is True


def test_server_with_insufficient_capacity():
    """Server rejects task that exceeds its available memory/bandwidth or queue."""
    server = EdgeServer(
        "ES_TEST", "Test Server", "Femto-Edge",
        total_cpu_cores=4.0, total_memory_gb=8.0,
        total_bandwidth_mbps=200.0, base_latency_ms=5.0
    )
    server.current_mem_util = 90.0  # Only 0.8 GB left

    task = Task("T2", "eMBB", cpu_required=2.0, memory_required=4.0, bandwidth_required=100.0, computation_gflops=10.0, deadline_ms=100.0, priority=2)
    assert server.can_accommodate(task) is False


def test_exact_resource_capacity_boundary():
    """Server handles exact boundary capacity conditions for memory/bandwidth/CPU."""
    server = EdgeServer(
        "ES_BOUND", "Boundary Server", "Micro-Edge",
        total_cpu_cores=10.0, total_memory_gb=20.0,
        total_bandwidth_mbps=500.0, base_latency_ms=5.0
    )
    server.current_cpu_util = 50.0   # 5.0 cores available
    server.current_mem_util = 50.0   # 10.0 GB available
    server.current_bw_util = 250.0   # 250.0 Mbps available

    task_exact = Task("T_EXACT", "mMTC", cpu_required=5.0, memory_required=10.0, bandwidth_required=250.0, computation_gflops=1.0, deadline_ms=50.0, priority=1)
    assert server.can_accommodate(task_exact) is True

    task_exceed_mem = Task("T_EXCEED", "mMTC", cpu_required=1.0, memory_required=10.5, bandwidth_required=250.0, computation_gflops=1.0, deadline_ms=50.0, priority=1)
    assert server.can_accommodate(task_exceed_mem) is False


def test_no_available_server():
    """When all edge servers are memory/bandwidth saturated, task scheduling yields REJECTED."""
    res_mgr = EdgeResourceManager()
    for s in res_mgr.get_all_servers():
        s.current_mem_util = 99.0  # Exhaust memory across all servers

    engine = SchedulingEngine(resource_manager=res_mgr, scheduler=TransformerPredictiveScheduler())
    task = Task("T_HEAVY", "eMBB", cpu_required=8.0, memory_required=16.0, bandwidth_required=500.0, computation_gflops=20.0, deadline_ms=50.0, priority=2)

    success, reason, record = engine.schedule_task(task)
    assert success is False
    assert record["status"] == "REJECTED"
    assert "REJECTED" in reason


def test_scheduler_resource_updates_and_completion_release():
    """Scheduler allocates resources and discrete-time advancement releases them upon completion."""
    res_mgr = EdgeResourceManager()
    server = res_mgr.get_server("ES_1")
    initial_avail_cpu = server.available_cpu

    task = Task("T_ALLOC", "URLLC", cpu_required=2.0, memory_required=4.0, bandwidth_required=100.0, computation_gflops=2.0, deadline_ms=100.0, priority=4)
    task.execution_time_ms = 10.0
    task.total_completion_time_ms = 15.0
    server.allocate(task, current_time_ms=0.0)

    assert task.status == "RUNNING"
    assert server.available_cpu < initial_avail_cpu
    assert server.total_allocated_cpu == 2.0

    # Advance past completion_timestamp_ms (15.0 ms)
    finished = server.advance_time(current_time_ms=20.0)
    assert len(finished) == 1
    assert finished[0].task_id == "T_ALLOC"
    assert finished[0].status == "COMPLETED"
    assert server.total_allocated_cpu == 0.0
    assert abs(server.available_cpu - initial_avail_cpu) < 1e-4


def test_6g_traffic_classes_generation():
    """TaskGenerator produces valid URLLC, eMBB, and mMTC tasks with data sizes and deadlines."""
    gen = TaskGenerator(random_seed=42)
    tasks = gen.generate_task_batch(count=30, start_time_ms=0.0)
    types = {t.task_type for t in tasks}
    assert types.issubset({"URLLC", "eMBB", "mMTC"})
    for t in tasks:
        assert t.cpu_required > 0
        assert t.memory_required > 0
        assert t.bandwidth_required > 0
        assert t.deadline_ms > 0
        assert 1 <= t.priority <= 4


def test_multiple_incoming_tasks_and_delay_breakdown():
    """Validates batch task scheduling, millisecond delay components, and status tracking."""
    gen = TaskGenerator(random_seed=123)
    tasks = gen.generate_task_batch(count=10, start_time_ms=0.0, interval_ms=5.0)

    res_mgr = EdgeResourceManager()
    engine = SchedulingEngine(resource_manager=res_mgr, scheduler=TransformerPredictiveScheduler())

    for t in tasks:
        success, reason, record = engine.schedule_task(t)
        assert record["task_id"] == t.task_id
        assert len(reason) > 0
        if success:
            assert record["status"] in ["RUNNING", "QUEUED"]
            assert record["completion_time_ms"] > 0.0
            assert "transmission_time_ms" in record
            assert "queue_wait_time_ms" in record
            assert "execution_time_ms" in record


def test_end_to_end_simulator_cycle():
    """Integration test running 6 simulation steps and verifying Transformer predictions and 5-status counts."""
    sim = MECSimulator(random_seed=42)
    for _ in range(6):
        state = sim.step(num_incoming_tasks=3)

    sm = state["summary_metrics"]
    assert sm["total_servers"] == 5
    assert sm["total_tasks_generated"] == 18
    assert sm["completed_tasks"] + sm["deadline_missed_tasks"] + sm["running_tasks"] + sm["queued_tasks"] + sm["total_rejected"] == 18
    for srv in state["edge_servers"]:
        assert 0.0 <= srv["predicted_cpu"] <= 100.0
        assert len(srv.get("forecast_steps", [])) == 6

    # Reset after multiple steps restores clean initial state
    sim.reset(new_seed=42)
    reset_state = sim.get_state()
    assert reset_state["simulation_status"]["current_step"] == 0
    assert reset_state["summary_metrics"]["total_tasks_generated"] == 0
    assert reset_state["summary_metrics"]["allocation_success_rate"] is None
    assert len(reset_state["metrics_history"]) == 0


def test_bandwidth_capacity_boundary():
    """Server enforces strict bandwidth capacity boundary."""
    server = EdgeServer(
        "ES_BW", "BW Server", "Micro-Edge",
        total_cpu_cores=16.0, total_memory_gb=32.0,
        total_bandwidth_mbps=500.0, base_latency_ms=4.0
    )
    server.current_cpu_util = 10.0
    server.current_mem_util = 10.0
    server.current_bw_util = 400.0  # 100 Mbps remaining

    t_fit = Task("T_BW_OK", "URLLC", cpu_required=1.0, memory_required=1.0, bandwidth_required=100.0, computation_gflops=1.0, deadline_ms=50.0, priority=4)
    assert server.can_accommodate(t_fit) is True

    t_over = Task("T_BW_OVER", "eMBB", cpu_required=1.0, memory_required=1.0, bandwidth_required=101.0, computation_gflops=1.0, deadline_ms=50.0, priority=2)
    assert server.can_accommodate(t_over) is False


def test_switching_between_all_four_algorithms():
    """Simulator supports switching across all four schedulers and records explainable evaluations."""
    sim = MECSimulator(random_seed=42)
    for algo in ["Transformer_Predictive_Scheduler", "Least_Loaded", "Round_Robin", "First_Fit"]:
        sim.set_algorithm(algo)
        state = sim.step(num_incoming_tasks=2)
        assert state["simulation_status"]["selected_algorithm"] == algo
        assert len(state["recent_tasks"]) >= 2
        assert "candidate_evaluations" in state["recent_tasks"][0]


def test_overloaded_server_avoidance_and_deadline_sensitivity():
    """TPS penalizes overloaded servers and prefers low-latency feasible servers for urgent URLLC tasks."""
    res_mgr = EdgeResourceManager()
    # Make ES_1 overloaded
    s1 = res_mgr.get_server("ES_1")
    s1.current_cpu_util = 90.0
    s1.predicted_cpu = 92.0
    # Make ES_4 healthy with low latency (2.2ms)
    s4 = res_mgr.get_server("ES_4")
    s4.current_cpu_util = 25.0
    s4.predicted_cpu = 28.0

    sched = TransformerPredictiveScheduler()
    urgent_task = Task("T_URLLC", "URLLC", cpu_required=1.0, memory_required=1.0, bandwidth_required=50.0, computation_gflops=2.0, deadline_ms=15.0, priority=4, data_size_mb=0.5)
    selected, score, reason, latencies = sched.select_server(urgent_task, res_mgr.get_all_servers())
    assert selected is not None
    assert selected.server_id != "ES_1"
    assert "candidate_evaluations" in latencies
