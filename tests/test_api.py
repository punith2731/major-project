"""
Integration Tests for FastAPI Backend Endpoints
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.main import app

client = TestClient(app)


def test_api_health():
    """GET /api/health returns 200 with service status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_root_serves_dashboard_html():
    """GET / returns 200 serving compiled React frontend."""
    response = client.get("/")
    assert response.status_code == 200
    assert "<!doctype html>" in response.text.lower()
    assert "id=\"root\"" in response.text


def test_api_servers():
    """GET /api/servers returns heterogeneous edge servers list."""
    response = client.get("/api/servers")
    assert response.status_code == 200
    servers = response.json()
    assert len(servers) >= 5
    for s in servers:
        assert "server_id" in s
        assert "cpu_utilization" in s
        assert "predicted_cpu" in s
        assert "queue_length" in s


def test_api_workload():
    """GET /api/workload returns historical time series."""
    response = client.get("/api/workload?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert "records" in data


def test_api_predict():
    """POST /api/predict returns multi-step horizon workload predictions."""
    payload = {"server_id": "ES_1"}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["server_id"] == "ES_1"
    assert len(data["forecast_steps"]) == 6
    assert "avg_predicted_cpu" in data


def test_api_prediction_chart():
    """GET /api/prediction-chart returns historical actuals and Transformer forecast."""
    response = client.get("/api/prediction-chart?server_id=ES_1&history_limit=24")
    assert response.status_code == 200
    data = response.json()
    assert data["server_id"] == "ES_1"
    assert "historical" in data
    assert "forecast" in data


def test_api_schedule_valid_task():
    """POST /api/schedule successfully allocates valid incoming task."""
    task_payload = {
        "task_type": "URLLC",
        "cpu_required": 1.5,
        "memory_required": 2.0,
        "bandwidth_required": 50.0,
        "computation_gflops": 3.0,
        "deadline_ms": 30.0,
        "priority": 4
    }
    response = client.post("/api/schedule", json=task_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["allocated_server"] is not None
    assert "scheduling_score" in data


def test_api_schedule_invalid_task():
    """POST /api/schedule rejects invalid parameters with 422 Unprocessable Entity."""
    invalid_payload = {
        "cpu_required": -5.0
    }
    response = client.post("/api/schedule", json=invalid_payload)
    assert response.status_code == 422


def test_api_simulation_lifecycle():
    """Tests /api/simulation/start, /step, and /reset endpoints with 11 KPIs."""
    res_start = client.post("/api/simulation/start")
    assert res_start.status_code == 200
    assert res_start.json()["status"] == "started"

    res_step = client.post("/api/simulation/step", json={"num_incoming_tasks": 2})
    assert res_step.status_code == 200
    data_step = res_step.json()
    assert data_step["step"] >= 1
    sm = data_step["state"]["summary_metrics"]
    for key in [
        "total_servers", "total_tasks_generated", "completed_tasks",
        "deadline_missed_tasks", "total_rejected", "queued_tasks",
        "running_tasks", "avg_cpu_utilization", "avg_memory_utilization",
        "avg_bandwidth_usage", "deadline_miss_rate", "allocation_success_rate"
    ]:
        assert key in sm

    res_reset = client.post("/api/simulation/reset", json={"random_seed": 42})
    assert res_reset.status_code == 200
    assert res_reset.json()["status"] == "reset"


def test_api_model_metrics_and_performance():
    """Verifies that model-metrics and performance benchmark endpoints respond with metrics."""
    res_metrics = client.get("/api/model-metrics")
    assert res_metrics.status_code == 200

    res_perf = client.get("/api/performance")
    assert res_perf.status_code == 200

    res_pub = client.get("/api/publication-experiments")
    assert res_pub.status_code == 200
    pub = res_pub.json()
    assert "multi_seed_ablation" in pub
    assert "traffic_class_breakdown" in pub
    assert "load_stress_scaling" in pub
