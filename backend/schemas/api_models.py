"""
Pydantic Schemas for FastAPI Endpoints — Enhanced with full 5-status task lifecycle metrics.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class HealthResponse(BaseModel):
    status: str = "healthy"
    service: str = "6G-MEC Transformer Resource Scheduler API"
    version: str = "2.0.0"
    model_loaded: bool = True
    device: str = "cpu"


class ServerInfo(BaseModel):
    server_id: str
    name: str
    server_type: str
    total_cpu: float
    total_memory: float
    total_bandwidth: float
    core_frequency_ghz: float
    cpu_utilization: float
    memory_utilization: float
    bandwidth_usage: float
    available_cpu: float
    available_memory: float
    available_bandwidth: float
    predicted_cpu: float
    predicted_memory: float
    predicted_bandwidth: float
    forecast_steps: List[Dict[str, Any]] = []
    base_latency_ms: float
    active_tasks_count: int
    queue_length: int
    max_queue_capacity: int
    status: str


class TaskRequest(BaseModel):
    task_type: str = Field(default="URLLC", description="URLLC, eMBB, or mMTC")
    cpu_required: float = Field(default=2.0, ge=0.1, le=64.0, description="CPU cores needed")
    memory_required: float = Field(default=4.0, ge=0.1, le=128.0, description="Memory (GB) needed")
    bandwidth_required: float = Field(default=100.0, ge=1.0, le=5000.0, description="Bandwidth (Mbps)")
    data_size_mb: float = Field(default=1.5, ge=0.05, le=500.0, description="Payload size (MB)")
    computation_gflops: float = Field(default=5.0, ge=0.1, le=100.0, description="Complexity (GFLOPs)")
    deadline_ms: float = Field(default=30.0, ge=5.0, le=1000.0, description="Deadline (ms)")
    priority: int = Field(default=3, ge=1, le=4, description="Priority 1 (Low) → 4 (Critical)")
    preferred_algorithm: Optional[str] = Field(default=None)


class ScheduleResponse(BaseModel):
    success: bool
    task_id: str
    task_type: str
    allocated_server: Optional[str] = None
    server_name: Optional[str] = None
    scheduling_score: float
    scheduling_delay_ms: float
    transmission_time_ms: Optional[float] = None
    queue_wait_time_ms: Optional[float] = None
    execution_time_ms: Optional[float] = None
    completion_time_ms: Optional[float] = None
    deadline_ms: float
    deadline_met: Optional[bool] = None
    status: str = "REJECTED"
    reason: str
    cpu_req: Optional[float] = None
    mem_req: Optional[float] = None
    bw_req: Optional[float] = None
    candidate_evaluations: List[Dict[str, Any]] = []


class PredictRequest(BaseModel):
    server_id: str = Field(default="ES_1", description="Target Edge Server ID")
    history_window: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional custom historical time steps (at least seq_len rows).",
    )


class ForecastStep(BaseModel):
    horizon_step: int
    predicted_cpu: float
    predicted_memory: float
    predicted_bandwidth: float


class PredictResponse(BaseModel):
    server_id: str
    pred_len: int
    forecast_steps: List[ForecastStep]
    avg_predicted_cpu: float
    avg_predicted_memory: float
    avg_predicted_bandwidth: float
    model_used: str = "Transformer"


class SimulationStepRequest(BaseModel):
    num_incoming_tasks: int = Field(default=2, ge=1, le=20)
    algorithm: Optional[str] = Field(default=None, description="Optional algorithm switch")


class SimulationResetRequest(BaseModel):
    random_seed: int = Field(default=42, ge=0)
    algorithm: Optional[str] = Field(default="Transformer_Predictive_Scheduler")


# ---- Summary metric schemas ----

class SummaryMetrics(BaseModel):
    total_servers: int
    total_tasks_generated: int
    total_allocated: int
    total_rejected: int
    completed_tasks: int
    deadline_missed_tasks: int
    queued_tasks: int
    running_tasks: int
    allocation_success_rate: Optional[float] = None
    deadline_miss_rate: Optional[float] = None
    successful_completion_rate: Optional[float] = None
    server_overload_rate: Optional[float] = None
    avg_cpu_utilization: float
    avg_memory_utilization: float
    avg_bandwidth_usage: float


class SimulationStatus(BaseModel):
    is_running: bool
    current_step: int
    simulation_time_ms: float
    selected_algorithm: str
    random_seed: int


class SimulationState(BaseModel):
    simulation_status: SimulationStatus
    summary_metrics: SummaryMetrics
    edge_servers: List[Dict[str, Any]]
    server_history: Dict[str, List[Dict[str, Any]]] = {}
    recent_tasks: List[Dict[str, Any]]
    metrics_history: List[Dict[str, Any]]
    simulation_logs: List[Dict[str, Any]] = []
