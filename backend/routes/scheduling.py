"""
Resource Scheduling Route
"""

import os
import uuid
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException
from backend.schemas.api_models import TaskRequest, ScheduleResponse
from backend.services.simulation_service import get_simulation_service
from scheduler.task_generator import Task

router = APIRouter(tags=["Scheduling"])

@router.post("/schedule", response_model=ScheduleResponse)
async def schedule_task(req: TaskRequest):
    service = get_simulation_service()
    
    # Optional algorithm override
    if req.preferred_algorithm and req.preferred_algorithm in service.simulator.schedulers:
        service.simulator.set_algorithm(req.preferred_algorithm)
        
    task_id = f"TASK-{req.task_type}-{uuid.uuid4().hex[:6].upper()}"
    task = Task(
        task_id=task_id,
        task_type=req.task_type,
        cpu_required=req.cpu_required,
        memory_required=req.memory_required,
        bandwidth_required=req.bandwidth_required,
        data_size_mb=req.data_size_mb,
        computation_gflops=req.computation_gflops,
        deadline_ms=req.deadline_ms,
        priority=req.priority,
        arrival_time_ms=service.simulator.simulation_time_ms
    )
    
    success, reason, record = service.simulator.engine.schedule_task(task)
    service.simulator.total_generated_tasks += 1
    
    if success:
        service.simulator.total_allocated_tasks += 1
        srv = service.simulator.resource_manager.get_server(record["allocated_server"])
        if srv and srv.is_overloaded():
            service.simulator.total_overloads += 1
    else:
        service.simulator.total_rejected_tasks += 1
        
    service.simulator._refresh_live_task_counts()
    service.simulator.recent_tasks = ([record] + service.simulator.recent_tasks)[:50]
    
    return ScheduleResponse(
        success=success,
        task_id=record["task_id"],
        task_type=record["task_type"],
        allocated_server=record.get("allocated_server"),
        server_name=record.get("server_name"),
        scheduling_score=record.get("scheduling_score", 999.0),
        scheduling_delay_ms=record.get("scheduling_delay_ms", 0.0),
        transmission_time_ms=record.get("transmission_time_ms"),
        queue_wait_time_ms=record.get("queue_wait_time_ms"),
        execution_time_ms=record.get("execution_time_ms"),
        completion_time_ms=record.get("completion_time_ms"),
        deadline_ms=record["deadline_ms"],
        deadline_met=record.get("deadline_met"),
        status=record.get("status", "REJECTED"),
        reason=record["reason"],
        cpu_req=record.get("cpu_req"),
        mem_req=record.get("mem_req"),
        bw_req=record.get("bw_req"),
        candidate_evaluations=record.get("candidate_evaluations", []),
    )

@router.get("/scheduling-results")
async def get_scheduling_results():
    service = get_simulation_service()
    return {
        "count": len(service.simulator.recent_tasks),
        "tasks": service.simulator.recent_tasks
    }

@router.get("/performance")
async def get_performance_comparison():
    service = get_simulation_service()
    return service.get_scheduling_benchmark()


@router.get("/publication-experiments")
async def get_publication_experiments():
    service = get_simulation_service()
    return service.get_publication_experiments()


@router.post("/performance/run")
async def run_performance_comparison():
    from scheduler.scheduling_engine import run_scheduler_benchmark
    service = get_simulation_service()
    results_dir = os.path.join(service.project_root, "results")
    return run_scheduler_benchmark(num_tasks=500, random_seed=42, output_dir=results_dir)
