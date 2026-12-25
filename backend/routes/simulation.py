"""
Interactive MEC Simulation Route
"""

from fastapi import APIRouter
from backend.schemas.api_models import SimulationStepRequest, SimulationResetRequest
from backend.services.simulation_service import get_simulation_service

router = APIRouter(prefix="/simulation", tags=["Simulation"])

@router.post("/start")
async def start_simulation():
    service = get_simulation_service()
    service.simulator.is_running = True
    return {
        "status": "started",
        "state": service.simulator.get_state()
    }

@router.post("/pause")
async def pause_simulation():
    service = get_simulation_service()
    service.simulator.is_running = False
    return {
        "status": "paused",
        "state": service.simulator.get_state()
    }

@router.post("/step")
async def step_simulation(req: SimulationStepRequest = SimulationStepRequest()):
    service = get_simulation_service()
    if req.algorithm and req.algorithm in service.simulator.schedulers:
        service.simulator.set_algorithm(req.algorithm)
    state = service.simulator.step(num_incoming_tasks=req.num_incoming_tasks)
    return {
        "status": "success",
        "step": service.simulator.current_step,
        "state": state
    }

@router.post("/reset")
async def reset_simulation(req: SimulationResetRequest = SimulationResetRequest()):
    service = get_simulation_service()
    if req.algorithm and req.algorithm in service.simulator.schedulers:
        service.simulator.set_algorithm(req.algorithm)
    service.simulator.reset(new_seed=req.random_seed)
    return {
        "status": "reset",
        "state": service.simulator.get_state()
    }

@router.get("/state")
async def get_simulation_state():
    service = get_simulation_service()
    return service.simulator.get_state()
