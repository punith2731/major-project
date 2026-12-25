"""
Health Check Route
"""

from fastapi import APIRouter
from backend.schemas.api_models import HealthResponse
from backend.services.simulation_service import get_simulation_service

router = APIRouter(tags=["Health"])

@router.get("/health", response_model=HealthResponse)
async def health_check():
    service = get_simulation_service()
    has_model = service.predictor is not None
    return HealthResponse(
        status="healthy",
        service="6G-MEC Transformer Resource Scheduler API",
        version="1.0.0",
        model_loaded=has_model,
        device=str(service.predictor.device) if has_model else "cpu"
    )
