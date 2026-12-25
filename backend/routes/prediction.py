"""
Transformer Workload Prediction Route
"""

from fastapi import APIRouter, HTTPException, Query
from backend.schemas.api_models import PredictRequest, PredictResponse
from backend.services.simulation_service import get_simulation_service

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictResponse)
async def predict_workload(req: PredictRequest):
    service = get_simulation_service()
    try:
        res = service.predict_workload(server_id=req.server_id, history_window=req.history_window)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.get("/model-metrics")
async def get_model_metrics():
    service = get_simulation_service()
    return service.get_model_metrics()


@router.get("/prediction-chart")
async def get_prediction_chart(
    server_id: str = Query(default="ES_1", description="Edge server ID"),
    history_limit: int = Query(default=48, ge=10, le=200),
):
    """
    Returns historical actual workload + Transformer forecast for the
    actual-vs-predicted chart on the Workload Prediction page.
    """
    service = get_simulation_service()
    return service.get_prediction_chart_data(server_id=server_id, history_limit=history_limit)
