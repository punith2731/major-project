"""
Workload Telemetry and Historical Telemetry Route
"""

from typing import Optional
from fastapi import APIRouter, Query
from backend.services.simulation_service import get_simulation_service

router = APIRouter(tags=["Workload"])


@router.get("/workload")
async def get_workload_history(
    server_id: Optional[str] = Query(default=None, description="Optional Edge Server ID filter"),
    limit: int = Query(default=50, ge=5, le=500),
):
    service = get_simulation_service()
    records = service.get_workload_history(server_id=server_id, limit=limit)
    return {
        "count": len(records),
        "server_id": server_id or "ALL",
        "records": records,
    }
