"""
Edge Servers Monitoring Route
"""

from typing import List
from fastapi import APIRouter
from backend.schemas.api_models import ServerInfo
from backend.services.simulation_service import get_simulation_service

router = APIRouter(tags=["Edge Servers"])

@router.get("/servers", response_model=List[ServerInfo])
async def get_servers():
    service = get_simulation_service()
    return service.get_servers()
