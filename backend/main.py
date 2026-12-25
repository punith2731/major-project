"""
FastAPI Backend Application Entrypoint
6G-MEC Transformer-Based Predictive Resource Scheduling
"""

import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from backend.routes.health import router as health_router
from backend.routes.servers import router as servers_router
from backend.routes.workload import router as workload_router
from backend.routes.prediction import router as prediction_router
from backend.routes.scheduling import router as scheduling_router
from backend.routes.simulation import router as simulation_router
from backend.services.simulation_service import get_simulation_service

app = FastAPI(
    title="Transformer-Based Predictive Resource Scheduling in 6G MEC",
    description="Academic Major Project REST API providing deep learning workload forecasting and intelligent edge scheduling.",
    version="1.0.0"
)

# Enable CORS for local Vite React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include modular API routers
app.include_router(health_router, prefix="/api")
app.include_router(servers_router, prefix="/api")
app.include_router(workload_router, prefix="/api")
app.include_router(prediction_router, prefix="/api")
app.include_router(scheduling_router, prefix="/api")
app.include_router(simulation_router, prefix="/api")

# Serve React static frontend if built
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

frontend_dist = os.path.join(root_dir, "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/assets", StaticFiles(directory=os.path.join(frontend_dist, "assets")), name="assets")
    
    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_dist, "index.html"))
else:
    @app.get("/")
    async def root():
        return {
            "project": "Transformer-Based Predictive Resource Scheduling for Multi-Access Edge Computing in 6G Networks",
            "documentation": "/docs",
            "health_check": "/api/health"
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
