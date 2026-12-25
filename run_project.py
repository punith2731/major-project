"""
Project Launcher Script
Starts the FastAPI backend and serves the production React dashboard.
"""

import os
import sys
import webbrowser
import uvicorn

if __name__ == "__main__":
    project_root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, project_root)
    
    print("=" * 70)
    print(" 6G-MEC Transformer-Based Predictive Resource Scheduling System ")
    print("=" * 70)
    print("-> Loading PyTorch Deep Learning Weights & Edge Simulator...")
    print("-> Launching FastAPI Backend on http://127.0.0.1:8000")
    print("-> Interactive React Dashboard hosted at http://127.0.0.1:8000")
    print("-> API Interactive Swagger Docs at http://127.0.0.1:8000/docs")
    print("=" * 70)
    
    # Auto open browser
    try:
        webbrowser.open("http://127.0.0.1:8000")
    except Exception:
        pass
        
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
