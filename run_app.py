"""
SeismoSeg Application Launcher.
Starts the FastAPI application and web dashboard on http://127.0.0.1:8000.
"""

import sys
import os
from pathlib import Path
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

def main():
    print(f"\n{'='*65}")
    print(f"  Starting SeismoSeg Deep Learning Geophysical Dashboard")
    print(f"  Web UI & API running on: http://127.0.0.1:8000")
    print(f"  API Documentation (Swagger UI): http://127.0.0.1:8000/docs")
    print(f"{'='*65}\n")
    
    uvicorn.run(
        "app.backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info"
    )

if __name__ == "__main__":
    main()
