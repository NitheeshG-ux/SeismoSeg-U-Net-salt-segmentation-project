"""
FastAPI Backend Server for SeismoSeg.
Provides RESTful APIs for seismic image segmentation inference,
pre-packaged test samples, evaluation metrics, and visualization delivery.
Uses JSON request bodies (Pydantic models) for robust, dependency-free operation.
"""

import os
import sys
import json
import base64
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import SeismoPredictor, array_to_base64_png

app = FastAPI(
    title="SeismoSeg AI Backend",
    description="U-Net Deep Learning Framework for Salt Deposit Detection in Seismic Imagery",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = SeismoPredictor()
    return predictor

class PredictRequest(BaseModel):
    image_b64: Optional[str] = None
    sample_id: Optional[str] = None
    threshold: float = 0.5

@app.get("/api/health")
def health():
    pred = get_predictor()
    return {
        "status": "healthy",
        "service": "SeismoSeg",
        "device": str(pred.device),
        "target_size": pred.target_size,
        "model_parameters": pred.config.get("total_parameters", 1942289)
    }

@app.get("/api/metrics")
def get_metrics():
    metrics_path = PROJECT_ROOT / "reports" / "evaluation_metrics.json"
    config_path = PROJECT_ROOT / "saved_models" / "model_config.json"
    
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metrics report not yet generated.")
        
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    
    config = {}
    if config_path.exists():
        with open(config_path, "r") as f:
            config = json.load(f)
            
    return {
        "metrics": metrics,
        "config": config
    }

@app.get("/api/samples")
def get_sample_images():
    """Returns curated representative seismic samples for 1-click testing."""
    samples_dir = PROJECT_ROOT / "data" / "raw" / "images"
    meta_path = PROJECT_ROOT / "data" / "raw" / "metadata.csv"
    
    if not samples_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset samples directory not found.")
        
    import pandas as pd
    df = pd.read_csv(meta_path)
    
    picks = []
    for cat, label in [("empty", "Salt-Free Sediment Formation"),
                       ("low", "Subtle Diapir Flank"),
                       ("medium", "Intermediate Salt Dome"),
                       ("high", "Massive Subsurface Salt Deposit")]:
        subset = df[df["salt_category"] == cat]
        if not subset.empty:
            row = subset.iloc[0]
            s_id = row["id"]
            img_file = samples_dir / f"{s_id}.png"
            if img_file.exists():
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                picks.append({
                    "id": s_id,
                    "label": label,
                    "category": cat,
                    "salt_fraction": float(row["salt_fraction"]),
                    "image_b64": array_to_base64_png(img)
                })
    return {"samples": picks}

@app.post("/api/predict")
def predict_image(req: PredictRequest):
    """
    Inference endpoint. Accepts JSON with either an image_b64 string or sample_id.
    """
    pred = get_predictor()
    
    try:
        if req.image_b64:
            # Strip data URL prefix if present
            b64_str = req.image_b64
            if "," in b64_str:
                b64_str = b64_str.split(",")[1]
            img_bytes = base64.b64decode(b64_str)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise HTTPException(status_code=400, detail="Could not decode base64 image data.")
        elif req.sample_id:
            img_path = PROJECT_ROOT / "data" / "raw" / "images" / f"{req.sample_id}.png"
            if not img_path.exists():
                raise HTTPException(status_code=404, detail=f"Sample ID {req.sample_id} not found.")
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            raise HTTPException(status_code=400, detail="No image_b64 or sample_id provided.")
            
        # Run U-Net prediction
        results = pred.predict(img, threshold=req.threshold, restore_original_size=True)
        
        return {
            "verdict": results["verdict"],
            "salt_percentage": results["salt_percentage"],
            "mean_confidence": results["mean_confidence"],
            "salt_pixels": results["salt_pixels"],
            "total_pixels": results["total_pixels"],
            "threshold_used": req.threshold,
            "original_image": array_to_base64_png(results["original_image"]),
            "binary_mask": array_to_base64_png(results["binary_mask"]),
            "overlay_image": array_to_base64_png(results["overlay_image"]),
            "heatmap": array_to_base64_png(results["heatmap"])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/reports/{image_name}")
def get_report_image(image_name: str):
    valid_names = [
        "loss_accuracy_curves.png",
        "confusion_matrix.png",
        "roc_curve.png",
        "sample_predictions.png"
    ]
    if image_name not in valid_names:
        raise HTTPException(status_code=404, detail="Report visualization not found.")
    img_path = PROJECT_ROOT / "reports" / image_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Report file {image_name} does not exist.")
    return FileResponse(str(img_path), media_type="image/png")

# Mount frontend static files
frontend_dir = PROJECT_ROOT / "app" / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
