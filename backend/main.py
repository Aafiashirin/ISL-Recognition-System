"""
FastAPI Backend for Real-Time Indian Sign Language (ISL) Recognition System.

Endpoints:
  GET  /api/health          - Lightweight server liveness check
  GET  /api/diagnostics     - Full diagnostic status (MediaPipe, models, dataset, library)
  GET  /api/model/info      - Trained model architecture, metrics, classes & datasets
  GET  /api/languages       - Supported multilingual output options (en/hi/kn/ml)
  GET  /api/library         - Gesture library entries populated from real dataset images
  GET  /api/library/image/{category}/{filename} - Serves verified ISL gesture image
  POST /api/predict         - Real-time gesture prediction from webcam frame (base64 JPEG/PNG)
  POST /api/reset           - Reset multi-frame prediction smoothing buffers

Also serves the built React/Vite frontend from frontend/dist when present,
allowing single-command local launch on http://localhost:8000.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    ATTRIBUTIONS_FILE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD,
    DEFAULT_SMOOTHING_WINDOW,
    DEFAULT_STABILITY_REQUIRED,
    FRONTEND_DIST_DIR,
    LIBRARY_DIR,
    MANIFEST_FILE,
    PROCESSED_DIR,
    SEQUENCE_LENGTH,
)
from backend.hand_tracker import HandTracker
from backend.metadata import SUPPORTED_LANGUAGES, get_gesture_metadata
from backend.predictor import ISLPredictor

# Global singletons loaded ONCE at startup
tracker: Optional[HandTracker] = None
predictor: Optional[ISLPredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tracker, predictor
    tracker = HandTracker(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
        model_complexity=1,
    )
    predictor = ISLPredictor()
    yield
    if tracker is not None:
        tracker.close()


app = FastAPI(
    title="Indian Sign Language (ISL) Real-Time Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image frame (data URL or raw base64).")
    mode: Literal["alphabet", "emergency"] = Field(default="alphabet")
    confidence_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.99)
    smoothing_window: int = Field(default=DEFAULT_SMOOTHING_WINDOW, ge=1, le=15)
    stability_required: int = Field(default=DEFAULT_STABILITY_REQUIRED, ge=1, le=10)
    mirror: bool = Field(default=False, description="Whether to horizontally mirror frame before inference.")


def decode_base64_image(data: str) -> Optional[np.ndarray]:
    if not data:
        return None
    if "," in data:
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _read_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "timestamp": time.time(),
        "static_model_loaded": bool(predictor and predictor.static_ready),
        "dynamic_model_loaded": bool(predictor and predictor.dynamic_ready),
        "mediapipe_ready": bool(tracker and tracker.available),
    }


@app.get("/api/diagnostics")
def diagnostics():
    dataset_stats = _read_json(PROCESSED_DIR / "dataset_stats.json")
    manifest = _read_json(MANIFEST_FILE)

    alpha_imgs = sorted((LIBRARY_DIR / "alphabet").glob("*.jpg")) if (LIBRARY_DIR / "alphabet").exists() else []
    emerg_imgs = sorted((LIBRARY_DIR / "emergency").glob("*.jpg")) if (LIBRARY_DIR / "emergency").exists() else []

    return {
        "api": {"status": "ok", "message": "Recognition API is responding normally."},
        "mediapipe": {
            "status": "ok" if (tracker and tracker.available) else "error",
            "message": "MediaPipe Hands (2-hand tracking) is ready." if (tracker and tracker.available) else (tracker.error if tracker else "Not initialized"),
        },
        "models": {
            "static": {
                "loaded": bool(predictor and predictor.static_ready),
                "backend": predictor.static_backend if predictor else None,
                "num_classes": len(predictor.static_labels) if predictor else 0,
                "classes": predictor.static_labels if predictor else [],
                "metrics": predictor.metrics.get("static", {}) if predictor else {},
            },
            "dynamic": {
                "loaded": bool(predictor and predictor.dynamic_ready),
                "backend": predictor.dynamic_backend if predictor else None,
                "num_classes": len(predictor.dynamic_labels) if predictor else 0,
                "classes": predictor.dynamic_labels if predictor else [],
                "sequence_length": SEQUENCE_LENGTH,
                "metrics": predictor.metrics.get("dynamic", {}) if predictor else {},
            },
        },
        "dataset": {
            "available": bool(dataset_stats),
            "static": dataset_stats.get("static", {}),
            "dynamic": dataset_stats.get("dynamic", {}),
            "manifest": manifest.get("datasets", {}),
            "library_counts": {
                "alphabet": len(alpha_imgs),
                "emergency": len(emerg_imgs),
                "total": len(alpha_imgs) + len(emerg_imgs),
            },
        },
    }


@app.get("/api/model/info")
def model_info():
    manifest = _read_json(MANIFEST_FILE)
    dataset_stats = _read_json(PROCESSED_DIR / "dataset_stats.json")
    return {
        "static": {
            "loaded": bool(predictor and predictor.static_ready),
            "backend": predictor.static_backend if predictor else None,
            "classes": predictor.static_labels if predictor else [],
            "metrics": predictor.metrics.get("static", {}) if predictor else {},
            "default_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        },
        "dynamic": {
            "loaded": bool(predictor and predictor.dynamic_ready),
            "backend": predictor.dynamic_backend if predictor else None,
            "classes": predictor.dynamic_labels if predictor else [],
            "metrics": predictor.metrics.get("dynamic", {}) if predictor else {},
            "default_threshold": DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD,
            "sequence_length": SEQUENCE_LENGTH,
        },
        "datasets": manifest.get("datasets", {}),
        "dataset_stats": dataset_stats,
        "attributions_available": ATTRIBUTIONS_FILE.exists(),
    }


@app.get("/api/languages")
def languages():
    return SUPPORTED_LANGUAGES


@app.get("/api/library")
def get_library():
    """
    Populate the Gesture Library strictly from verified downloaded dataset images.
    Explicitly flags whether each entry is supported by a live trained model class.
    """
    static_set = set(predictor.static_labels) if (predictor and predictor.static_ready) else set()
    dynamic_set = set(predictor.dynamic_labels) if (predictor and predictor.dynamic_ready) else set()
    entries: list[dict] = []

    alpha_dir = LIBRARY_DIR / "alphabet"
    if alpha_dir.exists():
        for img_path in sorted(alpha_dir.glob("*.jpg")):
            label = img_path.stem.upper()
            meta = get_gesture_metadata(label)
            entries.append(
                {
                    **meta,
                    "image_url": f"/api/library/image/alphabet/{img_path.name}",
                    "live_supported": label in static_set,
                    "model_mode": "alphabet" if label in static_set else None,
                    "source_dataset": "RealSign ISL Alphabet Dataset (CC0-1.0)",
                }
            )

    emerg_dir = LIBRARY_DIR / "emergency"
    if emerg_dir.exists():
        for img_path in sorted(emerg_dir.glob("*.jpg")):
            label = img_path.stem.upper()
            meta = get_gesture_metadata(label)
            entries.append(
                {
                    **meta,
                    "image_url": f"/api/library/image/emergency/{img_path.name}",
                    "live_supported": label in dynamic_set,
                    "model_mode": "emergency" if label in dynamic_set else None,
                    "source_dataset": "Emergency ISL Hand Gesture Video Dataset (CC BY 4.0)",
                }
            )

    # Sort alphabetically by display_name within combined library
    entries.sort(key=lambda e: e["display_name"].lower())
    return {
        "total": len(entries),
        "categories": ["Alphabet", "Emergency"],
        "gestures": entries,
    }


@app.get("/api/library/image/{category}/{filename}")
def get_library_image(category: str, filename: str):
    if category not in {"alphabet", "emergency"}:
        raise HTTPException(status_code=400, detail="Invalid library category.")
    safe_name = Path(filename).name
    target = (LIBRARY_DIR / category / safe_name).resolve()
    if not target.exists() or not target.is_file() or LIBRARY_DIR.resolve() not in target.parents:
        raise HTTPException(status_code=404, detail="Gesture image not found.")
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(target, media_type=media_type or "image/jpeg")


@app.post("/api/reset")
def reset_prediction_buffer():
    if predictor is not None:
        predictor.reset_buffers()
    return {"status": "ok", "message": "Smoothing buffers reset."}


@app.post("/api/predict")
def predict(req: PredictRequest):
    if tracker is None or not tracker.available:
        raise HTTPException(status_code=503, detail="MediaPipe hand tracker is unavailable.")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Prediction engine is not initialized.")

    t0 = time.perf_counter()
    img = decode_base64_image(req.image)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image frame payload.")

    if req.mirror:
        img = cv2.flip(img, 1)

    features, landmarks, hand_count = tracker.extract(img)
    if features is None or hand_count == 0:
        return {
            "status": "no_hand",
            "mode": req.mode,
            "recognized": False,
            "label": "NO HAND DETECTED",
            "display_text": "SHOW HAND(S) TO CAMERA",
            "confidence": 0.0,
            "hand_count": 0,
            "landmarks": [],
            "top_predictions": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    if req.mode == "emergency":
        threshold = req.confidence_threshold if req.confidence_threshold is not None else DEFAULT_DYNAMIC_CONFIDENCE_THRESHOLD
        result = predictor.predict_dynamic(features, confidence_threshold=threshold)
    else:
        threshold = req.confidence_threshold if req.confidence_threshold is not None else DEFAULT_CONFIDENCE_THRESHOLD
        result = predictor.predict_static(
            features,
            confidence_threshold=threshold,
            smoothing_window=req.smoothing_window,
            stability_required=req.stability_required,
        )

    result["hand_count"] = hand_count
    result["landmarks"] = landmarks
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


# Serve built React frontend for single-command deployment
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "API endpoint not found"}, status_code=404)
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.exists() and candidate.is_file() and FRONTEND_DIST_DIR.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
