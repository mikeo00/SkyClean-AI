"""Small local web interface for uploading and reviewing SkyClean images."""
from pathlib import Path
from typing import Optional
import base64
from functools import lru_cache
import io

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

import predict as skyclean

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "skyclean.joblib"
SAMPLES = {
    "image_gauss_blur.jpg": "Blurred cluster",
    "image.png": "Noisy starfield",
    "clean.jpg": "Clean cluster",
}
app = FastAPI(title="SkyClean")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@lru_cache(maxsize=1)
def load_bundle(model_mtime_ns):
    """Load the model once per file version, including after retraining."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    if not MODEL_PATH.is_file():
        return {"model_ready": False, "message": "Run python train_final.py to create the model."}
    try:
        bundle = load_bundle(MODEL_PATH.stat().st_mtime_ns)
        return {
            "model_ready": True,
            "classes": [str(value) for value in bundle.get("classes", [])],
            "damage_types": [str(value) for value in bundle["detector"].classes_],
        }
    except Exception as exc:
        return {"model_ready": False, "message": f"Could not load the model: {exc}"}


@app.get("/api/samples/{name}")
def sample_image(name: str):
    if name not in SAMPLES or not (ROOT / name).is_file():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(ROOT / name)


@app.post("/api/analyze")
async def analyze_images(
    files: list[UploadFile] = File(...),
    label: Optional[str] = Form(None),
    labels: Optional[list[str]] = Form(None),
):
    try:
        bundle = load_bundle(MODEL_PATH.stat().st_mtime_ns)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"SkyClean model is unavailable: {exc}") from exc
    results = []
    for idx, upload in enumerate(files):
        name = Path(upload.filename or "image").name
        file_label = (labels[idx] if labels and idx < len(labels) else label) or None
        try:
            raw = await upload.read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            if max(image.size) > skyclean.MAX_SIDE:
                image.thumbnail((skyclean.MAX_SIDE, skyclean.MAX_SIDE), Image.Resampling.LANCZOS)
            preview_buffer = io.BytesIO()
            image.save(preview_buffer, format="JPEG", quality=88)
            preview = base64.b64encode(preview_buffer.getvalue()).decode("ascii")
            image = np.asarray(image)
            result = skyclean.analyse(image, bundle, file_label)
            repaired = Image.fromarray(np.asarray(np.clip(result["repaired"], 0, 255), dtype=np.uint8))
            buffer = io.BytesIO()
            repaired.save(buffer, format="JPEG", quality=88)
            results.append({
                "name": name,
                "preview": "data:image/jpeg;base64," + preview,
                "repaired": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                "predicted": result["predicted"],
                "confidence": result["confidence"],
                "damage": result["damage"],
                "damage_conf": result["damage_conf"],
                "severity": result["severity"],
                "top3": [{"class": c, "probability": p} for c, p in result["top3"]],
                "verdict": result["verdict"],
                "suggested": result["suggested"],
            })
        except (UnidentifiedImageError, OSError, ValueError):
            results.append({"name": name, "error": "Could not read this image. Try a JPG or PNG."})
        except Exception:
            results.append({"name": name, "error": "SkyClean could not analyze this image."})
        finally:
            await upload.close()
    return {"results": results}
