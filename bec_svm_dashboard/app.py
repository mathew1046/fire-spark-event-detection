"""Minimal web dashboard for BEC-SVM model inference."""

from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from predictor import BEC_SVM_DIR, PredictConfig, BecSvmPredictor, load_model_registry

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BEC_SVM_DIR / "artifacts"
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_TTL_SECONDS = 24 * 60 * 60

app = FastAPI(title="BEC-SVM Dashboard", version="0.1.0")
predictor = BecSvmPredictor()

app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


def _cleanup_old_outputs() -> None:
    cutoff = time.time() - OUTPUT_TTL_SECONDS
    for path in OUTPUT_DIR.glob("*.mp4"):
        if path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/api/models")
def list_models():
    models = load_model_registry(ARTIFACTS_DIR)
    available = [model for model in models if model["exists"]]
    return {"models": available}


@app.get("/api/outputs/{video_id}")
def get_output_video(video_id: str):
    if not video_id.endswith(".mp4") or ".." in video_id or "/" in video_id:
        raise HTTPException(status_code=400, detail="Invalid video id.")
    video_path = OUTPUT_DIR / video_id
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(video_path, media_type="video/mp4", filename=video_id)


@app.post("/api/predict")
async def predict(
    video: UploadFile = File(...),
    model_path: str = Form(...),
    score_threshold: float = Form(0.5),
    window_ms: float = Form(33.0),
    image_width: int = Form(173),
    threshold: int = Form(20),
    candidate_num: int = Form(1),
    proposal_mode: str = Form("bec"),
    nms_iou: float = Form(0.3),
    min_consecutive_windows: int = Form(2),
):
    path = Path(model_path).resolve()
    if not path.exists() or path.suffix != ".joblib":
        raise HTTPException(status_code=400, detail=f"Model not found: {model_path}")
    artifacts_root = str(ARTIFACTS_DIR.resolve())
    if not str(path).startswith(artifacts_root + "/"):
        raise HTTPException(status_code=400, detail="Model must be under bec_svm/artifacts/")

    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    work_dir = Path(tempfile.mkdtemp(prefix="bec_svm_dashboard_"))
    video_path = work_dir / f"input{suffix}"
    output_id = f"{uuid.uuid4().hex}.mp4"
    output_video_path = OUTPUT_DIR / output_id

    try:
        _cleanup_old_outputs()
        with video_path.open("wb") as handle:
            shutil.copyfileobj(video.file, handle)

        config = PredictConfig(
            model_path=path,
            output_video_path=output_video_path,
            score_threshold=score_threshold,
            window_ms=window_ms,
            image_width=image_width or None,
            threshold=threshold,
            candidate_num=candidate_num,
            proposal_mode=proposal_mode,
            nms_iou=nms_iou,
            min_consecutive_windows=min_consecutive_windows,
        )
        result = predictor.predict_video(video_path, config)

        if result.output_video_path is None or not result.output_video_path.exists():
            raise RuntimeError("Failed to write event output video.")

        detection_windows = [
            window for window in result.windows if window.get("displayed") and window["predictions"]
        ]

        return {
            "model_id": result.model_id,
            "label_map": result.label_map,
            "video": {
                "fps": result.fps,
                "width": result.width,
                "height": result.height,
                "frames_written": result.frames_written,
                "frames_processed": len(result.windows),
            },
            "event_video_url": f"/api/outputs/{output_id}",
            "summary": result.summary,
            "detection_windows": detection_windows,
        }
    except FileNotFoundError as exc:
        output_video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        output_video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=True)
