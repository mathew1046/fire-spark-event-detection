"""RGB video inference wrapper for BEC-SVM models."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from joblib import load

ROOT = Path(__file__).resolve().parent.parent
BEC_SVM_DIR = ROOT / "bec_svm"
sys.path.insert(0, str(BEC_SVM_DIR))

from infer_rgb_video import (  # noqa: E402
    frame_events,
    load_label_map,
    predict_window,
    render_event_frame,
    resize_frame,
)


@dataclass
class PredictConfig:
    model_path: Path
    output_video_path: Path | None = None
    window_ms: float = 33.0
    threshold: int = 15
    score_threshold: float = 0.5
    max_events: int = 60000
    image_width: int | None = 173
    candidate_num: int = 1
    proposal_mode: str = "bec"
    nms_iou: float = 0.3
    min_consecutive_windows: int = 2


@dataclass
class PredictResult:
    model_id: str
    label_map: dict[int, str]
    fps: float
    width: int
    height: int
    frames_written: int
    output_video_path: Path | None = None
    windows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=dict)


def _model_feature_count(model) -> int:
    from model_utils import model_feature_count

    return model_feature_count(model)


def _label_color_bgr(label: str) -> tuple[int, int, int]:
    lower = str(label).lower()
    if "spark" in lower:
        return (0, 220, 255)
    if "fire" in lower or "flame" in lower:
        return (0, 0, 255)
    return (0, 200, 120)


def draw_event_predictions(frame: np.ndarray, predictions: list[dict[str, Any]]) -> np.ndarray:
    height, width = frame.shape[:2]
    for pred in predictions:
        x, y, w, h = pred["box_xywh_norm"]
        left = max(0, min(width - 1, int(x * width)))
        top = max(0, min(height - 1, int(y * height)))
        right = max(0, min(width - 1, int((x + w) * width)))
        bottom = max(0, min(height - 1, int((y + h) * height)))
        color = _label_color_bgr(pred["label"])
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        text = f"{pred['label']} {pred['score']:.2f}"
        cv2.putText(frame, text, (left, max(18, top - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def _transcode_for_browser(source: Path, destination: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if source != destination:
            source.replace(destination)
        return destination

    temp_path = destination.with_suffix(".browser.mp4")
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
        if temp_path.exists() and temp_path.stat().st_size > 0:
            source.unlink(missing_ok=True)
            temp_path.replace(destination)
            return destination
    except (subprocess.CalledProcessError, OSError):
        temp_path.unlink(missing_ok=True)

    if source != destination:
        source.replace(destination)
    return destination


class BecSvmPredictor:
    def __init__(self) -> None:
        self._models: dict[str, Any] = {}

    def load_model(self, model_path: Path):
        key = str(model_path.resolve())
        if key not in self._models:
            self._models[key] = load(model_path)
        return self._models[key]

    def predict_video(self, video_path: Path, config: PredictConfig) -> PredictResult:
        model = self.load_model(config.model_path)
        label_map = load_label_map(config.model_path)
        from model_utils import model_uses_rgb_features

        include_rgb_features = model_uses_rgb_features(model, config.model_path)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        ok, prev_frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read first frame from: {video_path}")

        prev_frame = resize_frame(prev_frame, config.image_width)
        height, width = prev_frame.shape[:2]
        resolution = (width, height)
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        window_us = int(config.window_ms * 1000)
        frame_us = int(1_000_000 / fps)
        current_us = 0
        window_start_us = 0
        buffer: list[np.ndarray] = []
        frame_index = 0
        frames_written = 0
        latest_predictions: list[dict[str, Any]] = []
        display_predictions: list[dict[str, Any]] = []
        detection_streak = 0

        writer = None
        raw_video_path: Path | None = None
        if config.output_video_path is not None:
            config.output_video_path.parent.mkdir(parents=True, exist_ok=True)
            raw_video_path = config.output_video_path.with_suffix(".raw.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_video_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Could not create output video: {raw_video_path}")

        windows: list[dict[str, Any]] = []
        summary: dict[str, int] = {}

        if writer is not None:
            blank = draw_event_predictions(render_event_frame(resolution, np.empty((0, 4), dtype=np.int64)), [])
            writer.write(blank)
            frames_written += 1

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = resize_frame(frame, config.image_width)
            current_us += frame_us
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            events = frame_events(prev_gray, gray, current_us, config.threshold, config.max_events)
            if len(events):
                buffer.append(events)

            if current_us - window_start_us >= window_us:
                window_events = np.concatenate(buffer) if buffer else np.empty((0, 4), dtype=np.int64)
                latest_predictions = predict_window(
                    model,
                    resolution,
                    window_events,
                    config.score_threshold,
                    label_map,
                    prev_gray,
                    gray,
                    frame,
                    config.candidate_num,
                    config.proposal_mode,
                    config.nms_iou,
                    include_rgb_features,
                )
                record = {
                    "frame_index": frame_index,
                    "timestamp_s": round(current_us / 1_000_000, 3),
                    "event_count": int(len(window_events)),
                    "predictions": latest_predictions,
                }

                if latest_predictions:
                    detection_streak += 1
                else:
                    detection_streak = 0

                if detection_streak >= config.min_consecutive_windows:
                    display_predictions = latest_predictions
                    record["displayed"] = True
                    for pred in latest_predictions:
                        label = pred["label"]
                        summary[label] = summary.get(label, 0) + 1
                else:
                    if not latest_predictions:
                        display_predictions = []
                    record["displayed"] = False

                windows.append(record)
                render_events = window_events
                buffer = []
                window_start_us = current_us
            else:
                render_events = events

            if writer is not None:
                event_frame = render_event_frame(resolution, render_events)
                annotated = draw_event_predictions(event_frame.copy(), display_predictions)
                writer.write(annotated)
                frames_written += 1

            prev_gray = gray
            frame_index += 1

        cap.release()
        if writer is not None:
            writer.release()

        final_video_path = config.output_video_path
        if raw_video_path is not None and final_video_path is not None:
            _transcode_for_browser(raw_video_path, final_video_path)

        return PredictResult(
            model_id=config.model_path.stem,
            label_map=label_map,
            fps=fps,
            width=width,
            height=height,
            frames_written=frames_written,
            output_video_path=final_video_path,
            windows=windows,
            summary=summary,
        )


def load_model_registry(artifacts_dir: Path) -> list[dict[str, Any]]:
    config_path = artifacts_dir / "model_matrix_config.json"
    registry: list[dict[str, Any]] = []

    if config_path.exists():
        entries = json.loads(config_path.read_text())
        for entry in entries:
            model_rel = entry.get("model", "")
            model_path = (BEC_SVM_DIR / model_rel).resolve()
            if not model_path.exists() and entry.get("legacy_model"):
                legacy = (BEC_SVM_DIR / entry["legacy_model"]).resolve()
                if legacy.exists():
                    model_path = legacy
            labels_path = model_path.with_suffix(".labels.json")
            labels = {}
            if labels_path.exists():
                labels = json.loads(labels_path.read_text())
            registry.append(
                {
                    "id": entry["id"],
                    "description": entry.get("description", ""),
                    "mode": entry.get("mode", "unknown"),
                    "model_file": model_path.name,
                    "path": str(model_path),
                    "exists": model_path.exists(),
                    "labels": labels,
                    "candidate_num": entry.get("candidate_num", 5),
                    "nms_iou": entry.get("nms_iou", 0.4),
                    "score_threshold": entry.get("score_threshold", 0.5),
                    "score_threshold_f1": entry.get("score_threshold_f1", entry.get("score_threshold", 0.5)),
                    "rgb_friendly": "frame_delta" in entry["id"] or "rgb" in model_path.name,
                }
            )

    seen = {item["path"] for item in registry}
    for model_path in sorted(artifacts_dir.glob("*.joblib")):
        if model_path.name.startswith("_"):
            continue
        resolved = str(model_path.resolve())
        if resolved in seen:
            continue
        labels_path = model_path.with_suffix(".labels.json")
        labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
        registry.append(
            {
                "id": model_path.stem,
                "description": "Additional trained model",
                "mode": "unknown",
                "model_file": model_path.name,
                "path": resolved,
                "exists": True,
                "labels": labels,
                "candidate_num": 5,
                "rgb_friendly": "rgb" in model_path.name or model_path.name == "bec_svm.joblib",
            }
        )

    return registry
