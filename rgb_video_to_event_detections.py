#!/usr/bin/env python3
"""Convert an RGB video to synthetic events and write an event-view detection video."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from joblib import load


ROOT = Path(__file__).resolve().parent
BEC_SVM_DIR = ROOT / "bec_svm"
sys.path.insert(0, str(BEC_SVM_DIR))

from extractor import FeatExtractor  # noqa: E402
from infer_rgb_video import frame_events, load_label_map  # noqa: E402
from model_utils import model_uses_rgb_features  # noqa: E402
from proposals import HybridEventRgbProposer, nms_detections  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert RGB video to synthetic events, run BEC-SVM, and output an event video with labels."
    )
    parser.add_argument("video", help="Input RGB video path.")
    parser.add_argument(
        "--model",
        default="bec_svm/artifacts/bec_svm_v2e_3class_improved.joblib",
        help="Trained BEC-SVM joblib model.",
    )
    parser.add_argument(
        "--label-map",
        default=None,
        help="Optional label map JSON. Defaults to <model>.labels.json.",
    )
    parser.add_argument(
        "--output-video",
        default="bec_svm/artifacts/event_detections.mp4",
        help="Output event visualization MP4.",
    )
    parser.add_argument(
        "--output-jsonl",
        default="bec_svm/artifacts/event_detections.jsonl",
        help="Optional JSONL predictions output.",
    )
    parser.add_argument("--image-width", type=int, default=173, help="Resize input frames to this width.")
    parser.add_argument("--threshold", type=int, default=15, help="Pixel delta needed to emit an event.")
    parser.add_argument("--score-threshold", type=float, default=0.2, help="Minimum confidence to draw/report.")
    parser.add_argument("--max-events", type=int, default=20000, help="Maximum events retained per frame/window.")
    parser.add_argument("--candidate-num", type=int, default=3, help="Maximum proposal boxes per window.")
    parser.add_argument("--nms-iou", type=float, default=0.4, help="Class-wise NMS IoU threshold.")
    parser.add_argument(
        "--window-ms",
        type=float,
        default=33.0,
        help="Accumulation window for model inference and event rendering.",
    )
    parser.add_argument("--show", action="store_true", help="Preview the event detection video in an OpenCV window.")
    return parser.parse_args()


def resize_frame(frame, target_width):
    if target_width is None or target_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def event_frame(events, resolution):
    width, height = resolution
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if events is None or len(events) == 0:
        return canvas

    xs = events[:, 1].astype(np.int32)
    ys = events[:, 2].astype(np.int32)
    polarities = events[:, 3].astype(np.int32)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)

    pos = valid & (polarities > 0)
    neg = valid & ~pos
    canvas[ys[pos], xs[pos]] = (0, 80, 255)
    canvas[ys[neg], xs[neg]] = (255, 180, 0)
    return cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))


def predict(model, label_map, resolution, events, previous_gray, current_gray, current_bgr, args, include_rgb_features):
    if events is None or len(events) == 0:
        return []

    sample = {
        "events": events,
        "previous_gray": previous_gray,
        "current_gray": current_gray,
        "current_bgr": current_bgr,
    }
    boxes = HybridEventRgbProposer(resolution, candidate_num=args.candidate_num).detect(sample)
    feats = FeatExtractor(resolution, include_rgb_features=include_rgb_features).process(sample, boxes)
    if not feats:
        return []

    label_ids = model.predict(feats)
    probabilities = model.predict_proba(feats)
    predictions = []
    for box, label_id, probability in zip(boxes, label_ids, probabilities):
        label_id = int(label_id)
        label = label_map.get(label_id, str(label_id))
        score = float(probability.max())
        if label == "background" or score < args.score_threshold:
            continue
        predictions.append(
            {
                "label_id": label_id,
                "label": label,
                "score": score,
                "box_xywh_norm": [float(value) for value in box],
            }
        )
    return nms_detections(predictions, iou_threshold=args.nms_iou)


def draw_predictions(frame, predictions):
    height, width = frame.shape[:2]
    for pred in predictions:
        x, y, w, h = pred["box_xywh_norm"]
        left = max(0, min(width - 1, int(x * width)))
        top = max(0, min(height - 1, int(y * height)))
        right = max(0, min(width - 1, int((x + w) * width)))
        bottom = max(0, min(height - 1, int((y + h) * height)))
        label = pred["label"]
        color = (0, 0, 255) if label == "fire" else (0, 220, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        text = f"{label} {pred['score']:.2f}"
        cv2.putText(frame, text, (left, max(18, top - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def main():
    args = parse_args()
    video_path = Path(args.video)
    model_path = Path(args.model)
    output_video = Path(args.output_video)
    output_jsonl = Path(args.output_jsonl)

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    model = load(model_path)
    label_map = load_label_map(model_path, args.label_map)
    include_rgb_features = model_uses_rgb_features(model, model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, previous_bgr = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read first frame from: {video_path}")

    previous_bgr = resize_frame(previous_bgr, args.image_width)
    previous_gray = cv2.cvtColor(previous_bgr, cv2.COLOR_BGR2GRAY)
    height, width = previous_bgr.shape[:2]
    resolution = (width, height)

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_video}")

    frame_us = int(1_000_000 / fps)
    window_us = int(args.window_ms * 1000)
    current_us = 0
    window_start_us = 0
    event_buffer = []
    latest_predictions = []
    frame_index = 0

    print(f"input={video_path}")
    print(f"model={model_path}")
    print(f"output_video={output_video}")
    print(f"output_jsonl={output_jsonl}")
    print(f"resolution={width}x{height} fps={fps:.3f} score_threshold={args.score_threshold}")

    with output_jsonl.open("w", encoding="utf-8") as jsonl:
        while True:
            ok, current_bgr = cap.read()
            if not ok:
                break

            current_bgr = resize_frame(current_bgr, args.image_width)
            current_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)
            current_us += frame_us

            events = frame_events(previous_gray, current_gray, current_us, args.threshold, args.max_events)
            if len(events):
                event_buffer.append(events)

            if current_us - window_start_us >= window_us:
                window_events = np.concatenate(event_buffer) if event_buffer else np.empty((0, 4), dtype=np.int64)
                latest_predictions = predict(
                    model,
                    label_map,
                    resolution,
                    window_events,
                    previous_gray,
                    current_gray,
                    current_bgr,
                    args,
                    include_rgb_features,
                )
                record = {
                    "frame_index": frame_index,
                    "timestamp_s": current_us / 1_000_000,
                    "event_count": int(len(window_events)),
                    "predictions": latest_predictions,
                }
                jsonl.write(json.dumps(record) + "\n")
                event_buffer = []
                window_start_us = current_us
                render_events = window_events
            else:
                render_events = events

            output_frame = event_frame(render_events, resolution)
            output_frame = draw_predictions(output_frame, latest_predictions)
            writer.write(output_frame)

            if args.show:
                cv2.imshow("event detections", output_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            previous_gray = current_gray
            frame_index += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"processed_frames={frame_index}")


if __name__ == "__main__":
    main()
