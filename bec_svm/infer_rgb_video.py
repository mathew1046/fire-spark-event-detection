import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from joblib import load

from extractor import FeatExtractor
from generator import BinaryEventContour
from model_utils import build_temporal_sample, make_feat_extractor, model_classes, model_uses_rgb_features
from proposals import HybridEventRgbProposer, nms_detections


LABELS = {
    0: "Background",
    1: "Flame",
    2: "Person",
    3: "Light",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert an RGB video to simple event windows and run the trained BEC-SVM model."
    )
    parser.add_argument("video", help="Input RGB video path.")
    parser.add_argument(
        "--model",
        default=str(Path(__file__).resolve().parent / "artifacts" / "bec_svm.joblib"),
        help="Path to the saved BEC-SVM joblib model.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(Path(__file__).resolve().parent / "artifacts" / "rgb_video_predictions.jsonl"),
        help="Where to save one JSON prediction record per event window.",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional annotated output video path.",
    )
    parser.add_argument(
        "--render-mode",
        choices=("rgb", "events"),
        default="rgb",
        help="Video background to annotate. 'events' renders a synthetic event image.",
    )
    parser.add_argument(
        "--label-map",
        default=None,
        help="Optional JSON label map. Defaults to <model>.labels.json when present.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show an OpenCV preview window with predicted boxes.",
    )
    parser.add_argument(
        "--window-ms",
        type=float,
        default=33.0,
        help="Event accumulation window in milliseconds. FlaDE samples use about 33 ms.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=15,
        help="Pixel intensity change threshold used to emit synthetic events.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.95,
        help="Minimum class probability to report and draw a detection.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=60000,
        help="Maximum synthetic events kept per window to avoid very large CPU batches.",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=None,
        help="Resize frames to this width before synthetic event generation.",
    )
    parser.add_argument(
        "--candidate-num",
        type=int,
        default=1,
        help="Maximum proposal boxes per event window. Original FlaDE demo uses 1.",
    )
    parser.add_argument(
        "--proposal-mode",
        choices=("bec", "hybrid"),
        default="bec",
        help="bec uses BinaryEventContour; hybrid also uses RGB motion/color proposals.",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.4,
        help="Class-wise NMS IoU threshold for reported boxes.",
    )
    return parser.parse_args()


def load_label_map(model_path, label_map_path=None):
    path = Path(label_map_path) if label_map_path else Path(model_path).with_suffix(".labels.json")
    if path.exists():
        data = json.loads(path.read_text())
        return {int(key): value for key, value in data.items()}
    return LABELS


def frame_events(prev_gray, gray, timestamp_us, threshold, max_events):
    diff = gray.astype(np.int16) - prev_gray.astype(np.int16)
    ys_pos, xs_pos = np.where(diff >= threshold)
    ys_neg, xs_neg = np.where(diff <= -threshold)

    count = len(xs_pos) + len(xs_neg)
    if count == 0:
        return np.empty((0, 4), dtype=np.int64)

    events = np.empty((count, 4), dtype=np.int64)
    events[: len(xs_pos), 0] = timestamp_us
    events[: len(xs_pos), 1] = xs_pos
    events[: len(xs_pos), 2] = ys_pos
    events[: len(xs_pos), 3] = 1
    events[len(xs_pos) :, 0] = timestamp_us
    events[len(xs_pos) :, 1] = xs_neg
    events[len(xs_pos) :, 2] = ys_neg
    events[len(xs_pos) :, 3] = 0

    if len(events) > max_events:
        indices = np.linspace(0, len(events) - 1, max_events).astype(np.int64)
        events = events[indices]
    return events


def predict_window(
    model,
    resolution,
    events,
    score_threshold,
    label_map,
    previous_gray,
    current_gray,
    current_bgr,
    candidate_num,
    proposal_mode,
    nms_iou,
    include_rgb_features,
):
    sample = build_temporal_sample(events)
    sample.update(
        {
            "previous_gray": previous_gray,
            "current_gray": current_gray,
            "current_bgr": current_bgr,
        }
    )
    if proposal_mode == "hybrid":
        generator = HybridEventRgbProposer(resolution, candidate_num=candidate_num)
    else:
        generator = BinaryEventContour(resolution, candidate_num=candidate_num)
    boxes = generator.detect(sample)
    feats = make_feat_extractor(model, resolution, include_rgb_features=include_rgb_features).process(sample, boxes)

    predictions = []
    if not boxes:
        return predictions

    probabilities = model.predict_proba(feats)
    classes = model_classes(model)
    positive_indices = [idx for idx, cls in enumerate(classes) if int(cls) != 0]
    for box, probability in zip(boxes, probabilities):
        if not positive_indices:
            continue
        pos_scores = probability[positive_indices]
        best_pos = int(positive_indices[int(np.argmax(pos_scores))])
        label = int(classes[best_pos])
        score = float(probability[best_pos])
        if label == 0 or score < score_threshold:
            continue
        predictions.append(
            {
                "label_id": label,
                "label": label_map.get(label, str(label)),
                "score": score,
                "box_xywh_norm": [float(value) for value in box],
            }
        )
    return nms_detections(predictions, iou_threshold=nms_iou)


def draw_predictions(frame, predictions):
    height, width = frame.shape[:2]
    for pred in predictions:
        x, y, w, h = pred["box_xywh_norm"]
        left = int(x * width)
        top = int(y * height)
        right = int((x + w) * width)
        bottom = int((y + h) * height)
        color = (0, 0, 255) if pred["label"] == "Flame" else (0, 220, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        text = f"{pred['label']} {pred['score']:.2f}"
        cv2.putText(frame, text, (left, max(20, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def render_event_frame(resolution, events):
    width, height = resolution
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    if events is None or len(events) == 0:
        return frame

    xs = events[:, 1].astype(np.int64)
    ys = events[:, 2].astype(np.int64)
    pol = events[:, 3].astype(np.int64)
    valid = (xs >= 0) & (ys >= 0) & (xs < width) & (ys < height)
    if not np.any(valid):
        return frame

    xs = xs[valid]
    ys = ys[valid]
    pol = pol[valid]

    pos = np.zeros((height, width), dtype=np.float32)
    neg = np.zeros((height, width), dtype=np.float32)
    np.add.at(pos, (ys[pol == 1], xs[pol == 1]), 1.0)
    np.add.at(neg, (ys[pol == 0], xs[pol == 0]), 1.0)

    if pos.max() > 0:
        pos = (pos / pos.max() * 255.0).astype(np.uint8)
    if neg.max() > 0:
        neg = (neg / neg.max() * 255.0).astype(np.uint8)

    frame[:, :, 1] = pos
    frame[:, :, 2] = pos
    frame[:, :, 0] = neg
    return frame


def resize_frame(frame, target_width):
    if target_width is None:
        return frame
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def main():
    args = parse_args()
    video_path = Path(args.video)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    model = load(args.model)
    label_map = load_label_map(args.model, args.label_map)
    include_rgb_features = model_uses_rgb_features(model, args.model)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, prev_frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read first frame from: {video_path}")

    prev_frame = resize_frame(prev_frame, args.image_width)
    height, width = prev_frame.shape[:2]
    resolution = (width, height)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    window_us = int(args.window_ms * 1000)
    frame_us = int(1_000_000 / fps)
    current_us = 0
    window_start_us = 0
    buffer = []
    frame_index = 0

    writer = None
    if args.output_video:
        output_video = Path(args.output_video)
        output_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    with output_jsonl.open("w", encoding="utf-8") as file:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = resize_frame(frame, args.image_width)
            current_us += frame_us
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            events = frame_events(prev_gray, gray, current_us, args.threshold, args.max_events)
            if len(events):
                buffer.append(events)

            predictions = []
            if current_us - window_start_us >= window_us:
                window_events = np.concatenate(buffer) if buffer else np.empty((0, 4), dtype=np.int64)
                predictions = predict_window(
                    model,
                    resolution,
                    window_events,
                    args.score_threshold,
                    label_map,
                    prev_gray,
                    gray,
                    frame,
                    args.candidate_num,
                    args.proposal_mode,
                    args.nms_iou,
                    include_rgb_features,
                )
                record = {
                    "frame_index": frame_index,
                    "timestamp_s": current_us / 1_000_000,
                    "event_count": int(len(window_events)),
                    "predictions": predictions,
                }
                file.write(json.dumps(record) + "\n")
                print(json.dumps(record))
                buffer = []
                window_start_us = current_us

            render_frame = frame if args.render_mode == "rgb" else render_event_frame(resolution, window_events)
            annotated = draw_predictions(render_frame, predictions)
            if writer is not None:
                writer.write(annotated)
            if args.show:
                cv2.imshow("BEC-SVM flame detections", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            prev_gray = gray
            frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
