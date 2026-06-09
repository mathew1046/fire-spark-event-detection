# BEC-SVM inference

Core module for running the trained fire/spark BEC-SVM models on RGB video.

## Files

| Path | Role |
|------|------|
| `infer_rgb_video.py` | Main CLI — synthetic events → proposals → SVM → JSONL / video |
| `model_utils.py` | Feature extraction helpers, temporal windows |
| `proposals.py` | BEC and hybrid RGB/event proposers, NMS |
| `feature_config.py` | Feature dimension flags |
| `generator/`, `extractor/` | Native Binary Event Contour ops (`.so`) |
| `artifacts/` | Trained `.joblib` models, label maps, evaluation JSON |

## Quick start

From this directory:

```bash
pip install opencv-python-headless numpy joblib scikit-learn

python infer_rgb_video.py ../path/to/video.mp4 \
  --model artifacts/bec_svm_v2e_3class_improved.joblib \
  --score-threshold 0.2 \
  --candidate-num 3 \
  --nms-iou 0.4 \
  --window-ms 33 \
  --image-width 173 \
  --proposal-mode bec \
  --render-mode events \
  --output-video artifacts/output.mp4
```

## Models and thresholds

| Artifact | Classes | Recommended `--score-threshold` | `--candidate-num` |
|----------|---------|--------------------------------|---------------------|
| `bec_svm_fire_flade_v2e_improved.joblib` | background, Flame | 0.1–0.2 | 2 |
| `bec_svm_fire_spark_flade_v2e_improved.joblib` | background, Flame | 0.3 | 2 |
| `bec_svm_v2e_3class_improved.joblib` | background, fire, spark | 0.2 | 3 |

Each model has a companion `*.labels.json` (class id → name) loaded automatically.

## Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--score-threshold` | 0.95 | Minimum class probability to emit a box. **Use 0.1–0.3** for these models. |
| `--window-ms` | 33 | Event accumulation window (ms). Matches FlaDE sampling (~33 ms). |
| `--threshold` | 15 | Pixel intensity delta to emit a synthetic event. |
| `--candidate-num` | 1 | Max proposal boxes per window. Use 2–3 for fire/spark models. |
| `--proposal-mode` | `bec` | `bec` = BinaryEventContour; `hybrid` adds RGB motion proposals. |
| `--nms-iou` | 0.4 | Per-class non-max suppression IoU. |
| `--image-width` | none | Resize frames before event generation (173 matches training). |
| `--render-mode` | `rgb` | `events` draws on synthetic event canvas; `rgb` on original frames. |
| `--output-jsonl` | `artifacts/rgb_video_predictions.jsonl` | One JSON record per inference window. |
| `--show` | off | OpenCV live preview. |

## Output format (JSONL)

Each line is one accumulated window:

```json
{
  "frame_index": 12,
  "timestamp_s": 0.4,
  "event_count": 842,
  "predictions": [
    {
      "label": "spark",
      "score": 0.87,
      "box_xywh_norm": [0.42, 0.31, 0.08, 0.12]
    }
  ]
}
```

Boxes are normalized `[x, y, w, h]` in `[0, 1]`.

## Performance summary

Best end-to-end F1 on the 37-clip RGB evaluation set:

- **Fire + flame model:** F1 **0.56** (threshold 0.1) — fire F1 0.59, spark F1 0.56
- **3-class model:** F1 **0.48** (threshold 0.2) — spark F1 0.52
- **Held-out SVM accuracy:** up to **87%** (fire + flame model)

See the root [README.md](../README.md) for full metrics and dataset instructions.
