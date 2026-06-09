# BEC-SVM Dashboard

Web UI for running the trained fire/spark BEC-SVM models on uploaded RGB videos. Converts frame pairs to synthetic events, runs BEC proposals + SVM classification, and returns an **event-view MP4** with bounding boxes.

## Setup

```bash
cd bec_svm_dashboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
./run.sh
```

Or manually:

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8765 --reload
```

Open **http://127.0.0.1:8765**.

## Usage

1. **Select a model** from the dropdown. Three improved models are registered via `../bec_svm/artifacts/model_matrix_config.json`:
   - `binary_fire_flame_only` — best overall detector (fire + flame)
   - `binary_fire_flame_spark_flade` — binary flame on fire and spark clips
   - `multiclass_v2e_fire_spark` — separate fire vs spark classes
2. **Set score threshold** before running (important):
   - Fire + flame only → **0.1–0.2**
   - Fire + flame + spark → **0.3**
   - Multiclass → **0.2**
   
   The form default (0.5) is too high and will suppress most detections.
3. **Upload** an MP4 or other OpenCV-readable video.
4. Optional: adjust **image width** (173 matches training resolution), **window ms** (33), **candidate num** (2 for binary, 3 for multiclass).
5. Click **Run inference**.

## Output

- Playable **event-view MP4** (ON events yellow/red, OFF blue, boxes overlaid)
- Per-class detection counts
- Table of detections with timestamps and scores

Rendered videos are stored in `outputs/` (gitignored) and served at `GET /api/outputs/{video_id}`.

## Models

Models are loaded from `../bec_svm/artifacts/*.joblib`. The registry is built from `model_matrix_config.json`; each entry includes the recommended `score_threshold` and `candidate_num`.

| Registry ID | Model file | Recommended threshold |
|-------------|------------|----------------------|
| `binary_fire_flame_only` | `bec_svm_fire_flade_v2e_improved.joblib` | 0.2 |
| `binary_fire_flame_spark_flade` | `bec_svm_fire_spark_flade_v2e_improved.joblib` | 0.3 |
| `multiclass_v2e_fire_spark` | `bec_svm_v2e_3class_improved.joblib` | 0.2 |

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/models` | GET | List available models and thresholds |
| `/api/predict` | POST | Multipart: `video`, `model_path`, optional `score_threshold`, `window_ms`, `image_width`, `candidate_num`, `proposal_mode`, `nms_iou` |
| `/api/outputs/{video_id}` | GET | Serve rendered MP4 |

Example with `curl`:

```bash
curl -X POST http://127.0.0.1:8765/api/predict \
  -F "video=@/path/to/clip.mp4" \
  -F "model_path=$(pwd)/../bec_svm/artifacts/bec_svm_v2e_3class_improved.joblib" \
  -F "score_threshold=0.2" \
  -F "candidate_num=3"
```

## Dependencies

See `requirements.txt`: FastAPI, uvicorn, opencv-python-headless, numpy, joblib, scikit-learn.

Inference logic is in `predictor.py`, which wraps `bec_svm/infer_rgb_video.py`.
