# Fire & Spark Event Detection

Detect **fire** and **spark** in ordinary RGB video by converting frames to synthetic event streams and classifying BEC (Binary Event Contour) proposals with a trained SVM. Models are built on the [FlaDE](https://github.com/KugaMaxx/cocoa-flade) flame-detection stack and extended with custom fire/spark RGB clips.

## Repository layout

```
bec_svm/                      # Inference core, native BEC ops, trained models
bec_svm_dashboard/            # Browser UI for video upload + inference
rgb_video_to_event_detections.py   # Root CLI (event-view output video)
dump/                         # Training scripts, datasets, logs (local archive)
```

## Model performance

Evaluated on **37 RGB clips** (10 fire, 20 spark, 7 negative; 9,130 frames) with overlap-based matching. Thresholds below are the **tuned values** that maximize detection F1 on this set.

### End-to-end detection (overlap F1)

| Model | Threshold | Precision | Recall | **F1** |
|-------|-----------|-----------|--------|--------|
| `bec_svm_fire_flade_v2e_improved` (fire + flame) | 0.1 | 0.53 | 0.60 | **0.56** |
| `bec_svm_fire_spark_flade_v2e_improved` (fire + flame + spark) | 0.3 | 0.39 | 0.61 | **0.47** |
| `bec_svm_v2e_3class_improved` (background / fire / spark) | 0.2 | 0.40 | 0.60 | **0.48** |

**Best overall:** `bec_svm_fire_flade_v2e_improved` — fire F1 **0.59**, spark F1 **0.56** at threshold 0.1.

Per-class highlights (`bec_svm_fire_flade_v2e_improved`, threshold 0.1):

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| Fire | 0.72 | 0.50 | 0.59 |
| Spark | 0.49 | 0.67 | 0.56 |

Full sweep results: `bec_svm/artifacts/rgb_videos_overlap_threshold_sweep.json`.

### Proposal-level classification (held-out validation)

Accuracy of the SVM on held-out BEC proposals during training:

| Model | Accuracy | Best class F1 |
|-------|----------|---------------|
| `bec_svm_fire_flade_v2e_improved` | **87%** | Flame 0.79 |
| `bec_svm_fire_spark_flade_v2e_improved` | **75%** | Flame 0.61 |
| `bec_svm_v2e_3class_improved` | **73%** | Spark 0.63 |

---

## Datasets

Training and evaluation use two data sources.

### 1. FlaDE (event-camera flame dataset)

FlaDE provides event streams and flame annotations for training BEC features. Acquire it through the official **[cocoa-flade](https://github.com/KugaMaxx/cocoa-flade)** repository:

```bash
git clone https://github.com/KugaMaxx/cocoa-flade.git
cd cocoa-flade

# System deps (dv-processing, OpenCV, etc.)
bash setup.sh

# Python environment
conda create -n cocoa python=3.10 -y
conda activate cocoa
pip install -r requirements.txt
pip install external/dv-toolkit/.
pip install .
```

Download FlaDE via the loader (auto-download on first use):

```python
import cocoa_flade as cocoa

dataset = cocoa.FlaDE("/path/to/data")  # creates FlaDE/ under this path if missing
cats = dataset.get_cats(key="name")
tags = dataset.get_tags(key="partition", query=["train", "val"])
```

If automatic download fails, use the [Google Drive mirror](https://drive.google.com/file/d/1rLWpY98RdBYUQ7XnbdBPqWrrBf-GTeQ5/view?usp=drive_link) and extract into your data directory. COCO-format labels are at `FlaDE/flade_coco/` after extraction.

**Citation** (please cite when using FlaDE or the BEC-SVM baseline):

```bibtex
@article{ding2024hyper,
  title={Hyper real-time flame detection: Dynamic insights from event cameras and FlaDE dataset},
  author={Ding, Saizhe and Zhang, Haorui and Zhang, Yuxin and Huang, Xinyan and Song, Weiguo},
  journal={Expert Systems with Applications},
  volume={263},
  pages={125764},
  year={2024},
  publisher={Elsevier}
}
```

### 2. Custom RGB fire/spark dataset

Fire and spark models were also trained on a YOLO-labelled RGB video set (37 clips). Expected layout:

```
rgb_videos/dataset/
  fire/1.mp4 … fire/10.mp4
  spark/1.mp4 … spark/20.mp4
  negative/1.mp4 … negative/7.mp4
  labels/fire/fire_clip01/000001.txt    # YOLO txt per frame
  labels/spark/spark_clip01/…
  labels/negative/clip01/…
```

Label directories use one folder per clip; each `.txt` file holds normalized `class cx cy w h` boxes. Training scripts that consume this layout are archived under `dump/bec_svm/scripts/` (restore `dump/rgb_videos/` locally if you have a copy).

---

## Installation

Minimum requirements for **inference** (no v2e / dv-processing needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python-headless numpy joblib scikit-learn
```

For the **web dashboard**, also install FastAPI and uvicorn (see `bec_svm_dashboard/requirements.txt`).

> **Note:** `bec_svm/generator/` and `bec_svm/extractor/` ship pre-built `.so` binaries for Linux x86_64 / Python 3.12. Rebuild from sources in `dump/bec_svm/native_src/` if your platform differs.

---

## Running inference

All three trained models live in `bec_svm/artifacts/`. Use the **recommended score threshold** for each — the UI default of 0.5 is too conservative for these models.

| Model file | Use case | `--score-threshold` | `--candidate-num` |
|------------|----------|---------------------|-------------------|
| `bec_svm_fire_flade_v2e_improved.joblib` | Fire + flame (best F1) | **0.1–0.2** | 2 |
| `bec_svm_fire_spark_flade_v2e_improved.joblib` | Fire + flame + spark (binary) | **0.3** | 2 |
| `bec_svm_v2e_3class_improved.joblib` | Separate fire vs spark | **0.2** | 3 |

Common flags: `--nms-iou 0.4`, `--window-ms 33`, `--image-width 173` (resize width; omit to keep native resolution).

### Option A — Web dashboard (recommended)

```bash
cd bec_svm_dashboard
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Open **http://127.0.0.1:8765**, select a model, set the score threshold from the table above, upload an MP4, and run inference. See [bec_svm_dashboard/README.md](bec_svm_dashboard/README.md).

### Option B — Root CLI (event-view video)

Produces an MP4 where each frame shows synthetic events plus bounding boxes:

```bash
source .venv/bin/activate   # from repo root

python rgb_video_to_event_detections.py /path/to/video.mp4 \
  --model bec_svm/artifacts/bec_svm_v2e_3class_improved.joblib \
  --score-threshold 0.2 \
  --candidate-num 3 \
  --nms-iou 0.4 \
  --output-video bec_svm/artifacts/event_detections.mp4 \
  --output-jsonl bec_svm/artifacts/event_detections.jsonl
```

Fire-only (best detector):

```bash
python rgb_video_to_event_detections.py /path/to/video.mp4 \
  --model bec_svm/artifacts/bec_svm_fire_flade_v2e_improved.joblib \
  --score-threshold 0.2 \
  --candidate-num 2
```

Add `--show` for a live OpenCV preview window.

### Option C — `bec_svm` CLI (RGB or event render modes)

```bash
cd bec_svm

python infer_rgb_video.py /path/to/video.mp4 \
  --model artifacts/bec_svm_v2e_3class_improved.joblib \
  --score-threshold 0.2 \
  --candidate-num 3 \
  --proposal-mode bec \
  --render-mode events \
  --output-video artifacts/preview.mp4 \
  --output-jsonl artifacts/predictions.jsonl
```

`--render-mode rgb` overlays boxes on the original RGB frames instead of the event canvas.

---

## Retraining (optional)

Training scripts, v2e caches, and full evaluation pipelines are in `dump/`. See [dump/README.md](dump/README.md) for restoring datasets and scripts. Requires v2e, dv-processing, FlaDE, and the RGB dataset described above.

---

## References

| Resource | URL |
|----------|-----|
| FlaDE / cocoa-flade | https://github.com/KugaMaxx/cocoa-flade |
| FlaDE paper | [Expert Systems with Applications, 2024](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=wSfBvMQAAAAJ&citation_for_view=wSfBvMQAAAAJ:UeHWp8X0CEIC) |
| FlaDE download (mirror) | [Google Drive](https://drive.google.com/file/d/1rLWpY98RdBYUQ7XnbdBPqWrrBf-GTeQ5/view?usp=drive_link) |
