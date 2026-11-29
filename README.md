# Local CPU-Only Face Recognition Application

A production-quality, privacy-first, CPU-only face enrollment and real-time recognition application built in Python with **OpenCV YuNet + SFace (ONNX)**, **Lucas-Kanade multi-face optical-flow tracking**, **temporal identity stabilization**, **SQLite + local `.npy` embedding storage**, and a **PyQt6 desktop GUI**.

All video frames, face thumbnails, identity metadata, and 128-D face embeddings remain strictly local on your machine.

---

## Key Features

- **CPU-Only Inference:** Uses `cv2.FaceDetectorYN` (YuNet) and `cv2.FaceRecognizerSF` (SFace) explicitly configured with `DNN_BACKEND_OPENCV` and `DNN_TARGET_CPU` (no CUDA or GPU required).
- **Two Enrollment Workflows:**
  - **Webcam Enrollment (5–10 s):** Captures live 640×480 frames, provides real-time quality feedback (face size, detection confidence, sharpness via Laplacian variance, exposure bounds, landmark/pose checks), and extracts diverse representative embeddings.
  - **Video Enrollment (~30 s or any duration):** Samples local `.mp4`/`.avi`/`.mov`/`.mkv`/`.webm` files at ~4 FPS, filters poor-quality/multi-face frames, and deduplicates near-identical poses.
- **Identity Management:** Supports multiple identities, re-enrollment (`replace` or `append` modes), and full deletion (removes SQLite metadata, `.npy` embeddings, and `.jpg` thumbnails).
- **Real-Time Multi-Face Recognition:**
  - Vectorized cosine-similarity matching (`GalleryMatcher`) with configurable threshold and top-2 margin check for `UNKNOWN` rejection.
  - Batched **Lucas-Kanade optical-flow tracking** (`cv2.calcOpticalFlowPyrLK`) between detection frames (`detect_interval=3` by default) plus Hungarian IoU association (`scipy.optimize.linear_sum_assignment`).
  - Smart SFace scheduling (`re_embed_interval=6` for confirmed tracks, immediate for new/`UNKNOWN` tracks).
  - **Temporal Identity Stabilizer:** Sliding-window weighted voting + hysteresis prevents identity flickering across frames.
- **Desktop GUI & CLI:** Full PyQt6 GUI (Live Recognition, Webcam Enrollment, Video Enrollment, Identity Manager) plus CLI subcommands for scripted workflows.

---

## Project Structure

```text
Face_detect/
├── app.py                              # Application entrypoint (PyQt6 GUI + CLI subcommands)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Project documentation & reproduction guide
├── .gitignore                          # Excludes __pycache__, venvs, and local biometric data/
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── data/                               # Created at runtime (ignored by git)
│   ├── face_db.sqlite                  # SQLite identity metadata store
│   ├── embeddings/                     # Local per-identity L2-normalized (N, 128) .npy files
│   └── thumbnails/                     # Local aligned 112x112 representative .jpg thumbnails
├── src/
│   ├── __init__.py
│   ├── config.py                       # AppConfig dataclass (paths, thresholds, tracking/quality params)
│   ├── detector.py                     # YuNetDetector wrapper (CPU-only, dynamic input sizing)
│   ├── recognizer.py                   # SFaceRecognizer & vectorized cosine GalleryMatcher
│   ├── quality.py                      # Face quality assessment (size, pose/landmarks, blur, luma)
│   ├── database.py                     # FaceDatabase (SQLite CRUD, .npy storage, diversity selection)
│   ├── enrollment.py                   # FaceEnroller (webcam 5-10s & video ~30s workflows)
│   ├── tracker.py                      # MultiFaceTracker (batched LK optical flow + Hungarian IoU)
│   ├── stabilizer.py                   # IdentityStabilizer (sliding-window voting + hysteresis)
│   ├── pipeline.py                     # FaceRecognitionPipeline + FPS/latency/CPU/RAM telemetry
│   ├── benchmark.py                    # CPU throughput & latency benchmark CLI
│   └── gui/
│       ├── __init__.py
│       ├── main_window.py              # PyQt6 MainWindow (4 tabs + live tuning controls)
│       ├── video_widget.py             # Aspect-ratio-preserving OpenCV-to-QPixmap widget
│       └── workers.py                  # Background QThreads for live inference & enrollment
└── tests/
    ├── __init__.py
    ├── test_database.py                # Unit tests for SQLite, .npy storage, diversity, matcher
    ├── test_tracker_and_stabilizer.py  # Unit tests for LK tracker, IoU matching, hysteresis
    ├── test_pipeline_e2e.py            # E2E tests for video enroll/recognize/delete, CLI, GUI
    └── evaluate_accuracy.py            # Separate-video FAR, FRR, and multi-face evaluation
```

---

## Architecture & Implementation Details

1. **Detection (`src/detector.py`):** YuNet (`face_detection_yunet_2023mar.onnx`) runs on CPU every `detect_interval` frames (default `3`), returning bounding boxes, 5 facial landmarks (left/right eye, nose, mouth corners), and confidence scores.
2. **Inter-Frame Tracking (`src/tracker.py`):** Between detection frames, `MultiFaceTracker` tracks 14 points per face (5 landmarks + 3×3 interior grid) in a single batched `cv2.calcOpticalFlowPyrLK` call (~0.5–0.7 ms/frame) and updates boxes with median displacement and bounded scale change. On detection frames, Hungarian matching (`linear_sum_assignment`) associates detections with active tracks by IoU.
3. **Quality Filtering & Diversity (`src/quality.py`, `src/database.py`):** During enrollment, candidate crops are aligned to 112×112 and checked for detection confidence (`>= 0.80`), minimum size (`>= 52 px`), landmark bounds/tilt/yaw symmetry, Laplacian sharpness (`>= 35.0`), and brightness (`30–230`). Greedy diversity selection keeps up to `15` non-redundant L2-normalized 128-D embeddings (`cosine_sim < 0.95` where available) per identity.
4. **Embedding & Cosine Matching (`src/recognizer.py`):** SFace (`face_recognition_sface_2021dec.onnx`) aligns and extracts 128-D L2-normalized vectors. `GalleryMatcher` scores probes via a single matrix-vector product, combining `0.7 * max_sim + 0.3 * topk_mean_sim` per enrolled person, rejecting probes below `similarity_threshold` (default `0.38`) or within `margin_threshold` (`0.02`) of the runner-up as `UNKNOWN`.
5. **Temporal Stabilization (`src/stabilizer.py`):** Each track runs an `IdentityStabilizer` with a 7-observation weighted sliding window, `confirm_frames=2` promotion (or immediate lock at `threshold + 0.10`), and `hysteresis_margin=0.04` to prevent frame-to-frame label flicker.

---

## Reproduction Instructions (Linux / Other Machines)

### 1. System Prerequisites

- **OS:** Linux (tested on Ubuntu x86_64 with Wayland/X11 and UVC USB webcam `/dev/video0`)
- **Python:** 3.10–3.12 (verified with Python 3.12.13)
- **Hardware:** x86_64 or ARM CPU (no GPU/CUDA needed) and a USB/built-in webcam for live capture

If using a webcam on Linux, verify your user is in the `video` group (`ls -l /dev/video*`).

### 2. Clone & Create an Isolated Environment

```bash
git clone <your-repo-url> Face_detect
cd Face_detect

# Option A: Conda environment
conda create -n face_detect python=3.12 -y
conda activate face_detect
pip install -r requirements.txt

# Option B: Python venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On this reference machine, the project was verified using the existing `bhs` conda environment (`conda activate bhs`).

### 3. Download Pretrained ONNX Models (OpenCV Zoo)

Download the official YuNet and SFace models into `models/`:

```bash
mkdir -p models

curl -fSL -o models/face_detection_yunet_2023mar.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

curl -fSL -o models/face_recognition_sface_2021dec.onnx \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
```

Verify model integrity with `sha256sum`:

```bash
sha256sum models/*.onnx
# Expected:
# 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  models/face_detection_yunet_2023mar.onnx
# 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  models/face_recognition_sface_2021dec.onnx
```

---

## Usage

### Launch the Desktop GUI

```bash
python app.py
```

1. **Enroll (Webcam):** Enter the person's name, pick capture duration (5–10 s), and click **Start Webcam Enrollment**.
2. **Enroll (Video):** Enter the person's name, browse to a local video (~30 s), and click **Start Video Enrollment**.
3. **Live Recognition:** Click **Start Live Recognition** to detect and recognize multiple faces at 640×480. Adjust cosine threshold, detection interval, re-embedding interval, and stabilizer window live from the side panel.
4. **Identities:** Inspect enrolled sample counts/quality, jump to re-enrollment (`replace` or `append`), or delete an identity (erases SQLite row + `.npy` + thumbnail).

### CLI Subcommands

```bash
# Enroll from a local video file
python app.py enroll-video --name "Alice" --video /path/to/alice.mp4 --mode replace

# Enroll from webcam (8 seconds)
python app.py enroll-webcam --name "Bob" --duration 8.0 --camera 0

# List enrolled identities
python app.py list

# Delete an enrolled identity and its local embeddings
python app.py delete --name "Alice"
```

---

## Running Tests, Accuracy Evaluation, and Benchmarks

### Unit & End-to-End Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -p "test_*.py" -v
```

Verified result: **7/7 tests passing** (`test_database.py`, `test_tracker_and_stabilizer.py`, `test_pipeline_e2e.py`).

### Accuracy Evaluation (Separate Enrollment & Held-Out Test Videos)

Evaluates YuNet + SFace on separate ~30 s enrollment videos (first half of each LFW subject's photos) vs. held-out single-face, impostor (`UNKNOWN`), and 3-person multi-face test videos (second half + unseen subjects):

```bash
PYTHONPATH=. python tests/evaluate_accuracy.py --enrolled 6 --unknown 6 --enroll-seconds 30.0
```

Measured results (6 enrolled identities, 6 unseen impostors):

| Cosine Threshold | Genuine Frames | Correct | False Rejects | Wrong ID | FRR (%) | Known Acc (%) | Impostor Frames | False Accepts | FAR (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.34` | 504 | 501 | 3 | 0 | 0.60% | 99.40% | 414 | 39 | 9.42% |
| `0.38` *(default)* | 504 | 501 | 3 | 0 | **0.60%** | **99.40%** | 414 | 0 | **0.00%** |
| `0.42` | 504 | 501 | 3 | 0 | 0.60% | 99.40% | 414 | 0 | 0.00% |

- **Simultaneous Multi-Face Test (2 enrolled + 1 unknown):** `84/84` frames (`100.00%` foreground accuracy).

### CPU Performance Benchmarks

Run the live webcam or video benchmark:

```bash
PYTHONPATH=. python src/benchmark.py --webcam --frames 120 --detect-interval 3 --re-embed-interval 6
```

Measured on **12th Gen Intel Core i7-12700H** (20 logical CPUs, 14 GiB RAM, 640×480 input, CPU-only):

| Scenario | Detect Interval | Re-Embed Interval | Throughput (FPS) | Avg Frame (ms) | p95 Frame (ms) | YuNet Detect (ms) | SFace Recog (ms) | LK Track (ms) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-Face Video (Baseline) | 1 | 1 | 71.24 | 14.03 | 20.08 | 5.76 | 7.40 | 0.17 | 355.59 |
| 1-Face Video (Optimized) | 3 | 6 | **180.10** | 5.55 | 18.14 | 5.85 | 7.89 | 0.53 | 373.62 |
| 3-Face Video (Optimized) | 3 | 6 | **100.70** | 9.93 | 28.52 | 6.28 | 20.32 | 0.74 | 370.00 |
| Live Webcam (`/dev/video0`) | 3 | 6 | **255.54** | 3.91 | 12.85 | 5.82 | 9.43 | 0.47 | 353.05 |
