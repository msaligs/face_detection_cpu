# Local CPU-Only Face Recognition (Headless CLI & FastAPI)

CPU-only face enrollment and recognition service built in Python with **OpenCV YuNet + SFace (ONNX)**, **Lucas-Kanade multi-face optical-flow tracking**, **temporal identity stabilization**, **SQLite + local `.npy` embedding storage**, **CLI**, and **FastAPI**.


---

## Key Features

- **CPU-Only:**  Uses `cv2.FaceDetectorYN` (YuNet) and `cv2.FaceRecognizerSF` (SFace) on CPU (`DNN_BACKEND_OPENCV`, `DNN_TARGET_CPU`).
- **Mandatory-Camera Authentication (`recognize` / `POST /recognize`):**
  - Opens the camera headlessly, records a short video clip (default `3.0 s`), immediately closes the camera, runs the recognition pipeline, and returns a success message with the recognized person's `name` (or `UNKNOWN` / failure details).

- **Two Enrollment Workflows:**
  - **Camera Enrollment (`enroll-camera` / `POST /enroll/camera`):** Opens the camera headlessly, records a short clip (default `6.0 s`), exits/releases the camera, filters quality, and enrolls representative embeddings.
  - **Video Enrollment (`enroll-video` / `POST /enroll/video`):** Takes a local video file (CLI path or FastAPI file upload / path), extracts quality-checked diverse embeddings, and enrolls the identity.
- **CPU & RAM Cost Telemetry:** Every enrollment and recognition call reports wall-clock duration, process CPU time (`user + system`), single-core and total-capacity CPU %, baseline RSS RAM, peak RSS RAM, RAM delta, and Python heap peak (`src/resource_monitor.py`).

---

## Project Structure

```text
face_detection_cpu/
├── app.py                              # Headless CLI & FastAPI server launcher
├── requirements.txt                    # Python dependencies (headless + FastAPI)
├── README.md                           # Documentation & usage guide
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── src/
│   ├── config.py                       # AppConfig dataclass
│   ├── camera.py                       # Headless OpenCV camera clip recorder
│   ├── detector.py                     # YuNetDetector wrapper (CPU-only)
│   ├── recognizer.py                   # SFaceRecognizer & GalleryMatcher
│   ├── quality.py                      # Face quality assessment
│   ├── database.py                     # FaceDatabase (SQLite + .npy embeddings)
│   ├── enrollment.py                   # FaceEnroller (camera + video workflows)
│   ├── tracker.py                      # MultiFaceTracker (LK optical flow + IoU)
│   ├── stabilizer.py                   # IdentityStabilizer (voting + hysteresis)
│   ├── pipeline.py                     # FaceRecognitionPipeline
│   ├── resource_monitor.py             # CPU & RAM cost profiler
│   ├── service.py                      # Shared FaceService layer
│   ├── api.py                          # FastAPI HTTP endpoints
│   └── benchmark.py                    # Throughput/latency benchmark CLI
└── tests/
    ├── test_database.py
    ├── test_tracker_and_stabilizer.py
    ├── test_pipeline_e2e.py
    └── evaluate_accuracy.py
```

---

## CLI Usage

```bash
# Authenticate using mandatory camera capture (3s default)
python app.py recognize --duration 3.0 --camera 0

# Enroll a new person via camera (opens camera, records 6s, exits, enrolls)
python app.py enroll-camera --name "Alice" --duration 6.0 --camera 0 --mode replace

# Enroll a new person from a video file
python app.py enroll-video --name "Bob" --video path/to/bob.mp4 --mode replace

# List / delete enrolled identities
python app.py list
python app.py delete --name "Alice"

# Start the FastAPI server
python app.py serve --host 127.0.0.1 --port 8000
```

Add `--json` to `recognize`, `enroll-camera`, `enroll-video`, or `list` for structured JSON output including CPU and RAM costs.

---

## FastAPI Endpoints

Start the server with `python app.py serve` (interactive Swagger docs at `http://127.0.0.1:8000/docs`):

- `GET /health` — Service health & enrolled count
- `GET /identities` — List enrolled identities
- `DELETE /identities/{name}` — Delete an enrolled identity
- `POST /recognize` — Mandatory camera authentication (`{"duration_seconds": 3.0, "camera_index": 0}`)
- `POST /enroll/camera` — Camera enrollment (`{"name": "Alice", "duration_seconds": 6.0, "camera_index": 0, "mode": "replace"}`)
- `POST /enroll/video` — Video file enrollment (`multipart/form-data` with `name`, `mode`, and either `video` file upload or `video_path`)

---

## Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
