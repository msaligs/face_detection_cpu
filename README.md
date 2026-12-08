# Automated CPU-Only RTSP / Webcam Face Attendance System

A clean, modular, CPU-only face attendance and video enrollment service built with **OpenCV YuNet + SFace (ONNX)**, **lightweight centroid + IoU tracking**, **SQLite daily deduplication**, **asynchronous API outbox**, and **FastAPI** enrollment endpoints.

All settings are read strictly from [config.yaml](config.yaml) (no environment variables or CLI flags).

---

## How It Works

1. **Always-On Enrollment API (`server.enabled: true`)**:
   - Exposes `GET /health` and `POST /enroll/video` 24/7, restricted to 1 or more configured domains in `server.allowed_origins`.
   - Extracts diverse embeddings from platform-uploaded enrollment videos (no liveness checks), stores them in `users` + `.npy`, and reloads the live attendance gallery automatically.
2. **Scheduled RTSP / Webcam Attendance (`schedule`)**:
   - Reads `camera.rtsp_url` (or falls back to `camera.webcam_index` if empty) only during configured operating hours/days (`Asia/Kolkata` by default).
   - Samples at `camera.processing_fps` (`1.0` FPS default), detects faces via CPU YuNet, filters by `roi`, and tracks 1–5 people via centroid + IoU tracking.
   - Runs SFace only on new or uncertain tracks (after face quality checks), caches confirmed identities per track, and puts unknown visitors into cooldown (**never** auto-enrolls from RTSP).
   - Records attendance **once per calendar day** per enrolled user (`UNIQUE(user_id, attendance_date)` in SQLite).
3. **Asynchronous API Outbox (`api`)**:
   - Queues every marked attendance event in SQLite `attendance_outbox` and delivers it asynchronously with custom headers, timeouts, and exponential backoff retries.

---

## Project Structure

```text
face_detection_cpu/
├── app.py                              # Entry point (python app.py)
├── config.yaml                         # Active YAML configuration
├── config.example.yaml                 # Reference configuration template
├── requirements.txt                    # Python dependencies (CPU-only)
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── data/                               # SQLite DB, .npy embeddings, .jpg thumbnails
├── logs/
│   ├── event_pp.log                    # App lifecycle, schedule, camera, enroll & API logs
│   └── face_recognition.log            # Event-driven detection, quality, recognition & attendance logs
├── src/
│   ├── config.py                       # YAML-only dataclass configuration loader
│   ├── logger.py                       # Rotating dual-file logger (10 MB x 10 backups)
│   ├── scheduler.py                    # Operating hours & days evaluator (Asia/Kolkata)
│   ├── camera.py                       # Threaded RTSP/webcam reader with 1-slot buffer
│   ├── detector.py                     # CPU YuNet face detector
│   ├── roi.py                          # Region-of-Interest detection filter
│   ├── quality.py                      # Face quality checks for live attendance
│   ├── recognizer.py                   # Pluggable recognizer (sface, onnx) & GalleryMatcher
│   ├── tracker.py                      # Centroid + IoU tracker & recognition state machine
│   ├── database.py                     # SQLite users, auth_logs, attendance_records, outbox
│   ├── api_outbox.py                   # Async HTTP outbox worker with retries & backoff
│   ├── attendance.py                   # Main AttendanceSystem loop (runs in scheduled hours)
│   ├── enroller.py                     # Modular video enroller for POST /enroll/video
│   └── web_api.py                      # Modular FastAPI server (GET /health, POST /enroll/video)
├── tests/                              # Unit & integration test suite
└── benchmarks/                         # Standalone removable CPU/memory/threading benchmark
```

---

## Setup & Running

```bash
pip install -r requirements.txt
python app.py
```

Stop gracefully with `Ctrl+C` (or `SIGTERM`).

### Key Configuration (`config.yaml`)

- `camera`: `rtsp_url` (empty → `webcam_index`), `processing_fps`, `max_inference_dim`.
- `schedule`: `enabled`, `timezone` (`Asia/Kolkata`), `operating_days`, `start_time`, `end_time`.
- `api`: `enabled`, `endpoint_url`, `headers`, `payload` (`timestamp_format`, `include_image`, `fields`).
- `server`:
  - `enabled`: `true` to expose `GET /health` and `POST /enroll/video` 24/7; `false` to disable FastAPI completely.
  - `allowed_origins`: list of 1 or more allowed domains/origins (e.g. `["https://staging-api.rastaa.ai"]`).
  - `require_origin`: set `true` to reject requests missing an `Origin`/`Referer` header.

---

## Logging

- **`logs/event_pp.log`**: `[SCRIPT START]`, `[SCRIPT STOP]`, `[WORKING HOURS START]`, `[WORKING HOURS END]` + **Business Hours Summary**, `[APP]`, `[CAMERA]`, `[ENROLL]`, `[SERVER]`, `[API]`.
- **`logs/face_recognition.log`**: Event-driven `[DETECT]`, `[TRACK]`, `[QUALITY]`, `[RECOGNIZE]`, `[ATTENDANCE]` (no consecutive duplicate frame spam).

---

## Tests & Benchmarks

```bash
python -m unittest discover -s tests -v
python benchmarks/benchmark_attendance.py --frames 60 --iters 30 --threads 1 2 4 8
```
