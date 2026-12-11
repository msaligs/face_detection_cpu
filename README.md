# Automated CPU-Only RTSP / Webcam Face Attendance System

A clean, modular, CPU-only face attendance and video enrollment service built with **OpenCV YuNet + SFace (ONNX)**, **lightweight centroid + IoU tracking**, **2-table SQLite storage (`users`, `auth_logs`)**, **asynchronous API delivery**, and **FastAPI** enrollment endpoints.

All settings are read strictly from [config.yaml](config.yaml) with validation (no environment variables, CLI flags, or hidden Python fallbacks).

---

## How It Works

1. **Single Shared Initialization ([app.py](app.py))**:
   - Loads `config.yaml` once, initializes **one** `FaceDatabase`, **one** thread-safe `YuNetDetector`, and **one** thread-safe recognizer (`SFaceRecognizer` / configurable architecture), then shares them between attendance and FastAPI enrollment.
2. **Always-On Enrollment API (`server.enabled: true`)**:
   - Exposes `GET /health` and `POST /enroll/video` 24/7, restricted to domains/origins in `server.allowed_origins` (supports exact origins, bare domains, and wildcards like `https://*.rastaa.ai`).
   - Accepts `userId`, `hubId`, `fullName`, `email`, `phone`, optional `mode` (`create` | `replace` | `append`), optional `status`, and `video` file. Rejects existing `userId` with `USER_ID_TAKEN` when `mode=create`.
3. **Scheduled RTSP / Webcam Attendance (`schedule`)**:
   - Connects to `camera.rtsp_url` (or `camera.webcam_index` when `rtsp_url` is `""`) during configured operating hours/days (`Asia/Kolkata` by default).
   - Samples at `camera.processing_fps`, detects via YuNet, filters by `roi`, tracks 1–5 people via centroid + IoU, runs recognition only on new/uncertain tracks, and records attendance **once per calendar day** in `auth_logs`.
4. **Asynchronous API Delivery (`api`)**:
   - Background worker polls pending `'authenticated'` rows in `auth_logs` and delivers payloads with custom headers, timeouts, `Idempotency-Key`, and exponential backoff retries.

---

## Database Schema (2 Tables)

- **`users`**: `id`, `user_id` (unique external ID from API), `hub_id`, `full_name`, `email`, `phone`, `status`, `sample_count`, `avg_quality`, `embedding_path`, `thumbnail_path`, `created_at`, `updated_at`
- **`auth_logs`**: `id`, `user_id`, `hub_id`, `full_name`, `status` (`authenticated` | `failed`), `similarity`, `timestamp`, `auth_date`, `camera_id`, `remarks`, plus API delivery state (`api_status`, `api_payload`, `attempt_count`, `next_retry_at`, `last_error`, `last_http_status`, `delivered_at`, `updated_at`), with a unique partial index on `(user_id, auth_date) WHERE status = 'authenticated'`.

---

## Project Structure

```text
face_detection_cpu/
├── app.py                              # Single entrypoint (python app.py)
├── config.yaml                         # Active YAML configuration (strictly validated)
├── config.example.yaml                 # Reference configuration template
├── requirements.txt                    # Python dependencies (CPU-only)
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── data/                               # face_db.sqlite, embeddings/, thumbnails/
├── logs/
│   ├── event_pp.log                    # App lifecycle, schedule, camera, enroll & API status
│   ├── face_recognition.log            # Detection, track, quality, recognition & attendance events
│   ├── debug.log                       # Verbose debug diagnostics (frame timings, HTTP metadata)
│   └── error.log                       # Errors and exceptions across all modules
├── src/
│   ├── config.py                       # Strict YAML-only config loader
│   ├── logger.py                       # Rotating 4-stream logger (info, face, debug, error)
│   ├── scheduler.py                    # Operating hours & days evaluator (Asia/Kolkata)
│   ├── camera.py                       # Threaded RTSP/webcam reader with 1-slot buffer
│   ├── detector.py                     # Thread-safe CPU YuNet detector & resize helper
│   ├── roi.py                          # Region-of-Interest detection filter
│   ├── quality.py                      # Unified face quality assessment (live & video enroll)
│   ├── recognizer.py                   # Thread-safe pluggable recognizer & GalleryMatcher
│   ├── tracker.py                      # Centroid + IoU tracker & recognition state machine
│   ├── database.py                     # SQLite users + auth_logs manager and .npy storage
│   ├── api_outbox.py                   # Async HTTP delivery worker reading auth_logs
│   ├── attendance.py                   # AttendanceSystem loop
│   ├── enroller.py                     # VideoEnroller for POST /enroll/video
│   └── web_api.py                      # FastAPI server (GET /health, POST /enroll/video)
├── tests/                              # Unit & integration test suite
└── benchmarks/                         # Standalone CPU/memory/threading benchmark
```

---

## Setup & Running

```bash
pip install -r requirements.txt
python app.py
```

Stop gracefully with `Ctrl+C` (or `SIGTERM`).

---

## Tests & Benchmarks

```bash
python -m unittest discover -s tests -v
python benchmarks/benchmark_attendance.py --frames 60 --iters 30 --threads 1 2 4 8
```
