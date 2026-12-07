# Automated CPU-Only RTSP / Webcam Face Attendance System

A clean, modular, CPU-only automated attendance service built with **OpenCV YuNet + SFace (ONNX)**, **lightweight centroid + IoU tracking**, **track recognition caching**, **SQLite daily deduplication**, and an **asynchronous API outbox**.

All settings are read strictly from [config.yaml](config.yaml) (no environment variables or CLI flags).

---

## How It Works

1. **Camera Source (`RTSP` or Webcam Fallback)**: Reads `camera.rtsp_url` from `config.yaml`; if empty, automatically falls back to `camera.webcam_index`. A dedicated reader thread maintains a 1-slot latest-frame buffer (zero frame backlog) with automatic reconnection.
2. **Operating Hours Schedule**: Checks `schedule` (`Asia/Kolkata` timezone by default). Outside operating hours/days, the camera reader is paused and automatically resumes when the next window opens.
3. **1-FPS Detection & ROI Filtering**: Samples frames at `camera.processing_fps` (`1.0` FPS default), runs YuNet face detection on CPU, and ignores faces outside `roi` (if enabled).
4. **Lightweight Centroid + IoU Tracking**: Tracks 1–5 simultaneous people entering, moving, crossing, and re-entering without heavyweight tracking models or optical flow.
5. **Quality Gate & Recognition State Machine**:
   - Checks face size, detection confidence, landmarks/pose, brightness, and Laplacian blur on the face crop before running SFace.
   - Runs SFace (or any configured pluggable recognizer architecture) **only on new or uncertain tracks**, caching confirmed identities for the track's lifetime.
   - Confirms borderline matches temporally across multiple frames.
6. **New Person Auto-Storage & Daily Deduplication**:
   - **Existing person**: Marks attendance **once per calendar day** in SQLite (`attendance_records` + `auth_logs`).
   - **New person**: If `recognition.auto_register_new_person` is `true`, stores their embeddings (`.npy`), thumbnail (`.jpg`), and `users` record after `unknown_confirm_frames` good-quality frames, then marks today's attendance.
7. **Asynchronous API Outbox**: Every attendance record is atomically queued in SQLite `attendance_outbox`. When `api.enabled` is `true`, a background worker delivers events with `Idempotency-Key`, timeouts, and exponential backoff retries. When `false`, local attendance continues and pending events are delivered once re-enabled.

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
│   ├── event_pp.log                    # Application, schedule, camera & API status logs
│   └── face_recognition.log            # Per-frame detection, quality, recognition & attendance logs
├── src/
│   ├── config.py                       # YAML-only dataclass configuration loader
│   ├── logger.py                       # Rotating dual-file logger (10 MB x 10 backups)
│   ├── scheduler.py                    # Operating hours & days evaluator (Asia/Kolkata)
│   ├── camera.py                       # Threaded RTSP/webcam reader with 1-slot buffer
│   ├── detector.py                     # CPU YuNet face detector
│   ├── roi.py                          # Region-of-Interest detection filter
│   ├── quality.py                      # Face quality checks (size, confidence, pose, blur)
│   ├── recognizer.py                   # Pluggable recognizer (sface, onnx) & GalleryMatcher
│   ├── tracker.py                      # Centroid + IoU tracker & recognition state machine
│   ├── database.py                     # SQLite users, auth_logs, attendance_records, outbox
│   ├── api_outbox.py                   # Async HTTP outbox worker with retries & backoff
│   └── attendance.py                   # Main AttendanceSystem orchestrator
├── tests/                              # Unit & integration test suite
└── benchmarks/                         # Standalone removable CPU/memory/threading benchmark
```

---

## Installation & Running

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(On minimal Ubuntu/Linux hosts where `cv2` requires system libraries, install `libgl1 libglib2.0-0 libgomp1`.)*

### 2. Configure `config.yaml`

Edit `config.yaml` (or copy from `config.example.yaml`):

- `camera.rtsp_url`: RTSP stream URL (leave `""` to use local `camera.webcam_index`).
- `camera.processing_fps`: Frames processed per second (default `1.0`).
- `roi`: Enable/disable and set normalized (`0.0..1.0`) or pixel (`x1, y1, x2, y2`) bounding area.
- `recognition.architecture`: `"sface"` (default) or `"onnx"` / custom registered model; `auto_register_new_person`: `true`/`false`.
- `schedule`: Set `enabled: true`, `timezone: "Asia/Kolkata"`, `operating_days`, `start_time`, `end_time`.
- `api`: Set `enabled: true`, `endpoint_url`, custom `headers` (e.g. `client-app-id`, `client-secret`), `bearer_token`, `timeout_seconds`, retry backoff, `max_attempts`, and `payload` (`timestamp_format`, `include_image`, `image_jpeg_quality`, `fields`, `extra_fields`) to shape the JSON request body.
- `opencv.num_threads`: CPU threads for OpenCV DNN (e.g. `2` or `4`).

### 3. Run

```bash
python app.py
```

Press `Ctrl+C` (or send `SIGTERM`) for graceful shutdown.

---

## Logging (Separated & Event-Driven)

Logs rotate automatically (`10 MB`, `10` backups) into two dedicated files under `logs/`. Both files write clear start/stop and operating-hours banners (`[SCRIPT START]`, `[WORKING HOURS START]`, `[WORKING HOURS END]`, `[SCRIPT STOP]`) with exact date, time, and timezone so sessions are visible at a glance:

1. **`logs/event_pp.log`** (`logger["info"]`) — Application lifecycle & external integrations:
   - `[SCRIPT START]` / `[SCRIPT STOP]` — Session start/end timestamps, source, uptime, frames processed.
   - `[WORKING HOURS START]` / `[WORKING HOURS END]` — Business-hours schedule transitions, including a readable **Business Hours Summary** when operating hours end (attendance marked, new faces stored, pipeline stats, API outbox status).
   - `[APP]` — Gallery loaded (`users`, `embeddings`), calendar day rollover.
   - `[CAMERA]` — Reader started, connected, disconnected/reconnecting with backoff, stopped.
   - `[API]` — Outbox worker started/idle, delivered (`http_status`), retry scheduled, dead-letter.

2. **`logs/face_recognition.log`** (`logger["face"]`) — Concise event-driven detection, recognition & attendance logs (no repetitive per-frame dumps):
   - `[DETECT]` — Logged only when face/ROI/track counts change (e.g. person enters or leaves).
   - `[TRACK]` — Logged when a track `ENTERED` or `LEFT` (with duration), not repeated every frame while cached.
   - `[QUALITY]` — Logged when quality rejection reason changes (`Face too small`, `Blurry face`, etc.).
   - `[RECOGNIZE]` — Logged when inference runs (`known`, `name`, `score`, `state`, `quality`) or enters `COOLDOWN`.
   - `[REGISTER]` — New unknown person stored (`NEW_USER_STORED user_id=... name=... samples=...`).
   - `[ATTENDANCE]` — `MARKED` (with `outbox_id` and API status) or `ALREADY_MARKED` (once per track when daily duplicate skipped).

---

## SQLite Database Schema (`data/face_db.sqlite`)

- `users`: User metadata + paths to `.npy` embeddings and `.jpg` thumbnails.
- `auth_logs`: Audit trail reusing existing schema (`code = 'ATTENDANCE_MARKED'`).
- `attendance_records`: Enforces **`UNIQUE(user_id, attendance_date)`** and **`UNIQUE(idempotency_key)`** at the database level so attendance is recorded at most once per person per calendar day.
- `attendance_outbox`: Persistent queue (`pending`, `in_flight`, `delivered`, `dead_letter`) delivering JSON payloads with header `Idempotency-Key: att-<user_id>-<YYYY-MM-DD>`.

---

## Tests & Modular Benchmarks

Run all unit and integration tests:

```bash
python -m unittest discover -s tests -v
```

Run the standalone CPU, memory, and OpenCV threading benchmark (isolated under `benchmarks/` so it can be deleted cleanly without touching runtime code):

```bash
python benchmarks/benchmark_attendance.py --frames 60 --iters 30 --threads 1 2 4 8
```
