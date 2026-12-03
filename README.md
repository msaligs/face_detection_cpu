# Local CPU-Only Face Recognition (Headless CLI, FastAPI & Docker)

A privacy-first, CPU-only face enrollment and authentication service built in Python with **OpenCV YuNet + SFace (ONNX)**, **Lucas-Kanade multi-face optical-flow tracking**, **temporal identity stabilization**, **SQLite + local `.npy` embedding storage**, **CLI**, and **FastAPI**.

All video frames, face thumbnails, user metadata, authentication logs, and 128-D face embeddings remain strictly local on your machine.

---

## Key Features

- **100% Headless & CPU-Only:** Uses `cv2.FaceDetectorYN` (YuNet) and `cv2.FaceRecognizerSF` (SFace) on CPU (`DNN_BACKEND_OPENCV`, `DNN_TARGET_CPU`).
- **SQLite `users` & `auth_logs` Tables:**
  - `users` stores `id`, `fullName`, `email`, `phone`, `status` (`true`/`false`), `faceStatus` (`true`/`false`), `source_type`, `sample_count`, `avg_quality`, `embedding_path`, `thumbnail_path`, `created_at`, `updated_at`.
  - `auth_logs` records every authentication attempt with `user_id`, `fullName`, `authenticated`, `status`, `code`, `similarity`, `source_type`, `auth_date`, `auth_time`, `authenticated_at`, and `message`.
- **Duplicate Embedding Confidence Check:** When registering a person, if a matching face embedding already exists in `users`, the higher-confidence embedding set is kept and the `updated_at` timestamp is refreshed.
- **Platform Video & Camera Authentication:**
  - `POST /recognize/video` — Authenticates from a recorded video uploaded by the platform.
  - `POST /recognize` / `python app.py recognize` — Authenticates from the local camera.
- **Specific Website CORS + Private Network Access:** Restricts browser access to `ALLOWED_ORIGINS` and sets `Access-Control-Allow-Private-Network: true` when requested by a cloud-hosted website calling `http://127.0.0.1:8000` on the same machine.
- **Identity Deletion Disabled:** `DELETE /users/{name}` / `DELETE /identities/{name}` and CLI `delete` are disabled by default (`ALLOW_DELETE=false`).

---

## Ubuntu / Linux System Dependencies

The `Dockerfile` does **not** install Ubuntu/Debian packages. If you run on Ubuntu or a minimal Linux environment where `opencv-python` fails to import `cv2` due to missing system libraries, install them on the host (or add them as needed):

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  libgl1 libglib2.0-0 libgomp1
```

---

## FastAPI Endpoints

Start locally with a specific allowed website origin:

```bash
python app.py serve --host 127.0.0.1 --port 8000 --allowed-origins "https://your-cloud-website.com"
```

- `GET /health` — Service health, enrolled user count, and `delete_enabled` flag
- `GET /users` (alias `GET /identities`) — List enrolled users (`id`, `fullName`, `email`, `phone`, `status`, `faceStatus`, etc.)
- `GET /authentications` — Query past authentications with optional filters: `person`, `user_id`, `date`, `date_from`, `date_to`, `time_from`, `time_to`, `authenticated`, `limit`
- `POST /recognize/video` — Authenticate from uploaded video (`multipart/form-data` with `video` file or `video_path`)
- `POST /recognize` — Authenticate using local camera (`{"duration_seconds": 3.0, "camera_index": 0}`)
- `POST /enroll/video` — Enroll user (`fullName`, `email`, `phone`, `status`, `faceStatus`, `mode`, plus `video` file or `video_path`)
- `POST /enroll/camera` — Enroll user from local camera (`{"fullName": "...", "email": "...", "phone": "...", "status": true, "faceStatus": true}`)
- `DELETE /users/{name}` — Disabled by default (`403 DELETE_DISABLED`)

---

## Docker Usage

Set your cloud website origin and start the single-service container bound to `127.0.0.1:8000`:

```bash
ALLOWED_ORIGINS="https://your-cloud-website.com" docker compose up -d --build
```

- Accessed from a cloud website running in the browser on the **same machine** via `http://127.0.0.1:8000`.
- Persistent SQLite database (`face_db.sqlite`), `.npy` embeddings, and thumbnails are stored in `./data` mounted to `/app/data`.

---

## Test UI (`cloud_local_check/index.html`)

Open `cloud_local_check/index.html` from your cloud test deployment (or local static server whose origin is included in `ALLOWED_ORIGINS`) to test health checks, user enrollment (`fullName`, `email`, `phone`, `status`, `faceStatus`), camera/video recognition, and filtering past authentications by person, date, time, and outcome.

---

## CLI Usage

```bash
python app.py serve --host 127.0.0.1 --port 8000 --allowed-origins "https://your-cloud-website.com"
python app.py recognize --duration 3.0 --camera 0
python app.py enroll --full-name "Alice" --email "alice@example.com" --phone "1234567890"
python app.py enroll-video --full-name "Bob" --email "bob@example.com" --phone "9876543210" --video path/to/bob.mp4
python app.py list
python app.py auth-logs --person "Alice" --date-from 2026-12-01
```
