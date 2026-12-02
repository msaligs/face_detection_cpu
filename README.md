# Local CPU-Only Face Recognition (Headless CLI, FastAPI & Docker)

A privacy-first, CPU-only face enrollment and authentication service built in Python with **OpenCV YuNet + SFace (ONNX)**, **Lucas-Kanade multi-face optical-flow tracking**, **temporal identity stabilization**, **SQLite + local `.npy` embedding storage**, **CLI**, and **FastAPI**.

All video frames, face thumbnails, identity metadata, and 128-D face embeddings remain strictly local.

---

## Key Features

- **100% Headless & CPU-Only:** Uses `cv2.FaceDetectorYN` (YuNet) and `cv2.FaceRecognizerSF` (SFace) on CPU (`DNN_BACKEND_OPENCV`, `DNN_TARGET_CPU`).
- **Platform Video Authentication (`POST /recognize/video`):**
  - Accepts a recorded video uploaded by an external platform (after platform liveness verification) and returns a structured JSON response (`authenticated`, `status`, `code`, `identity`, `similarity`, `message`).
- **Local Camera Authentication (`recognize` / `POST /recognize`):**
  - Opens the local camera headlessly, records a short clip (default `3.0 s`), closes the camera, and authenticates.
- **Two Enrollment Workflows:**
  - **Video Enrollment (`enroll-video` / `POST /enroll/video`):** Takes a local video file or uploaded video file, extracts quality-checked diverse embeddings, and enrolls the identity.
  - **Camera Enrollment (`enroll` / `enroll-camera` / `POST /enroll/camera`):** Opens the local camera headlessly, records a short clip (default `6.0 s`), releases the camera, and enrolls.
- **Identity Deletion Disabled:** `DELETE /identities/{name}` and CLI `delete` are disabled by default (`ALLOW_DELETE=false`), returning `403` (`DELETE_DISABLED`).

---

## FastAPI Endpoints

Start locally with `python app.py serve --host 0.0.0.0 --port 8000` (Swagger docs at `http://localhost:8000/docs`):

- `GET /health` — Service health, enrolled count, and `delete_enabled` flag
- `GET /identities` — List enrolled identities
- `POST /recognize/video` — Authenticate from an uploaded video (`multipart/form-data` with `video` file upload or `video_path`)
- `POST /recognize` — Authenticate using local camera capture (`{"duration_seconds": 3.0, "camera_index": 0}`)
- `POST /enroll/video` — Enroll from video (`multipart/form-data` with `name`, `mode`, and `video` file upload or `video_path`)
- `POST /enroll/camera` — Enroll from local camera (`{"name": "Alice", "duration_seconds": 6.0, "camera_index": 0, "mode": "replace"}`)
- `DELETE /identities/{name}` — Disabled by default (`403 DELETE_DISABLED`)

### Example Platform Response (`POST /recognize/video`)

Authenticated:
```json
{
  "success": true,
  "authenticated": true,
  "status": "authenticated",
  "code": "AUTHENTICATED",
  "message": "Authentication successful: Recognized 'shahid' (similarity=0.61).",
  "identity": {
    "id": 1,
    "name": "shahid",
    "similarity": 0.6124,
    "max_similarity": 0.6481,
    "threshold": 0.38,
    "confirmed_frames": 8
  },
  "name": "shahid",
  "identity_id": 1,
  "similarity": 0.6124,
  "max_similarity": 0.6481,
  "threshold": 0.38,
  "confirmed_frames": 8,
  "frames_processed": 45,
  "faces_detected": true,
  "elapsed_seconds": 0.412
}
```

Status/code values for platform handling:
- `authenticated` (`AUTHENTICATED`)
- `unknown_face` (`UNKNOWN_FACE`)
- `no_face_detected` (`NO_FACE_DETECTED`)
- `no_enrolled_identities` (`NO_ENROLLED_IDENTITIES`)
- `invalid_video` (`INVALID_VIDEO`) / `video_not_found` (`VIDEO_NOT_FOUND`)
- `camera_error` (`CAMERA_ERROR`)

---

## Docker Usage

Build and run with Docker Compose:

```bash
docker compose up -d --build
```

### Calling from Another Service
- **From host / global system:** `http://localhost:8000` (or `http://<server-ip>:8000`)
- **From another container on the same Compose/external network (`face_recognition_network`):**
  ```yaml
  networks:
    face_recognition_network:
      external: true
  ```
  Then call `http://face-recognition-api:8000/recognize/video` (or `http://face_recognition_api:8000/recognize/video`).
- **From a separate container not on `face_recognition_network`:** `http://host.docker.internal:8000/recognize/video`

Enrolled SQLite metadata, embeddings, and thumbnails are persisted in `./data` mounted to `/app/data`.

---

## CLI Usage

```bash
python app.py serve --host 0.0.0.0 --port 8000
python app.py recognize --duration 3.0 --camera 0
python app.py enroll --name "Alice" --duration 6.0 --camera 0 --mode replace
python app.py enroll-video --name "Bob" --video path/to/bob.mp4 --mode replace
python app.py list
```
