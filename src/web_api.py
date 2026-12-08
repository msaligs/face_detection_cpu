"""Modular FastAPI endpoints (GET /health and POST /enroll/video) with domain restriction."""

from __future__ import annotations

from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.attendance import AttendanceSystem
from src.config import AppConfig
from src.database import FaceDatabase
from src.enroller import VideoEnroller, VideoEnrollmentResult
from src.logger import logger


app_log = logger["info"]


def _normalize_origin(raw: str) -> str:
    val = (raw or "").strip().rstrip("/")
    return val.lower()


def _extract_request_origin(request: Request) -> str | None:
    origin = request.headers.get("origin")
    if origin and origin.strip() and origin.strip().lower() != "null":
        return _normalize_origin(origin)
    referer = request.headers.get("referer")
    if referer and referer.strip():
        parsed = urlparse(referer.strip())
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return None


def _is_origin_allowed(request_origin: str, allowed_origins: list[str]) -> bool:
    if "*" in allowed_origins:
        return True
    req_norm = _normalize_origin(request_origin)
    req_host = (urlparse(req_norm).hostname or "").lower()
    for allowed in allowed_origins:
        a_norm = _normalize_origin(allowed)
        if not a_norm:
            continue
        if req_norm == a_norm:
            return True
        # Also allow matching by bare domain name (e.g. "staging-api.rastaa.ai")
        if "://" not in a_norm and req_host and req_host == a_norm:
            return True
    return False


async def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "enroll.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(prefix="enroll_video_", suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            shutil.copyfileobj(upload.file, tmp)
        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise ValueError("Uploaded video file is empty.")
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def _serialize_enrollment(res: VideoEnrollmentResult) -> dict[str, Any]:
    rec = res.record
    return {
        "success": res.success,
        "status": res.status,
        "code": res.code,
        "message": res.message,
        "userId": rec.id if rec else None,
        "user_id": rec.id if rec else None,
        "fullName": rec.fullName if rec else None,
        "email": rec.email if rec else None,
        "phone": rec.phone if rec else None,
        "sample_count": res.stored_samples,
        "collected_samples": res.collected_samples,
        "frames_inspected": res.frames_inspected,
        "avg_quality": round(res.avg_quality, 3),
        "elapsed_seconds": round(res.elapsed_seconds, 3),
    }


def create_app(
    config: AppConfig | None = None,
    database: FaceDatabase | None = None,
    attendance_system: AttendanceSystem | None = None,
    enroller: VideoEnroller | None = None,
    start_attendance: bool = False,
) -> FastAPI:
    """Create FastAPI app with GET /health and POST /enroll/video."""
    cfg = config or (attendance_system.config if attendance_system else AppConfig.from_yaml("config.yaml"))
    db = database or (attendance_system.database if attendance_system else FaceDatabase(cfg))
    video_enroller = enroller or VideoEnroller(config=cfg, database=db)

    att_thread: threading.Thread | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal att_thread
        if start_attendance and attendance_system is not None:
            att_thread = threading.Thread(
                target=attendance_system.run,
                name="attendance-loop",
                daemon=True,
            )
            att_thread.start()
            app_log.info(
                f"[SERVER] Enrollment API active 24/7 | host={cfg.server.host} port={cfg.server.port} "
                f"allowed_origins={cfg.server.allowed_origins}"
            )
        try:
            yield
        finally:
            if attendance_system is not None and attendance_system.is_running:
                attendance_system.stop(reason="server_shutdown")
            if att_thread is not None and att_thread.is_alive():
                att_thread.join(timeout=5.0)
            app_log.info("[SERVER] Enrollment API stopped")

    app = FastAPI(
        title="Face Attendance Enrollment API",
        version="1.0.0",
        lifespan=lifespan,
    )

    allowed_origins = [
        ("*" if o.strip() == "*" else o.strip().rstrip("/"))
        for o in cfg.server.allowed_origins
        if o and o.strip()
    ] or ["*"]

    cors_kwargs: dict[str, Any] = {
        "allow_origins": allowed_origins,
        "allow_credentials": ("*" not in allowed_origins),
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def enforce_allowed_domain_and_pna(request: Request, call_next):
        if request.url.path != "/health" and request.method != "OPTIONS" and "*" not in allowed_origins:
            req_origin = _extract_request_origin(request)
            if req_origin is not None and not _is_origin_allowed(req_origin, allowed_origins):
                app_log.warning(
                    f"[SERVER] Blocked request from disallowed origin={req_origin} path={request.url.path}"
                )
                return JSONResponse(
                    status_code=403,
                    content={
                        "success": False,
                        "status": "forbidden",
                        "code": "ORIGIN_NOT_ALLOWED",
                        "message": f"Origin '{req_origin}' is not allowed.",
                    },
                )
            if req_origin is None and cfg.server.require_origin:
                return JSONResponse(
                    status_code=403,
                    content={
                        "success": False,
                        "status": "forbidden",
                        "code": "ORIGIN_REQUIRED",
                        "message": "Origin header is required.",
                    },
                )

        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "success": True,
            "status": "ok",
            "service": "face-attendance-cpu",
            "enrolled_users": db.count_users(),
            "attendance_running": bool(attendance_system and attendance_system.is_running),
            "camera_connected": bool(attendance_system and attendance_system.reader.is_connected),
        }

    @app.post("/enroll/video")
    async def enroll_video(
        fullName: str | None = Form(None),
        name: str | None = Form(None),
        userId: int | None = Form(None),
        user_id: int | None = Form(None),
        email: str = Form(""),
        phone: str = Form(""),
        status: bool = Form(True),
        faceStatus: bool = Form(True),
        mode: Literal["replace", "append"] = Form("replace"),
        video: UploadFile | None = File(None),
        video_path: str | None = Form(None),
    ) -> JSONResponse:
        clean_name = " ".join(((fullName or name or "").strip()).split())
        if not clean_name:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "status": "invalid_input",
                    "code": "INVALID_NAME",
                    "message": "fullName cannot be empty.",
                },
            )

        if video is None and not video_path:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "status": "invalid_input",
                    "code": "MISSING_VIDEO",
                    "message": "Provide either a 'video' upload or 'video_path'.",
                },
            )

        resolved_user_id = userId if userId is not None else user_id
        tmp_path: Path | None = None
        try:
            if video is not None:
                tmp_path = await _save_upload_to_temp(video)
                target_path: str | Path = tmp_path
            else:
                target_path = str(video_path)

            res = video_enroller.enroll_from_video(
                video_path=target_path,
                full_name=clean_name,
                user_id=resolved_user_id,
                email=email,
                phone=phone,
                status=status,
                face_status=faceStatus,
                mode=mode,
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "status": "invalid_input",
                    "code": "EMPTY_UPLOAD",
                    "message": str(exc),
                },
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if res.success and attendance_system is not None:
            attendance_system.reload_gallery()

        http_code = 200
        if res.code == "VIDEO_NOT_FOUND":
            http_code = 404
        elif res.code == "INVALID_VIDEO":
            http_code = 422

        return JSONResponse(status_code=http_code, content=_serialize_enrollment(res))

    return app
