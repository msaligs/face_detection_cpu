"""FastAPI endpoints (GET /health and POST /enroll/video) with CORS and domain enforcement."""

from __future__ import annotations

from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.attendance import AttendanceSystem
from src.config import AppConfig
from src.database import FaceDatabase, format_api_user_id
from src.enroller import VideoEnroller
from src.logger import logger


app_log = logger["info"]
debug_log = logger["debug"]
error_log = logger["error"]


class EmptyUploadError(ValueError):
    """Raised when an uploaded video file contains 0 bytes."""


def _normalize_origin(raw: str) -> str:
    return (raw or "").strip().rstrip("/").lower()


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


def _origin_entry_to_regex(allowed: str) -> str | None:
    """Convert an allowed origin, wildcard (https://*.rastaa.ai), or bare domain into a regex."""
    a_norm = _normalize_origin(allowed)
    if not a_norm or a_norm == "*":
        return None
    if "://" in a_norm:
        scheme, rest = a_norm.split("://", 1)
        if rest.startswith("*."):
            return rf"{re.escape(scheme)}://(?:[a-z0-9-]+\.)+{re.escape(rest[2:])}"
        return re.escape(a_norm)
    if a_norm.startswith("*."):
        domain = a_norm[2:]
        port_suffix = "" if ":" in domain else r"(?::\d+)?"
        return rf"https?://(?:[a-z0-9-]+\.)+{re.escape(domain)}{port_suffix}"
    port_suffix = "" if ":" in a_norm else r"(?::\d+)?"
    return rf"https?://{re.escape(a_norm)}{port_suffix}"


def _build_origin_regex(allowed_origins: list[str]) -> str | None:
    if "*" in allowed_origins:
        return None
    patterns = [p for item in allowed_origins if (p := _origin_entry_to_regex(item))]
    if not patterns:
        return None
    return rf"^(?:{'|'.join(patterns)})$"


def _is_origin_allowed(request_origin: str, allowed_origins: list[str]) -> bool:
    if "*" in allowed_origins:
        return True
    req_norm = _normalize_origin(request_origin)
    if not req_norm:
        return False
    regex = _build_origin_regex(allowed_origins)
    return bool(regex and re.fullmatch(regex, req_norm))


async def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "enroll.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(prefix="enroll_video_", suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            shutil.copyfileobj(upload.file, tmp)
        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise EmptyUploadError("The uploaded video was empty.")
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "code": code, "message": message},
    )


def create_app(
    config: AppConfig,
    database: FaceDatabase,
    enroller: VideoEnroller,
    attendance_system: AttendanceSystem | None = None,
    start_attendance: bool = False,
) -> FastAPI:
    """Create FastAPI app with GET /health and POST /enroll/video using shared dependencies."""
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
            "[SERVER] Enrollment API started | host=%s port=%s allowed_origins=%s",
            config.server.host,
            config.server.port,
            config.server.allowed_origins,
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
        for o in config.server.allowed_origins
        if o and o.strip()
    ]
    if not allowed_origins:
        raise ValueError("server.allowed_origins in config.yaml cannot be empty.")

    exact_origins = [o for o in allowed_origins if o == "*" or ("://" in o and "*." not in o)]
    origin_regex = _build_origin_regex(allowed_origins)
    cors_kwargs: dict[str, Any] = {
        "allow_origins": exact_origins,
        "allow_credentials": ("*" not in allowed_origins),
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }
    if origin_regex:
        cors_kwargs["allow_origin_regex"] = origin_regex
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def enforce_allowed_domain_and_pna(request: Request, call_next):
        if request.url.path != "/health" and request.method != "OPTIONS" and "*" not in allowed_origins:
            req_origin = _extract_request_origin(request)
            if req_origin is not None and not _is_origin_allowed(req_origin, allowed_origins):
                error_log.error(
                    "[SERVER] Blocked disallowed origin=%s path=%s", req_origin, request.url.path
                )
                return _error_response(
                    403, "ORIGIN_NOT_ALLOWED", f"Origin '{req_origin}' is not allowed."
                )
            if req_origin is None and config.server.require_origin:
                error_log.error("[SERVER] Missing Origin header on path=%s", request.url.path)
                return _error_response(403, "ORIGIN_REQUIRED", "Origin header is required.")

        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        debug_log.debug("[API HEALTH] Health check requested")
        return {
            "success": True,
            "status": "ok",
            "service": "face-attendance-cpu",
            "enrolled_users": database.count_users(),
            "attendance_running": bool(attendance_system and attendance_system.is_running),
            "camera_connected": bool(attendance_system and attendance_system.reader.is_connected),
        }

    @app.post("/enroll/video")
    async def enroll_video(
        userId: str | None = Form(None),
        hubId: str | None = Form(None),
        fullName: str | None = Form(None),
        email: str | None = Form(None),
        phone: str | None = Form(None),
        mode: str = Form("create"),
        status: bool = Form(True),
        video: UploadFile | None = File(None),
    ) -> JSONResponse:
        clean_user_id = (userId or "").strip()
        clean_hub_id = (hubId or "").strip()
        clean_name = " ".join((fullName or "").strip().split())
        clean_email = (email or "").strip()
        clean_phone = (phone or "").strip()
        clean_mode = (mode or "create").strip().lower()

        debug_log.debug(
            "[API ENROLL] userId=%s hubId=%s fullName=%s email=%s phone=%s mode=%s status=%s has_video=%s",
            clean_user_id,
            clean_hub_id,
            clean_name,
            clean_email,
            clean_phone,
            clean_mode,
            status,
            video is not None,
        )

        if video is None:
            return _error_response(400, "MISSING_VIDEO", "No video was sent.")

        missing_fields = [
            field_name
            for field_name, val in (
                ("userId", clean_user_id),
                ("hubId", clean_hub_id),
                ("fullName", clean_name),
                ("email", clean_email),
                ("phone", clean_phone),
            )
            if not val
        ]
        if missing_fields:
            await video.close()
            return _error_response(
                400,
                "INVALID_INPUT",
                f"Missing required field(s): {', '.join(missing_fields)}.",
            )

        if clean_mode not in ("create", "replace"):
            await video.close()
            return _error_response(
                400,
                "INVALID_INPUT",
                f"Unsupported mode '{mode}'. Use 'create' or 'replace'.",
            )

        tmp_path: Path | None = None
        try:
            tmp_path = await _save_upload_to_temp(video)
            res = enroller.enroll_from_video(
                video_path=tmp_path,
                user_id=clean_user_id,
                hub_id=clean_hub_id,
                full_name=clean_name,
                email=clean_email,
                phone=clean_phone,
                status=status,
                mode=clean_mode,
            )
        except EmptyUploadError:
            error_log.error("[API ENROLL] Empty upload for userId=%s", clean_user_id)
            return _error_response(400, "EMPTY_UPLOAD", "The uploaded video was empty.")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if not res.success or res.record is None:
            status_map = {
                "USER_ID_TAKEN": 409,
                "INVALID_VIDEO": 422,
                "INSUFFICIENT_SAMPLES": 422,
            }
            return _error_response(status_map.get(res.code, 400), res.code, res.message)

        if attendance_system is not None:
            attendance_system.reload_gallery()

        rec = res.record
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "identity_id": rec.id,
                "userId": format_api_user_id(rec.user_id),
                "fullName": rec.full_name,
                "email": rec.email,
                "sample_count": rec.sample_count,
            },
        )

    return app
