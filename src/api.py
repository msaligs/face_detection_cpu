"""FastAPI application for face enrollment, authentication, and auth logs."""

from __future__ import annotations

import inspect
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import AppConfig
from src.database import AuthLogRecord, UserRecord
from src.enrollment import EnrollmentResult
from src.service import FaceService, RecognitionResult


class APIError(Exception):
    """Structured API error converted to a uniform platform-friendly JSON payload."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        status: str = "error",
        details: Any | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.status = status
        self.details = details
        super().__init__(message)


class CameraEnrollRequest(BaseModel):
    fullName: str | None = Field(default=None, description="User's full name")
    name: str | None = Field(default=None, description="Alias for fullName")
    email: str = Field(..., min_length=1, description="User email address")
    phone: str = Field(..., min_length=1, description="User phone number")
    status: bool = Field(default=True, description="User active status")
    faceStatus: bool = Field(default=True, description="Face authentication status")
    duration_seconds: float | None = Field(
        default=None, ge=0.5, le=30.0, description="Camera recording duration in seconds"
    )
    camera_index: int | None = Field(default=None, ge=0, description="Camera device index")
    mode: Literal["replace", "append"] = "replace"


class RecognizeRequest(BaseModel):
    duration_seconds: float | None = Field(
        default=None, ge=0.5, le=15.0, description="Camera recording duration in seconds"
    )
    camera_index: int | None = Field(default=None, ge=0, description="Camera device index")


class ErrorResponse(BaseModel):
    success: bool = False
    status: str = "error"
    code: str
    message: str
    details: Any | None = None


class HealthResponse(BaseModel):
    success: bool = True
    status: str = "ok"
    code: str = "OK"
    service: str = "face-recognition-cpu"
    enrolled_users: int
    enrolled_identities: int
    delete_enabled: bool


class UserItem(BaseModel):
    id: int
    fullName: str
    name: str
    email: str
    phone: str
    status: bool
    faceStatus: bool
    source_type: str
    sample_count: int
    avg_quality: float
    created_at: str
    updated_at: str


class UsersListResponse(BaseModel):
    success: bool = True
    status: str = "ok"
    code: str = "OK"
    count: int
    users: list[UserItem]
    identities: list[UserItem]


class RecognizedIdentity(BaseModel):
    id: int | None = None
    name: str
    fullName: str
    similarity: float
    max_similarity: float
    threshold: float
    confirmed_frames: int


class RecognitionResponse(BaseModel):
    success: bool
    authenticated: bool
    status: str
    code: str
    message: str
    identity: RecognizedIdentity | None = None
    name: str | None = None
    fullName: str | None = None
    identity_id: int | None = None
    similarity: float = 0.0
    max_similarity: float = 0.0
    threshold: float = 0.38
    confirmed_frames: int = 0
    frames_processed: int = 0
    faces_detected: bool = False
    elapsed_seconds: float = 0.0
    auth_log_id: int | None = None
    auth_date: str | None = None
    auth_time: str | None = None
    authenticated_at: str | None = None


class EnrollmentResponse(BaseModel):
    success: bool
    status: str
    code: str
    message: str
    user: UserItem | None = None
    identity: UserItem | None = None
    id: int | None = None
    identity_id: int | None = None
    fullName: str | None = None
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    user_status: bool | None = None
    faceStatus: bool | None = None
    sample_count: int = 0
    collected_raw_samples: int = 0
    frames_processed: int = 0
    elapsed_seconds: float = 0.0
    matched_existing: bool = False
    kept_existing: bool = False
    confidence: float = 0.0
    previous_confidence: float | None = None


class AuthLogItem(BaseModel):
    id: int
    user_id: int | None = None
    fullName: str | None = None
    authenticated: bool
    status: str
    code: str
    similarity: float
    max_similarity: float
    source_type: str
    auth_date: str
    auth_time: str
    authenticated_at: str
    message: str


class AuthHistoryResponse(BaseModel):
    success: bool = True
    status: str = "ok"
    code: str = "OK"
    count: int
    records: list[AuthLogItem]


def _serialize_user(rec: UserRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "fullName": rec.fullName,
        "name": rec.fullName,
        "email": rec.email,
        "phone": rec.phone,
        "status": rec.status,
        "faceStatus": rec.faceStatus,
        "source_type": rec.source_type,
        "sample_count": rec.sample_count,
        "avg_quality": round(rec.avg_quality, 3),
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
    }


def _serialize_auth_log(rec: AuthLogRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "user_id": rec.user_id,
        "fullName": rec.fullName,
        "authenticated": rec.authenticated,
        "status": rec.status,
        "code": rec.code,
        "similarity": round(rec.similarity, 4),
        "max_similarity": round(rec.max_similarity, 4),
        "source_type": rec.source_type,
        "auth_date": rec.auth_date,
        "auth_time": rec.auth_time,
        "authenticated_at": rec.authenticated_at,
        "message": rec.message,
    }


def _serialize_enrollment(res: EnrollmentResult) -> dict[str, Any]:
    user_item = _serialize_user(res.record) if res.record is not None else None
    return {
        "success": res.success,
        "status": res.status,
        "code": res.code,
        "message": res.message,
        "user": user_item,
        "identity": user_item,
        "id": res.record.id if res.record else None,
        "identity_id": res.record.id if res.record else None,
        "fullName": res.record.fullName if res.record else None,
        "name": res.record.fullName if res.record else None,
        "email": res.record.email if res.record else None,
        "phone": res.record.phone if res.record else None,
        "user_status": res.record.status if res.record else None,
        "faceStatus": res.record.faceStatus if res.record else None,
        "sample_count": res.stored_samples,
        "collected_raw_samples": res.collected_raw_samples,
        "frames_processed": res.frames_processed,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
        "matched_existing": res.matched_existing,
        "kept_existing": res.kept_existing,
        "confidence": round(res.confidence, 4),
        "previous_confidence": (
            round(res.previous_confidence, 4)
            if res.previous_confidence is not None
            else None
        ),
    }


def _serialize_recognition(res: RecognitionResult) -> dict[str, Any]:
    identity_obj = None
    if res.success and res.name is not None:
        identity_obj = {
            "id": res.identity_id,
            "name": res.name,
            "fullName": res.name,
            "similarity": round(res.similarity, 4),
            "max_similarity": round(res.max_similarity, 4),
            "threshold": round(res.threshold, 4),
            "confirmed_frames": res.confirmed_frames,
        }
    return {
        "success": res.success,
        "authenticated": res.success,
        "status": res.status,
        "code": res.code,
        "message": res.message,
        "identity": identity_obj,
        "name": res.name,
        "fullName": res.name,
        "identity_id": res.identity_id,
        "similarity": round(res.similarity, 4),
        "max_similarity": round(res.max_similarity, 4),
        "threshold": round(res.threshold, 4),
        "confirmed_frames": res.confirmed_frames,
        "frames_processed": res.frames_processed,
        "faces_detected": res.faces_detected,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
        "auth_log_id": res.auth_log_id,
        "auth_date": res.auth_date,
        "auth_time": res.auth_time,
        "authenticated_at": res.authenticated_at,
    }


def _recognition_http_status(res: RecognitionResult) -> int:
    if res.code == "CAMERA_ERROR":
        return 503
    if res.code == "VIDEO_NOT_FOUND":
        return 404
    if res.code == "INVALID_VIDEO":
        return 422
    return 200


def _enrollment_http_status(res: EnrollmentResult) -> int:
    if res.code == "CAMERA_ERROR":
        return 503
    if res.code == "VIDEO_NOT_FOUND":
        return 404
    if res.code == "INVALID_VIDEO":
        return 422
    if res.code == "INVALID_NAME":
        return 400
    return 200


def _validate_enroll_fields(
    full_name: str | None, name: str | None, email: str, phone: str
) -> tuple[str, str, str]:
    raw_name = full_name if (full_name and full_name.strip()) else (name or "")
    clean_name = " ".join(raw_name.strip().split())
    clean_email = email.strip()
    clean_phone = phone.strip()
    if not clean_name:
        raise APIError(400, "INVALID_NAME", "fullName cannot be empty.")
    if not clean_email:
        raise APIError(400, "INVALID_EMAIL", "email cannot be empty.")
    if not clean_phone:
        raise APIError(400, "INVALID_PHONE", "phone cannot be empty.")
    return clean_name, clean_email, clean_phone


async def _save_upload_to_temp(upload: UploadFile, prefix: str) -> Path:
    suffix = Path(upload.filename or "upload.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            shutil.copyfileobj(upload.file, tmp)
        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise APIError(400, "EMPTY_UPLOAD", "Uploaded video file is empty.")
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def create_app(
    config: AppConfig | None = None,
    service: FaceService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="CPU Face Recognition API",
        description=(
            "Headless CPU-only face enrollment and authentication "
            "(camera and recorded liveness video) using YuNet + SFace."
        ),
        version="2.2.0",
    )

    face_service = service or FaceService(config=config)
    app.state.face_service = face_service

    allowed_origins = [
        ("*" if o.strip() == "*" else o.strip().rstrip("/"))
        for o in face_service.config.allowed_origins
        if o and o.strip()
    ]
    cors_kwargs: dict[str, Any] = {
        "allow_origins": allowed_origins,
        "allow_credentials": ("*" not in allowed_origins),
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def add_private_network_access_header(request: Request, call_next):
        """Allow cloud HTTPS websites on the same machine to call loopback API in Chromium."""
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "status": exc.status,
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "status": "validation_error",
                "code": "VALIDATION_ERROR",
                "message": "Invalid request payload or parameters.",
                "details": exc.errors(),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "status": "error",
                "code": f"HTTP_{exc.status_code}",
                "message": str(exc.detail),
                "details": None,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "status": "error",
                "code": "INTERNAL_ERROR",
                "message": "An unexpected internal error occurred.",
                "details": str(exc),
            },
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        users = face_service.list_identities()
        return {
            "success": True,
            "status": "ok",
            "code": "OK",
            "service": "face-recognition-cpu",
            "enrolled_users": len(users),
            "enrolled_identities": len(users),
            "delete_enabled": face_service.config.allow_delete,
        }

    @app.get("/users", response_model=UsersListResponse)
    @app.get("/identities", response_model=UsersListResponse)
    def list_users() -> dict[str, Any]:
        records = face_service.list_identities()
        serialized = [_serialize_user(rec) for rec in records]
        return {
            "success": True,
            "status": "ok",
            "code": "OK",
            "count": len(serialized),
            "users": serialized,
            "identities": serialized,
        }

    @app.get("/authentications", response_model=AuthHistoryResponse)
    def list_authentications(
        person: str | None = Query(default=None, description="Filter by person fullName"),
        user_id: int | None = Query(default=None, description="Filter by user id"),
        date: str | None = Query(default=None, description="Exact date YYYY-MM-DD"),
        date_from: str | None = Query(default=None, description="Start date YYYY-MM-DD"),
        date_to: str | None = Query(default=None, description="End date YYYY-MM-DD"),
        time_from: str | None = Query(default=None, description="Start time HH:MM or HH:MM:SS"),
        time_to: str | None = Query(default=None, description="End time HH:MM or HH:MM:SS"),
        authenticated: bool | None = Query(default=None, description="Filter by true/false outcome"),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        logs = face_service.list_authentications(
            person=person,
            user_id=user_id,
            date=date,
            date_from=date_from,
            date_to=date_to,
            time_from=time_from,
            time_to=time_to,
            authenticated=authenticated,
            limit=limit,
        )
        return {
            "success": True,
            "status": "ok",
            "code": "OK",
            "count": len(logs),
            "records": [_serialize_auth_log(r) for r in logs],
        }

    @app.delete("/users/{name}", response_model=ErrorResponse)
    @app.delete("/identities/{name}", response_model=ErrorResponse)
    def delete_identity(name: str) -> JSONResponse:
        if not face_service.config.allow_delete:
            raise APIError(
                status_code=403,
                code="DELETE_DISABLED",
                status="disabled",
                message="Identity deletion is currently disabled.",
            )
        deleted = face_service.delete_identity(name)
        if not deleted:
            raise APIError(
                status_code=404,
                code="USER_NOT_FOUND",
                status="not_found",
                message=f"User '{name}' not found.",
            )
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "status": "deleted",
                "code": "DELETED",
                "message": f"Deleted '{name}'.",
            },
        )

    @app.post("/recognize", response_model=RecognitionResponse)
    def recognize(payload: RecognizeRequest | None = None) -> JSONResponse:
        """Authenticate a person using local camera capture."""
        req = payload or RecognizeRequest()
        res = face_service.recognize_from_camera(
            duration_seconds=req.duration_seconds,
            camera_index=req.camera_index,
        )
        return JSONResponse(
            status_code=_recognition_http_status(res),
            content=_serialize_recognition(res),
        )

    @app.post("/recognize/video", response_model=RecognitionResponse)
    async def recognize_video(
        video: UploadFile | None = File(None),
        video_path: str | None = Form(None),
    ) -> JSONResponse:
        """Authenticate a person from a recorded video sent by the platform."""
        if video is None and not video_path:
            raise APIError(
                status_code=400,
                code="MISSING_VIDEO",
                message="Provide either a 'video' file upload or 'video_path'.",
            )

        if video is not None:
            tmp_path = await _save_upload_to_temp(video, prefix="auth_upload_")
            try:
                res = face_service.recognize_from_video(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            return JSONResponse(
                status_code=_recognition_http_status(res),
                content=_serialize_recognition(res),
            )

        res = face_service.recognize_from_video(str(video_path))
        return JSONResponse(
            status_code=_recognition_http_status(res),
            content=_serialize_recognition(res),
        )

    @app.post("/enroll/camera", response_model=EnrollmentResponse)
    def enroll_camera(payload: CameraEnrollRequest) -> JSONResponse:
        """Open camera, record video clip, close camera, and enroll the user."""
        clean_name, clean_email, clean_phone = _validate_enroll_fields(
            payload.fullName, payload.name, payload.email, payload.phone
        )

        res = face_service.enroll_from_camera(
            name=clean_name,
            email=clean_email,
            phone=clean_phone,
            status=payload.status,
            faceStatus=payload.faceStatus,
            duration_seconds=payload.duration_seconds,
            camera_index=payload.camera_index,
            mode=payload.mode,
        )
        return JSONResponse(
            status_code=_enrollment_http_status(res),
            content=_serialize_enrollment(res),
        )

    @app.post("/enroll/video", response_model=EnrollmentResponse)
    async def enroll_video(
        fullName: str | None = Form(None),
        name: str | None = Form(None),
        email: str = Form(...),
        phone: str = Form(...),
        status: bool = Form(True),
        faceStatus: bool = Form(True),
        mode: Literal["replace", "append"] = Form("replace"),
        video: UploadFile | None = File(None),
        video_path: str | None = Form(None),
    ) -> JSONResponse:
        """Enroll a user from an uploaded video file or local video path."""
        clean_name, clean_email, clean_phone = _validate_enroll_fields(
            fullName, name, email, phone
        )

        if video is None and not video_path:
            raise APIError(
                status_code=400,
                code="MISSING_VIDEO",
                message="Provide either a 'video' file upload or 'video_path'.",
            )

        if video is not None:
            tmp_path = await _save_upload_to_temp(video, prefix="enroll_upload_")
            try:
                res = face_service.enroll_from_video(
                    name=clean_name,
                    video_path=tmp_path,
                    email=clean_email,
                    phone=clean_phone,
                    status=status,
                    faceStatus=faceStatus,
                    mode=mode,
                )
            finally:
                tmp_path.unlink(missing_ok=True)
            return JSONResponse(
                status_code=_enrollment_http_status(res),
                content=_serialize_enrollment(res),
            )

        res = face_service.enroll_from_video(
            name=clean_name,
            video_path=str(video_path),
            email=clean_email,
            phone=clean_phone,
            status=status,
            faceStatus=faceStatus,
            mode=mode,
        )
        return JSONResponse(
            status_code=_enrollment_http_status(res),
            content=_serialize_enrollment(res),
        )

    return app


app = create_app()
