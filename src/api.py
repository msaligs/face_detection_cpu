"""FastAPI application for face enrollment and authentication."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import AppConfig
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
    name: str = Field(..., min_length=1, description="Identity name to enroll")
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
    enrolled_identities: int
    delete_enabled: bool


class IdentityItem(BaseModel):
    id: int
    name: str
    source_type: str
    sample_count: int
    avg_quality: float
    created_at: str
    updated_at: str


class IdentitiesListResponse(BaseModel):
    success: bool = True
    status: str = "ok"
    code: str = "OK"
    count: int
    identities: list[IdentityItem]


class RecognizedIdentity(BaseModel):
    id: int | None = None
    name: str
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
    identity_id: int | None = None
    similarity: float = 0.0
    max_similarity: float = 0.0
    threshold: float = 0.38
    confirmed_frames: int = 0
    frames_processed: int = 0
    faces_detected: bool = False
    elapsed_seconds: float = 0.0


class EnrollmentResponse(BaseModel):
    success: bool
    status: str
    code: str
    message: str
    identity: IdentityItem | None = None
    name: str | None = None
    identity_id: int | None = None
    sample_count: int = 0
    collected_raw_samples: int = 0
    frames_processed: int = 0
    elapsed_seconds: float = 0.0


def _serialize_enrollment(res: EnrollmentResult) -> dict[str, Any]:
    identity_item = None
    if res.record is not None:
        identity_item = {
            "id": res.record.id,
            "name": res.record.display_name,
            "source_type": res.record.source_type,
            "sample_count": res.record.sample_count,
            "avg_quality": round(res.record.avg_quality, 3),
            "created_at": res.record.created_at,
            "updated_at": res.record.updated_at,
        }
    return {
        "success": res.success,
        "status": res.status,
        "code": res.code,
        "message": res.message,
        "identity": identity_item,
        "name": res.record.display_name if res.record else None,
        "identity_id": res.record.id if res.record else None,
        "sample_count": res.stored_samples,
        "collected_raw_samples": res.collected_raw_samples,
        "frames_processed": res.frames_processed,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
    }


def _serialize_recognition(res: RecognitionResult) -> dict[str, Any]:
    identity_obj = None
    if res.success and res.name is not None:
        identity_obj = {
            "id": res.identity_id,
            "name": res.name,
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
        "identity_id": res.identity_id,
        "similarity": round(res.similarity, 4),
        "max_similarity": round(res.max_similarity, 4),
        "threshold": round(res.threshold, 4),
        "confirmed_frames": res.confirmed_frames,
        "frames_processed": res.frames_processed,
        "faces_detected": res.faces_detected,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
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
        version="2.1.0",
    )

    cors_raw = os.getenv("CORS_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=("*" not in cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    face_service = service or FaceService(config=config)
    app.state.face_service = face_service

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
        identities = face_service.list_identities()
        return {
            "success": True,
            "status": "ok",
            "code": "OK",
            "service": "face-recognition-cpu",
            "enrolled_identities": len(identities),
            "delete_enabled": face_service.config.allow_delete,
        }

    @app.get("/identities", response_model=IdentitiesListResponse)
    def list_identities() -> dict[str, Any]:
        records = face_service.list_identities()
        return {
            "success": True,
            "status": "ok",
            "code": "OK",
            "count": len(records),
            "identities": [
                {
                    "id": rec.id,
                    "name": rec.display_name,
                    "source_type": rec.source_type,
                    "sample_count": rec.sample_count,
                    "avg_quality": round(rec.avg_quality, 3),
                    "created_at": rec.created_at,
                    "updated_at": rec.updated_at,
                }
                for rec in records
            ],
        }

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
                code="IDENTITY_NOT_FOUND",
                status="not_found",
                message=f"Identity '{name}' not found.",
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
        """Open camera, record video clip, close camera, and enroll the identity."""
        clean_name = " ".join(payload.name.strip().split())
        if not clean_name:
            raise APIError(400, "INVALID_NAME", "Person name cannot be empty.")

        res = face_service.enroll_from_camera(
            name=clean_name,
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
        name: str = Form(...),
        mode: Literal["replace", "append"] = Form("replace"),
        video: UploadFile | None = File(None),
        video_path: str | None = Form(None),
    ) -> JSONResponse:
        """Enroll an identity from an uploaded video file or local video path."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            raise APIError(400, "INVALID_NAME", "Person name cannot be empty.")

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
            mode=mode,
        )
        return JSONResponse(
            status_code=_enrollment_http_status(res),
            content=_serialize_enrollment(res),
        )

    return app


app = create_app()
