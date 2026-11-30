"""FastAPI application for headless CPU-only face enrollment and camera authentication."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import AppConfig
from src.enrollment import EnrollmentResult
from src.service import FaceService, RecognitionResult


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


def _serialize_enrollment(res: EnrollmentResult) -> dict:
    return {
        "success": res.success,
        "name": res.record.display_name if res.record else None,
        "identity_id": res.record.id if res.record else None,
        "sample_count": res.stored_samples,
        "collected_raw_samples": res.collected_raw_samples,
        "frames_processed": res.frames_processed,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
        "message": res.message,
        "resource_cost": res.resource_cost.to_dict() if res.resource_cost else None,
        "capture_cost": res.capture_cost.to_dict() if res.capture_cost else None,
        "processing_cost": res.processing_cost.to_dict() if res.processing_cost else None,
    }


def _serialize_recognition(res: RecognitionResult) -> dict:
    return {
        "success": res.success,
        "name": res.name,
        "similarity": round(res.similarity, 4),
        "max_similarity": round(res.max_similarity, 4),
        "confirmed_frames": res.confirmed_frames,
        "frames_processed": res.frames_processed,
        "faces_detected": res.faces_detected,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
        "message": res.message,
        "resource_cost": res.resource_cost.to_dict() if res.resource_cost else None,
        "capture_cost": res.capture_cost.to_dict() if res.capture_cost else None,
        "processing_cost": res.processing_cost.to_dict() if res.processing_cost else None,
    }


def create_app(
    config: AppConfig | None = None,
    service: FaceService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="CPU Face Recognition API",
        description=(
            "Headless CPU-only face enrollment (camera or video file) "
            "and mandatory-camera authentication using YuNet + SFace."
        ),
        version="2.0.0",
    )
    face_service = service or FaceService(config=config)
    app.state.face_service = face_service

    @app.get("/health")
    def health() -> dict:
        identities = face_service.list_identities()
        return {
            "status": "ok",
            "enrolled_identities": len(identities),
        }

    @app.get("/identities")
    def list_identities() -> dict:
        records = face_service.list_identities()
        return {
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

    @app.delete("/identities/{name}")
    def delete_identity(name: str) -> dict:
        deleted = face_service.delete_identity(name)
        if not deleted:
            raise HTTPException(
                status_code=404, detail=f"Identity '{name}' not found."
            )
        return {"success": True, "message": f"Deleted '{name}'."}

    @app.post("/recognize")
    def recognize(payload: RecognizeRequest | None = None) -> dict:
        """Authenticate a person using mandatory camera capture (no video upload)."""
        req = payload or RecognizeRequest()
        res = face_service.recognize_from_camera(
            duration_seconds=req.duration_seconds,
            camera_index=req.camera_index,
        )
        return _serialize_recognition(res)

    @app.post("/enroll/camera")
    def enroll_camera(payload: CameraEnrollRequest) -> dict:
        """Open camera, record video clip, close camera, and enroll the identity."""
        clean_name = " ".join(payload.name.strip().split())
        if not clean_name:
            raise HTTPException(status_code=400, detail="Person name cannot be empty.")

        res = face_service.enroll_from_camera(
            name=clean_name,
            duration_seconds=payload.duration_seconds,
            camera_index=payload.camera_index,
            mode=payload.mode,
        )
        return _serialize_enrollment(res)

    @app.post("/enroll/video")
    async def enroll_video(
        name: str = Form(...),
        mode: Literal["replace", "append"] = Form("replace"),
        video: UploadFile | None = File(None),
        video_path: str | None = Form(None),
    ) -> dict:
        """Enroll an identity from an uploaded video file or local video path."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            raise HTTPException(status_code=400, detail="Person name cannot be empty.")

        if video is None and not video_path:
            raise HTTPException(
                status_code=400,
                detail="Provide either a 'video' file upload or 'video_path'.",
            )

        if video is not None:
            suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
            tmp = tempfile.NamedTemporaryFile(
                prefix="enroll_upload_", suffix=suffix, delete=False
            )
            tmp_path = Path(tmp.name)
            try:
                with tmp:
                    shutil.copyfileobj(video.file, tmp)
                res = face_service.enroll_from_video(
                    name=clean_name,
                    video_path=tmp_path,
                    mode=mode,
                )
            finally:
                await video.close()
                tmp_path.unlink(missing_ok=True)
            return _serialize_enrollment(res)

        res = face_service.enroll_from_video(
            name=clean_name,
            video_path=str(video_path),
            mode=mode,
        )
        return _serialize_enrollment(res)

    return app


app = create_app()
