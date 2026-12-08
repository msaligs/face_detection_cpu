""" configuration loader """

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _merge(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in valid})


@dataclass
class PathsConfig:
    data_dir: Path = PROJECT_ROOT / "data"
    yunet_model: Path = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    sface_model: Path = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
    db_path: Path | None = None
    embeddings_dir: Path | None = None
    thumbnails_dir: Path | None = None


@dataclass
class CameraConfig:
    camera_id: str = "cam-01"
    rtsp_url: str = ""
    webcam_index: int = 0
    processing_fps: float = 1.0
    transport: str = "tcp"
    reconnect_delay: float = 3.0
    reconnect_max_delay: float = 30.0
    read_timeout_seconds: float = 5.0
    max_read_failures: int = 5
    max_frame_age_seconds: float = 2.5
    max_inference_dim: int = 960
    use_grab_skip: bool = True

    @property
    def source(self) -> str | int:
        """Return RTSP URL if provided, otherwise fallback to local webcam index."""
        url = (self.rtsp_url or "").strip()
        return url if url else int(self.webcam_index)

    @property
    def is_rtsp(self) -> bool:
        return bool((self.rtsp_url or "").strip())


@dataclass
class ROIConfig:
    enabled: bool = False
    normalized: bool = True
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 1.0
    match_mode: str = "center"
    min_overlap: float = 0.50


@dataclass
class DetectionConfig:
    conf_threshold: float = 0.72
    nms_threshold: float = 0.30
    top_k: int = 5000
    input_scale: float = 1.0


@dataclass
class TrackingConfig:
    max_missed_frames: int = 3
    iou_threshold: float = 0.15
    max_centroid_distance: float = 2.2
    iou_weight: float = 0.45
    distance_weight: float = 0.55
    velocity_damping: float = 0.6


@dataclass
class RecognitionConfig:
    architecture: str = "sface"
    model_path: Path | None = None
    embedding_dim: int = 128
    similarity_threshold: float = 0.38
    strong_threshold: float = 0.48
    margin_threshold: float = 0.02
    top_k_embeddings: int = 3
    confirm_hits: int = 2
    confirm_window: int = 4
    unknown_confirm_attempts: int = 2
    unknown_retry_cooldown: float = 5.0
    quality_improvement_margin: float = 0.15
    reverify_interval_seconds: float = 0.0


@dataclass
class QualityConfig:
    min_face_size: int = 44
    min_det_score: float = 0.72
    min_sharpness: float = 25.0
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    check_pose: bool = True


@dataclass
class ScheduleConfig:
    enabled: bool = False
    timezone: str = "Asia/Kolkata"
    operating_days: list[str] = field(
        default_factory=lambda: ["mon", "tue", "wed", "thu", "fri", "sat"]
    )
    start_time: str = "08:30"
    end_time: str = "19:30"
    outside_hours_poll_seconds: float = 15.0


@dataclass
class APIPayloadConfig:
    timestamp_format: str = "utc"  # "utc" (2026-12-07T03:45:00Z) or "local"
    include_image: bool = True
    image_jpeg_quality: int = 85
    fields: dict[str, str] = field(
        default_factory=lambda: {
            "userId": "user_id",
            "timestamp": "timestamp",
            "image": "image_base64",
        }
    )
    extra_fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class APIConfig:
    enabled: bool = False
    endpoint_url: str = ""
    method: str = "POST"
    timeout_seconds: float = 5.0
    bearer_token: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    idempotency_header: str = "Idempotency-Key"
    poll_interval_seconds: float = 2.0
    base_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 120.0
    max_attempts: int = 10
    batch_size: int = 10
    payload: APIPayloadConfig = field(default_factory=APIPayloadConfig)

    def __post_init__(self) -> None:
        self.endpoint_url = (self.endpoint_url or "").strip()


@dataclass
class OpenCVConfig:
    num_threads: int = 4
    use_opencl: bool = False


@dataclass
class EnrollmentConfig:
    target_fps: float = 4.0
    max_samples: int = 15
    min_samples: int = 3
    diversity_cos_threshold: float = 0.95
    min_face_size: int = 48
    min_det_score: float = 0.78
    min_sharpness: float = 25.0
    min_brightness: float = 25.0
    max_brightness: float = 235.0


@dataclass
class ServerConfig:
    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    allowed_origins: list[str] = field(
        default_factory=lambda: ["https://staging-api.rastaa.ai"]
    )
    require_origin: bool = False
    enrollment: EnrollmentConfig = field(default_factory=EnrollmentConfig)


@dataclass
class AppConfig:
    """Single source of truth for all application settings."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    api: APIConfig = field(default_factory=APIConfig)
    opencv: OpenCVConfig = field(default_factory=OpenCVConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    def __post_init__(self) -> None:
        self.paths.data_dir = Path(self.paths.data_dir)
        self.paths.yunet_model = Path(self.paths.yunet_model)
        self.paths.sface_model = Path(self.paths.sface_model)

        if self.paths.db_path is None:
            self.paths.db_path = self.paths.data_dir / "face_db.sqlite"
        else:
            self.paths.db_path = Path(self.paths.db_path)

        if self.paths.embeddings_dir is None:
            self.paths.embeddings_dir = self.paths.data_dir / "embeddings"
        else:
            self.paths.embeddings_dir = Path(self.paths.embeddings_dir)

        if self.paths.thumbnails_dir is None:
            self.paths.thumbnails_dir = self.paths.data_dir / "thumbnails"
        else:
            self.paths.thumbnails_dir = Path(self.paths.thumbnails_dir)

        if self.recognition.model_path is None:
            self.recognition.model_path = self.paths.sface_model
        else:
            self.recognition.model_path = Path(self.recognition.model_path)

    def ensure_dirs(self) -> None:
        self.paths.data_dir.mkdir(parents=True, exist_ok=True)
        assert self.paths.embeddings_dir is not None and self.paths.thumbnails_dir is not None
        self.paths.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.paths.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    def apply_opencv_threading(self) -> None:
        try:
            cv2.ocl.setUseOpenCL(bool(self.opencv.use_opencl))
        except Exception:
            pass
        if self.opencv.num_threads > 0:
            cv2.setNumThreads(int(self.opencv.num_threads))

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> "AppConfig":
        cfg_path = Path(path).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        if not isinstance(raw, dict):
            raise ValueError(f"YAML root must be a mapping: {cfg_path}")

        base_dir = cfg_path.parent
        paths_cfg = _merge(PathsConfig, raw.get("paths"))
        paths_cfg.data_dir = _resolve_path(paths_cfg.data_dir, base_dir)
        paths_cfg.yunet_model = _resolve_path(paths_cfg.yunet_model, base_dir)
        paths_cfg.sface_model = _resolve_path(paths_cfg.sface_model, base_dir)
        if paths_cfg.db_path is not None:
            paths_cfg.db_path = _resolve_path(paths_cfg.db_path, base_dir)
        if paths_cfg.embeddings_dir is not None:
            paths_cfg.embeddings_dir = _resolve_path(paths_cfg.embeddings_dir, base_dir)
        if paths_cfg.thumbnails_dir is not None:
            paths_cfg.thumbnails_dir = _resolve_path(paths_cfg.thumbnails_dir, base_dir)

        rec_cfg = _merge(RecognitionConfig, raw.get("recognition"))
        if rec_cfg.model_path is not None:
            rec_cfg.model_path = _resolve_path(rec_cfg.model_path, base_dir)

        raw_api = dict(raw.get("api") or {})
        raw_payload = raw_api.pop("payload", None)
        api_cfg = _merge(APIConfig, raw_api)
        if isinstance(raw_payload, dict):
            api_cfg.payload = _merge(APIPayloadConfig, raw_payload)

        raw_server = dict(raw.get("server") or {})
        raw_enroll = raw_server.pop("enrollment", None)
        server_cfg = _merge(ServerConfig, raw_server)
        if isinstance(raw_enroll, dict):
            server_cfg.enrollment = _merge(EnrollmentConfig, raw_enroll)

        return cls(
            paths=paths_cfg,
            camera=_merge(CameraConfig, raw.get("camera")),
            roi=_merge(ROIConfig, raw.get("roi")),
            detection=_merge(DetectionConfig, raw.get("detection")),
            tracking=_merge(TrackingConfig, raw.get("tracking")),
            recognition=rec_cfg,
            quality=_merge(QualityConfig, raw.get("quality")),
            schedule=_merge(ScheduleConfig, raw.get("schedule")),
            api=api_cfg,
            opencv=_merge(OpenCVConfig, raw.get("opencv")),
            server=server_cfg,
        )
