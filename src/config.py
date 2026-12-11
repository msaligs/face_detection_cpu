"""Strict YAML-only configuration loader (single source of truth, zero env/fallback overrides)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.logger import logger


PROJECT_ROOT = Path(__file__).resolve().parent.parent
error_log = logger["error"]


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _strict_build(cls: type[Any], raw: Any, section_name: str, skip_fields: set[str] | None = None) -> Any:
    """Build dataclass strictly from YAML mapping, rejecting missing or unknown keys."""
    if not isinstance(raw, dict):
        msg = f"Config section '{section_name}' is missing or not a mapping."
        error_log.error("[CONFIG] %s", msg)
        raise ValueError(msg)

    allowed = {f.name for f in fields(cls)} - (skip_fields or set())
    provided = set(raw.keys())
    missing = sorted(allowed - provided)
    if missing:
        msg = f"Config section '{section_name}' is missing required key(s): {', '.join(missing)}"
        error_log.error("[CONFIG] %s", msg)
        raise ValueError(msg)

    unknown = sorted(provided - allowed)
    if unknown:
        msg = f"Config section '{section_name}' has unknown key(s): {', '.join(unknown)}"
        error_log.error("[CONFIG] %s", msg)
        raise ValueError(msg)

    return cls(**{k: raw[k] for k in allowed})


@dataclass
class PathsConfig:
    data_dir: Path = PROJECT_ROOT / "data"
    yunet_model: Path = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    sface_model: Path = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "face_db.sqlite"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_dir / "thumbnails"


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
    max_inference_dim: int = 1280
    use_grab_skip: bool = True

    @property
    def source(self) -> str | int:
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
    conf_threshold: float = 0.76
    nms_threshold: float = 0.30
    top_k: int = 5000
    input_scale: float = 1.0


@dataclass
class TrackingConfig:
    max_missed_frames: int = 5
    iou_threshold: float = 0.12
    max_centroid_distance: float = 2.5
    iou_weight: float = 0.45
    distance_weight: float = 0.55
    velocity_damping: float = 0.6


@dataclass
class RecognitionConfig:
    architecture: str = "sface"
    embedding_dim: int = 128
    similarity_threshold: float = 0.38
    strong_threshold: float = 0.46
    margin_threshold: float = 0.03
    top_k_embeddings: int = 3
    confirm_hits: int = 2
    confirm_window: int = 5
    unknown_confirm_attempts: int = 2
    unknown_retry_cooldown: float = 5.0
    quality_improvement_margin: float = 0.15
    reverify_interval_seconds: float = 0.0


@dataclass
class QualityConfig:
    min_face_size: int = 28
    min_det_score: float = 0.76
    min_sharpness: float = 18.0
    min_brightness: float = 18.0
    max_brightness: float = 235.0
    check_pose: bool = False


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
    timestamp_format: str = "utc"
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
    allowed_origins: list[str] = field(default_factory=lambda: ["https://*.rastaa.ai"])
    require_origin: bool = False
    enrollment: EnrollmentConfig = field(default_factory=EnrollmentConfig)


@dataclass
class AppConfig:
    """Single source of truth for all application settings loaded from config.yaml."""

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

    def ensure_dirs(self) -> None:
        self.paths.data_dir.mkdir(parents=True, exist_ok=True)
        self.paths.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.paths.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    def apply_opencv_threading(self) -> None:
        cv2.ocl.setUseOpenCL(bool(self.opencv.use_opencl))
        if self.opencv.num_threads > 0:
            cv2.setNumThreads(int(self.opencv.num_threads))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        
        cfg_path = Path(path).resolve()
        if not cfg_path.exists():
            msg = f"Configuration file not found: {cfg_path}"
            error_log.error("[CONFIG] %s", msg)
            raise FileNotFoundError(msg)

        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        if not isinstance(raw, dict):
            msg = f"YAML root must be a mapping: {cfg_path}"
            error_log.error("[CONFIG] %s", msg)
            raise ValueError(msg)

        expected_sections = {f.name for f in fields(cls)}
        unknown_sections = sorted(set(raw.keys()) - expected_sections)
        missing_sections = sorted(expected_sections - set(raw.keys()))
        if missing_sections or unknown_sections:
            msg = (
                f"Invalid top-level config sections in {cfg_path}: "
                f"missing={missing_sections} unknown={unknown_sections}"
            )
            error_log.error("[CONFIG] %s", msg)
            raise ValueError(msg)

        base_dir = cfg_path.parent
        paths_cfg = _strict_build(PathsConfig, raw["paths"], "paths")
        paths_cfg.data_dir = _resolve_path(paths_cfg.data_dir, base_dir)
        paths_cfg.yunet_model = _resolve_path(paths_cfg.yunet_model, base_dir)
        paths_cfg.sface_model = _resolve_path(paths_cfg.sface_model, base_dir)

        raw_api = raw["api"]
        if not isinstance(raw_api, dict):
            raise ValueError("Config section 'api' must be a mapping.")
        payload_cfg = _strict_build(APIPayloadConfig, raw_api.get("payload"), "api.payload")
        api_cfg = _strict_build(
            APIConfig,
            {k: v for k, v in raw_api.items() if k != "payload"},
            "api",
            skip_fields={"payload"},
        )
        # Validate missing 'payload' key explicitly since we popped/filtered it above
        if "payload" not in raw_api:
            raise ValueError("Config section 'api' is missing required key(s): payload")
        api_cfg.payload = payload_cfg

        raw_server = raw["server"]
        if not isinstance(raw_server, dict):
            raise ValueError("Config section 'server' must be a mapping.")
        enroll_cfg = _strict_build(
            EnrollmentConfig, raw_server.get("enrollment"), "server.enrollment"
        )
        server_cfg = _strict_build(
            ServerConfig,
            {k: v for k, v in raw_server.items() if k != "enrollment"},
            "server",
            skip_fields={"enrollment"},
        )
        if "enrollment" not in raw_server:
            raise ValueError("Config section 'server' is missing required key(s): enrollment")
        server_cfg.enrollment = enroll_cfg

        return cls(
            paths=paths_cfg,
            camera=_strict_build(CameraConfig, raw["camera"], "camera"),
            roi=_strict_build(ROIConfig, raw["roi"], "roi"),
            detection=_strict_build(DetectionConfig, raw["detection"], "detection"),
            tracking=_strict_build(TrackingConfig, raw["tracking"], "tracking"),
            recognition=_strict_build(RecognitionConfig, raw["recognition"], "recognition"),
            quality=_strict_build(QualityConfig, raw["quality"], "quality"),
            schedule=_strict_build(ScheduleConfig, raw["schedule"], "schedule"),
            api=api_cfg,
            opencv=_strict_build(OpenCVConfig, raw["opencv"], "opencv"),
            server=server_cfg,
        )
