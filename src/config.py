"""Configuration settings for the local CPU-only face recognition application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class AppConfig:
    """Central configuration for detection, recognition, enrollment, and tracking."""

    base_dir: Path = PROJECT_ROOT
    yunet_model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    )
    sface_model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
    )
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "face_db.sqlite")
    embeddings_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "embeddings"
    )
    thumbnails_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "thumbnails"
    )

    # Webcam / Frame geometry
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # YuNet detection parameters
    det_conf_threshold: float = 0.75
    det_nms_threshold: float = 0.30
    det_top_k: int = 5000
    det_input_scale: float = 1.0  # 1.0 -> 640x480; <1.0 downscales for extra speed

    # SFace recognition parameters (cosine similarity in [-1, 1])
    similarity_threshold: float = 0.38
    margin_threshold: float = 0.02
    top_k_embeddings: int = 3

    # Enrollment quality & diversity parameters
    enroll_min_face_size: int = 52
    enroll_min_det_score: float = 0.80
    enroll_min_sharpness: float = 35.0
    enroll_min_brightness: float = 30.0
    enroll_max_brightness: float = 230.0
    enroll_max_samples: int = 15
    enroll_min_samples: int = 3
    enroll_diversity_cos_threshold: float = 0.95
    webcam_enroll_seconds: float = 6.0
    auth_record_seconds: float = 3.0
    camera_record_fps: float = 20.0
    video_enroll_target_fps: float = 4.0

    # Tracking & scheduling parameters
    detect_interval: int = 3
    re_embed_interval: int = 6
    track_max_missed: int = 6
    iou_match_threshold: float = 0.25

    # Temporal stabilization parameters
    stabilizer_window: int = 7
    confirm_frames: int = 2
    hysteresis_margin: float = 0.04

    def ensure_dirs(self) -> None:
        """Create local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)
