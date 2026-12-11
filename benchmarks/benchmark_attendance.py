"""Modular standalone benchmark for OpenCV threading, YuNet latency, SFace calls, CPU, and memory.

Usage:
    python benchmarks/benchmark_attendance.py --frames 60 --threads 1 2 4 8
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attendance import AttendanceSystem
from src.config import AppConfig, OpenCVConfig, PathsConfig, QualityConfig, ScheduleConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.recognizer import SFaceRecognizer


def _build_test_frame(width: int = 640, height: int = 480) -> np.ndarray:
    rng = np.random.default_rng(42)
    canvas = rng.integers(80, 140, size=(height, width, 3), dtype=np.uint8)
    cv2.GaussianBlur(canvas, (5, 5), 0, dst=canvas)

    thumb_dir = PROJECT_ROOT / "data" / "thumbnails"
    thumbs = sorted(thumb_dir.glob("*.jpg")) if thumb_dir.exists() else []
    if thumbs:
        face_img = cv2.imread(str(thumbs[0]))
        if face_img is not None and face_img.size > 0:
            fw, fh = 112, 112
            resized = cv2.resize(face_img, (fw, fh), interpolation=cv2.INTER_LINEAR)
            x0 = (width - fw) // 2
            y0 = (height - fh) // 2
            canvas[y0 : y0 + fh, x0 : x0 + fw] = resized
    return canvas


def _percentile(vals: list[float], p: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), p)) if vals else 0.0


def benchmark_opencv_threads(
    thread_counts: list[int], frame: np.ndarray, iterations: int
) -> list[dict[str, float | int]]:
    cfg = AppConfig()
    det = YuNetDetector(
        model_path=cfg.paths.yunet_model,
        input_size=(frame.shape[1], frame.shape[0]),
        conf_threshold=0.50,
    )
    rec = SFaceRecognizer(model_path=cfg.paths.sface_model)

    faces = det.detect(frame)
    aligned = (
        rec.align_crop(frame, faces[0].raw_row)
        if faces
        else np.full((112, 112, 3), 128, dtype=np.uint8)
    )

    results: list[dict[str, float | int]] = []
    for t in thread_counts:
        cv2.ocl.setUseOpenCL(False)
        if t > 0:
            cv2.setNumThreads(t)
        effective_threads = cv2.getNumThreads()

        det.detect(frame)
        rec.extract_embedding_from_aligned(aligned)

        det_ms: list[float] = []
        sface_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            det.detect(frame)
            det_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            rec.extract_embedding_from_aligned(aligned)
            sface_ms.append((time.perf_counter() - t1) * 1000.0)

        results.append(
            {
                "requested_threads": t,
                "effective_threads": effective_threads,
                "det_mean_ms": round(float(np.mean(det_ms)), 2),
                "det_p95_ms": round(_percentile(det_ms, 95), 2),
                "sface_mean_ms": round(float(np.mean(sface_ms)), 2),
                "sface_p95_ms": round(_percentile(sface_ms, 95), 2),
            }
        )
    return results


def benchmark_pipeline_simulation(
    frames_count: int, num_threads: int, frame: np.ndarray
) -> dict[str, float | int]:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig(
            paths=PathsConfig(data_dir=Path(tmp)),
            quality=QualityConfig(min_det_score=0.50, min_sharpness=5.0),
            opencv=OpenCVConfig(num_threads=num_threads, use_opencl=False),
            schedule=ScheduleConfig(enabled=False, timezone="Asia/Kolkata"),
        )
        cfg.detection.conf_threshold = 0.50

        db = FaceDatabase(cfg)
        det = YuNetDetector(
            model_path=cfg.paths.yunet_model,
            input_size=(frame.shape[1], frame.shape[0]),
            conf_threshold=0.50,
        )
        rec = SFaceRecognizer(model_path=cfg.paths.sface_model)

        faces = det.detect(frame)
        if faces:
            _, emb = rec.extract_embedding(frame, faces[0].raw_row)
            emb_mat = np.vstack([emb, emb, emb]).astype(np.float32)
        else:
            emb_mat = np.ones((3, 128), dtype=np.float32)
            emb_mat /= np.linalg.norm(emb_mat, axis=1, keepdims=True)

        db.enroll_user(
            user_id="9999",
            hub_id="bench-hub",
            full_name="Benchmark Person",
            email="bench@example.com",
            phone="0000000000",
            embeddings=emb_mat,
            qualities=np.array([0.85, 0.85, 0.85], dtype=np.float32),
        )

        system = AttendanceSystem(config=cfg, database=db, detector=det, recognizer=rec)
        system.process_frame(frame, now_mono=0.0)
        system.tracker.reset()

        cpu_t0 = proc.cpu_times()
        wall_t0 = time.perf_counter()

        det_latencies: list[float] = []
        total_latencies: list[float] = []
        total_sface = 0
        total_faces = 0

        for idx in range(frames_count):
            shift_x = (idx % 3) - 1
            test_frame = (
                cv2.warpAffine(frame, np.float32([[1, 0, shift_x], [0, 1, 0]]), (frame.shape[1], frame.shape[0]))
                if shift_x != 0
                else frame
            )
            out = system.process_frame(test_frame, now_mono=float(idx + 1))
            det_latencies.append(out.detection_ms)
            total_latencies.append(out.total_ms)
            total_sface += out.sface_calls
            total_faces += out.detections_in_roi

        wall_elapsed = max(1e-6, time.perf_counter() - wall_t0)
        cpu_t1 = proc.cpu_times()
        cpu_used = (cpu_t1.user - cpu_t0.user) + (cpu_t1.system - cpu_t0.system)
        rss_after_mb = proc.memory_info().rss / (1024 * 1024)

        naive_sface = total_faces
        reduction = ((naive_sface - total_sface) / float(naive_sface) * 100.0) if naive_sface > 0 else 0.0

        return {
            "frames": frames_count,
            "faces_detected_total": total_faces,
            "sface_calls_actual": total_sface,
            "sface_calls_naive": naive_sface,
            "sface_reduction_pct": round(reduction, 2),
            "det_mean_ms": round(float(np.mean(det_latencies)), 2),
            "det_p95_ms": round(_percentile(det_latencies, 95), 2),
            "frame_mean_ms": round(float(np.mean(total_latencies)), 2),
            "frame_p95_ms": round(_percentile(total_latencies, 95), 2),
            "burst_wall_s": round(wall_elapsed, 3),
            "cpu_time_s": round(cpu_used, 3),
            "projected_1fps_cpu_pct": round((cpu_used / float(frames_count)) * 100.0, 2),
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_mb": round(rss_after_mb, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU attendance pipeline")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    frame = _build_test_frame(args.width, args.height)
    print(f"Frame size: {args.width}x{args.height} | CPU logical cores: {psutil.cpu_count(logical=True)}")
    print("\n--- OpenCV Threading Benchmark (YuNet + SFace) ---")
    thread_results = benchmark_opencv_threads(args.threads, frame, args.iters)
    for row in thread_results:
        print(
            f"threads={row['requested_threads']} (effective={row['effective_threads']}) | "
            f"YuNet mean={row['det_mean_ms']}ms p95={row['det_p95_ms']}ms | "
            f"SFace mean={row['sface_mean_ms']}ms p95={row['sface_p95_ms']}ms"
        )

    best_threads = int(min(thread_results, key=lambda r: float(r["det_mean_ms"]))["requested_threads"])
    print(f"\n--- 1-FPS Pipeline Simulation ({args.frames}s, threads={best_threads}) ---")
    for k, v in benchmark_pipeline_simulation(args.frames, best_threads, frame).items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
