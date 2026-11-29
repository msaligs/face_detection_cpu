"""CPU performance benchmark for YuNet + LK tracking + SFace pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import cv2
import numpy as np
import psutil

from src.config import AppConfig
from src.pipeline import FaceRecognitionPipeline


def run_benchmark(
    num_frames: int = 300,
    video_path: str | None = None,
    use_webcam: bool = False,
    detect_interval: int = 3,
    re_embed_interval: int = 6,
) -> dict[str, float]:
    """Measure real CPU FPS, detection/recognition/tracking latencies, CPU %, and RAM."""
    config = AppConfig(
        detect_interval=detect_interval,
        re_embed_interval=re_embed_interval,
    )
    pipeline = FaceRecognitionPipeline(config)
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    frames: list[np.ndarray] = []
    if use_webcam:
        cap = cv2.VideoCapture(config.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
        for _ in range(min(num_frames, 120)):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
        cap.release()
    elif video_path and Path(video_path).exists():
        cap = cv2.VideoCapture(video_path)
        while len(frames) < num_frames:
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append(cv2.resize(f, (config.frame_width, config.frame_height)))
        cap.release()

    if not frames:
        raise RuntimeError("No frames available for benchmark.")

    # Warmup
    for f in frames[:10]:
        pipeline.process_frame(f, draw_overlay=True)
    pipeline.reset_tracking()

    t_wall0 = time.perf_counter()
    det_latencies: list[float] = []
    rec_latencies: list[float] = []
    trk_latencies: list[float] = []
    frame_latencies: list[float] = []
    cpu_samples: list[float] = []
    ram_samples: list[float] = []

    for i in range(num_frames):
        f = frames[i % len(frames)]
        t0 = time.perf_counter()
        res = pipeline.process_frame(f, draw_overlay=True)
        frame_latencies.append((time.perf_counter() - t0) * 1000.0)
        if res.ran_detection:
            det_latencies.append(res.metrics.detect_latency_ms)
        if res.ran_recognition:
            rec_latencies.append(res.metrics.recognize_latency_ms)
        trk_latencies.append(res.metrics.track_latency_ms)
        if i % 30 == 29:
            cpu_samples.append(proc.cpu_percent(interval=None))
            ram_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))

    elapsed = time.perf_counter() - t_wall0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    stats = {
        "frames": float(num_frames),
        "wall_seconds": elapsed,
        "throughput_fps": num_frames / max(elapsed, 1e-6),
        "avg_frame_ms": float(np.mean(frame_latencies)),
        "p95_frame_ms": float(np.percentile(frame_latencies, 95)),
        "avg_detect_ms": float(np.mean(det_latencies)) if det_latencies else 0.0,
        "avg_recognize_ms": float(np.mean(rec_latencies)) if rec_latencies else 0.0,
        "avg_track_ms": float(np.mean(trk_latencies)) if trk_latencies else 0.0,
        "avg_cpu_percent": float(np.mean(cpu_samples)) if cpu_samples else proc.cpu_percent(),
        "ram_mb": float(np.max(ram_samples)) if ram_samples else rss_mb,
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU face recognition pipeline")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--video", type=str, default="")
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--detect-interval", type=int, default=3)
    parser.add_argument("--re-embed-interval", type=int, default=6)
    args = parser.parse_args()

    stats = run_benchmark(
        num_frames=args.frames,
        video_path=args.video or None,
        use_webcam=args.webcam,
        detect_interval=args.detect_interval,
        re_embed_interval=args.re_embed_interval,
    )
    for k, v in stats.items():
        print(f"{k}: {v:.2f}")


if __name__ == "__main__":
    main()
