"""Evaluate YuNet + SFace accuracy (FAR, FRR, multi-face) on separate enrollment and test videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np

from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.enrollment import FaceEnroller
from src.pipeline import FaceRecognitionPipeline
from src.recognizer import SFaceRecognizer


def _find_lfw_people(
    lfw_root: Path, min_photos: int = 16, limit: int = 20
) -> list[tuple[str, list[Path]]]:
    people: list[tuple[str, list[Path]]] = []
    if not lfw_root.exists():
        raise FileNotFoundError(f"LFW funneled directory not found: {lfw_root}")
    for person_dir in sorted(lfw_root.iterdir()):
        if not person_dir.is_dir():
            continue
        imgs = sorted(person_dir.glob("*.jpg"))
        if len(imgs) >= min_photos:
            people.append((person_dir.name.replace("_", " "), imgs))
            if len(people) >= limit:
                break
    return people


def _render_person_video(
    image_paths: list[Path],
    out_path: Path,
    duration_sec: float = 30.0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
) -> int:
    """Create a realistic 640x480 moving-face video from real photographs."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    total_frames = int(round(duration_sec * fps))
    frames_per_img = max(1, total_frames // max(1, len(image_paths)))

    loaded = [cv2.imread(str(p)) for p in image_paths]
    loaded = [im for im in loaded if im is not None]
    if not loaded:
        writer.release()
        return 0

    rng = np.random.default_rng(123)
    written = 0
    for f_idx in range(total_frames):
        im = loaded[min(len(loaded) - 1, f_idx // frames_per_img)]
        # Smooth pan + scale variation on a soft studio-like backdrop
        canvas = np.full((height, width, 3), 48, dtype=np.uint8)
        canvas[:, :] = np.array([52, 46, 42], dtype=np.uint8)

        t = f_idx / max(1.0, float(total_frames - 1))
        scale = 0.85 + 0.15 * np.sin(2 * np.pi * t * 3.0)
        pw = int(round(im.shape[1] * scale))
        ph = int(round(im.shape[0] * scale))
        patch = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_LINEAR)

        cx = int(round(width * 0.5 + 55.0 * np.sin(2 * np.pi * t * 2.0)))
        cy = int(round(height * 0.5 + 25.0 * np.cos(2 * np.pi * t * 1.5)))
        x1 = int(np.clip(cx - pw // 2, 0, width - pw))
        y1 = int(np.clip(cy - ph // 2, 0, height - ph))
        canvas[y1 : y1 + ph, x1 : x1 + pw] = patch

        # Mild natural sensor noise
        noise = rng.normal(0, 1.5, canvas.shape).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(canvas)
        written += 1

    writer.release()
    return written


def _render_multiface_video(
    slots: list[tuple[str, Path]],
    out_path: Path,
    duration_sec: float = 8.0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
) -> None:
    """Render a 640x480 video with up to 3 people simultaneously visible."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    total_frames = int(round(duration_sec * fps))
    patches = []
    for _, p in slots:
        im = cv2.imread(str(p))
        patches.append(cv2.resize(im, (175, 175)))

    anchors = [(30, 140), (235, 140), (440, 140)]
    for f_idx in range(total_frames):
        canvas = np.full((height, width, 3), 46, dtype=np.uint8)
        dy = int(round(12.0 * np.sin(2 * np.pi * f_idx / 45.0)))
        for idx, patch in enumerate(patches):
            ax, ay = anchors[idx]
            y = int(np.clip(ay + (dy if idx % 2 == 0 else -dy), 0, height - 175))
            canvas[y : y + 175, ax : ax + 175] = patch
        writer.write(canvas)
    writer.release()


def evaluate_videos(
    num_enrolled: int = 6,
    num_unknown: int = 6,
    enroll_seconds: float = 30.0,
) -> dict[str, object]:
    lfw_root = Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled"
    people = _find_lfw_people(lfw_root, min_photos=16, limit=num_enrolled + num_unknown)
    if len(people) < num_enrolled + num_unknown:
        raise RuntimeError(
            f"Need {num_enrolled + num_unknown} people with >=16 photos in {lfw_root}, found {len(people)}"
        )

    enrolled_people = people[:num_enrolled]
    unknown_people = people[num_enrolled : num_enrolled + num_unknown]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        vid_dir = tmp / "videos"
        vid_dir.mkdir(parents=True, exist_ok=True)

        config = AppConfig(
            data_dir=tmp / "data",
            db_path=tmp / "data" / "face_db.sqlite",
            embeddings_dir=tmp / "data" / "embeddings",
            thumbnails_dir=tmp / "data" / "thumbnails",
            detect_interval=3,
            re_embed_interval=6,
            stabilizer_window=7,
            confirm_frames=2,
        )
        db = FaceDatabase(config)
        detector = YuNetDetector(config.yunet_model_path, input_size=(640, 480), conf_threshold=config.det_conf_threshold)
        recognizer = SFaceRecognizer(config.sface_model_path)
        enroller = FaceEnroller(config, detector, recognizer, db)

        # 1. Generate separate ~30s enrollment videos and held-out test videos
        known_test_videos: list[tuple[str, Path]] = []
        for idx, (name, imgs) in enumerate(enrolled_people):
            mid = len(imgs) // 2
            enroll_imgs = imgs[:mid]
            test_imgs = imgs[mid:]

            enroll_vid = vid_dir / f"enroll_{idx}.mp4"
            test_vid = vid_dir / f"test_known_{idx}.mp4"
            _render_person_video(enroll_imgs, enroll_vid, duration_sec=enroll_seconds, fps=15.0)
            _render_person_video(test_imgs, test_vid, duration_sec=6.0, fps=15.0)

            res = enroller.enroll_from_video(name, enroll_vid, mode="replace")
            if not res.success:
                raise RuntimeError(f"Failed enrolling {name}: {res.message}")
            print(f"Enrolled {name}: {res.stored_samples} representative samples", flush=True)
            known_test_videos.append((name, test_vid))

        unknown_test_videos: list[tuple[str, Path]] = []
        for idx, (name, imgs) in enumerate(unknown_people):
            test_vid = vid_dir / f"test_unknown_{idx}.mp4"
            _render_person_video(imgs[:8], test_vid, duration_sec=5.0, fps=15.0)
            unknown_test_videos.append((name, test_vid))

        # Multi-face video with 2 enrolled + 1 unknown
        multiface_vid = vid_dir / "test_multiface.mp4"
        multi_slots = [
            (enrolled_people[0][0], enrolled_people[0][1][-1]),
            (unknown_people[0][0], unknown_people[0][1][-1]),
            (enrolled_people[1][0], enrolled_people[1][1][-1]),
        ]
        _render_multiface_video(multi_slots, multiface_vid, duration_sec=6.0, fps=15.0)

        # 2. Threshold sweep on full stabilized FaceRecognitionPipeline
        thresholds = [0.34, 0.38, 0.42]
        sweep_results: list[dict[str, float]] = []

        for thresh in thresholds:
            print(f"Running pipeline evaluation at threshold={thresh:.2f}...", flush=True)
            config.similarity_threshold = thresh
            pipeline = FaceRecognitionPipeline(config, db)

            genuine_total = 0
            false_rejects = 0
            wrong_identity = 0
            correct_known = 0

            for true_name, vpath in known_test_videos:
                pipeline.reset_tracking()
                cap = cv2.VideoCapture(str(vpath))
                fnum = 0
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    fnum += 1
                    res = pipeline.process_frame(frame, draw_overlay=False)
                    if fnum <= 6 or not res.faces:
                        continue
                    # Largest face
                    pred = max(res.faces, key=lambda x: x.bbox[2] * x.bbox[3])
                    genuine_total += 1
                    if not pred.is_known:
                        false_rejects += 1
                    elif pred.name == true_name:
                        correct_known += 1
                    else:
                        wrong_identity += 1
                cap.release()

            impostor_total = 0
            false_accepts = 0
            for _, vpath in unknown_test_videos:
                pipeline.reset_tracking()
                cap = cv2.VideoCapture(str(vpath))
                fnum = 0
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    fnum += 1
                    res = pipeline.process_frame(frame, draw_overlay=False)
                    if fnum <= 6 or not res.faces:
                        continue
                    pred = max(res.faces, key=lambda x: x.bbox[2] * x.bbox[3])
                    impostor_total += 1
                    if pred.is_known:
                        false_accepts += 1
                cap.release()

            frr = (false_rejects / max(1, genuine_total)) * 100.0
            far = (false_accepts / max(1, impostor_total)) * 100.0
            acc = (correct_known / max(1, genuine_total)) * 100.0
            sweep_results.append(
                {
                    "threshold": thresh,
                    "genuine_frames": genuine_total,
                    "correct_known": correct_known,
                    "false_rejects": false_rejects,
                    "wrong_identity": wrong_identity,
                    "FRR_pct": frr,
                    "known_acc_pct": acc,
                    "impostor_frames": impostor_total,
                    "false_accepts": false_accepts,
                    "FAR_pct": far,
                }
            )

        # 3. Evaluate multi-face video at default threshold 0.38
        config.similarity_threshold = 0.38
        pipeline = FaceRecognitionPipeline(config, db)
        cap = cv2.VideoCapture(str(multiface_vid))
        mf_frames = 0
        mf_exact_all3 = 0
        expected_set = {enrolled_people[0][0], enrolled_people[1][0], "UNKNOWN"}
        fnum = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fnum += 1
            res = pipeline.process_frame(frame, draw_overlay=False)
            if fnum <= 6:
                continue
            mf_frames += 1
            foreground = [f for f in res.faces if min(f.bbox[2], f.bbox[3]) >= 40]
            names_seen = {f.name for f in foreground}
            if len(foreground) == 3 and names_seen == expected_set:
                mf_exact_all3 += 1
        cap.release()

        return {
            "enrolled_count": len(enrolled_people),
            "unknown_count": len(unknown_people),
            "sweep": sweep_results,
            "multiface_frames": mf_frames,
            "multiface_exact_3of3_frames": mf_exact_all3,
            "multiface_exact_pct": (mf_exact_all3 / max(1, mf_frames)) * 100.0,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FAR/FRR on separate videos")
    parser.add_argument("--enrolled", type=int, default=6)
    parser.add_argument("--unknown", type=int, default=6)
    parser.add_argument("--enroll-seconds", type=float, default=30.0)
    args = parser.parse_args()

    out = evaluate_videos(args.enrolled, args.unknown, args.enroll_seconds)
    print(f"Evaluated {out['enrolled_count']} enrolled vs {out['unknown_count']} unknown identities:")
    print("Thresh | Genuine | Correct | FR  | WrongID | FRR (%) | Acc (%) | Impostor | FA  | FAR (%)")
    for r in out["sweep"]:
        print(
            f"{r['threshold']:6.2f} | {r['genuine_frames']:7d} | {r['correct_known']:7d} | "
            f"{r['false_rejects']:3d} | {r['wrong_identity']:7d} | {r['FRR_pct']:7.2f} | "
            f"{r['known_acc_pct']:7.2f} | {r['impostor_frames']:8d} | {r['false_accepts']:3d} | "
            f"{r['FAR_pct']:7.2f}"
        )
    print(
        f"Multi-face simultaneous (2 known + 1 unknown): "
        f"{out['multiface_exact_3of3_frames']}/{out['multiface_frames']} "
        f"({out['multiface_exact_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
