"""CLI and FastAPI launcher for local CPU-only face recognition."""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.config import AppConfig
from src.resource_monitor import ResourceCost
from src.service import FaceService


def _print_resource_cost(
    total: ResourceCost | None,
    capture: ResourceCost | None = None,
    processing: ResourceCost | None = None,
) -> None:
    if capture is not None and processing is not None:
        print(f"  {capture.format_summary('Camera Capture Cost')}")
        print(f"  {processing.format_summary('Model/DB Processing Cost')}")
    if total is not None:
        print(f"  {total.format_summary('Total CPU/RAM Cost')}")


def _result_to_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Face Recognition CLI & FastAPI Server (YuNet + SFace)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser(
        "recognize",
        help="Authenticate by opening camera, recording a few seconds, and recognizing",
    )
    p_rec.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Camera recording seconds (default: 3.0)",
    )
    p_rec.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    p_rec.add_argument("--json", action="store_true", help="Output JSON result")

    p_cam = sub.add_parser(
        "enroll",
        aliases=["enroll"],
        help="Open camera, record video, close camera, and enroll identity",
    )
    p_cam.add_argument("--name", required=True, help="Person name")
    p_cam.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Camera recording seconds (default: 6.0)",
    )
    p_cam.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    p_cam.add_argument("--mode", choices=["replace", "append"], default="replace")
    p_cam.add_argument("--json", action="store_true", help="Output JSON result")

    p_vid = sub.add_parser("enroll-video", help="Enroll an identity from a local video file")
    p_vid.add_argument("--name", required=True, help="Person name")
    p_vid.add_argument("--video", required=True, help="Path to local video file")
    p_vid.add_argument("--mode", choices=["replace", "append"], default="replace")
    p_vid.add_argument("--json", action="store_true", help="Output JSON result")

    p_list = sub.add_parser("list", help="List enrolled identities")
    p_list.add_argument("--json", action="store_true", help="Output JSON result")

    p_del = sub.add_parser("delete", help="Delete an enrolled identity by name")
    p_del.add_argument("--name", required=True, help="Person name to delete")

    p_srv = sub.add_parser("serve", help="Run the FastAPI HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port")

    args = parser.parse_args(argv)
    config = AppConfig()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
        return 0

    service = FaceService(config=config)

    if args.command == "list":
        records = service.list_identities()
        if args.json:
            print(
                _result_to_json(
                    {
                        "count": len(records),
                        "identities": [
                            {
                                "id": r.id,
                                "name": r.display_name,
                                "sample_count": r.sample_count,
                                "avg_quality": round(r.avg_quality, 3),
                                "source_type": r.source_type,
                            }
                            for r in records
                        ],
                    }
                )
            )
            return 0
        if not records:
            print("No identities enrolled.")
        for rec in records:
            print(
                f"[{rec.id}] {rec.display_name} | samples={rec.sample_count} "
                f"| quality={rec.avg_quality:.2f} | source={rec.source_type}"
            )
        return 0

    if args.command == "delete":
        ok = service.delete_identity(args.name)
        print(f"Deleted '{args.name}'" if ok else f"Identity '{args.name}' not found.")
        return 0 if ok else 1

    if args.command == "recognize":
        res = service.recognize_from_camera(
            duration_seconds=args.duration,
            camera_index=args.camera,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "success": res.success,
                        "name": res.name,
                        "similarity": round(res.similarity, 4),
                        "max_similarity": round(res.max_similarity, 4),
                        # "confirmed_frames": res.confirmed_frames,
                        # "frames_processed": res.frames_processed,
                        # "faces_detected": res.faces_detected,
                        # "elapsed_seconds": round(res.elapsed_seconds, 3),
                        # "message": res.message,
                        # "resource_cost": res.resource_cost.to_dict() if res.resource_cost else None,
                        # "capture_cost": res.capture_cost.to_dict() if res.capture_cost else None,
                        "processing_cost": res.processing_cost.to_dict() if res.processing_cost else None,
                    }
                )
            )
        else:
            print(res.message)
            _print_resource_cost(res.resource_cost, res.capture_cost, res.processing_cost)
        return 0 if res.success else 1

    if args.command in ("enroll","enroll-camera", "enroll-webcam"):
        res = service.enroll_from_camera(
            name=args.name,
            duration_seconds=args.duration,
            camera_index=args.camera,
            mode=args.mode,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "success": res.success,
                        "name": res.record.display_name if res.record else None,
                        "sample_count": res.stored_samples,
                        "collected_raw_samples": res.collected_raw_samples,
                        "frames_processed": res.frames_processed,
                        "elapsed_seconds": round(res.elapsed_seconds, 3),
                        "message": res.message,
                        "resource_cost": res.resource_cost.to_dict() if res.resource_cost else None,
                        "capture_cost": res.capture_cost.to_dict() if res.capture_cost else None,
                        "processing_cost": res.processing_cost.to_dict() if res.processing_cost else None,
                    }
                )
            )
        else:
            print(res.message)
            _print_resource_cost(res.resource_cost, res.capture_cost, res.processing_cost)
        return 0 if res.success else 1

    if args.command == "enroll-video":
        res = service.enroll_from_video(
            name=args.name,
            video_path=args.video,
            mode=args.mode,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "success": res.success,
                        "name": res.record.display_name if res.record else None,
                        "sample_count": res.stored_samples,
                        "collected_raw_samples": res.collected_raw_samples,
                        "frames_processed": res.frames_processed,
                        "elapsed_seconds": round(res.elapsed_seconds, 3),
                        "message": res.message,
                        "resource_cost": res.resource_cost.to_dict() if res.resource_cost else None,
                    }
                )
            )
        else:
            print(res.message)
            _print_resource_cost(res.resource_cost)
        return 0 if res.success else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
