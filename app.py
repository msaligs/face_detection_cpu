"""CLI and FastAPI launcher for local CPU-only face recognition."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from src.config import AppConfig
from src.service import FaceService


def _result_to_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)


def _str_to_bool(val: str) -> bool:
    lower = val.strip().lower()
    if lower in ("1", "true", "yes", "on"):
        return True
    if lower in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got '{val}'")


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
        aliases=["enroll-camera", "enroll-webcam"],
        help="Open camera, record video, close camera, and enroll user",
    )
    p_cam.add_argument("--full-name", "--name", dest="full_name", required=True, help="Full name")
    p_cam.add_argument("--email", required=True, help="Email address")
    p_cam.add_argument("--phone", required=True, help="Phone number")
    p_cam.add_argument("--status", type=_str_to_bool, default=True, help="User active status (true/false)")
    p_cam.add_argument("--face-status", type=_str_to_bool, default=True, help="Face status (true/false)")
    p_cam.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Camera recording seconds (default: 6.0)",
    )
    p_cam.add_argument("--camera", type=int, default=None, help="Camera index (default: 0)")
    p_cam.add_argument("--mode", choices=["replace", "append"], default="replace")
    p_cam.add_argument("--json", action="store_true", help="Output JSON result")

    p_vid = sub.add_parser("enroll-video", help="Enroll a user from a local video file")
    p_vid.add_argument("--full-name", "--name", dest="full_name", required=True, help="Full name")
    p_vid.add_argument("--email", required=True, help="Email address")
    p_vid.add_argument("--phone", required=True, help="Phone number")
    p_vid.add_argument("--status", type=_str_to_bool, default=True, help="User active status (true/false)")
    p_vid.add_argument("--face-status", type=_str_to_bool, default=True, help="Face status (true/false)")
    p_vid.add_argument("--video", required=True, help="Path to local video file")
    p_vid.add_argument("--mode", choices=["replace", "append"], default="replace")
    p_vid.add_argument("--json", action="store_true", help="Output JSON result")

    p_list = sub.add_parser("list", help="List enrolled users")
    p_list.add_argument("--json", action="store_true", help="Output JSON result")

    p_logs = sub.add_parser("auth-logs", help="List past authentication records")
    p_logs.add_argument("--person", default=None, help="Filter by person fullName")
    p_logs.add_argument("--date", default=None, help="Filter by exact date (YYYY-MM-DD)")
    p_logs.add_argument("--date-from", default=None, help="Start date (YYYY-MM-DD)")
    p_logs.add_argument("--date-to", default=None, help="End date (YYYY-MM-DD)")
    p_logs.add_argument("--time-from", default=None, help="Start time (HH:MM or HH:MM:SS)")
    p_logs.add_argument("--time-to", default=None, help="End time (HH:MM or HH:MM:SS)")
    p_logs.add_argument("--limit", type=int, default=50, help="Max records to display")
    p_logs.add_argument("--json", action="store_true", help="Output JSON result")

    p_del = sub.add_parser("delete", help="Delete an enrolled user by name/email (if enabled)")
    p_del.add_argument("--name", required=True, help="User fullName or email to delete")

    p_srv = sub.add_parser("serve", help="Run the FastAPI HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port")
    p_srv.add_argument(
        "--allowed-origins",
        default=None,
        help="Comma-separated allowed website origins for CORS",
    )

    args = parser.parse_args(argv)

    if args.command == "serve":
        if args.allowed_origins:
            os.environ["ALLOWED_ORIGINS"] = args.allowed_origins
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
        return 0

    config = AppConfig()
    service = FaceService(config=config)

    if args.command == "list":
        records = service.list_identities()
        if args.json:
            print(
                _result_to_json(
                    {
                        "count": len(records),
                        "users": [
                            {
                                "id": r.id,
                                "fullName": r.fullName,
                                "email": r.email,
                                "phone": r.phone,
                                "status": r.status,
                                "faceStatus": r.faceStatus,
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
            print("No users enrolled.")
        for rec in records:
            print(
                f"[{rec.id}] {rec.fullName} | email={rec.email or '-'} | phone={rec.phone or '-'} "
                f"| status={rec.status} | faceStatus={rec.faceStatus} "
                f"| samples={rec.sample_count} | quality={rec.avg_quality:.2f}"
            )
        return 0

    if args.command == "auth-logs":
        logs = service.list_authentications(
            person=args.person,
            date=args.date,
            date_from=args.date_from,
            date_to=args.date_to,
            time_from=args.time_from,
            time_to=args.time_to,
            limit=args.limit,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "count": len(logs),
                        "records": [
                            {
                                "id": r.id,
                                "user_id": r.user_id,
                                "fullName": r.fullName,
                                "authenticated": r.authenticated,
                                "status": r.status,
                                "code": r.code,
                                "similarity": round(r.similarity, 4),
                                "source_type": r.source_type,
                                "auth_date": r.auth_date,
                                "auth_time": r.auth_time,
                                "authenticated_at": r.authenticated_at,
                                "message": r.message,
                            }
                            for r in logs
                        ],
                    }
                )
            )
            return 0
        if not logs:
            print("No authentication records found.")
        for log in logs:
            print(
                f"[{log.id}] {log.auth_date} {log.auth_time} | {log.fullName or 'UNKNOWN'} "
                f"| auth={log.authenticated} | sim={log.similarity:.2f} | {log.source_type}"
            )
        return 0

    if args.command == "delete":
        try:
            ok = service.delete_identity(args.name)
        except PermissionError as exc:
            print(str(exc))
            return 1
        print(f"Deleted '{args.name}'" if ok else f"User '{args.name}' not found.")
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
                        "authenticated": res.success,
                        "status": res.status,
                        "code": res.code,
                        "name": res.name,
                        "similarity": round(res.similarity, 4),
                        "max_similarity": round(res.max_similarity, 4),
                        "auth_date": res.auth_date,
                        "auth_time": res.auth_time,
                        "message": res.message,
                    }
                )
            )
        else:
            print(res.message)
        return 0 if res.success else 1

    if args.command in ("enroll", "enroll-camera", "enroll-webcam"):
        res = service.enroll_from_camera(
            name=args.full_name,
            email=args.email,
            phone=args.phone,
            status=args.status,
            faceStatus=args.face_status,
            duration_seconds=args.duration,
            camera_index=args.camera,
            mode=args.mode,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "success": res.success,
                        "status": res.status,
                        "code": res.code,
                        "fullName": res.record.fullName if res.record else None,
                        "email": res.record.email if res.record else None,
                        "phone": res.record.phone if res.record else None,
                        "user_status": res.record.status if res.record else None,
                        "faceStatus": res.record.faceStatus if res.record else None,
                        "sample_count": res.stored_samples,
                        "matched_existing": res.matched_existing,
                        "kept_existing": res.kept_existing,
                        "confidence": round(res.confidence, 4),
                        "message": res.message,
                    }
                )
            )
        else:
            print(res.message)
        return 0 if res.success else 1

    if args.command == "enroll-video":
        res = service.enroll_from_video(
            name=args.full_name,
            video_path=args.video,
            email=args.email,
            phone=args.phone,
            status=args.status,
            faceStatus=args.face_status,
            mode=args.mode,
        )
        if args.json:
            print(
                _result_to_json(
                    {
                        "success": res.success,
                        "status": res.status,
                        "code": res.code,
                        "fullName": res.record.fullName if res.record else None,
                        "email": res.record.email if res.record else None,
                        "phone": res.record.phone if res.record else None,
                        "user_status": res.record.status if res.record else None,
                        "faceStatus": res.record.faceStatus if res.record else None,
                        "sample_count": res.stored_samples,
                        "matched_existing": res.matched_existing,
                        "kept_existing": res.kept_existing,
                        "confidence": round(res.confidence, 4),
                        "message": res.message,
                    }
                )
            )
        else:
            print(res.message)
        return 0 if res.success else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
