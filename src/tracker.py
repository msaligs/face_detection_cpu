"""Multi-face Lucas-Kanade optical-flow tracker and Hungarian IoU detector matcher."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.detector import DetectedFace
from src.recognizer import MatchResult
from src.stabilizer import IdentityStabilizer


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes_a (N, 4) and boxes_b (M, 4) in [x, y, w, h]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1 = boxes_a[:, 0:1]
    ay1 = boxes_a[:, 1:2]
    ax2 = ax1 + boxes_a[:, 2:3]
    ay2 = ay1 + boxes_a[:, 3:4]

    bx1 = boxes_b[:, 0:1].T
    by1 = boxes_b[:, 1:2].T
    bx2 = bx1 + boxes_b[:, 2:3].T
    by2 = by1 + boxes_b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, boxes_a[:, 2:3] * boxes_a[:, 3:4])
    area_b = np.maximum(1.0, boxes_b[:, 2:3] * boxes_b[:, 3:4]).T
    union = area_a + area_b - inter
    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


def _sample_track_points(bbox: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Build 14 tracking points (5 landmarks + 3x3 interior grid) in shape (14, 2)."""
    x, y, w, h = bbox
    xs = np.linspace(x + 0.2 * w, x + 0.8 * w, 3, dtype=np.float32)
    ys = np.linspace(y + 0.2 * h, y + 0.8 * h, 3, dtype=np.float32)
    grid = np.array([[gx, gy] for gy in ys for gx in xs], dtype=np.float32)
    return np.vstack([landmarks.astype(np.float32), grid])


@dataclass
class FaceTrack:
    """State for a single tracked face across detection and tracking frames."""

    track_id: int
    bbox: np.ndarray  # [x, y, w, h] float32
    landmarks: np.ndarray  # (5, 2) float32
    det_score: float
    raw_row: np.ndarray  # (15,) float32
    points: np.ndarray  # (14, 2) float32
    stabilizer: IdentityStabilizer
    missed_detections: int = 0
    frames_since_embed: int = 999
    last_embed_box_size: float = 0.0
    last_match: MatchResult | None = None
    confirmed_name: str = "UNKNOWN"
    confirmed_similarity: float = 0.0
    is_known: bool = False
    _velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))

    def needs_embedding(self, re_embed_interval: int) -> bool:
        """Decide whether SFace embedding extraction is needed for this track now."""
        if self.last_match is None:
            return True
        # Always re-check UNKNOWN tracks on detection frames so new/turning faces resolve fast
        if not self.is_known:
            return True
        if self.frames_since_embed >= re_embed_interval:
            return True
        cur_size = float(min(self.bbox[2], self.bbox[3]))
        if self.last_embed_box_size > 1.0:
            rel_change = abs(cur_size - self.last_embed_box_size) / self.last_embed_box_size
            if rel_change > 0.20:
                return True
        return False


class MultiFaceTracker:
    """Manages active face tracks using batched LK optical flow + YuNet association."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed: int = 6,
        stabilizer_window: int = 7,
        confirm_frames: int = 2,
        hysteresis_margin: float = 0.04,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.stabilizer_window = int(stabilizer_window)
        self.confirm_frames = int(confirm_frames)
        self.hysteresis_margin = float(hysteresis_margin)

        self._next_id = 1
        self._tracks: list[FaceTrack] = []
        self._prev_gray: np.ndarray | None = None

    @property
    def tracks(self) -> list[FaceTrack]:
        return list(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._prev_gray = None
        self._next_id = 1

    def update_stabilizer_params(
        self, window_size: int, confirm_frames: int, hysteresis_margin: float
    ) -> None:
        self.stabilizer_window = int(window_size)
        self.confirm_frames = int(confirm_frames)
        self.hysteresis_margin = float(hysteresis_margin)
        for tr in self._tracks:
            tr.stabilizer.window_size = self.stabilizer_window
            tr.stabilizer.confirm_frames = self.confirm_frames
            tr.stabilizer.hysteresis_margin = self.hysteresis_margin

    def _create_track(self, det: DetectedFace) -> FaceTrack:
        tid = self._next_id
        self._next_id += 1
        tr = FaceTrack(
            track_id=tid,
            bbox=det.bbox.copy(),
            landmarks=det.landmarks.copy(),
            det_score=det.score,
            raw_row=det.raw_row.copy(),
            points=_sample_track_points(det.bbox, det.landmarks),
            stabilizer=IdentityStabilizer(
                window_size=self.stabilizer_window,
                confirm_frames=self.confirm_frames,
                hysteresis_margin=self.hysteresis_margin,
            ),
        )
        return tr

    def track_only(self, frame_gray: np.ndarray) -> list[FaceTrack]:
        """Advance all active tracks by one intermediate frame via batched LK optical flow."""
        if not self._tracks or self._prev_gray is None:
            self._prev_gray = frame_gray
            return self.tracks

        h, w = frame_gray.shape[:2]
        # Stack all track points for a single OpenCV call
        counts = [len(tr.points) for tr in self._tracks]
        pts_prev = np.vstack([tr.points for tr in self._tracks]).reshape(-1, 1, 2)

        pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            frame_gray,
            pts_prev,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        offset = 0
        surviving: list[FaceTrack] = []
        for tr, cnt in zip(self._tracks, counts):
            p0 = pts_prev[offset : offset + cnt, 0, :]
            p1 = pts_next[offset : offset + cnt, 0, :]
            st = status[offset : offset + cnt, 0].astype(bool)
            offset += cnt

            tr.frames_since_embed += 1
            if np.sum(st) >= 5:
                good0 = p0[st]
                good1 = p1[st]
                deltas = good1 - good0
                dx = float(np.median(deltas[:, 0]))
                dy = float(np.median(deltas[:, 1]))

                # Estimate mild scale factor from point spread around centroid
                c0 = np.median(good0, axis=0)
                c1 = np.median(good1, axis=0)
                r0 = np.median(np.linalg.norm(good0 - c0, axis=1))
                r1 = np.median(np.linalg.norm(good1 - c1, axis=1))
                scale = float(np.clip(r1 / max(r0, 1e-3), 0.90, 1.10)) if r0 > 4.0 else 1.0

                cx = tr.bbox[0] + tr.bbox[2] * 0.5 + dx
                cy = tr.bbox[1] + tr.bbox[3] * 0.5 + dy
                nw = float(np.clip(tr.bbox[2] * scale, 24.0, float(w)))
                nh = float(np.clip(tr.bbox[3] * scale, 24.0, float(h)))
                nx = float(np.clip(cx - nw * 0.5, 0.0, max(0.0, w - nw)))
                ny = float(np.clip(cy - nh * 0.5, 0.0, max(0.0, h - nh)))

                tr.bbox = np.array([nx, ny, nw, nh], dtype=np.float32)
                tr.landmarks = tr.landmarks + np.array([dx, dy], dtype=np.float32)
                tr.points = good1 if len(good1) == cnt else _sample_track_points(tr.bbox, tr.landmarks)
                tr._velocity = np.array([dx, dy], dtype=np.float32)
                surviving.append(tr)
            else:
                # Fallback constant-velocity shift
                nx = float(np.clip(tr.bbox[0] + tr._velocity[0], 0.0, max(0.0, w - tr.bbox[2])))
                ny = float(np.clip(tr.bbox[1] + tr._velocity[1], 0.0, max(0.0, h - tr.bbox[3])))
                tr.bbox[0], tr.bbox[1] = nx, ny
                tr.points = _sample_track_points(tr.bbox, tr.landmarks)
                surviving.append(tr)

        self._tracks = surviving
        self._prev_gray = frame_gray
        return self.tracks

    def update_with_detections(
        self, frame_gray: np.ndarray, detections: list[DetectedFace]
    ) -> list[FaceTrack]:
        """Associate YuNet detections with active tracks using Hungarian IoU matching."""
        for tr in self._tracks:
            tr.frames_since_embed += 1

        if not self._tracks:
            self._tracks = [self._create_track(d) for d in detections]
            self._prev_gray = frame_gray
            return self.tracks

        if not detections:
            kept: list[FaceTrack] = []
            for tr in self._tracks:
                tr.missed_detections += 1
                if tr.missed_detections <= self.max_missed:
                    kept.append(tr)
            self._tracks = kept
            self._prev_gray = frame_gray
            return self.tracks

        track_boxes = np.vstack([tr.bbox for tr in self._tracks])
        det_boxes = np.vstack([d.bbox for d in detections])
        iou_mat = compute_iou_matrix(track_boxes, det_boxes)

        # Hungarian assignment minimizing (1 - IoU)
        row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self.iou_threshold:
                tr = self._tracks[r]
                det = detections[c]
                tr.bbox = det.bbox.copy()
                tr.landmarks = det.landmarks.copy()
                tr.det_score = det.score
                tr.raw_row = det.raw_row.copy()
                tr.points = _sample_track_points(det.bbox, det.landmarks)
                tr.missed_detections = 0
                matched_tracks.add(r)
                matched_dets.add(c)

        surviving: list[FaceTrack] = []
        for idx, tr in enumerate(self._tracks):
            if idx in matched_tracks:
                surviving.append(tr)
            else:
                tr.missed_detections += 1
                if tr.missed_detections <= self.max_missed:
                    surviving.append(tr)

        for idx, det in enumerate(detections):
            if idx not in matched_dets:
                surviving.append(self._create_track(det))

        self._tracks = surviving
        self._prev_gray = frame_gray
        return self.tracks
