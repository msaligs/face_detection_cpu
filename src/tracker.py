"""Lightweight centroid + IoU tracker and recognition state machine for 1 FPS attendance."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from src.config import QualityConfig, RecognitionConfig, TrackingConfig
from src.detector import DetectedFace
from src.quality import QualityReport, assess_face_quality
from src.recognizer import BaseFaceRecognizer, GalleryMatcher, MatchResult


class TrackState(str, Enum):
    """Recognition lifecycle state for a tracked person."""

    NEW = "NEW"
    UNCERTAIN = "UNCERTAIN"
    CONFIRMED = "CONFIRMED"
    UNKNOWN_COOLDOWN = "UNKNOWN_COOLDOWN"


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

    inter = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1)) * np.maximum(
        0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1)
    )
    area_a = np.maximum(1.0, boxes_a[:, 2:3] * boxes_a[:, 3:4])
    area_b = np.maximum(1.0, boxes_b[:, 2:3] * boxes_b[:, 3:4]).T
    union = area_a + area_b - inter
    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


def _solve_assignment(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """Assign rows to cols minimizing total cost."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], []

    try:
        from scipy.optimize import linear_sum_assignment

        r_ind, c_ind = linear_sum_assignment(cost)
        return r_ind.tolist(), c_ind.tolist()
    except ImportError:
        pass

    if max(n_rows, n_cols) <= 8:
        best_cost = float("inf")
        best_pairs: list[tuple[int, int]] = []
        used_cols: set[int] = set()
        k = min(n_rows, n_cols)

        def dfs(r: int, chosen: list[tuple[int, int]], acc: float) -> None:
            nonlocal best_cost, best_pairs
            if acc >= best_cost:
                return
            if len(chosen) == k:
                best_cost = acc
                best_pairs = list(chosen)
                return
            if r >= n_rows:
                return
            for c in range(n_cols):
                if c not in used_cols:
                    used_cols.add(c)
                    chosen.append((r, c))
                    dfs(r + 1, chosen, acc + float(cost[r, c]))
                    chosen.pop()
                    used_cols.remove(c)
            if (n_rows - r - 1) >= (k - len(chosen)):
                dfs(r + 1, chosen, acc)

        dfs(0, [], 0.0)
        return [p[0] for p in best_pairs], [p[1] for p in best_pairs]

    pairs = sorted(
        ((r, c, float(cost[r, c])) for r in range(n_rows) for c in range(n_cols)),
        key=lambda item: item[2],
    )
    used_r: set[int] = set()
    used_c: set[int] = set()
    out_r: list[int] = []
    out_c: list[int] = []
    for r, c, _ in pairs:
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            out_r.append(r)
            out_c.append(c)
    return out_r, out_c


def _bbox_centroid(bbox: np.ndarray) -> tuple[float, float]:
    return (float(bbox[0] + 0.5 * bbox[2]), float(bbox[1] + 0.5 * bbox[3]))


@dataclass
class FaceTrack:
    """State of a single tracked face across sampled frames."""

    track_id: int
    bbox: np.ndarray
    centroid: tuple[float, float]
    landmarks: np.ndarray
    det_score: float
    raw_row: np.ndarray
    last_seen_ts: float
    velocity: tuple[float, float] = (0.0, 0.0)
    age_frames: int = 1
    hits: int = 1
    missed_frames: int = 0
    matched_current_frame: bool = True

    # Recognition state machine fields
    state: TrackState = TrackState.NEW
    confirmed_gallery_key: str | None = None
    confirmed_similarity: float = 0.0
    last_recognition_ts: float = 0.0
    last_quality_score: float = 0.0
    candidate_history: deque[tuple[str, float, bool]] = field(default_factory=deque)
    uncertain_attempts: int = 0
    unknown_attempts: int = 0
    unknown_samples: list[tuple[np.ndarray, float, np.ndarray]] = field(default_factory=list)
    attendance_marked: bool = False


class CentroidIoUTracker:
    """Lightweight centroid + IoU tracker for 1–5 simultaneous people at ~1 FPS."""

    def __init__(self, config: TrackingConfig | None = None) -> None:
        self.config = config or TrackingConfig()
        self._next_id = 1
        self._tracks: list[FaceTrack] = []

    @property
    def tracks(self) -> list[FaceTrack]:
        return list(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _create_track(self, det: DetectedFace, now_ts: float) -> FaceTrack:
        tid = self._next_id
        self._next_id += 1
        return FaceTrack(
            track_id=tid,
            bbox=det.bbox.copy(),
            centroid=_bbox_centroid(det.bbox),
            landmarks=det.landmarks.copy(),
            det_score=det.score,
            raw_row=det.raw_row.copy(),
            last_seen_ts=now_ts,
        )

    @staticmethod
    def _advance_missed_track(tr: FaceTrack, damping: float) -> None:
        tr.missed_frames += 1
        dx = tr.velocity[0] * damping
        dy = tr.velocity[1] * damping
        tr.bbox[0] += dx
        tr.bbox[1] += dy
        tr.centroid = (tr.centroid[0] + dx, tr.centroid[1] + dy)
        tr.velocity = (tr.velocity[0] * 0.7, tr.velocity[1] * 0.7)

    def update(self, detections: list[DetectedFace], now_ts: float) -> list[FaceTrack]:
        """Associate current frame detections with active tracks."""
        max_missed = max(0, int(self.config.max_missed_frames))
        damping = float(self.config.velocity_damping)

        for tr in self._tracks:
            tr.age_frames += 1
            tr.matched_current_frame = False

        if not self._tracks:
            self._tracks = [self._create_track(d, now_ts) for d in detections]
            return self.tracks

        if not detections:
            kept: list[FaceTrack] = []
            for tr in self._tracks:
                self._advance_missed_track(tr, damping)
                if tr.missed_frames <= max_missed:
                    kept.append(tr)
            self._tracks = kept
            return self.tracks

        pred_boxes = np.empty((len(self._tracks), 4), dtype=np.float32)
        pred_centroids: list[tuple[float, float]] = []
        track_diags: list[float] = []
        for idx, tr in enumerate(self._tracks):
            dx = tr.velocity[0] * damping
            dy = tr.velocity[1] * damping
            pb = tr.bbox.copy()
            pb[0] += dx
            pb[1] += dy
            pred_boxes[idx] = pb
            pred_centroids.append((tr.centroid[0] + dx, tr.centroid[1] + dy))
            track_diags.append(max(1.0, math.hypot(float(tr.bbox[2]), float(tr.bbox[3]))))

        det_boxes = np.vstack([d.bbox for d in detections])
        iou_mat = compute_iou_matrix(pred_boxes, det_boxes)

        n_t, n_d = len(self._tracks), len(detections)
        cost_mat = np.full((n_t, n_d), 10.0, dtype=np.float32)
        valid_mask = np.zeros((n_t, n_d), dtype=bool)

        max_dist = max(0.1, float(self.config.max_centroid_distance))
        iou_thresh = float(self.config.iou_threshold)
        w_iou = float(self.config.iou_weight)
        w_dist = float(self.config.distance_weight)

        for r in range(n_t):
            pcx, pcy = pred_centroids[r]
            tdiag = track_diags[r]
            for c in range(n_d):
                det = detections[c]
                dcx, dcy = _bbox_centroid(det.bbox)
                ddiag = max(1.0, math.hypot(float(det.bbox[2]), float(det.bbox[3])))
                dist_norm = math.hypot(dcx - pcx, dcy - pcy) / max(tdiag, ddiag, 1.0)
                iou = float(iou_mat[r, c])
                size_ratio = min(tdiag, ddiag) / max(tdiag, ddiag)

                if iou >= iou_thresh or (dist_norm <= max_dist and size_ratio >= 0.45):
                    dist_sim = max(0.0, 1.0 - (dist_norm / max_dist))
                    cost_mat[r, c] = 1.0 - (w_iou * iou + w_dist * dist_sim)
                    valid_mask[r, c] = True

        row_ind, col_ind = _solve_assignment(cost_mat)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if not valid_mask[r, c]:
                continue
            tr = self._tracks[r]
            det = detections[c]
            new_cx, new_cy = _bbox_centroid(det.bbox)
            dt_frames = max(1, tr.missed_frames + 1)
            inst_vx = (new_cx - tr.centroid[0]) / float(dt_frames)
            inst_vy = (new_cy - tr.centroid[1]) / float(dt_frames)
            if tr.hits <= 1:
                tr.velocity = (inst_vx, inst_vy)
            else:
                tr.velocity = (
                    0.5 * inst_vx + 0.5 * tr.velocity[0],
                    0.5 * inst_vy + 0.5 * tr.velocity[1],
                )
            tr.bbox = det.bbox.copy()
            tr.centroid = (new_cx, new_cy)
            tr.landmarks = det.landmarks.copy()
            tr.det_score = det.score
            tr.raw_row = det.raw_row.copy()
            tr.last_seen_ts = now_ts
            tr.hits += 1
            tr.missed_frames = 0
            tr.matched_current_frame = True
            matched_tracks.add(r)
            matched_dets.add(c)

        surviving: list[FaceTrack] = []
        for idx, tr in enumerate(self._tracks):
            if idx in matched_tracks:
                surviving.append(tr)
            else:
                self._advance_missed_track(tr, damping)
                if tr.missed_frames <= max_missed:
                    surviving.append(tr)

        for idx, det in enumerate(detections):
            if idx not in matched_dets:
                surviving.append(self._create_track(det, now_ts))

        self._tracks = surviving
        return self.tracks


@dataclass(slots=True)
class TrackStepResult:
    """Outcome of evaluating one track on the current frame."""

    ran_recognition: bool
    quality: QualityReport | None
    match: MatchResult | None
    state: TrackState
    ready_to_register_new: bool = False


class TrackRecognitionController:
    """State machine minimizing recognizer invocations across active face tracks."""

    def __init__(
        self,
        recognizer: BaseFaceRecognizer,
        matcher: GalleryMatcher,
        rec_config: RecognitionConfig,
        quality_config: QualityConfig,
    ) -> None:
        self.recognizer = recognizer
        self.matcher = matcher
        self.rec_config = rec_config
        self.quality_config = quality_config

    def evaluate_track(
        self,
        track: FaceTrack,
        frame: np.ndarray,
        now_ts: float,
    ) -> TrackStepResult:
        """Evaluate whether `track` needs recognition and update its state."""
        if not track.matched_current_frame:
            return TrackStepResult(False, None, None, track.state)

        # 1. Cached identity fast path
        if track.state == TrackState.CONFIRMED:
            reverify = float(self.rec_config.reverify_interval_seconds)
            if reverify <= 0.0 or (now_ts - track.last_recognition_ts) < reverify:
                return TrackStepResult(False, None, None, track.state)

        # 2. Fast quality check on face crop
        det = DetectedFace(
            bbox=track.bbox,
            landmarks=track.landmarks,
            score=track.det_score,
            raw_row=track.raw_row,
        )
        quality = assess_face_quality(frame, det, self.quality_config)

        # 3. Cooldown gate for unknown faces
        was_cooldown = track.state == TrackState.UNKNOWN_COOLDOWN
        if was_cooldown:
            elapsed = now_ts - track.last_recognition_ts
            cooldown_expired = elapsed >= float(self.rec_config.unknown_retry_cooldown)
            quality_improved = (
                quality.acceptable
                and (quality.quality_score - track.last_quality_score)
                >= float(self.rec_config.quality_improvement_margin)
            )
            if not (cooldown_expired or quality_improved):
                return TrackStepResult(False, quality, None, track.state)

        if not quality.acceptable:
            return TrackStepResult(False, quality, None, track.state)

        # 4. Run recognizer + gallery match
        aligned, emb = self.recognizer.extract_embedding(frame, track.raw_row)
        match = self.matcher.match(
            emb,
            threshold=self.rec_config.similarity_threshold,
            top_k=self.rec_config.top_k_embeddings,
            margin=self.rec_config.margin_threshold,
        )
        track.last_recognition_ts = now_ts
        track.last_quality_score = quality.quality_score

        # 5. Strong immediate confirmation
        strong_thresh = max(
            float(self.rec_config.similarity_threshold),
            float(self.rec_config.strong_threshold),
        )
        if match.is_known and match.similarity >= strong_thresh:
            track.state = TrackState.CONFIRMED
            track.confirmed_gallery_key = match.name
            track.confirmed_similarity = float(match.similarity)
            track.uncertain_attempts = 0
            track.unknown_attempts = 0
            track.unknown_samples.clear()
            track.candidate_history.clear()
            return TrackStepResult(True, quality, match, track.state)

        # 6. Borderline temporal confirmation
        is_borderline = match.is_known or (
            match.best_candidate != "UNKNOWN"
            and match.best_score >= float(self.rec_config.similarity_threshold)
        )
        if is_borderline:
            window = max(1, int(self.rec_config.confirm_window))
            if track.candidate_history.maxlen != window:
                track.candidate_history = deque(track.candidate_history, maxlen=window)
            track.candidate_history.append(
                (match.best_candidate, float(match.best_score), bool(match.is_known))
            )
            track.uncertain_attempts += 1
            track.unknown_attempts = 0

            scores_by_name: dict[str, list[float]] = defaultdict(list)
            for cand_name, cand_score, cand_known in track.candidate_history:
                if cand_known or cand_score >= float(self.rec_config.similarity_threshold):
                    scores_by_name[cand_name].append(cand_score)

            if scores_by_name:
                top_name, top_scores = max(
                    scores_by_name.items(),
                    key=lambda kv: (len(kv[1]), float(np.mean(kv[1]))),
                )
                mean_sim = float(np.mean(top_scores))
                if (
                    len(top_scores) >= max(1, int(self.rec_config.confirm_hits))
                    and mean_sim >= float(self.rec_config.similarity_threshold)
                ):
                    track.state = TrackState.CONFIRMED
                    track.confirmed_gallery_key = top_name
                    track.confirmed_similarity = mean_sim
                    track.uncertain_attempts = 0
                    track.unknown_attempts = 0
                    track.unknown_samples.clear()
                    track.candidate_history.clear()
                    return TrackStepResult(True, quality, match, track.state)

            if track.uncertain_attempts >= window:
                track.state = TrackState.UNKNOWN_COOLDOWN
                track.uncertain_attempts = 0
                track.candidate_history.clear()
            else:
                track.state = TrackState.UNCERTAIN
            return TrackStepResult(True, quality, match, track.state)

        # 7. Unknown face handling
        if was_cooldown:
            track.state = TrackState.UNKNOWN_COOLDOWN
            return TrackStepResult(True, quality, match, track.state)

        track.unknown_attempts += 1
        track.unknown_samples.append((emb, quality.quality_score, aligned))
        need_unknown = max(1, int(self.rec_config.unknown_confirm_frames))

        if track.unknown_attempts >= need_unknown:
            if self.rec_config.auto_register_new_person:
                return TrackStepResult(
                    True, quality, match, track.state, ready_to_register_new=True
                )
            track.state = TrackState.UNKNOWN_COOLDOWN
            track.unknown_attempts = 0
            track.uncertain_attempts = 0
            track.unknown_samples.clear()
            track.candidate_history.clear()
            return TrackStepResult(True, quality, match, track.state)

        track.state = TrackState.UNCERTAIN
        return TrackStepResult(True, quality, match, track.state)
