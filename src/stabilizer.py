"""Temporal identity stabilization to eliminate frame-to-frame recognition flicker."""

from __future__ import annotations

from collections import defaultdict, deque

from src.recognizer import MatchResult


class IdentityStabilizer:
    """Sliding-window weighted voter with hysteresis for a single tracked face."""

    def __init__(
        self,
        window_size: int = 7,
        confirm_frames: int = 2,
        hysteresis_margin: float = 0.04,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.confirm_frames = max(1, int(confirm_frames))
        self.hysteresis_margin = float(hysteresis_margin)

        self._history: deque[tuple[str, float, str, float]] = deque(
            maxlen=self.window_size
        )
        self._ema_scores: dict[str, float] = {}
        self.confirmed_name: str = "UNKNOWN"
        self.confirmed_similarity: float = 0.0
        self.is_known: bool = False

    def update(self, match: MatchResult, threshold: float) -> tuple[str, float, bool]:
        """Incorporate a new MatchResult and return stabilized (name, similarity, is_known)."""
        # Decay existing EMAs gently and update active candidate
        for key in list(self._ema_scores):
            self._ema_scores[key] *= 0.85
        if match.best_candidate != "UNKNOWN":
            prev = self._ema_scores.get(match.best_candidate, match.best_score)
            self._ema_scores[match.best_candidate] = (
                0.5 * match.best_score + 0.5 * prev
            )

        self._history.append(
            (match.name, match.similarity, match.best_candidate, match.best_score)
        )

        # Weighted votes across window (newer entries carry higher weight)
        weights: dict[str, float] = defaultdict(float)
        total_weight = 0.0
        for idx, (pred_name, _, _, _) in enumerate(self._history, start=1):
            w = float(idx)
            weights[pred_name] += w
            total_weight += w

        if self.confirmed_name == "UNKNOWN":
            # Immediate high-confidence lock or confirm_frames consistent hits
            if match.is_known and match.similarity >= (threshold + 0.10):
                self.confirmed_name = match.name
                self.confirmed_similarity = match.similarity
                self.is_known = True
            else:
                recent = list(self._history)[-min(len(self._history), self.confirm_frames + 1) :]
                counts: dict[str, int] = defaultdict(int)
                for pred_name, _, _, _ in recent:
                    if pred_name != "UNKNOWN":
                        counts[pred_name] += 1
                if counts:
                    top_name, top_count = max(counts.items(), key=lambda kv: kv[1])
                    if top_count >= self.confirm_frames:
                        self.confirmed_name = top_name
                        self.confirmed_similarity = self._ema_scores.get(
                            top_name, match.best_score
                        )
                        self.is_known = True
        else:
            current = self.confirmed_name
            # Check if another known identity has strongly taken over
            recent_tail = list(self._history)[-self.confirm_frames :]
            if (
                len(recent_tail) >= self.confirm_frames
                and all(r[0] != "UNKNOWN" and r[0] != current for r in recent_tail)
                and len({r[0] for r in recent_tail}) == 1
            ):
                new_name = recent_tail[-1][0]
                self.confirmed_name = new_name
                self.confirmed_similarity = self._ema_scores.get(
                    new_name, match.best_score
                )
                self.is_known = True
            else:
                # Apply hysteresis before dropping back to UNKNOWN
                soft_floor = threshold - self.hysteresis_margin
                current_still_plausible = (
                    match.best_candidate == current and match.best_score >= soft_floor
                )
                unknown_ratio = weights.get("UNKNOWN", 0.0) / max(total_weight, 1e-6)
                tail_unknown = len(recent_tail) >= min(2, self.confirm_frames) and all(
                    r[0] == "UNKNOWN" and r[3] < soft_floor for r in recent_tail[-2:]
                )
                if not current_still_plausible and unknown_ratio >= 0.65 and tail_unknown:
                    self.confirmed_name = "UNKNOWN"
                    self.confirmed_similarity = match.best_score
                    self.is_known = False
                else:
                    self.confirmed_similarity = self._ema_scores.get(
                        current, match.best_score
                    )
                    self.is_known = True

        if not self.is_known:
            self.confirmed_similarity = match.best_score

        return self.confirmed_name, float(self.confirmed_similarity), self.is_known
