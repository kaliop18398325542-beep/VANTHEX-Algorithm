"""Deterministic IoU-based online tracking baseline for frame detections.

This is a lightweight association baseline, not ByteTrack/DeepSORT and not a
Kalman filter. It uses constant-velocity box prediction and greedy IoU matching.
"""
from __future__ import annotations

from dataclasses import dataclass

from .nms import Detection, intersection_over_union


@dataclass(frozen=True)
class Track:
    track_id: str
    label: str
    box: tuple[float, float, float, float]
    score: float
    hits: int
    age: int
    missed: int


@dataclass
class _TrackState:
    track_id: str
    label: str
    box: tuple[float, float, float, float]
    velocity: tuple[float, float, float, float]
    score: float
    hits: int = 1
    age: int = 1
    missed: int = 0


def _box_detection(track: _TrackState) -> Detection:
    return Detection(
        track.track_id, track.label, *track.box, track.score
    )


class IoUTracker:
    """Associate detections frame by frame using predicted-box IoU.

    Args:
        iou_threshold: Minimum IoU required to associate a detection.
        max_age: Number of consecutive missed frames before a track is removed.
        min_hits: Minimum matched detections before a track is considered stable
            by downstream callers. Tracks are still returned before confirmation.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        max_age: int = 2,
        min_hits: int = 1,
    ) -> None:
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must be within [0, 1]")
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        self.iou_threshold = float(iou_threshold)
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracks: dict[str, _TrackState] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Clear all tracks and restart deterministic ID allocation."""
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: tuple[Detection, ...] | list[Detection]) -> tuple[Track, ...]:
        """Advance one frame and return live tracks, including temporarily lost ones."""
        current = tuple(detections)
        # Predict one frame ahead with a constant-velocity box model.
        previous_boxes = {key: state.box for key, state in self._tracks.items()}
        for state in self._tracks.values():
            predicted = tuple(a + v for a, v in zip(state.box, state.velocity))
            # Large scale changes can make a coordinate-wise prediction invalid.
            state.box = (
                predicted
                if predicted[2] > predicted[0] and predicted[3] > predicted[1]
                else previous_boxes[state.track_id]
            )

        pairs: list[tuple[float, str, str, int]] = []
        track_ids = sorted(self._tracks)
        for track_id in track_ids:
            state = self._tracks[track_id]
            predicted = _box_detection(state)
            for index, detection in enumerate(current):
                if state.label != detection.label:
                    continue
                overlap = intersection_over_union(predicted, detection)
                if overlap >= self.iou_threshold:
                    pairs.append((-overlap, track_id, detection.detection_id, index))
        pairs.sort()

        matched_tracks: set[str] = set()
        matched_detections: set[int] = set()
        for _, track_id, detection_id, index in pairs:
            if track_id in matched_tracks or index in matched_detections:
                continue
            state = self._tracks[track_id]
            detection = current[index]
            previous_box = previous_boxes[track_id]
            new_box = (detection.x1, detection.y1, detection.x2, detection.y2)
            state.velocity = tuple(new - old for new, old in zip(new_box, previous_box))
            state.box = new_box
            state.score = detection.score
            state.hits += 1
            state.age += 1
            state.missed = 0
            matched_tracks.add(track_id)
            matched_detections.add(index)

        for track_id in list(self._tracks):
            state = self._tracks[track_id]
            if track_id not in matched_tracks:
                state.age += 1
                state.missed += 1
                if state.missed > self.max_age:
                    del self._tracks[track_id]

        for index, detection in enumerate(current):
            if index in matched_detections:
                continue
            track_id = f"track-{self._next_id:06d}"
            self._next_id += 1
            self._tracks[track_id] = _TrackState(
                track_id=track_id,
                label=detection.label,
                box=(detection.x1, detection.y1, detection.x2, detection.y2),
                velocity=(0.0, 0.0, 0.0, 0.0),
                score=detection.score,
            )

        return tuple(
            Track(
                track_id=state.track_id,
                label=state.label,
                box=state.box,
                score=state.score,
                hits=state.hits,
                age=state.age,
                missed=state.missed,
            )
            for _, state in sorted(self._tracks.items())
        )

    def confirmed_tracks(self) -> tuple[Track, ...]:
        """Return tracks whose hit count reached min_hits."""
        return tuple(
            Track(s.track_id, s.label, s.box, s.score, s.hits, s.age, s.missed)
            for _, s in sorted(self._tracks.items())
            if s.hits >= self.min_hits
        )
