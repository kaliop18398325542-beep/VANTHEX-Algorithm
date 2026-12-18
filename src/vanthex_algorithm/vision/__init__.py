"""Vision and video detection post-processing baselines."""

from .nms import Detection, intersection_over_union, non_max_suppression
from .adapters import detection_signals
from .tracking import IoUTracker, Track
from .kalman import KalmanBoxFilter, KalmanIoUTracker

__all__ = ["Detection", "intersection_over_union", "non_max_suppression", "detection_signals", "IoUTracker", "Track", "KalmanBoxFilter", "KalmanIoUTracker"]
