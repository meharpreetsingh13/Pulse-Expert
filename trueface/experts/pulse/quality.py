"""Quality gates. Each check returns None when OK, or a short reason string."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def first_failure(reasons: Iterable[str | None]) -> str | None:
    return next((r for r in reasons if r), None)


def check_face_lost(now: float | None, last_face_t: float | None, max_gap_s: float) -> str | None:
    if now is None:
        return None
    if last_face_t is None:
        return "no face detected"
    gap = now - last_face_t
    return f"face lost for {gap:.1f}s" if gap > max_gap_s else None


def check_data(times: np.ndarray, min_duration_s: float, min_fps: float) -> str | None:
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    if duration < min_duration_s:
        return f"insufficient data ({duration:.1f}s of {min_duration_s:.1f}s)"
    fps = (len(times) - 1) / duration
    return f"frame rate too low ({fps:.1f} fps)" if fps < min_fps else None


def check_skin(n_skin: np.ndarray, min_pixels: float) -> str | None:
    worst = float(np.median(n_skin, axis=0).min())
    return f"too few skin pixels ({worst:.0f})" if worst < min_pixels else None


def check_brightness(luma: np.ndarray, min_luma: float) -> str | None:
    worst = float(np.median(luma, axis=0).min())
    return f"ROI too dark (Y={worst:.0f})" if worst < min_luma else None


def check_clipping(clip: np.ndarray, max_fraction: float) -> str | None:
    worst = float(clip.mean(axis=0).max())
    return f"pixel clipping ({100 * worst:.0f}% saturated)" if worst > max_fraction else None


def motion_magnitude(times: np.ndarray, anchors: np.ndarray, lag_s: float) -> float:
    """Largest mean anchor displacement over any `lag_s` interval (face widths).

    Comparing positions a fixed time apart makes the measure independent of
    frame rate and insensitive to landmark jitter and very slow drift.
    """
    earlier = np.searchsorted(times, times - lag_s)
    disp = np.linalg.norm(anchors - anchors[earlier], axis=-1).mean(axis=-1)
    return float(disp.max())


def check_motion(times: np.ndarray, anchors: np.ndarray, lag_s: float, max_motion: float) -> str | None:
    motion = motion_magnitude(times, anchors, lag_s)
    return f"head motion ({motion:.2f} face widths)" if motion > max_motion else None
