"""Face regions of interest (ROIs) for rPPG.

Builds forehead / cheek polygons from MediaPipe Face Mesh landmark indices,
keeps only skin pixels inside them (YCrCb threshold, eyes / brows / mouth cut
out) and summarises each region per frame as mean R, G, B plus quality stats.

Landmark indices refer to the canonical 468-point Face Mesh topology (the
Tasks FaceLandmarker returns the same 468 points plus 10 iris points).
"left" / "right" are the *subject's* anatomical sides, so the left cheek
appears on the right of a non-mirrored image.

    Region        Indices (perimeter order)
    forehead      109 10 338 297 332 333 299 337 151 108 69 104 103 67
                  (hairline arc down to a line just above the brows)
    right_cheek   116 117 118 119 100 142 203 206 207 187 147 123
                  (below the right eye, beside the nose, above the mouth corner)
    left_cheek    345 346 347 348 329 371 423 426 427 411 376 352
                  (mirror of right_cheek)

Excluded polygons: both eye contours, both brows and the outer lip contour.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np

ROI_LANDMARKS: dict[str, tuple[int, ...]] = {
    "forehead": (109, 10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104, 103, 67),
    "left_cheek": (345, 346, 347, 348, 329, 371, 423, 426, 427, 411, 376, 352),
    "right_cheek": (116, 117, 118, 119, 100, 142, 203, 206, 207, 187, 147, 123),
}
ROI_NAMES: tuple[str, ...] = tuple(ROI_LANDMARKS)

EXCLUDE_LANDMARKS: tuple[tuple[int, ...], ...] = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),
)

# Rigid landmarks (nose, eye corners, forehead) used for head-motion checks.
ANCHOR_LANDMARKS: tuple[int, ...] = (1, 4, 6, 10, 33, 133, 168, 263, 362)

# Chai & Ngan (1999) skin cluster in YCrCb.
SKIN_YCRCB_LOW = (0, 133, 77)
SKIN_YCRCB_HIGH = (255, 173, 127)
CLIP_LEVEL = 250


@dataclass
class FrameSample:
    """Per-frame ROI summary. Arrays carry an extra leading time axis when stacked.

    rgb: (R, 3) mean skin RGB per ROI (NaN when a ROI has no skin pixels)
    luma: (R,) mean Y over the whole polygon
    clip: (R,) fraction of polygon pixels with a channel >= CLIP_LEVEL
    n_skin: (R,) number of skin pixels used
    anchors: (K, 2) rigid landmark positions in face-width units
    """

    t: float | np.ndarray
    rgb: np.ndarray
    luma: np.ndarray
    clip: np.ndarray
    n_skin: np.ndarray
    anchors: np.ndarray

    def to_row(self) -> dict[str, float]:
        row: dict[str, float] = {}
        for i, name in enumerate(ROI_NAMES):
            row.update(_roi_row(self, i, name))
        return row

    @staticmethod
    def columns() -> list[str]:
        return [f"{n}_{k}" for n in ROI_NAMES for k in ("r", "g", "b", "luma", "clip", "n_skin")]


def _roi_row(sample: FrameSample, i: int, name: str) -> dict[str, float]:
    r, g, b = (float(v) for v in sample.rgb[i])
    return {f"{name}_r": r, f"{name}_g": g, f"{name}_b": b,
            f"{name}_luma": float(sample.luma[i]), f"{name}_clip": float(sample.clip[i]),
            f"{name}_n_skin": float(sample.n_skin[i])}


def stack_samples(samples: list[FrameSample]) -> FrameSample:
    """Stack samples along a new leading time axis."""
    return FrameSample(**{f.name: np.stack([getattr(s, f.name) for s in samples]).astype(float)
                          for f in fields(FrameSample)})


def roi_polygons(landmarks: np.ndarray) -> dict[str, np.ndarray]:
    """Integer pixel polygons for each ROI (for extraction and drawing)."""
    return {name: _points(landmarks, idx) for name, idx in ROI_LANDMARKS.items()}


def _points(landmarks: np.ndarray, idx: tuple[int, ...]) -> np.ndarray:
    return np.round(landmarks[list(idx), :2]).astype(np.int32)


def face_anchors(landmarks: np.ndarray) -> np.ndarray:
    """Rigid anchor positions divided by face width (scale-invariant)."""
    width = max(float(np.ptp(landmarks[:, 0])), 1.0)
    return landmarks[list(ANCHOR_LANDMARKS), :2] / width


def extract_sample(frame_bgr: np.ndarray, landmarks: np.ndarray, t: float,
                   skin_low=SKIN_YCRCB_LOW, skin_high=SKIN_YCRCB_HIGH) -> FrameSample:
    """Summarise every ROI of one frame. Only crops of each ROI are processed."""
    exclusions = [_points(landmarks, idx) for idx in EXCLUDE_LANDMARKS]
    stats = [roi_stats(frame_bgr, poly, exclusions, skin_low, skin_high)
             for poly in roi_polygons(landmarks).values()]
    cols = list(zip(*stats))
    return FrameSample(t=float(t), rgb=np.array(cols[0]), luma=np.array(cols[1]),
                       clip=np.array(cols[2]), n_skin=np.array(cols[3]),
                       anchors=face_anchors(landmarks))


def roi_stats(frame_bgr, polygon, exclusions, skin_low, skin_high):
    """Return (mean_rgb, mean_luma, clip_fraction, n_skin) for one polygon."""
    x0, y0, x1, y1 = _bbox(polygon, frame_bgr.shape)
    if x1 <= x0 or y1 <= y0:
        return np.full(3, np.nan), 0.0, 0.0, 0
    crop = frame_bgr[y0:y1, x0:x1]
    region = _region_mask(crop.shape[:2], polygon, exclusions, (x0, y0))
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    skin = cv2.bitwise_and(region, cv2.inRange(ycrcb, skin_low, skin_high))
    return (_mean_rgb(crop, skin), cv2.mean(ycrcb[..., 0], region)[0],
            _clip_fraction(crop, region), cv2.countNonZero(skin))


def _bbox(polygon: np.ndarray, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0 = np.clip(polygon.min(axis=0), 0, [w, h])
    x1, y1 = np.clip(polygon.max(axis=0) + 1, 0, [w, h])
    return int(x0), int(y0), int(x1), int(y1)


def _region_mask(shape, polygon, exclusions, offset) -> np.ndarray:
    off = np.array(offset, dtype=np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon - off], 255)
    cv2.fillPoly(mask, [e - off for e in exclusions], 0)
    return mask


def _mean_rgb(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if cv2.countNonZero(mask) == 0:
        return np.full(3, np.nan)
    b, g, r, _ = cv2.mean(crop, mask)
    return np.array([r, g, b])


def _clip_fraction(crop: np.ndarray, region: np.ndarray) -> float:
    total = cv2.countNonZero(region)
    below = cv2.inRange(crop, (0, 0, 0), (CLIP_LEVEL - 1,) * 3)  # every channel unclipped
    return (total - cv2.countNonZero(cv2.bitwise_and(below, region))) / max(total, 1)
