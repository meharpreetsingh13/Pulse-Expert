"""OpenCV drawing helpers for the pulse demo (no matplotlib)."""
from __future__ import annotations

import cv2
import numpy as np

from trueface.experts.pulse import PulseResult

GREEN, RED, YELLOW, WHITE, GREY = (0, 220, 0), (0, 0, 230), (0, 220, 255), (255, 255, 255), (60, 60, 60)
ROI_COLOURS = ((255, 180, 0), (0, 200, 255), (255, 0, 200))
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_polygons(img: np.ndarray, polygons: dict[str, np.ndarray]) -> None:
    for colour, poly in zip(ROI_COLOURS, polygons.values()):
        cv2.polylines(img, [poly], True, colour, 1, cv2.LINE_AA)


def draw_lines(img: np.ndarray, lines: list[tuple[str, tuple]], origin=(10, 22), step=20) -> None:
    x, y = origin
    for i, (text, colour) in enumerate(lines):
        pos = (x, y + i * step)
        cv2.putText(img, text, pos, FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, pos, FONT, 0.5, colour, 1, cv2.LINE_AA)


def result_lines(res: PulseResult, fps: float) -> list[tuple[str, tuple]]:
    bpm = f"{res.bpm:5.1f}" if res.bpm is not None else "  --"
    snr = " ".join(f"{n[0].upper()}:{v:+.1f}" for n, v in res.per_roi_snr_db.items())
    lines = [(f"FPS {fps:4.1f}   BPM {bpm}", WHITE),
             (f"SNR dB  {snr or '--'}", WHITE),
             (f"corr {res.cross_roi_correlation:+.2f}   agree {'yes' if res.bpm_agreement else 'no'}", WHITE)]
    if res.abstain:
        lines.append((f"ABSTAIN: {res.abstain_reason}", YELLOW))
    return lines


def draw_score_bar(img: np.ndarray, score: float, abstain: bool, rect=(10, 100, 200, 16)) -> None:
    x, y, w, h = rect
    colour = YELLOW if abstain else (GREEN if score >= 0.5 else RED)
    cv2.rectangle(img, (x, y), (x + w, y + h), GREY, -1)
    cv2.rectangle(img, (x, y), (x + int(w * np.clip(score, 0, 1)), y + h), colour, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    draw_lines(img, [(f"live {score:.2f}", WHITE)], origin=(x + w + 8, y + h - 3))


def draw_waveform(img: np.ndarray, waveform: np.ndarray, height: int = 80) -> None:
    """Pulse waveform strip along the bottom of the frame."""
    h, w = img.shape[:2]
    top = h - height
    img[top:] = (img[top:] * 0.3).astype(img.dtype)
    if len(waveform) < 2:
        return
    span = max(float(np.abs(waveform).max()), 1e-6)
    xs = np.linspace(0, w - 1, len(waveform))
    ys = top + height / 2 - (waveform / span) * (height / 2 - 4)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    cv2.polylines(img, [pts], False, GREEN, 2, cv2.LINE_AA)


def render(img: np.ndarray, polygons: dict | None, res: PulseResult, fps: float) -> None:
    if polygons:
        draw_polygons(img, polygons)
    draw_lines(img, result_lines(res, fps))
    draw_score_bar(img, res.live_score, res.abstain)
    draw_waveform(img, res.waveform)
