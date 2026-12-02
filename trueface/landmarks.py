"""Face landmarks via the MediaPipe Tasks FaceLandmarker (VIDEO mode).

Kept outside the experts so they stay independent of the detector.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


class FaceLandmarkSource:
    """Returns (478, 2) pixel landmarks for the first face, or None."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing: run `python scripts/get_model.py`")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> np.ndarray | None:
        ms = max(int(timestamp_s * 1000), self._last_ms + 1)  # must strictly increase
        self._last_ms = ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        faces = self._landmarker.detect_for_video(image, ms).face_landmarks
        if not faces:
            return None
        h, w = frame_bgr.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in faces[0]], dtype=np.float32)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
