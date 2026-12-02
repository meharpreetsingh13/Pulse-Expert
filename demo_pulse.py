"""Live rPPG pulse-expert demo.

    python demo_pulse.py                       # webcam 0
    python demo_pulse.py --video clip.mp4      # same pipeline on a file
    python demo_pulse.py --record out.csv      # log samples + results for calibration

Keys: q quit, r reset buffer.
"""
from __future__ import annotations

import argparse
import csv
import time

import cv2

from trueface.experts.pulse import PulseExpert, PulseResult
from trueface.experts.pulse.roi import FrameSample, roi_polygons
from trueface.landmarks import DEFAULT_MODEL, FaceLandmarkSource
from trueface.overlay import render

WINDOW = "TrueFace pulse expert"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", help="video file instead of the webcam")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--record", help="CSV file to log samples and results")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="face_landmarker.task path")
    return p.parse_args()


class FrameClock:
    """Timestamps: wall clock for webcams, container timestamps for files."""

    def __init__(self, cap: cv2.VideoCapture, is_file: bool):
        self._cap, self._is_file = cap, is_file
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._start = time.perf_counter()
        self._last = -1.0

    def now(self) -> float:
        t = self._file_time() if self._is_file else time.perf_counter() - self._start
        self._last = t
        return t

    def _file_time(self) -> float:
        t = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return t if t > self._last else self._last + 1.0 / self._fps


class CsvRecorder:
    """One row per frame: timestamp, ROI means (blank when no face), every result field.

    The waveform column is only filled on rows where a new analysis was produced.
    """

    def __init__(self, path: str):
        self._file = open(path, "w", newline="", encoding="utf-8")
        cols = ["t", "face"] + FrameSample.columns() + PulseResult.columns()
        self._writer = csv.DictWriter(self._file, fieldnames=cols)
        self._writer.writeheader()
        self._last_result_t = None

    def write(self, t: float, sample: FrameSample | None, res: PulseResult) -> None:
        row = {"t": t, "face": int(sample is not None)}
        row.update(sample.to_row() if sample is not None else {})
        row.update(res.to_row())
        if res.timestamp_s == self._last_result_t:
            row["waveform"] = ""
        self._last_result_t = res.timestamp_s
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()


class FpsMeter:
    def __init__(self, alpha: float = 0.1):
        self.alpha, self.fps, self._last = alpha, 0.0, None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            self.fps += self.alpha * (1.0 / max(now - self._last, 1e-6) - self.fps)
        self._last = now
        return self.fps


def process_frame(frame, t, source, expert, recorder) -> tuple[dict | None, PulseResult]:
    landmarks = source.detect(frame, t)
    expert.update(frame, landmarks, t)
    res = expert.result()
    if recorder:
        recorder.write(t, expert.last_sample if landmarks is not None else None, res)
    return (roi_polygons(landmarks) if landmarks is not None else None), res


def handle_key(expert: PulseExpert) -> bool:
    """Return False when the user asked to quit."""
    key = cv2.waitKey(1) & 0xFF
    if key == ord("r"):
        expert.reset()
    return key != ord("q")


def open_capture(args: argparse.Namespace) -> cv2.VideoCapture:
    source = args.video or args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source {source!r}")
    return cap


def run(args: argparse.Namespace) -> None:
    cap = open_capture(args)
    clock, expert, fps = FrameClock(cap, bool(args.video)), PulseExpert(), FpsMeter()
    recorder = CsvRecorder(args.record) if args.record else None
    try:
        with FaceLandmarkSource(args.model) as source:
            _loop(cap, clock, source, expert, recorder, fps)
    finally:
        _cleanup(cap, recorder)


def _cleanup(cap: cv2.VideoCapture, recorder: CsvRecorder | None) -> None:
    cap.release()
    cv2.destroyAllWindows()
    if recorder:
        recorder.close()


def _loop(cap, clock, source, expert, recorder, fps) -> None:
    keep_going = True
    while keep_going:
        ok, frame = cap.read()
        if not ok:
            break
        polygons, res = process_frame(frame, clock.now(), source, expert, recorder)
        render(frame, polygons, res, fps.tick())
        cv2.imshow(WINDOW, frame)
        keep_going = handle_key(expert)


if __name__ == "__main__":
    run(parse_args())
