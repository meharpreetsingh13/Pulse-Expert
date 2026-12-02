"""Fit live_score weights from demo_pulse.py --record CSVs.

    python scripts/calibrate.py --live me1.csv me2.csv --spoof print1.csv print2.csv

Uses rows where a fresh, non-abstaining analysis was produced, takes the same
three features live_score uses (clipped median SNR, mean correlation, BPM
agreement) and fits the four logistic parameters with Newton's method plus a
small ridge penalty. Paste the printed values into PulseConfig.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trueface.experts.pulse import PulseConfig  # noqa: E402
from trueface.experts.pulse.roi import ROI_NAMES  # noqa: E402


def features(path: str, cfg: PulseConfig) -> np.ndarray:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["waveform"] and r["abstain"] == "0"]
    return np.array([_row_features(r, cfg) for r in rows]).reshape(-1, 3)


def _row_features(row: dict, cfg: PulseConfig) -> list[float]:
    snr = np.median([float(row[f"snr_{n}"]) for n in ROI_NAMES])
    return [float(np.clip(snr, *cfg.snr_clip_db)), float(row["corr_mean"]), float(row["bpm_agreement"])]


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-2, iters: int = 50) -> np.ndarray:
    a = np.column_stack([x, np.ones(len(x))])
    w = np.zeros(a.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-a @ w))
        hessian = a.T @ (a * (p * (1 - p))[:, None]) + ridge * np.eye(len(w))
        w -= np.linalg.solve(hessian, a.T @ (p - y) + ridge * w)
    return w


def load(paths: list[str], label: int, cfg: PulseConfig) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([features(p, cfg) for p in paths])
    return x, np.full(len(x), label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", nargs="+", required=True)
    ap.add_argument("--spoof", nargs="+", required=True)
    args = ap.parse_args()
    cfg = PulseConfig()
    (xl, yl), (xs, ys) = load(args.live, 1, cfg), load(args.spoof, 0, cfg)
    x, y = np.vstack([xl, xs]), np.concatenate([yl, ys])
    w = fit_logistic(x, y)
    accuracy = np.mean(((np.column_stack([x, np.ones(len(x))]) @ w) > 0) == y)
    print(f"{len(xl)} live / {len(xs)} spoof analyses, training accuracy {accuracy:.3f}")
    print(f"w_snr={w[0]:.3f}, w_corr={w[1]:.3f}, w_agree={w[2]:.3f}, bias={w[3]:.3f}")


if __name__ == "__main__":
    main()
