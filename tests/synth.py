"""Synthetic rPPG traces for tests."""
from __future__ import annotations

import numpy as np

from trueface.experts.pulse.roi import ANCHOR_LANDMARKS, FrameSample

BASE_RGB = np.array([180.0, 130.0, 110.0])
PULSE_DIRECTION = np.array([0.33, 0.77, 0.53])  # PPG modulation, mostly green


def irregular_times(duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Timestamps with a jittery 18-35 fps frame rate."""
    dt = rng.uniform(1 / 35, 1 / 18, size=int(duration_s * 40))
    t = np.cumsum(dt)
    return t[t <= duration_s]


def roi_trace(t, bpm, rng, amplitude=0.004, noise=0.15, drift=0.08) -> np.ndarray:
    """(T, 3) mean-RGB trace: pulse x illumination drift + sensor noise."""
    illum = 1 + drift * t / t[-1] + 0.02 * np.sin(2 * np.pi * 0.07 * t)
    pulse = 1.0
    if bpm:
        pulse = 1 + amplitude * np.outer(np.sin(2 * np.pi * bpm / 60 * t), PULSE_DIRECTION)
    rgb = BASE_RGB * pulse * illum[:, None]
    return rgb + rng.normal(0, noise, size=(len(t), 3))


def make_samples(bpms, duration_s=10.0, seed=0, luma=150.0, clip=0.0, n_skin=2000, **kw):
    """One FrameSample per timestamp; `bpms` gives each ROI's pulse rate (None = static)."""
    rng = np.random.default_rng(seed)
    t = irregular_times(duration_s, rng)
    traces = np.stack([roi_trace(t, b, rng, **kw) for b in bpms], axis=1)
    anchors = np.zeros((len(ANCHOR_LANDMARKS), 2))
    return [FrameSample(t=float(ti), rgb=traces[i], luma=np.full(3, luma), clip=np.full(3, clip),
                        n_skin=np.full(3, n_skin), anchors=anchors.copy())
            for i, ti in enumerate(t)]


def feed(expert, samples):
    for s in samples:
        expert.push_sample(s)
    return expert.result()
