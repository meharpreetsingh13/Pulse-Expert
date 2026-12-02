"""PulseExpert: rPPG-based liveness cue (public interface of the pulse expert).

The expert never runs face detection; callers pass landmarks in pixel
coordinates (array of shape (N>=468, 2 or 3)) or None when no face was found.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import quality as q
from .roi import (ROI_NAMES, SKIN_YCRCB_HIGH, SKIN_YCRCB_LOW, FrameSample,
                  extract_sample, stack_samples)
from .signal import (bpm_agreement, pairwise_correlation, pulse_signal,
                     resample_uniform, spectrum_metrics)

PAIR_NAMES: tuple[str, ...] = tuple(
    f"{a}-{b}" for i, a in enumerate(ROI_NAMES) for b in ROI_NAMES[i + 1:])


@dataclass(frozen=True)
class PulseConfig:
    """Every tunable of the pulse expert. Calibrate the score block on recorded clips."""

    # buffering / sampling
    fs: float = 30.0                    # uniform resampling rate (Hz)
    window_s: float = 10.0              # sliding analysis window
    min_duration_s: float = 5.0         # first result after this much data
    min_fps: float = 8.0                # reject very sparse buffers
    analysis_interval_s: float = 0.5    # POS / PSD recomputation period
    # POS + filtering + spectrum
    pos_window_s: float = 1.6
    band_hz: tuple[float, float] = (0.7, 4.0)
    filter_order: int = 3
    welch_segment_s: float = 8.0
    nfft: int = 4096
    snr_half_width_hz: float = 0.1
    bpm_tolerance: float = 6.0
    waveform_s: float = 6.0
    # quality gates
    face_lost_s: float = 0.5
    motion_lag_s: float = 0.5
    max_motion: float = 0.05            # face widths moved within motion_lag_s
    min_luma: float = 40.0
    max_clip_fraction: float = 0.05
    min_skin_pixels: float = 150.0
    skin_ycrcb_low: tuple[int, int, int] = SKIN_YCRCB_LOW
    skin_ycrcb_high: tuple[int, int, int] = SKIN_YCRCB_HIGH
    # live_score = sigmoid(w_snr*clip(SNR) + w_corr*corr + w_agree*agree + bias)
    w_snr: float = 0.4                  # per dB of median ROI SNR
    w_corr: float = 4.0                 # mean pairwise ROI correlation
    w_agree: float = 1.5                # 1 if all ROI BPMs agree else 0
    bias: float = -3.0
    snr_clip_db: tuple[float, float] = (-15.0, 15.0)


@dataclass
class PulseResult:
    timestamp_s: float = float("nan")
    bpm: float | None = None
    per_roi_bpm: dict[str, float] = field(default_factory=dict)
    per_roi_snr_db: dict[str, float] = field(default_factory=dict)
    cross_roi_correlation: float = 0.0          # mean of the pairwise values
    pairwise_correlation: dict[str, float] = field(default_factory=dict)
    bpm_agreement: bool = False
    live_score: float = 0.5                     # neutral when nothing is known
    abstain: bool = True
    abstain_reason: str | None = "insufficient data"
    waveform: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def to_row(self) -> dict[str, object]:
        """Flat dict (CSV friendly) of every field."""
        row: dict[str, object] = {"result_t": self.timestamp_s, "bpm": self.bpm}
        row.update({f"bpm_{n}": self.per_roi_bpm.get(n) for n in ROI_NAMES})
        row.update({f"snr_{n}": self.per_roi_snr_db.get(n) for n in ROI_NAMES})
        row.update({f"corr_{p}": self.pairwise_correlation.get(p) for p in PAIR_NAMES})
        row.update(corr_mean=self.cross_roi_correlation, bpm_agreement=int(self.bpm_agreement),
                   live_score=self.live_score, abstain=int(self.abstain),
                   abstain_reason=self.abstain_reason or "",
                   waveform=" ".join(f"{v:.4g}" for v in self.waveform))
        return row

    @staticmethod
    def columns() -> list[str]:
        return list(PulseResult().to_row())


def live_score(median_snr_db: float, mean_corr: float, agree: bool, cfg: PulseConfig) -> float:
    snr = float(np.clip(median_snr_db, *cfg.snr_clip_db))
    z = cfg.w_snr * snr + cfg.w_corr * mean_corr + cfg.w_agree * float(agree) + cfg.bias
    return float(1.0 / (1.0 + np.exp(-z)))


class _FrameBuffer:
    """Time-bounded FIFO of FrameSamples."""

    def __init__(self, window_s: float):
        self._window_s = window_s
        self._frames: deque[FrameSample] = deque()

    def __len__(self) -> int:
        return len(self._frames)

    def append(self, sample: FrameSample) -> None:
        self._frames.append(sample)
        while sample.t - self._frames[0].t > self._window_s:
            self._frames.popleft()

    def clear(self) -> None:
        self._frames.clear()

    def stacked(self) -> FrameSample:
        return stack_samples(list(self._frames))


class PulseExpert:
    """Accumulates per-frame ROI colour and scores liveness from the rPPG pulse."""

    def __init__(self, config: PulseConfig | None = None):
        self.config = config or PulseConfig()
        self._buffer = _FrameBuffer(self.config.window_s)
        self.reset()

    def reset(self) -> None:
        self._buffer.clear()
        self._now: float | None = None
        self._last_face_t: float | None = None
        self._cached: PulseResult | None = None
        self.last_sample: FrameSample | None = None

    def update(self, frame_bgr: np.ndarray, landmarks, timestamp_s: float) -> None:
        """Cheap per-frame step: ROI extraction + buffering only."""
        self._now = float(timestamp_s)
        if landmarks is None:
            return
        cfg = self.config
        sample = extract_sample(frame_bgr, np.asarray(landmarks, dtype=float), self._now,
                                cfg.skin_ycrcb_low, cfg.skin_ycrcb_high)
        self.push_sample(sample)

    def push_sample(self, sample: FrameSample) -> None:
        """Append a pre-computed sample (used by update() and by synthetic tests)."""
        if self._starts_new_segment(sample.t):
            self._buffer.clear()
        self._buffer.append(sample)
        self._now = self._last_face_t = float(sample.t)
        self.last_sample = sample

    def result(self) -> PulseResult:
        """Latest result; POS / PSD rerun at most every analysis_interval_s."""
        lost = q.check_face_lost(self._now, self._last_face_t, self.config.face_lost_s)
        if lost or not self._buffer:
            now = float("nan") if self._now is None else self._now
            return PulseResult(timestamp_s=now, abstain_reason=lost or "insufficient data")
        if self._analysis_due():
            self._cached = analyze(self._buffer.stacked(), self.config)
        return self._cached

    def _starts_new_segment(self, t: float) -> bool:
        if self._last_face_t is None:
            return False
        gap = t - self._last_face_t
        return gap < 0 or gap > self.config.face_lost_s

    def _analysis_due(self) -> bool:
        if self._cached is None:
            return True
        return self._now - self._cached.timestamp_s >= self.config.analysis_interval_s


def analyze(frames: FrameSample, cfg: PulseConfig) -> PulseResult:
    """Full analysis of a stacked buffer of samples."""
    now = float(frames.t[-1])
    reason = _hard_gate(frames, cfg)
    if reason:
        return PulseResult(timestamp_s=now, abstain_reason=reason)
    result = _score(_filtered_signals(frames, cfg), cfg)
    result.timestamp_s = now
    result.abstain_reason = _soft_gate(frames, cfg)
    result.abstain = result.abstain_reason is not None
    return result


def _hard_gate(frames: FrameSample, cfg: PulseConfig) -> str | None:
    """Failures that make the signal unusable: no metrics are computed."""
    return q.first_failure((
        q.check_data(frames.t, cfg.min_duration_s, cfg.min_fps),
        q.check_skin(frames.n_skin, cfg.min_skin_pixels),
    ))


def _soft_gate(frames: FrameSample, cfg: PulseConfig) -> str | None:
    """Failures that make the signal untrustworthy: metrics are still reported."""
    return q.first_failure((
        q.check_brightness(frames.luma, cfg.min_luma),
        q.check_clipping(frames.clip, cfg.max_clip_fraction),
        q.check_motion(frames.t, frames.anchors, cfg.motion_lag_s, cfg.max_motion),
    ))


def _filtered_signals(frames: FrameSample, cfg: PulseConfig) -> dict[str, np.ndarray]:
    _, rgb = resample_uniform(frames.t, frames.rgb, cfg.fs)
    return {name: pulse_signal(rgb[:, i], cfg.fs, cfg.pos_window_s, cfg.band_hz, cfg.filter_order)
            for i, name in enumerate(ROI_NAMES)}


def _score(signals: dict[str, np.ndarray], cfg: PulseConfig) -> PulseResult:
    spectra = {n: spectrum_metrics(x, cfg.fs, cfg.band_hz, cfg.welch_segment_s, cfg.nfft,
                                   cfg.snr_half_width_hz) for n, x in signals.items()}
    bpms = {n: bpm for n, (bpm, _) in spectra.items()}
    snrs = {n: snr for n, (_, snr) in spectra.items()}
    pairs = pairwise_correlation(signals)
    mean_corr = float(np.mean(list(pairs.values())))
    agree = bpm_agreement(bpms.values(), cfg.bpm_tolerance)
    return PulseResult(
        bpm=float(np.median(list(bpms.values()))), per_roi_bpm=bpms, per_roi_snr_db=snrs,
        cross_roi_correlation=mean_corr, pairwise_correlation=pairs, bpm_agreement=agree,
        live_score=live_score(float(np.median(list(snrs.values()))), mean_corr, agree, cfg),
        abstain=False, abstain_reason=None, waveform=_waveform(signals, cfg))


def _waveform(signals: dict[str, np.ndarray], cfg: PulseConfig) -> np.ndarray:
    """Mean of the standardised ROI pulses, last `waveform_s` seconds."""
    z = [(x - x.mean()) / (x.std() + 1e-12) for x in signals.values()]
    return np.mean(z, axis=0)[-int(cfg.waveform_s * cfg.fs):]
