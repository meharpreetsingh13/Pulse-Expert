"""rPPG signal processing: resampling, POS, filtering, spectra and consistency.

All functions are pure and operate on NumPy arrays.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal as sps

# Wang et al. 2017: projection plane orthogonal to the skin-tone direction.
POS_PROJECTION = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
_EPS = 1e-12


def resample_uniform(t, x, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate x(t) onto a uniform grid at `fs` Hz.

    x has shape (N, ...). Rows with non-finite values or non-increasing
    timestamps are dropped first. Returns (grid, x_on_grid).
    """
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    keep = _valid_rows(t, x.reshape(len(t), -1))
    if keep.size < 2:
        raise ValueError("need at least two valid samples to resample")
    flat = x.reshape(len(t), -1)[keep]
    grid = np.arange(t[keep[0]], t[keep[-1]], 1.0 / fs)
    out = np.column_stack([np.interp(grid, t[keep], col) for col in flat.T])
    return grid, out.reshape((len(grid),) + x.shape[1:])


def _valid_rows(t: np.ndarray, flat: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(np.isfinite(flat).all(axis=1) & np.isfinite(t))
    return idx[np.concatenate(([True], np.diff(t[idx]) > 0))] if idx.size else idx


def _pos_core(windows: np.ndarray) -> np.ndarray:
    """POS on a batch of windows shaped (M, L, 3) -> zero-mean pulses (M, L)."""
    cn = windows / (windows.mean(axis=1, keepdims=True) + _EPS)
    s = cn @ POS_PROJECTION.T
    s1, s2 = s[..., 0], s[..., 1]
    alpha = s1.std(axis=1, keepdims=True) / (s2.std(axis=1, keepdims=True) + _EPS)
    h = s1 + alpha * s2
    return h - h.mean(axis=1, keepdims=True)


def pos_window(block: np.ndarray) -> np.ndarray:
    """POS pulse for a single (L, 3) RGB window."""
    return _pos_core(np.asarray(block, dtype=float)[None])[0]


def pos(rgb: np.ndarray, fs: float, window_s: float = 1.6) -> np.ndarray:
    """Full POS: sliding windows of `window_s`, step one sample, overlap-add."""
    rgb = np.asarray(rgb, dtype=float)
    length = int(round(window_s * fs))
    out = np.zeros(len(rgb))
    if len(rgb) < length:
        return out
    h = _pos_core(sliding_window_view(rgb, length, axis=0).transpose(0, 2, 1))
    for k in range(length):
        out[k:k + len(h)] += h[:, k]
    return out


def detrend(x: np.ndarray) -> np.ndarray:
    return sps.detrend(np.asarray(x, dtype=float), type="linear")


def bandpass(x: np.ndarray, fs: float, band=(0.7, 4.0), order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth bandpass (forward-backward, SOS form of filtfilt)."""
    sos = sps.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def pulse_signal(rgb: np.ndarray, fs: float, window_s: float, band, order: int) -> np.ndarray:
    """Uniformly sampled RGB trace -> filtered pulse waveform."""
    return bandpass(detrend(pos(rgb, fs, window_s)), fs, band, order)


def welch_psd(x: np.ndarray, fs: float, segment_s: float = 8.0, nfft: int = 4096):
    nperseg = min(len(x), int(segment_s * fs))
    return sps.welch(x, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
                     nfft=max(nfft, nperseg), detrend=False)


def band_mask(f: np.ndarray, band) -> np.ndarray:
    return (f >= band[0]) & (f <= band[1])


def peak_frequency(f: np.ndarray, p: np.ndarray, band) -> float:
    mask = band_mask(f, band)
    return float(f[mask][np.argmax(p[mask])])


def snr_db(f: np.ndarray, p: np.ndarray, f0: float, band, half_width: float = 0.1) -> float:
    """de Haan & Jeanne 2013: power near f0 and 2*f0 vs the rest of the band."""
    in_band = band_mask(f, band)
    near = (np.abs(f - f0) <= half_width) | (np.abs(f - 2 * f0) <= half_width)
    signal_power = p[in_band & near].sum()
    noise_power = p[in_band & ~near].sum()
    return float(10 * np.log10((signal_power + _EPS) / (noise_power + _EPS)))


def spectrum_metrics(x: np.ndarray, fs: float, band, segment_s: float, nfft: int,
                     half_width: float) -> tuple[float, float]:
    """Return (bpm, snr_db) of a filtered pulse signal."""
    f, p = welch_psd(x, fs, segment_s, nfft)
    f0 = peak_frequency(f, p, band)
    return 60.0 * f0, snr_db(f, p, f0, band, half_width)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]
    denom = a.std() * b.std()
    return 0.0 if denom < _EPS else float(np.mean((a - a.mean()) * (b - b.mean())) / denom)


def pairwise_correlation(signals: dict[str, np.ndarray]) -> dict[str, float]:
    """Pearson r for each ROI pair, keyed 'a-b'."""
    return {f"{a}-{b}": pearson(signals[a], signals[b]) for a, b in combinations(signals, 2)}


def bpm_agreement(bpms, tolerance: float) -> bool:
    """True when every BPM lies within +-tolerance of the median."""
    values = np.asarray(list(bpms), dtype=float)
    return bool(np.all(np.abs(values - np.median(values)) <= tolerance))
