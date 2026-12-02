import numpy as np
import pytest

from trueface.experts.pulse import signal as sig

FS = 30.0
BAND = (0.7, 4.0)


def test_resample_linear_function_exact():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.02, 0.06, 200))
    grid, x = sig.resample_uniform(t, 3 * t + 1, FS)
    assert np.allclose(np.diff(grid), 1 / FS)
    assert np.allclose(x, 3 * grid + 1)


def test_resample_multichannel_drops_nan_and_duplicate_times():
    t = np.array([0.0, 0.1, 0.1, 0.2, 0.3, 0.4])
    x = np.column_stack([t, 2 * t])
    x[3] = np.nan
    grid, out = sig.resample_uniform(t, x, 10.0)
    assert out.shape == (len(grid), 2)
    assert np.allclose(out[:, 1], 2 * grid)


def test_resample_needs_two_samples():
    with pytest.raises(ValueError):
        sig.resample_uniform([0.0], [[1.0, 1.0, 1.0]], FS)


def test_pos_window_cancels_pure_intensity_change():
    t = np.arange(48) / FS
    block = np.outer(1 + 0.1 * np.sin(2 * np.pi * 1.0 * t), [180.0, 130.0, 110.0])
    assert np.allclose(sig.pos_window(block), 0, atol=1e-9)


def test_pos_window_zero_mean_and_tracks_pulse():
    t = np.arange(48) / FS
    pulse = np.sin(2 * np.pi * 1.2 * t)
    block = np.array([180.0, 130.0, 110.0]) * (1 + 0.01 * np.outer(pulse, [0.33, 0.77, 0.53]))
    h = sig.pos_window(block)
    assert abs(h.mean()) < 1e-12
    assert np.corrcoef(h, pulse)[0, 1] > 0.99


def test_pos_short_input_returns_zeros():
    assert np.all(sig.pos(np.ones((10, 3)), FS) == 0)


def test_bandpass_keeps_pulse_rejects_out_of_band():
    t = np.arange(int(20 * FS)) / FS
    pulse = np.sin(2 * np.pi * 1.2 * t)
    x = pulse + 2 * np.sin(2 * np.pi * 0.1 * t) + np.sin(2 * np.pi * 8 * t)
    y = sig.bandpass(x, FS, BAND, 3)
    core = slice(60, -60)
    assert np.corrcoef(y[core], pulse[core])[0, 1] > 0.98
    assert np.std(y[core] - pulse[core]) < 0.15


def test_snr_high_for_sinusoid_low_for_noise():
    t = np.arange(int(10 * FS)) / FS
    f, p = sig.welch_psd(np.sin(2 * np.pi * 1.2 * t), FS)
    assert sig.peak_frequency(f, p, BAND) == pytest.approx(1.2, abs=0.02)
    assert sig.snr_db(f, p, 1.2, BAND) > 5
    noise = sig.bandpass(np.random.default_rng(0).normal(size=t.size), FS, BAND, 3)
    f, p = sig.welch_psd(noise, FS)
    assert sig.snr_db(f, p, sig.peak_frequency(f, p, BAND), BAND) < 0


def test_snr_counts_first_harmonic():
    t = np.arange(int(10 * FS)) / FS
    x = np.sin(2 * np.pi * 1.2 * t) + 0.7 * np.sin(2 * np.pi * 2.4 * t)
    f, p = sig.welch_psd(x, FS)
    with_harmonic = sig.snr_db(f, p, 1.2, BAND)
    assert with_harmonic > sig.snr_db(f, p, 1.2, BAND, half_width=0.0)


def test_spectrum_metrics_bpm():
    t = np.arange(int(10 * FS)) / FS
    bpm, _ = sig.spectrum_metrics(np.sin(2 * np.pi * 1.5 * t), FS, BAND, 8.0, 4096, 0.1)
    assert bpm == pytest.approx(90, abs=1)


def test_pairwise_correlation_and_agreement():
    t = np.arange(300) / FS
    a = np.sin(2 * np.pi * t)
    r = sig.pairwise_correlation({"x": a, "y": 2 * a, "z": -a})
    assert r == pytest.approx({"x-y": 1.0, "x-z": -1.0, "y-z": -1.0})
    assert sig.pearson(a, np.zeros_like(a)) == 0.0
    assert sig.bpm_agreement([70, 72, 75], 6)
    assert not sig.bpm_agreement([60, 72, 90], 6)
