# TrueFace: pulse expert (rPPG liveness)

Training-free liveness cue. A remote photoplethysmography (rPPG) pulse is
estimated from three facial regions with the POS algorithm; a live face shows a
strong, synchronised pulse in all of them, a printed photo shows none.
No deep learning and no model training: signal processing plus MediaPipe landmarks.

## Setup

Tested with Python 3.14.3 on Windows 11 (any Python >= 3.10 that has a MediaPipe wheel should work).

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + pytest/radon/lizard (requirements.txt = runtime only)
python scripts/get_model.py           # downloads models/face_landmarker.task (~3.7 MB)
pytest
```

**Landmarks:** the demo uses the **MediaPipe Tasks `FaceLandmarker` API** (VIDEO
running mode, `trueface/landmarks.py`). MediaPipe 1.x no longer ships the legacy
`mp.solutions.face_mesh`, so there is no fallback. MediaPipe depends on
`opencv-contrib-python`; do not also install `opencv-python` (both provide
`cv2`). MediaPipe tries to send usage logs to `play.googleapis.com`. That comes
from MediaPipe itself, not from this code, and failures are harmless.

## Running the demo

```bash
python demo_pulse.py                       # webcam 0 (--camera N for another)
python demo_pulse.py --video clip.mp4      # identical pipeline on a file
python demo_pulse.py --record out.csv      # log everything for calibration
```

Overlay: ROI polygons, BPM, per-ROI SNR (F/L/R), mean cross-ROI correlation, BPM
agreement, live_score bar (green = live, red = spoof, yellow = abstaining), the
abstain reason, a pulse waveform strip and FPS. Keys: **q** quit, **r** reset buffer.
Results need ~5 s of still face; stay still, face the camera, use even light.

## Public interface

```python
from trueface.experts.pulse import PulseExpert, PulseConfig

expert = PulseExpert(PulseConfig())
expert.update(frame_bgr, landmarks_px_or_None, timestamp_s)   # every frame, ~1.3 ms
res = expert.result()   # PulseResult: bpm, per_roi_bpm, per_roi_snr_db, cross_roi_correlation,
                        # pairwise_correlation, bpm_agreement, live_score, abstain,
                        # abstain_reason, waveform, timestamp_s
```

The expert never detects faces; pass `None` when no face was found.
`result()` reruns POS/PSD at most every 0.5 s and otherwise returns the cached result.

## Pipeline

| Stage | Module | Detail |
|---|---|---|
| ROIs | `roi.py` | forehead, left cheek, right cheek polygons (indices documented in the module docstring); YCrCb skin threshold (Cr 133-173, Cb 77-127); eyes, brows, lips cut out; per-frame mean RGB, luma, clipped fraction, skin pixel count |
| Buffer | `expert.py` | 10 s sliding window, results after 5 s; buffer restarts after a face gap > 0.5 s |
| Resample | `signal.py` | linear interpolation of real timestamps onto a uniform 30 Hz grid |
| POS | `signal.py` | 1.6 s windows, one-sample step, overlap-add |
| Filter | `signal.py` | linear detrend, 3rd-order Butterworth 0.7-4 Hz, zero-phase (`sosfiltfilt`, the SOS form of filtfilt) |
| BPM / SNR | `signal.py` | Welch PSD (8 s Hann segments, 4096-pt FFT); SNR = power within +-0.1 Hz of the peak and its 1st harmonic vs rest of band, dB |
| Consistency | `signal.py` | pairwise Pearson r of the filtered ROI signals; agreement = all ROI BPMs within +-6 of median |
| Score | `expert.py` | `live_score = sigmoid(w_snr*clip(median SNR) + w_corr*mean r + w_agree*agree + bias)` |
| Gating | `quality.py` | abstain on: no/lost face (> 0.5 s), < 5 s of data or < 8 fps, too few skin pixels, ROI too dark, clipping, head motion |

Hard gates (no face, insufficient data, too few skin pixels) give `live_score = 0.5`
and no metrics. Soft gates (dark, clipping, motion) still report metrics, so the
recordings stay useful for calibration, but set `abstain=True`. Head motion is the
largest mean displacement of rigid landmarks (nose, eye corners, forehead) over any
0.5 s span, in face widths, which makes it independent of the frame rate.

### POS in six lines (Wang et al., 2017)

1. Slide a 1.6 s window over the RGB trace of a skin region.
2. Divide each channel by its mean in the window. This removes skin tone and absolute brightness.
3. Project onto a plane orthogonal to the "intensity" direction [1,1,1]: `S = [[0,1,-1],[-2,1,1]] @ Cn`.
4. Brightness and specular changes mostly cancel in this plane; the blood-volume pulse does not.
5. Combine the two projections with an adaptive weight: `h = S1 + (std(S1)/std(S2)) * S2`. This "alpha-tunes" away the remaining distortion.
6. Zero-mean `h` and overlap-add the windows into one continuous pulse signal.

## Known limitations

- **Motion:** head movement and talking corrupt the colour traces. The expert abstains rather than guessing, so moving users get no decision.
- **Dim light / webcam processing:** at low light, sensor noise swamps the ~0.1-1 % pulse modulation. Auto-exposure, white-balance and compression also add artefacts. Gated by the luma and clipping checks, but thresholds are rough.
- **Replay attacks:** a video of a real person replayed on a screen **can carry a weakened but genuine pulse**. This expert is strongest against **print attacks** and some deepfakes (which often lack a coherent pulse), and weaker against replays; other TrueFace experts (moiré, screen reflection, depth) must cover those.
- **Skin tone:** darker skin reflects less light, so the pulse amplitude and SNR are lower. The fixed YCrCb skin box can also reject skin pixels at the extremes of tone or under coloured lighting (watch the "too few skin pixels" abstain). Calibrate and validate across skin tones (e.g. Fitzpatrick I-VI) before relying on the score.
- **Window length:** 5-10 s is needed before a decision; BPM resolution is limited by window length.
- **Default weights are uncalibrated guesses** that separate the synthetic test signals (live ~0.9, static ~0.005, desynchronised ~0.07). They must be calibrated on real recordings.

## Calibrating live_score

All weights and thresholds live in `PulseConfig` (`trueface/experts/pulse/expert.py`).

1. Record labelled clips (20-60 s each, several people, lighting conditions and skin tones):
   ```bash
   python demo_pulse.py --record rec/live_alice_office.csv
   python demo_pulse.py --record rec/print_alice_office.csv        # hold a printed photo
   python demo_pulse.py --video replay.mp4 --record rec/replay1.csv # or run on recorded files
   ```
   Each row holds the timestamp, per-ROI mean RGB / luma / clip / skin count, and
   every `PulseResult` field. `waveform` is filled only on rows where a fresh
   analysis ran, so filter on that to get one row per analysis.
2. Fit the four score parameters (logistic regression on the same features `live_score` uses, rows with `abstain=0` only):
   ```bash
   python scripts/calibrate.py --live rec/live_*.csv --spoof rec/print_*.csv
   # -> w_snr=..., w_corr=..., w_agree=..., bias=...
   ```
3. Paste the values into `PulseConfig` (or pass `PulseConfig(w_snr=..., ...)`). Check them on **held-out** people/clips, not on the clips you fitted.
4. Tune the gates the same way: plot `*_luma`, `*_clip`, `*_n_skin` and abstain rates from the CSVs and move `min_luma`, `max_clip_fraction`, `min_skin_pixels`, `max_motion` until bad-quality segments abstain without rejecting normal sessions.

This is calibration of four weights on top of hand-designed features, not model training. Keep the replay clips separate: they are expected to score in between.

## Layout

```
trueface/experts/pulse/  roi.py  signal.py  quality.py  expert.py
trueface/landmarks.py    MediaPipe FaceLandmarker wrapper (demo side)
trueface/overlay.py      OpenCV overlay drawing (demo side)
demo_pulse.py            webcam / video demo, CSV recorder
scripts/                 get_model.py, calibrate.py
tests/                   synthetic-signal and unit tests (pytest)
```
