import time

import numpy as np

from trueface.experts.pulse import PulseExpert
from trueface.experts.pulse.roi import EXCLUDE_LANDMARKS, ROI_LANDMARKS, extract_sample

SKIN_BGR = (120, 150, 200)  # inside the YCrCb skin cluster
MOUTH = list(EXCLUDE_LANDMARKS[4])


def circle(cx, cy, r, n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def landmarks_with_forehead(center=(100, 100), radius=30):
    lm = np.full((478, 2), 5.0)
    idx = list(ROI_LANDMARKS["forehead"])
    lm[idx] = circle(*center, radius, len(idx))
    return lm


def skin_frame():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:] = SKIN_BGR
    return frame


def test_mean_rgb_of_skin_region():
    s = extract_sample(skin_frame(), landmarks_with_forehead(), 0.0)
    assert np.allclose(s.rgb[0], SKIN_BGR[::-1], atol=0.5)
    assert s.n_skin[0] > 2000 and s.clip[0] == 0
    assert np.all(np.isnan(s.rgb[1])) and s.n_skin[1] == 0  # degenerate cheek


def test_non_skin_and_excluded_pixels_are_dropped():
    frame, lm = skin_frame(), landmarks_with_forehead()
    full = extract_sample(frame, lm, 0.0).n_skin[0]
    frame[95:105, 70:130] = (255, 0, 0)  # blue stripe: not skin
    lm[MOUTH] = circle(100, 100, 10, len(MOUTH))
    s = extract_sample(frame, lm, 0.0)
    assert s.n_skin[0] < full - 500
    assert np.allclose(s.rgb[0], SKIN_BGR[::-1], atol=0.5)


def test_clipping_fraction():
    frame = np.full((240, 320, 3), 255, np.uint8)
    assert extract_sample(frame, landmarks_with_forehead(), 0.0).clip[0] > 0.99


def test_update_is_cheap():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    lm = np.column_stack([rng.uniform(220, 420, 478), rng.uniform(120, 370, 478)])
    expert = PulseExpert()
    for i in range(20):
        expert.update(frame, lm, i / 30)
    n = 100
    start = time.perf_counter()
    for i in range(n):
        expert.update(frame, lm, (20 + i) / 30)
    assert (time.perf_counter() - start) / n < 0.005
