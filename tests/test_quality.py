import numpy as np

from trueface.experts.pulse import quality as q


def test_first_failure():
    assert q.first_failure([None, "a", "b"]) == "a"
    assert q.first_failure([None, None]) is None


def test_face_lost():
    assert q.check_face_lost(None, None, 0.5) is None
    assert q.check_face_lost(1.0, None, 0.5) == "no face detected"
    assert q.check_face_lost(1.4, 1.0, 0.5) is None
    assert "face lost" in q.check_face_lost(1.6, 1.0, 0.5)


def test_data_sufficiency():
    assert "insufficient" in q.check_data(np.linspace(0, 4, 100), 5, 8)
    assert "frame rate" in q.check_data(np.linspace(0, 6, 20), 5, 8)
    assert q.check_data(np.linspace(0, 6, 180), 5, 8) is None


def test_brightness_clipping_skin():
    ok, bad = np.full((50, 3), 120.0), np.full((50, 3), 120.0)
    bad[:, 1] = 20
    assert q.check_brightness(ok, 40) is None and "dark" in q.check_brightness(bad, 40)
    assert q.check_clipping(np.zeros((50, 3)), 0.05) is None
    assert "clipping" in q.check_clipping(np.full((50, 3), 0.2), 0.05)
    assert "skin" in q.check_skin(np.full((50, 3), 10), 150)


def test_motion_is_frame_rate_independent():
    for fps in (15, 60):
        t = np.arange(0, 6, 1 / fps)
        jitter = np.random.default_rng(0).normal(0, 0.002, (len(t), 9, 2))
        assert q.check_motion(t, jitter, 0.5, 0.05) is None
        jitter[t > 3] += 0.1
        assert "motion" in q.check_motion(t, jitter, 0.5, 0.05)
