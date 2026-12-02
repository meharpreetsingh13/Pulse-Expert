import numpy as np
import pytest

from synth import feed, make_samples
from trueface.experts.pulse import PulseConfig, PulseExpert, PulseResult
from trueface.experts.pulse.expert import live_score


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_live_72_bpm(seed):
    res = feed(PulseExpert(), make_samples([72, 72, 72], seed=seed))
    assert not res.abstain, res.abstain_reason
    assert res.bpm == pytest.approx(72, abs=2)
    assert all(b == pytest.approx(72, abs=2) for b in res.per_roi_bpm.values())
    assert res.bpm_agreement
    assert res.cross_roi_correlation > 0.6
    assert res.live_score > 0.8


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_static_face_scores_low(seed):
    res = feed(PulseExpert(), make_samples([None, None, None], seed=seed))
    assert np.median(list(res.per_roi_snr_db.values())) < 0
    assert res.live_score < 0.2


def test_desynchronised_rois_fail_agreement():
    res = feed(PulseExpert(), make_samples([60, 84, 108]))
    assert not res.bpm_agreement
    assert res.live_score < 0.5


def test_waveform_length():
    cfg = PulseConfig()
    res = feed(PulseExpert(cfg), make_samples([72, 72, 72]))
    assert len(res.waveform) == int(cfg.waveform_s * cfg.fs)


def test_insufficient_data_abstains_neutral():
    res = feed(PulseExpert(), make_samples([72, 72, 72], duration_s=3.0))
    assert res.abstain and "insufficient" in res.abstain_reason
    assert res.live_score == 0.5 and res.bpm is None


def test_empty_expert_abstains():
    assert PulseExpert().result().abstain


def test_face_lost_abstains_then_buffer_restarts():
    expert = PulseExpert()
    samples = make_samples([72, 72, 72])
    feed(expert, samples)
    t_end = samples[-1].t
    expert.update(None, None, t_end + 0.6)
    assert "face lost" in expert.result().abstain_reason
    late = make_samples([72, 72, 72], duration_s=2.0)[0]
    late.t = t_end + 0.7
    expert.push_sample(late)
    assert "insufficient" in expert.result().abstain_reason


def test_short_face_dropout_keeps_result():
    expert = PulseExpert()
    samples = make_samples([72, 72, 72])
    feed(expert, samples)
    expert.update(None, None, samples[-1].t + 0.3)
    assert not expert.result().abstain


def test_dark_roi_abstains():
    res = feed(PulseExpert(), make_samples([72, 72, 72], luma=20.0))
    assert res.abstain and "dark" in res.abstain_reason
    assert res.bpm is not None  # metrics still reported for calibration


def test_clipping_abstains():
    res = feed(PulseExpert(), make_samples([72, 72, 72], clip=0.3))
    assert res.abstain and "clipping" in res.abstain_reason


def test_head_motion_abstains():
    samples = make_samples([72, 72, 72])
    for s in samples[len(samples) // 2:]:
        s.anchors = s.anchors + 0.2
    res = feed(PulseExpert(), samples)
    assert res.abstain and "motion" in res.abstain_reason


def test_too_few_skin_pixels_abstains():
    res = feed(PulseExpert(), make_samples([72, 72, 72], n_skin=10))
    assert res.abstain and "skin" in res.abstain_reason


def test_analysis_runs_at_most_every_interval():
    expert = PulseExpert()
    samples = make_samples([72, 72, 72])
    first = feed(expert, samples[:-3])
    for s in samples[-3:]:
        expert.push_sample(s)
        if s.t - first.timestamp_s < expert.config.analysis_interval_s:
            assert expert.result() is first


def test_reset_clears_state():
    expert = PulseExpert()
    feed(expert, make_samples([72, 72, 72]))
    expert.reset()
    assert expert.result().abstain and expert.last_sample is None


def test_live_score_monotonic_in_features():
    cfg = PulseConfig()
    assert live_score(5, 0.9, True, cfg) > live_score(0, 0.5, True, cfg) > live_score(-8, 0.0, False, cfg)


def test_result_row_has_all_columns():
    res = feed(PulseExpert(), make_samples([72, 72, 72]))
    row = res.to_row()
    assert list(row) == PulseResult.columns()
    assert row["bpm_forehead"] is not None and row["corr_forehead-left_cheek"] is not None
