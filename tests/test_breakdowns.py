import numpy as np
import pandas as pd

from nba_defense.breakdowns import WINDOW_S, episodes, possession_breakdowns, rrv_curve, smooth
from nba_defense.possessions import after_shot


def frame(E, Ej=None, t0=3.0):
    n = len(E); d = pd.DataFrame(dict(poss_id=1, seg=0, frame_id=np.arange(n) * 5, t=t0 + np.arange(n) / 5, E_team=E, handler=0))
    for j in range(5):
        d[f"E_{j}"] = 0.0 if Ej is None else Ej[j]; d[f"def_pid_{j}"] = 100 + j; d[f"off_pid_{j}"] = 200 + j; d[f"ox_{j}"] = 70.0; d[f"oy_{j}"] = 25.0
    return d


def test_two_thresholds_do_not_flicker():
    s = np.array([0, .05, .12, .08, .12, .08, .02, 0, .12, .01])
    assert [e[1:] for e in episodes(s, .1, .04, hold=1)] == [(2, 6, "recovered"), (8, 9, "recovered")]


def test_a_recovery_must_hold():
    s = np.array([0, .12, .1, .02, .08, .12, .02, 0, 0, 0, 0, 0])
    assert [e[1:] for e in episodes(s, .1, .04)] == [(1, 6, "recovered")]            # the first drop did not last
    assert episodes(s, .1, .04, [3])[0][2:] == (3, "recovered")                       # low when the shot was released


def test_rrv_is_the_mean_exposure_removed_after_the_peak():
    n = round(WINDOW_S * 5); at_once = np.r_[.2, np.zeros(n)]; half = np.r_[.2, np.full(n // 2, .2), np.zeros(n - n // 2)]
    assert np.isclose(rrv_curve(at_once, 0)[-1], .2) and np.isclose(rrv_curve(half, 0)[-1], .1)
    assert np.isclose(rrv_curve(np.array([.2, .1]), 0)[-1], .1)           # play stopped: the last value is kept
    assert np.isclose(rrv_curve(np.full(n + 1, .2), 0)[-1], 0) and rrv_curve(at_once, 0)[0] == 0


def test_onset_is_the_last_moment_below_low():
    assert episodes(np.array([0, .01, .05, .07, .12, .02]), .1, .04)[0][:2] == (1, 4)


def test_shot_ends_a_breakdown_without_recovery():
    s = np.array([0, .12, .2, .2, .2, 0, 0])
    assert episodes(s, .1, .04, [3])[0][2:] == (3, "shot")
    assert episodes(s[:5], .1, .04)[0][2:] == (4, "end")


def test_recovery_numbers_and_defenders():
    E = np.r_[np.zeros(5), np.full(6, .3), np.zeros(6)]; Ej = np.zeros((5, len(E))); Ej[3] = E
    r = possession_breakdowns(frame(E, Ej), .1, .04)
    assert len(r) == 1 and r[0]["ending"] == "recovered" and abs(r[0]["peak_E"] - .3) < 1e-9 and r[0]["removed"] > .25
    assert r[0]["cause_id"] == r[0]["credit_id"] == 103 and abs(r[0]["rate"] - r[0]["removed"] / r[0]["time_to_end"]) < 1e-9


def test_unsettled_play_and_short_spikes_are_ignored():
    E = np.r_[np.zeros(5), np.full(6, .3), np.zeros(6)]
    assert possession_breakdowns(frame(E, t0=-5.0), .1, .04) == []
    s = np.zeros(20); s[8] = .31
    assert possession_breakdowns(frame(s), .1, .04) == []


def test_smooth_matches_a_centred_rolling_mean():
    x = np.random.default_rng(0).normal(size=(40, 3))
    assert np.allclose(smooth(x), pd.DataFrame(x).rolling(3, center=True, min_periods=1).mean())


def test_nothing_is_measured_after_a_shot():
    f = np.arange(0, 300, 5); held = np.ones(len(f), bool); held[18:24] = False
    a = after_shot(f, [100], held)
    assert not a[:18].any() and a[18:36].all() and not a[36:].any()


def test_a_shot_splits_the_possession():
    E = np.r_[np.zeros(5), np.full(5, .3), np.full(5, np.nan), np.full(5, .3), np.zeros(5)]; d = frame(E)
    r = possession_breakdowns(d, .1, .04, [48])
    assert [x["ending"] for x in r] == ["shot", "recovered"] and r[0]["end_frame"] == 45 and r[1]["onset_frame"] >= 75
