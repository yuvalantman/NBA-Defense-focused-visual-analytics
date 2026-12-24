"""Ball handler, ball control, attack direction and half-court possession segments.

Definitions (all thresholds are module constants so sensitivity runs can change them):
  * Ball handler: the player closest to the ball (2D) if within HANDLER_FT (3 ft, Wu et al. 2023)
    and the ball is below HANDLER_MAX_Z. Otherwise no handler (pass, shot, loose ball).
  * Ball control: the team of the handler, debounced: control switches only after the other team
    has had the handler for SWITCH_S seconds, and frames without a handler keep the current team.
    Control is reset at every time gap larger than GAP_S (dead ball / missing tracking).
  * Attack direction: for each (period, team), the half in which all ten players stand while that
    team controls the ball (majority vote). Checked for consistency: the two teams must attack
    opposite baskets in a period, and each team must switch baskets at half-time.
  * Control segment: a maximal run of frames with one team in control and no gap.
  * Half-court possession: the part of a control segment from the first frame in which all ten
    players are in the offense's attacking half while the game clock is running, kept if it lasts
    at least MIN_HALFCOURT_S. Free throws and other stopped-clock situations are excluded.
  * Outcome: the first play-by-play shot, turnover, foul or free-throw event whose clock falls
    between the possession's start clock and OUTCOME_TOL_S after its end clock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tracking import Game

COURT_X, COURT_Y = 94.0, 50.0
HALF_X = COURT_X / 2
HOOP_RIGHT = np.array([88.75, 25.0])
HANDLER_FT = 3.0
HANDLER_MAX_Z = 10.0
SWITCH_S = 0.5
GAP_S = 1.0
MIN_HALFCOURT_S = 2.0
OUTCOME_TOL_S = 2.0
FPS = 25.0


# ----------------------------------------------------------------------------- handler
def ball_handler(xy: np.ndarray, ball: np.ndarray, handler_ft: float = HANDLER_FT,
                 max_z: float = HANDLER_MAX_Z) -> tuple[np.ndarray, np.ndarray]:
    """Return (slot index 0..9 or -1, distance of closest player to ball)."""
    d = np.linalg.norm(xy - ball[:, None, :2], axis=-1)
    slot = d.argmin(1)
    dmin = d[np.arange(len(d)), slot]
    ok = (dmin <= handler_ft) & (ball[:, 2] <= max_z)
    return np.where(ok, slot, -1), dmin


# ----------------------------------------------------------------------------- control
def live_breaks(frames: pd.DataFrame, gap_s: float = GAP_S) -> np.ndarray:
    """True where a new live stretch starts (first frame, period change or time gap)."""
    ts = frames["ts_ms"].to_numpy()
    per = frames["period"].to_numpy()
    br = np.ones(len(ts), bool)
    br[1:] = (np.diff(ts) > gap_s * 1000) | (np.diff(per) != 0)
    return br


def ball_control(handler_team: np.ndarray, breaks: np.ndarray, switch_frames: int) -> np.ndarray:
    """Debounced team in control per frame (0 = nobody yet in this stretch)."""
    n = len(handler_team)
    ctrl = np.zeros(n, np.int64)
    cur = 0
    run_team, run_len = 0, 0
    for i in range(n):
        if breaks[i]:
            cur, run_team, run_len = 0, 0, 0
        h = handler_team[i]
        if h != 0:
            if h == run_team:
                run_len += 1
            else:
                run_team, run_len = h, 1
            if cur == 0 or (h != cur and run_len >= switch_frames):
                if cur != 0 and h != cur:
                    # back-date the switch to the start of the opponent's run
                    ctrl[i - run_len + 1:i] = h
                cur = h
        ctrl[i] = cur
    return ctrl


# ----------------------------------------------------------------------------- direction
def attack_direction(frames: pd.DataFrame, xy: np.ndarray, ctrl: np.ndarray) -> pd.DataFrame:
    """Per (period, team): attacks_right (True = attacks the basket at x = 88.75) and vote share."""
    right = (xy[:, :, 0] > HALF_X).all(1)
    left = (xy[:, :, 0] < HALF_X).all(1)
    df = pd.DataFrame(dict(period=frames["period"].to_numpy(), team=ctrl, right=right, left=left))
    df = df[(df["team"] != 0) & (df["right"] | df["left"])]
    g = df.groupby(["period", "team"])["right"].agg(["mean", "size"]).reset_index()
    g["attacks_right"] = g["mean"] > 0.5
    g["vote_share"] = np.where(g["attacks_right"], g["mean"], 1 - g["mean"])
    return g.rename(columns={"size": "n_frames"})[["period", "team", "attacks_right", "vote_share", "n_frames"]]


def direction_checks(direc: pd.DataFrame) -> dict:
    """Opposite baskets within each period; each team switches between halves 1-2 and 3-4."""
    opp = direc.groupby("period")["attacks_right"].agg(lambda s: len(s) == 2 and s.nunique() == 2)
    by_team = direc.pivot(index="period", columns="team", values="attacks_right")
    switch_ok = True
    for t in by_team.columns:
        s = by_team[t]
        if {1, 2, 3, 4} <= set(s.dropna().index):
            switch_ok &= bool(s[1] == s[2] and s[3] == s[4] and s[1] != s[3])
    return dict(dir_opposite_ok=bool(opp.all()), dir_halftime_switch_ok=switch_ok,
                dir_min_vote_share=float(direc["vote_share"].min()) if len(direc) else np.nan)


def normalise(xy: np.ndarray, ball: np.ndarray, flip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate frames where flip is True by 180 degrees so the offense always attacks x = 88.75."""
    xy, ball = xy.copy(), ball.copy()
    xy[flip, :, 0] = COURT_X - xy[flip, :, 0]
    xy[flip, :, 1] = COURT_Y - xy[flip, :, 1]
    ball[flip, 0] = COURT_X - ball[flip, 0]
    ball[flip, 1] = COURT_Y - ball[flip, 1]
    return xy, ball


AFTER_SHOT_FRAMES = 75     # 3 s, the same settling time as at the start of a possession


def after_shot(frame_ids, releases, held=None) -> np.ndarray:
    """True from a shot until 3 s after its release: the ball is in the air or loose, so nobody is attacking.

    held: moments with a ball handler; the mask then starts right after the last touch before the release.
    If the offense keeps the ball after a rebound, moments count again after these 3 s."""
    f = np.asarray(frame_ids); out = np.zeros(len(f), bool)
    for r in np.asarray(releases, float):
        if np.isnan(r):
            continue
        a = np.searchsorted(f, r, side="right"); b = np.searchsorted(f, r + AFTER_SHOT_FRAMES, side="right")
        if held is not None and a > 0:
            i = np.flatnonzero(held[:a]); a = i[-1] + 1 if len(i) else 0
        out[a:b] = True
    return out


# ----------------------------------------------------------------------------- outcomes
TERMINAL = {1: "made_fg", 2: "missed_fg", 5: "turnover", 6: "foul", 3: "free_throw"}


def match_outcome(pbp: pd.DataFrame, period: int, clock_start: float, clock_end: float) -> dict:
    sel = pbp[(pbp["pbp_period"] == period) & (pbp["pbp_clock_s"] <= clock_start + 0.5)
              & (pbp["pbp_clock_s"] >= clock_end - OUTCOME_TOL_S)]
    sel = sel[sel["EVENTMSGTYPE"].isin(list(TERMINAL))].sort_values("pbp_clock_s", ascending=False)
    if sel.empty:
        return dict(outcome="none", outcome_event=-1, outcome_team=-1, points=np.nan)
    e = sel.iloc[0]
    kind = TERMINAL[int(e["EVENTMSGTYPE"])]
    desc = " ".join(str(e[c]) for c in ("HOMEDESCRIPTION", "VISITORDESCRIPTION") if pd.notna(e[c]))
    pts = np.nan
    if kind == "made_fg":
        pts = 3.0 if "3PT" in desc else 2.0
    elif kind in ("missed_fg", "turnover"):
        pts = 0.0
    team = e["PLAYER1_TEAM_ID"]
    return dict(outcome=kind, outcome_event=int(e["event_id"]),
                outcome_team=int(team) if pd.notna(team) else -1, points=pts)


# ----------------------------------------------------------------------------- main
def segment_game(game: Game) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return (possessions, frame_labels, direction, qa)."""
    fr = game.frames
    n = len(fr)
    slot, dball = ball_handler(game.xy, game.ball)
    has = slot >= 0
    rows = np.arange(n)
    h_team = np.where(has, game.team[rows, np.maximum(slot, 0)], 0)
    h_pid = np.where(has, game.pid[rows, np.maximum(slot, 0)], 0)
    breaks = live_breaks(fr)
    ctrl = ball_control(h_team, breaks, int(SWITCH_S * FPS))

    direc = attack_direction(fr, game.xy, ctrl)
    checks = direction_checks(direc)
    dmap = {(p, t): r for p, t, r in direc[["period", "team", "attacks_right"]].itertuples(index=False)}
    period = fr["period"].to_numpy()
    att_right = np.array([dmap.get((p, t), True) for p, t in zip(period, ctrl)])
    # all ten players in the offense's attacking half
    xs = game.xy[:, :, 0]
    in_front = np.where(att_right, (xs > HALF_X).all(1), (xs < HALF_X).all(1)) & (ctrl != 0)
    # live ball only: the game clock must be running (it stops during free throws and dead balls)
    clk = fr["game_clock"].to_numpy()
    moved = np.r_[False, (np.diff(clk) != 0) & ~breaks[1:]]
    running = pd.Series(moved).rolling(5, min_periods=1).max().to_numpy().astype(bool)
    in_front &= running

    # control segments
    seg_start = breaks | np.r_[True, ctrl[1:] != ctrl[:-1]]
    seg_id = np.cumsum(seg_start) - 1
    clock = fr["game_clock"].to_numpy()
    shot = fr["shot_clock"].to_numpy()
    pbp = game.events[game.events["pbp_matched"]] if "pbp_matched" in game.events else game.events.iloc[0:0]

    poss_id = np.full(n, -1, np.int32)
    out = []
    min_len = int(MIN_HALFCOURT_S * FPS)
    starts = np.flatnonzero(seg_start)
    ends = np.r_[starts[1:], n]
    n_ctrl_segments = 0
    for s, e in zip(starts, ends):
        team = ctrl[s]
        if team == 0:
            continue
        n_ctrl_segments += 1
        front = np.flatnonzero(in_front[s:e])
        if front.size == 0:
            continue
        hs = s + front[0]
        # end the possession when the clock stops for good (whistle) inside the segment
        stop = np.flatnonzero(~running[hs:e])
        e = hs + stop[0] if stop.size else e
        if e - hs < min_len:
            continue
        pid_ = len(out)
        poss_id[hs:e] = pid_
        oc = match_outcome(pbp, int(period[hs]), float(clock[hs]), float(clock[e - 1]))
        out.append(dict(
            game_id=game.game_id, poss_id=pid_, offense=int(team),
            defense=int(game.home if team == game.away else game.away),
            period=int(period[hs]), attacks_right=bool(att_right[hs]),
            frame_start=int(fr["frame_id"].iat[hs]), frame_end=int(fr["frame_id"].iat[e - 1]),
            ctrl_frame_start=int(fr["frame_id"].iat[s]),
            clock_start=float(clock[hs]), clock_end=float(clock[e - 1]),
            shot_clock_start=float(shot[hs]), n_frames=int(e - hs),
            duration_s=float((fr["ts_ms"].iat[e - 1] - fr["ts_ms"].iat[hs]) / 1000),
            handler_share=float(has[hs:e].mean()),
            **oc,
        ))
    poss = pd.DataFrame(out)
    labels = pd.DataFrame(dict(
        game_id=game.game_id, frame_id=fr["frame_id"].to_numpy(), handler_id=h_pid, handler_team=h_team,
        ball_dist=dball.astype(np.float32), control=ctrl, attacks_right=att_right, all_in_front=in_front,
        poss_id=poss_id))
    with_out = poss[poss["outcome"] != "none"] if len(poss) else poss
    # shooter / turnover player must belong to the offense (fouls are committed by the defense)
    chk = with_out[with_out["outcome"].isin(["made_fg", "missed_fg", "turnover"])] if len(with_out) else with_out
    team_ok = (chk["outcome_team"] == chk["offense"]) if len(chk) else pd.Series(dtype=bool)
    shots = with_out[with_out["outcome"].isin(["made_fg", "missed_fg"])] if len(with_out) else with_out
    qa = dict(
        game_id=game.game_id, n_valid_frames=n, n_handler_frames=int(has.sum()),
        n_control_frames=int((ctrl != 0).sum()), n_control_segments=n_ctrl_segments,
        n_possessions=len(poss), n_poss_frames=int((poss_id >= 0).sum()),
        n_with_outcome=len(with_out),
        n_shot_outcomes=len(shots),
        n_shot_team_agree=int((shots["outcome_team"] == shots["offense"]).sum()) if len(shots) else 0,
        n_checkable=len(chk), n_checkable_agree=int(team_ok.sum()),
        **checks,
    )
    direc.insert(0, "game_id", game.game_id)
    return poss, labels, direc, qa
