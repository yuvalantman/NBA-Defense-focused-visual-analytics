"""Event tables from tracking: shots, passes, and ball-access training samples.

Coordinates are normalised so the team with the ball attacks the right basket (x = 88.75).

Shots (one row per field-goal attempt in the play-by-play, EVENTMSGTYPE 1 or 2):
  release frame = last frame before the ball reaches the rim (within 3 ft of the hoop, z >= 8.5 ft)
  where the ball is within 3.5 ft of the shooter; if the ball never reaches the rim (block, airball)
  the last shooter-held frame before the ball moves more than 6 ft away from him (method "fallback").
  Search window: same period, game clock within [pbp clock - 3, pbp clock + 4] s.
  Touch = run of frames, back from release, where the shooter is the handler, allowing gaps
  of up to 0.32 s (dribbles above 10 ft or passing near the ball do not end it).
  Dribbles = local minima of ball height below 1.5 ft during the touch.
  suspect = 1 when our release distance and the shot chart's distance differ by more than 4 ft
  (the chart's x, y are a noisy reference; its zones and distances are kept as given).
  Shot type (NBA tracking definitions, glossary wording to be checked):
    catch_shoot: jump shot from 10 ft or more, no dribble, touch <= 2 s
    pull_up:     jump shot from 10 ft or more, 1+ dribbles
    other:       everything else
Passes: inside half-court possessions, consecutive touches by two offensive teammates.
Access samples: 5 Hz frames inside half-court possessions where an offensive player holds the ball;
  label = who has the ball 1.5 s later (shot in between -> the shooter; possession over -> dropped;
  ball in the air at t + 1.5 s -> the receiver of the next touch).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .possessions import COURT_X, COURT_Y, FPS, HOOP_RIGHT
from .tracking import Game

RIM_FT, RIM_Z = 3.0, 8.5
HOLD_FT = 3.5
LEAVE_FT = 6.0
GAP_FRAMES = 8            # 0.32 s
MIN_TOUCH_FRAMES = 3
DRIBBLE_Z = 1.5
WINDOW = (-3.0, 4.0)      # seconds around the play-by-play clock (clock counts down)
HORIZON_S = 1.5
SAMPLE_STEP = 5           # 5 Hz
SHOOTING_FOUL_ACTIONS = {2, 29}


# ----------------------------------------------------------------------------- helpers
def flip_mask(period: np.ndarray, team: int, direc: pd.DataFrame) -> np.ndarray:
    m = {p: r for p, t, r in direc[["period", "team", "attacks_right"]].itertuples(index=False) if t == team}
    return np.array([not m.get(p, True) for p in period])


def norm_xy(xy: np.ndarray, flip: np.ndarray) -> np.ndarray:
    xy = xy.copy()
    xy[flip, ..., 0] = COURT_X - xy[flip, ..., 0]
    xy[flip, ..., 1] = COURT_Y - xy[flip, ..., 1]
    return xy


def touches(handler: np.ndarray, gap: int = GAP_FRAMES, min_len: int = MIN_TOUCH_FRAMES) -> list[tuple[int, int, int]]:
    """Runs (start, end_exclusive, player id) of one player holding the ball, bridging short gaps."""
    out = []
    i, n = 0, len(handler)
    while i < n:
        p = handler[i]
        if p == 0:
            i += 1; continue
        j, last = i + 1, i
        while j < n and (handler[j] == p or (handler[j] == 0 and j - last <= gap)):
            if handler[j] == p:
                last = j
            j += 1
        if last + 1 - i >= min_len:
            out.append((i, last + 1, int(p)))
        i = last + 1
    return out


def count_dribbles(z: np.ndarray) -> int:
    if len(z) < 3:
        return 0
    lo = (z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:]) & (z[1:-1] < DRIBBLE_Z)
    idx = np.flatnonzero(lo)
    if idx.size == 0:
        return 0
    return int(1 + (np.diff(idx) > 3).sum())     # minima closer than 4 frames are one bounce


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points p (..., 2) to segment a-b (2,)."""
    ab = b - a
    L = float(ab @ ab)
    t = np.clip(((p - a) @ ab) / L, 0, 1) if L > 1e-9 else np.zeros(p.shape[:-1])
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


# ----------------------------------------------------------------------------- shots
def find_release(sh_xy, ball, hoop) -> tuple[int, str]:
    d_sb = np.linalg.norm(ball[:, :2] - sh_xy, axis=-1)
    d_bh = np.linalg.norm(ball[:, :2] - hoop, axis=-1)
    held = d_sb <= HOLD_FT
    rim = (d_bh <= RIM_FT) & (ball[:, 2] >= RIM_Z)
    for r in np.flatnonzero(rim):
        h = np.flatnonzero(held[:r])
        if h.size and r - h[-1] <= 2.5 * FPS:
            return int(h[-1]), "rim"
    h = np.flatnonzero(held)
    for k in h[::-1]:
        after = d_sb[k + 1 : k + 1 + int(FPS)]
        if after.size and after.max() > LEAVE_FT and ball[k + 1 : k + 1 + int(FPS), 2].max() > ball[k, 2]:
            return int(k), "fallback"
    return -1, "none"


def build_shots(g: Game, labels: pd.DataFrame, direc: pd.DataFrame, shotchart: pd.DataFrame,
                matchups: pd.DataFrame | None) -> pd.DataFrame:
    fr = g.frames
    period = fr["period"].to_numpy(); clock = fr["game_clock"].to_numpy()
    fid = fr["frame_id"].to_numpy(); shot_clock = fr["shot_clock"].to_numpy()
    handler = labels["handler_id"].to_numpy(); poss_of = labels["poss_id"].to_numpy()
    ev = g.events
    pbp = ev[ev["pbp_matched"].fillna(False).astype(bool)] if "pbp_matched" in ev else ev.iloc[0:0]
    shots = pbp[pbp["EVENTMSGTYPE"].isin([1, 2])]
    fouls = pbp[(pbp["EVENTMSGTYPE"] == 6) & pbp["EVENTMSGACTIONTYPE"].isin(SHOOTING_FOUL_ACTIONS)]
    sc = shotchart.set_index("GAME_EVENT_ID") if len(shotchart) else shotchart
    tour = touches(handler)
    t_end = np.array([t[1] for t in tour]); t_start = np.array([t[0] for t in tour])
    rows, used = [], set()
    for e in shots.itertuples(index=False):
        shooter, team = int(e.PLAYER1_ID), int(e.PLAYER1_TEAM_ID)
        per, pc = int(e.pbp_period), float(e.pbp_clock_s)
        win = np.flatnonzero((period == per) & (clock >= pc + WINDOW[0]) & (clock <= pc + WINDOW[1]))
        row = dict(game_id=g.game_id, event_id=int(e.event_id), period=per, pbp_clock=pc, shooter_id=shooter,
                   team_id=team, made=int(e.EVENTMSGTYPE == 1),
                   assisted=int(e.EVENTMSGTYPE == 1 and (e.PLAYER2_ID or 0) > 0),
                   blocked=int(e.EVENTMSGTYPE == 2 and (e.PLAYER3_ID or 0) > 0))
        f = fouls[(fouls["pbp_period"] == per) & ((fouls["pbp_clock_s"] - pc).abs() <= 1)
                  & (fouls["PLAYER1_TEAM_ID"] != team)]
        row["shooting_foul"] = int(len(f) > 0)
        if int(e.event_id) in sc.index:
            s = sc.loc[int(e.event_id)]
            s = s.iloc[0] if isinstance(s, pd.DataFrame) else s
            row.update(sc_found=1, action_type=s["ACTION_TYPE"], shot_type=s["SHOT_TYPE"],
                       zone_basic=s["SHOT_ZONE_BASIC"], zone_area=s["SHOT_ZONE_AREA"],
                       zone_range=s["SHOT_ZONE_RANGE"], sc_distance=float(s["SHOT_DISTANCE"]),
                       loc_x=float(s["LOC_X"]), loc_y=float(s["LOC_Y"]), sc_made=int(s["SHOT_MADE_FLAG"]),
                       game_date=str(s["GAME_DATE"]))
        else:
            row["sc_found"] = 0
        row["points_value"] = 3 if str(row.get("shot_type", "")).startswith("3") else 2
        row["release_method"] = "none"
        if win.size:
            slots = np.flatnonzero(g.pid[win[0]] == shooter)
            if slots.size and (g.pid[win] == shooter).any(1).all():
                sl = int(slots[0])
                flip = flip_mask(period[win], team, direc)
                xy = norm_xy(g.xy[win], flip)
                ball = g.ball[win].copy(); ball[:, :2] = norm_xy(ball[:, None, :2], flip)[:, 0]
                k, method = find_release(xy[:, sl], ball, HOOP_RIGHT)
                if k >= 0 and int(win[k]) not in used:
                    i = int(win[k]); used.add(i)
                    off = g.team[i] == team
                    sxy = xy[k, sl]
                    dxy = xy[k, ~off]
                    dd = np.linalg.norm(dxy - sxy, axis=-1)
                    # touch containing the release
                    ti = np.flatnonzero((t_start <= i) & (t_end > i - int(FPS)))
                    ti = [t for t in ti if tour[t][2] == shooter]   # his touch ending at most 1 s before release
                    if ti:
                        a = tour[ti[-1]][0]
                        touch_s = (i - a) / FPS
                        drib = count_dribbles(g.ball[a : i + 1, 2])
                    else:
                        touch_s, drib = np.nan, -1
                    row.update(release_method=method, release_frame=int(fid[i]), game_clock=float(clock[i]),
                               shot_clock=float(shot_clock[i]), poss_id=int(poss_of[i]),
                               x=float(sxy[0]), y=float(sxy[1]),
                               dist_hoop=float(np.linalg.norm(sxy - HOOP_RIGHT)),
                               closest_def_dist=float(dd.min()), closest_def_id=int(g.pid[i][~off][dd.argmin()]),
                               touch_s=float(touch_s), dribbles=int(drib))
                    if matchups is not None and poss_of[i] >= 0:
                        m = matchups[matchups["poss_id"] == poss_of[i]]
                        if len(m):
                            r_ = m.iloc[int(np.abs(m["frame_id"].to_numpy() - fid[i]).argmin())]
                            ks = [kk for kk in range(5) if int(r_[f"off_pid_{kk}"]) == shooter]
                            if ks:
                                kk = ks[0]
                                pj = np.array([r_[f"p_{j}{kk}"] for j in range(5)])
                                j = int(pj.argmax()); gid_ = int(r_[f"def_pid_{j}"])
                                gs = np.flatnonzero(g.pid[i] == gid_)
                                if gs.size:
                                    row.update(hmm_def_id=gid_, hmm_def_prob=float(pj[j]),
                                               hmm_def_dist=float(np.linalg.norm(xy[k, gs[0]] - sxy)))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        jump = df.get("action_type", pd.Series("", index=df.index)).fillna("").str.contains("Jump", case=False)
        far = df.get("sc_distance", pd.Series(np.nan, index=df.index)) >= 10
        drib = df.get("dribbles", pd.Series(-1, index=df.index)).fillna(-1)
        touch = df.get("touch_s", pd.Series(np.nan, index=df.index))
        df["shot_kind"] = np.select([jump & far & (drib == 0) & (touch <= 2.0), jump & far & (drib >= 1)],
                                    ["catch_shoot", "pull_up"], "other")
        df.loc[df["release_method"] == "none", "shot_kind"] = "unknown"
        if "dist_hoop" in df and "sc_distance" in df:
            df["suspect"] = ((df["dist_hoop"] - df["sc_distance"]).abs() > 4).astype(int)
    return df


# ----------------------------------------------------------------------------- passes and access
def build_passes_access(g: Game, labels: pd.DataFrame, poss: pd.DataFrame, shots: pd.DataFrame):
    fr = g.frames
    fid = fr["frame_id"].to_numpy(); ts = fr["ts_ms"].to_numpy()
    handler = labels["handler_id"].to_numpy(); poss_of = labels["poss_id"].to_numpy()
    rel = {}
    if len(shots) and "release_frame" in shots:
        s = shots.dropna(subset=["release_frame"])
        pos = pd.Series(np.arange(len(fid)), index=fid)
        for f_, sid in zip(s["release_frame"].astype(int), s["shooter_id"]):
            if f_ in pos.index:
                rel[int(pos[f_])] = int(sid)
    rel_idx = np.array(sorted(rel)) if rel else np.array([], int)
    passes, access = [], []
    for r in poss.itertuples(index=False):
        idx = np.flatnonzero(poss_of == r.poss_id)
        if idx.size < 2:
            continue
        a0, a1 = idx[0], idx[-1] + 1
        off_team, flipv = r.offense, not r.attacks_right
        pids = g.pid[a0]
        off = g.team[a0] == off_team
        if off.sum() != 5:
            continue
        tch = [(a0 + s, a0 + e, p) for s, e, p in touches(handler[a0:a1])]
        tch = [t for t in tch if t[2] in set(pids[off].tolist())]   # offensive touches only
        xy_all = norm_xy(g.xy[a0:a1], np.full(a1 - a0, flipv))
        ball_all = g.ball[a0:a1].copy(); ball_all[:, :2] = norm_xy(ball_all[:, None, :2], np.full(a1 - a0, flipv))[:, 0]
        # passes
        for (s1, e1, p1), (s2, e2, p2) in zip(tch[:-1], tch[1:]):
            if p1 == p2:
                continue
            i1, i2 = e1 - 1, s2
            sl1 = np.flatnonzero(g.pid[i1] == p1); sl2 = np.flatnonzero(g.pid[i2] == p2)
            if not (sl1.size and sl2.size):
                continue
            q1, q2 = xy_all[i1 - a0, sl1[0]], xy_all[i2 - a0, sl2[0]]
            passes.append(dict(game_id=g.game_id, poss_id=int(r.poss_id), passer_id=p1, receiver_id=p2,
                               start_frame=int(fid[i1]), end_frame=int(fid[i2]),
                               air_s=float((ts[i2] - ts[i1]) / 1000), dist=float(np.linalg.norm(q2 - q1)),
                               x0=float(q1[0]), y0=float(q1[1]), x1=float(q2[0]), y1=float(q2[1]),
                               passer_touch_s=float((e1 - s1) / FPS)))
        # access samples
        if not tch:
            continue
        hz = int(HORIZON_S * FPS)
        t_s = np.array([t[0] for t in tch]); t_e = np.array([t[1] for t in tch])
        off_sl = np.flatnonzero(off); def_sl = np.flatnonzero(~off)
        for i in range(a0, a1, SAMPLE_STEP):
            cur = np.flatnonzero((t_s <= i) & (t_e > i))
            if cur.size == 0:
                continue
            holder = tch[cur[0]][2]
            j = i + hz
            sh = rel_idx[(rel_idx > i) & (rel_idx <= j)] if rel_idx.size else rel_idx
            if sh.size:
                label = rel[int(sh[0])]
            elif j >= a1:
                continue
            else:
                inside = np.flatnonzero((t_s <= j) & (t_e > j))
                if inside.size:
                    label = tch[inside[0]][2]
                else:
                    nxt = np.flatnonzero(t_s > j)
                    if nxt.size == 0:
                        continue
                    label = tch[nxt[0]][2]
            if not (g.pid[i] == pids).all() or i + 5 >= a1 or i - 5 < a0:
                continue
            k = i - a0
            O = xy_all[k, off_sl]; D = xy_all[k, def_sl]; B = ball_all[k, :2]
            Op = xy_all[k - 5, off_sl]
            dist_h = np.linalg.norm(O - HOOP_RIGHT, axis=-1)
            speed_h = (np.linalg.norm(Op - HOOP_RIGHT, axis=-1) - dist_h) / (5 / FPS)
            nearest = np.linalg.norm(O[:, None] - D[None], axis=-1).min(1)
            for n_, sl in enumerate(off_sl):
                p = int(pids[sl])
                is_h = p == holder
                lane = np.nan if is_h else float(seg_dist(D, B, O[n_]).min())
                access.append((g.game_id, int(r.poss_id), int(fid[i]), p, holder, int(is_h),
                               float(np.linalg.norm(O[n_] - B)), lane, float(nearest[n_]),
                               float(dist_h[n_]), float(speed_h[n_]), float(O[n_, 0]), float(O[n_, 1]),
                               int(p == label)))
    cols = ["game_id", "poss_id", "frame_id", "player_id", "holder_id", "is_holder", "dist_ball",
            "lane_open", "own_open", "dist_hoop", "speed_to_hoop", "x", "y", "label"]
    return pd.DataFrame(passes), pd.DataFrame(access, columns=cols)
