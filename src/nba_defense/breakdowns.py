"""Breakdowns and the recovery value (RRV), from the team exposure curve.

Signal     S(t) = centred 0.6 s mean of E_team, settled play only (3 s after all ten are in the
           half court; not after a shot, unless the offense keeps the ball for 3 more seconds).
Breakdown  S rises above HIGH; it ends when S falls below LOW and stays there for HOLD_S (or until a shot or the end),
           when a shot is released, or when the possession ends. Kept if it lasts at least MIN_S.
           HIGH and LOW are season percentiles of S, taken from the training games.
Onset      last moment before the start at which S was below LOW (or the first settled moment).
RRV        one value per breakdown, in points: RRV = S(peak) - mean of S over the WINDOW_S seconds after the peak.
           It is the area between the peak level and the curve, divided by the window. Large = much exposure removed
           and early; 0 = nothing removed; below 0 = it got worse. If the measured play stops inside the window (a shot
           or the end of the possession) S keeps its last value.
           "recovered" only if S fell below LOW, and stayed there, with no shot before it.
Defenders  cause = largest rise of E_j from onset to peak; credit = largest fall of E_j from peak to end.
           Both are descriptions of the curves, not proof of who made the mistake.
"""
from __future__ import annotations

import numpy as np

HZ = 5
SMOOTH = 3          # moments, 0.6 s
SETTLE_S = 3.0
MIN_S = 0.6
HOLD_S = 1.0
WINDOW_S = 2.0
EJ = [f"E_{j}" for j in range(5)]


def smooth(x):
    """Centred mean over SMOOTH moments along axis 0; shorter windows at the edges. No missing values allowed."""
    x = np.asarray(x, float); one = x.ndim == 1; x = x[:, None] if one else x
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)]); n = len(x); i = np.arange(n); h = SMOOTH // 2
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, n); y = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return y[:, 0] if one else y


def used(d):
    """Moments that count: settled play with a known exposure."""
    return ((d["t"] >= SETTLE_S - 1e-6) & d["E_team"].notna()).to_numpy()


def parts(d):
    """Index arrays of unbroken used moments. A shot splits a possession into parts."""
    i = np.flatnonzero(used(d))
    return np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(i) else []


def signal(d):
    """S(t) for the rows of one possession segment, NaN where it is not used. This is the curve the viewer draws."""
    s = np.full(len(d), np.nan); e = d["E_team"].to_numpy(float)
    for i in parts(d):
        s[i] = smooth(e[i])
    return s


def rrv_curve(s, pk):
    """RRV built up so far, for each moment from the peak to the end of the window; the last entry is RRV.

    s: smoothed exposure of one unbroken part, pk: index of the peak."""
    w = round(WINDOW_S * HZ); x = np.asarray(s[pk + 1:pk + 1 + w], float); x = np.r_[x, np.full(w - len(x), x[-1] if len(x) else s[pk])]
    return np.r_[0.0, np.cumsum(s[pk] - x) / w]


def episodes(s, high, low, stop=None, hold=round(HOLD_S * HZ)):
    """Runs [a, b] of indexes: a = first above high; b = first below low (recovered), the stop index, or the last.

    stop = first index at or after a shot release. Returns (onset, a, b, how) with how in recovered / shot / end."""
    out, i, n = [], 0, len(s); first = 0
    stops = np.sort(np.asarray([] if stop is None else stop, int))
    while i < n:
        if not s[i] > high:
            i += 1; continue
        a = i; on = a
        while on > first and s[on - 1] >= low:
            on -= 1
        if on > first:
            on -= 1                                      # the last moment below low
        nx = stops[stops >= a]; lim = nx[0] if len(nx) else n
        b = a
        while b + 1 < min(n, lim + 1) and not (s[b:min(b + hold, lim + 1)] < low).all():
            b += 1
        how = "recovered" if (s[b:min(b + hold, lim + 1)] < low).all() else "shot" if len(nx) and b >= min(lim, n - 1) else "end"
        out.append((on, a, b, how)); i = b + 1; first = i if how != "recovered" else b
    return out


NEED = ["poss_id", "seg", "frame_id", "t", "handler", "E_team"] + EJ + [f"{a}_{j}" for a in ("def_pid", "off_pid", "ox", "oy") for j in range(5)]
HOOP = np.array([88.75, 25.0])


def possession_breakdowns(d, high, low, releases=()):
    """d: exposure rows of one possession segment, in time order. releases: frame ids of shot releases."""
    return [b for i in parts(d) for b in _part(d.iloc[i], high, low, releases)]


def _part(d, high, low, releases):
    if len(d) < 2:
        return []
    f = d["frame_id"].to_numpy(); s = smooth(d["E_team"].to_numpy(float))
    if not s.max() > high:
        return []
    stop = [int(min(np.searchsorted(f, r, side="right") - 1, len(f) - 1)) for r in releases if f[0] <= r <= f[-1] + 50]
    t = d["t"].to_numpy(float); h = d["handler"].to_numpy(int); C = lambda a: d[[f"{a}_{j}" for j in range(5)]].to_numpy()
    Ej = smooth(C("E")); dp, op = C("def_pid"), C("off_pid"); i = np.arange(len(d)); rows = []
    ho = np.hypot(C("ox")[i, h] - HOOP[0], C("oy")[i, h] - HOOP[1])
    for on, a, b, how in episodes(s, high, low, stop):
        last = b - 1 if how == "recovered" else b         # last moment still above LOW
        if t[last] - t[a] < MIN_S - 1e-6:
            continue
        pk = a + int(np.argmax(s[a:b + 1])); up = Ej[pk] - Ej[on]; dn = Ej[pk] - Ej[b]; T = t[b] - t[pk]
        c, r = int(up.argmax()), int(dn.argmax())
        rows.append(dict(poss_id=int(d["poss_id"].iat[0]), seg=int(d["seg"].iat[0]), onset_frame=int(f[on]), start_frame=int(f[a]),
                         peak_frame=int(f[pk]), end_frame=int(f[b]), t_start=t[a], t_peak=t[pk], t_end=t[b], duration=t[b] - t[a],
                         ending=how, rrv=rrv_curve(s, pk)[-1], onset_E=s[on], peak_E=s[pk], end_E=s[b], removed=s[pk] - s[b], time_to_end=T,
                         rate=(s[pk] - s[b]) / T if T > 0 else np.nan, passed=bool((h[pk:b + 1] != h[pk]).any()),
                         handler_dist_peak=ho[pk], handler_id=int(op[pk, h[pk]]), cause_id=int(dp[pk, c]), cause_rise=up[c],
                         credit_id=int(dp[pk, r]), credit_drop=dn[r]))
    return rows
