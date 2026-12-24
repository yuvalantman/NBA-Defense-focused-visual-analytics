"""Write breakdowns and RRV for the games already in viewer/data: one rrv.json per game.

This is the only file the viewer reads for this step. The viewer shows whatever columns are listed here,
so to change the step: edit breakdowns.py, run run_breakdowns.py, run this script, reload the page.
Usage: uv run python scripts/export_rrv.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nba_defense.breakdowns import HOLD_S, MIN_S, SETTLE_S, SMOOTH, WINDOW_S, parts, rrv_curve, signal
from nba_defense.config import INTERIM_DIR, PROCESSED_DIR as P

OUT = Path(os.environ.get("VIEWER_DATA", Path(__file__).resolve().parents[1] / "viewer/data"))
# key in breakdowns.parquet (or added below), label, type, digits, help
COLUMNS = [("rrv", "RRV (points)", "number", 3, f"Recovery value: average exposure removed during the {WINDOW_S:g} seconds after the peak. Higher = more removed, and sooner."),
           ("rank", "Better than", "percent", 0, "Share of October-December breakdowns with a lower RRV"),
           ("duration", "Lasted (s)", "number", 1, "From crossing the start line to the end of the breakdown"),
           ("peak_E", "Peak exposure", "number", 2, "Highest smoothed team exposure, in points"),
           ("ending", "Breakdown ended with", "text", 0, f"Recovery: exposure fell below the lower line and stayed there for {HOLD_S:g} s, or until a shot. Shot: a shot was released first. Possession end: the possession ended first."),
           ("result", "Result of the possession", "text", 0, "First shot after the breakdown started; without a shot, the event that ended the possession"),
           ("when", "When", "text", 0, "Time of that event, compared with the end of the breakdown"),
           ("credit_id", "Largest own recovery", "player", 0, "Defender whose own exposure fell most from the peak to the end")]
ENDINGS = {"recovered": "Recovery", "shot": "Shot", "end": "Possession end"}


def results(gid, b):
    """What the breakdown led to, and when. Shots: release frame. Turnovers and fouls: end of the possession (event times are not exact)."""
    n = int(gid); q = lambda f: (lambda d: d[d["game_id"] == n])(pd.read_parquet(P / f, filters=[("game_id", "==", n)])); po, sh = q("possessions_all.parquet").set_index("poss_id"), q("tables/shots_all.parquet")
    ro = pd.read_parquet(INTERIM_DIR / f"games/{gid}/roster.parquet"); nm = {int(r.player_id): f"{r.first_name[:1]}. {r.last_name}" for r in ro.itertuples()}
    ev = pd.read_parquet(INTERIM_DIR / f"games/{gid}/events.parquet").drop_duplicates("event_id").set_index("event_id"); out = []
    for r in b.itertuples():
        s = sh[(sh["poss_id"] == r.poss_id)].sort_values("event_id"); s1 = s[s["release_frame"] >= r.start_frame]; o = po.loc[r.poss_id]; f = None
        if len(s1) or o["outcome"] in ("made_fg", "missed_fg"):
            z = s1.iloc[0] if len(s1) else s[s["release_frame"].isna()].iloc[-1] if s["release_frame"].isna().any() else None
            text = ("Made shot" if o["outcome"] == "made_fg" else "Missed shot") if z is None else f"{'Made' if z.made else 'Missed'} {int(z.points_value)}PT, {nm.get(int(z.shooter_id), '?')}"; f = float(z.release_frame) if len(s1) else None
        elif o["outcome"] == "turnover":
            e = ev.loc[o["outcome_event"]] if o["outcome_event"] in ev.index else None; st = e is not None and pd.notna(e["PLAYER2_ID"]) and int(e["PLAYER2_ID"]) in nm
            text = f"Steal, {nm[int(e['PLAYER2_ID'])]}" if st else "Turnover"; f = float(o["frame_end"])
        else:
            text = {"foul": "Foul", "free_throw": "Free throw"}.get(o["outcome"], "No event found"); f = float(o["frame_end"]) if o["outcome"] == "foul" else None
        gap = None if f is None else (f - r.end_frame) / 25
        # a breakdown that ended with a shot ends at the last touch, just before the release
        out.append((text, "–" if gap is None else "During" if gap <= 0.2 or (r.ending != "recovered" and gap <= 0.8) else f"{gap:.1f} s after"))
    return out


def main():
    t = time.time(); S = json.loads((P / "breakdowns/summary.json").read_text()); B = pd.read_parquet(P / "breakdowns/breakdowns.parquet"); size = 0; pct = np.array(S["rrv"]["percentiles"])
    B["rank"] = np.interp(B.rrv, pct, np.arange(101))
    d = dict(title="Breakdowns and RRV", settle_s=SETTLE_S, window_s=WINDOW_S, high=S["high"], low=S["low"], rrv_median=float(pct[50]),
             text=f"RRV is one number per breakdown: how much exposure the defense removed on average during the {WINDOW_S:g} seconds after the peak, in points. More removed, and sooner, gives a higher RRV. 0 means nothing was removed. "
                  f"A breakdown starts when team exposure ({SMOOTH / 5:.1f} s average) rises above {S['high']:.2f}, the highest {100 - S['high_pct']:g}% of moments. It ends when exposure falls below {S['low']:.2f} and stays there for {HOLD_S:g} s, "
                  f"at a shot, or at the end of the possession. It must last at least {MIN_S} s. The first {SETTLE_S:g} s are not counted.")
    for G in json.loads((OUT / "games.json").read_text()):
        gid = G["id"]; E = pd.read_parquet(P / f"exposure/{gid}.parquet", columns=["poss_id", "seg", "frame_id", "t", "E_team"]); b = B[B["game_id"] == int(gid)].sort_values(["poss_id", "t_start"]).copy(); have = {(r["poss_id"], r["seg"]) for r in json.loads((OUT / gid / "index.json").read_text())["possessions"]}
        g0 = {k: g for k, g in E.groupby(["poss_id", "seg"]) if k in have}; raw = {k: signal(g) for k, g in g0.items()}; b[["result", "when"]] = results(gid, b)
        sig = {f"{p}_{s}": [None if np.isnan(v) else round(float(v), 4) for v in x] for (p, s), x in raw.items()}
        rows = []
        for r in b.to_dict("records"):
            k = (r["poss_id"], r["seg"])
            if k in have:
                r["credit_id"] = r["credit_id"] if r["credit_drop"] >= 0.01 else None      # nobody, if no one's own exposure moved
                v = [ENDINGS[r[c]] if c == "ending" else None if pd.isna(r[c]) else r[c] if ty == "text" else int(r[c]) if ty == "player" else round(float(r[c]), 4) for c, _, ty, _, _ in COLUMNS]
                f = g0[k]["frame_id"].to_numpy(); i = int(np.searchsorted(f, r["peak_frame"])); e = i + int(np.argmax(np.r_[np.isnan(raw[k][i:]), True])); c = rrv_curve(raw[k][:e], i); assert abs(c[-1] - r["rrv"]) < 1e-3
                rows.append(dict(poss=f"{k[0]}_{k[1]}", start=round(r["t_start"], 2), peak=round(r["t_peak"], 2), end=round(r["t_end"], 2), build=[round(float(x), 4) for x in c], values=v))
        J = dict(definition=d, columns=[dict(key=k, label=l, type=ty, digits=n, help=h) for k, l, ty, n, h in COLUMNS], breakdowns=rows, signal=sig)
        f = OUT / gid / "rrv.json"; f.write_text(json.dumps(J, separators=(",", ":"))); size += f.stat().st_size; print(gid, len(rows), end=" | ")
    print("\n", round(size / 1e6, 1), "MB", round(time.time() - t), "s")


if __name__ == "__main__":
    main()
