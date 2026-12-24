"""Write viewer files for chosen games: positions and stored measures only, no breakdowns or RRV.

Breakdowns and RRV live in their own file per game (scripts/export_rrv.py), so that step can change
without exporting the games again. Format: viewer/DATA_FORMAT.md.
Default games: 15 January (test) games that together show all 30 teams.
Usage: uv run python scripts/export_viewer.py [--games 0021500614 ...] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nba_defense.config import INTERIM_DIR, PROCESSED_DIR as P
from nba_defense.possessions import normalise
from nba_defense.tracking import load_game

OUT = Path(os.environ.get("VIEWER_DATA", Path(__file__).resolve().parents[1] / "viewer/data"))
HEIGHTS = INTERIM_DIR.parent / "raw/nba_api/raw/players/2015-16/playerindex__asof_2016-04-13.json"
FINE = 5            # 25 Hz positions between two 5 Hz moments


def clean(a, nd):
    """Rounded nested lists, NaN as null."""
    a = np.round(np.asarray(a, float), nd); o = np.where(np.isnan(a), None, a.astype(object)); return o.tolist()


def heights():
    r = json.loads(HEIGHTS.read_text())["response"]["resultSets"][0]; d = pd.DataFrame(r["rowSet"], columns=r["headers"]); out = {}
    for i, h in zip(d["PERSON_ID"], d["HEIGHT"]):
        if isinstance(h, str) and "-" in h:
            f, n = h.split("-"); out[int(i)] = int(f) * 12 + int(n)
    return out


def outcome_text(o, pts, shot, name):
    if shot is not None and o in ("made_fg", "missed_fg"):
        return f"{'Made' if shot.made else 'Missed'} {int(shot.points_value)}PT · {name(shot.shooter_id)}"
    return {"made_fg": "Made shot", "missed_fg": "Missed shot", "foul": "Foul", "turnover": "Turnover", "free_throw": "Free throw"}.get(o, "No event found")


def export(a):
    gid, H = a; g = load_game(gid); fid = g.frames["frame_id"].to_numpy(); E = pd.read_parquet(P / f"exposure/{gid}.parquet"); n0 = int(gid)
    ro = pd.read_parquet(INTERIM_DIR / f"games/{gid}/roster.parquet"); R = {int(r.player_id): r for r in ro.itertuples()}
    abbr = {int(t): a for t, a in zip(ro["team_id"], ro["team_abbr"])}
    name = lambda i: f"{R[int(i)].first_name[:1]}. {R[int(i)].last_name}" if not pd.isna(i) and int(i) in R else "?"
    q = lambda f: (lambda d: d[d["game_id"] == n0])(pd.read_parquet(P / f, filters=[("game_id", "==", n0)]))
    ps, sh, pa = q("possessions_all.parquet").set_index("poss_id"), q("tables/shots_all.parquet"), q("tables/passes_all.parquet")
    date = str(sh["game_date"].iat[0]); date = f"{date[:4]}-{date[4:6]}-{date[6:]}"; out = OUT / gid; out.mkdir(parents=True, exist_ok=True); rows = []
    pl = lambda i: dict(id=int(i), name=name(i), num=str(R[int(i)].jersey) if int(i) in R else "?", pos=str(R[int(i)].position) if int(i) in R else "", height_in=H.get(int(i)))
    for (pid, seg), d in E.groupby(["poss_id", "seg"]):
        if len(d) < 5:
            continue
        r = ps.loc[pid]; f = d["frame_id"].to_numpy(); n = len(d); C = lambda s, k=5: d[[f"{s}_{i}" for i in range(k)]].to_numpy(float)
        XY = lambda s: np.stack([C(s + "x"), C(s + "y")], -1)
        o, de = d[[f"off_pid_{i}" for i in range(5)]].to_numpy()[0], d[[f"def_pid_{i}" for i in range(5)]].to_numpy()[0]
        # 25 Hz positions, by frame number, only from frames with the same ten players
        a0, a1 = np.searchsorted(fid, [f[0], f[-1] + 1]); ids = np.concatenate([o, de]); ix = np.arange(a0, a1); ix = ix[(np.sort(g.pid[ix], 1) == np.sort(ids)).all(1)]
        xy, b = normalise(g.xy[ix], g.ball[ix], np.full(len(ix), not r["attacks_right"])); order = np.argsort(g.pid[ix], 1); rank = np.argsort(np.argsort(ids))
        xy = np.take_along_axis(xy, order[..., None], 1)[:, rank]; m = np.arange(FINE * (n - 1) + 1) / FINE; at = np.interp(m, np.arange(n), f)
        fine = np.stack([[np.interp(at, fid[ix], xy[:, k, c]) for c in (0, 1)] for k in range(10)]).transpose(2, 0, 1); fb = np.stack([np.interp(at, fid[ix], b[:, c]) for c in range(3)], -1)
        fr = g.frames.iloc[np.searchsorted(fid, f)]; T = lambda k: float(np.interp(k, f, d["t"].to_numpy(float))); ev = []
        for p in pa[(pa["poss_id"] == pid) & pa["start_frame"].between(f[0], f[-1])].itertuples():
            ev.append(dict(t=round(T(p.start_frame), 2), t1=round(T(p.end_frame), 2), kind="pass", off=int(np.where(o == p.passer_id)[0][0]) if p.passer_id in o else -1, to=int(np.where(o == p.receiver_id)[0][0]) if p.receiver_id in o else -1,
                           label=f"{name(p.passer_id)} to {name(p.receiver_id)}"))
        S = sh[(sh["poss_id"] == pid)].sort_values("event_id")
        for s in S[S["release_frame"].between(f[0], f[-1])].itertuples():
            ev.append(dict(t=round(T(s.release_frame), 2), kind="shot", off=int(np.where(o == s.shooter_id)[0][0]) if s.shooter_id in o else -1, made=int(s.made), value=int(s.points_value),
                           label=f"{name(s.shooter_id)} {int(s.points_value)}PT {'made' if s.made else 'missed'}"))
        last = S.iloc[-1] if len(S) else None; txt = outcome_text(r["outcome"], r["points"], last, name); team = lambda t: dict(id=int(t), abbr=abbr[int(t)])
        file = f"{int(pid):03d}.json" if d["seg"].iat[0] == 0 else f"{int(pid):03d}_{int(seg)}.json"
        J = dict(meta=dict(game_id=gid, poss_id=int(pid), seg=int(seg), date=date, offense=team(r["offense"]), defense=team(r["defense"]), period=int(r["period"]), hz=5, fine=FINE, outcome=txt, points=float(r["points"]) if pd.notna(r["points"]) else None, synthetic=False),
                 players=dict(off=[pl(i) for i in o], **{"def": [pl(i) for i in de]}), t=clean(d["t"], 2), frame_id=f.tolist(), game_clock=clean(fr["game_clock"], 1), shot_clock=clean(fr["shot_clock"], 1),
                 handler=[int(h) if v else -1 for h, v in zip(d["handler"], d["live"])], last_handler=d["handler"].astype(int).tolist(), ball=clean(d[["ball_x", "ball_y", "ball_z"]], 1),
                 off=clean(XY("o"), 1), ep=clean(XY("ep"), 1), p=clean(d[[f"p_{j}{k}" for j in range(5) for k in range(5)]].to_numpy(float).reshape(n, 5, 5), 2),
                 A=clean(C("A"), 3), V=clean(C("V"), 3), T=clean(C("T"), 3), T_ep=clean(C("T_ep"), 3), E_team=clean(d["E_team"], 4), E_def=clean(C("E"), 4), d_def=clean(C("d"), 2),
                 fine=dict(off=clean(fine[:, :5], 2), ball=clean(fb, 2), **{"def": clean(fine[:, 5:], 2)}), events=sorted(ev, key=lambda e: e["t"]))
        J["def"] = clean(XY("def"), 1); (out / file).write_text(json.dumps(J, separators=(",", ":")))
        e = d["E_team"]; rows.append(dict(file=file, poss_id=int(pid), seg=int(seg), period=int(r["period"]), clock=round(float(r["clock_start"]), 1), offense=abbr[int(r["offense"])], defense=abbr[int(r["defense"])], outcome=txt, points=J["meta"]["points"],
                                          seconds=round(float(d["t"].iat[-1] - d["t"].iat[0]), 1), max_E=round(float(e.max()), 3) if e.notna().any() else None))
    rows.sort(key=lambda r: (r["period"], -r["clock"])); G = dict(id=gid, date=date, home=abbr[g.home], away=abbr[g.away], possessions=len(rows))
    (out / "index.json").write_text(json.dumps(dict(game=G, possessions=rows), separators=(",", ":"))); return G


def choose_games(must=("0021500622", "0021500623")):
    """15 January games covering all 30 teams, by augmenting paths on the games' team pairs."""
    s = pd.read_parquet(P / "tables/shots_all.parquet", columns=["game_id", "game_date", "team_id"]); s = s[s["game_date"] >= "20160101"]
    pairs = {f"{k:010d}": tuple(sorted(v.unique())) for k, v in s.groupby("game_id")["team_id"]}; pairs = {k: v for k, v in sorted(pairs.items(), reverse=True) if len(v) == 2}
    def go(left, used):
        if not left:
            return used
        t = min(left, key=lambda x: sum(x in v and set(v) <= left for v in pairs.values()))
        for k, v in pairs.items():
            if t in v and set(v) <= left:
                r = go(left - set(v), used + [k])
                if r:
                    return r
        return None
    left = {t for v in pairs.values() for t in v}; used = []
    for k in must:
        if k in pairs:
            used.append(k); left -= set(pairs[k])
    return go(left, used)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--games", nargs="*"); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); t = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    H = heights(); ids = a.games or choose_games()
    with ProcessPoolExecutor(a.workers) as ex:
        G = list(ex.map(export, [(g, H) for g in ids]))
    old = json.loads((OUT / "games.json").read_text()) if a.games and (OUT / "games.json").exists() else []
    G = sorted({x["id"]: x for x in old + G}.values(), key=lambda x: (x["date"], x["id"])); (OUT / "games.json").write_text(json.dumps(G, indent=1))
    print(len(G), "games", sum(x["possessions"] for x in G), "possessions", round(sum(f.stat().st_size for f in OUT.rglob("*.json")) / 1e6), "MB", round(time.time() - t), "s"); print([f"{x['date']} {x['away']}@{x['home']}" for x in G])


if __name__ == "__main__":
    main()
