"""Convert raw SportVU game archives into per-game Parquet tables (no interpretation).

Output per game, in <data>/interim/games/<game_id>/:
  frames.parquet        one row per UNIQUE timestamp (de-duplicated by timestamp_ms)
  players.parquet       10 rows per frame: team_id, player_id, x, y, z (feet, raw)
  events.parquet        one row per tracking event + joined play-by-play fields
  event_frames.parquet  (event_id, frame_id) links: a frame can belong to several events
  roster.parquet        players/teams listed in the game file
  qa.json               counts for this game (also appended to qa/convert_log.csv)

Design choices (from the inspection of 01.01.2016.CHA.at.TOR):
  * Frames are keyed by timestamp, not game clock: the clock is frozen during dead
    balls, so clock-keyed de-duplication would merge distinct frames.
  * Duplicate copies of a timestamp are compared; differing copies are counted, not hidden.
  * Raw coordinates are kept (no clipping, no court flipping); a flag count is recorded.
  * Missing ball -> NaN ball_x/y/z and has_ball=False. Nothing is interpolated.
  * Events join the play-by-play on EVENTNUM; clock_gap_s says how far the PBP clock is
    outside the event's tracked clock window (0 = inside). No tolerance is applied here.

Usage (from the repo root):
    uv run python -m nba_defense.convert --limit 2
    uv run python -m nba_defense.convert --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import py7zr

COURT_X, COURT_Y = 94.0, 50.0
CLOCK_TOL_S = 1.0  # used only for the convenience flag clock_agrees
PBP_COLS = [
    "GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING",
    "HOMEDESCRIPTION", "NEUTRALDESCRIPTION", "VISITORDESCRIPTION",
    "PLAYER1_ID", "PLAYER2_ID", "PLAYER3_ID",
    "PLAYER1_TEAM_ID", "PLAYER2_TEAM_ID", "PLAYER3_TEAM_ID", "SCORE", "SCOREMARGIN",
]
QA_FIELDS = [
    "game_id", "status", "message", "seconds", "n_events", "n_empty_events", "n_moments_raw",
    "n_frames", "n_dup_conflicts", "n_frames_no_ball", "n_frames_not_10_players",
    "n_gaps_gt_100ms", "n_gaps_gt_5s", "max_gap_ms", "n_positions", "n_oob", "n_oob_gt3ft",
    "n_unknown_players", "n_pbp_rows", "n_events_pbp_matched", "n_events_clock_agree",
    "n_tracking_no_pbp", "n_pbp_no_tracking",
]


# ---------------------------------------------------------------------------- PBP
def load_pbp(path: Path) -> pd.DataFrame:
    pbp = pd.read_csv(path, usecols=PBP_COLS, low_memory=False)
    mmss = pbp["PCTIMESTRING"].astype(str).str.split(":", expand=True).astype(float)
    pbp["pbp_clock_s"] = mmss[0] * 60 + mmss[1]
    return pbp


# ---------------------------------------------------------------------------- parse
def parse_game(d: dict, pbp: pd.DataFrame | None) -> tuple[dict[str, pd.DataFrame], dict]:
    gid_str = d["gameid"]
    gid = int(gid_str)
    events = d["events"]

    frames: dict[int, list] = {}
    conflicts = n_raw = 0
    links: list[tuple[int, int]] = []
    ev_rows: list[dict] = []
    roster: dict[tuple[int, int], dict] = {}

    for ev in events:
        eid = int(ev["eventId"])
        for side in ("home", "visitor"):
            team = ev.get(side) or {}
            for p in team.get("players", []):
                roster[(team["teamid"], p["playerid"])] = dict(
                    game_id=gid, team_id=team["teamid"], player_id=p["playerid"], side=side,
                    team_abbr=team.get("abbreviation"), first_name=p.get("firstname"),
                    last_name=p.get("lastname"), jersey=p.get("jersey"), position=p.get("position"),
                )
        ms = ev["moments"]
        for m in ms:
            n_raw += 1
            ts = m[1]
            old = frames.get(ts)
            if old is None:
                frames[ts] = m
            elif old[5] != m[5] or old[0] != m[0] or old[2] != m[2]:
                conflicts += 1
            links.append((eid, ts))
        if ms:
            period = ms[0][0]
            clocks = [m[2] for m in ms if m[0] == period]
            ev_rows.append(dict(event_id=eid, period=period, n_moments=len(ms),
                                ts_first=min(m[1] for m in ms), ts_last=max(m[1] for m in ms),
                                clock_hi=max(clocks), clock_lo=min(clocks)))
        else:
            ev_rows.append(dict(event_id=eid, period=np.nan, n_moments=0, ts_first=np.nan,
                                ts_last=np.nan, clock_hi=np.nan, clock_lo=np.nan))

    ts_sorted = sorted(frames)
    n = len(ts_sorted)
    frame_of = {ts: i for i, ts in enumerate(ts_sorted)}

    period = np.empty(n, np.int8)
    clock = np.empty(n, np.float32)
    shot = np.empty(n, np.float32)
    ball = np.full((n, 3), np.nan, np.float32)
    has_ball = np.zeros(n, bool)
    n_players = np.zeros(n, np.int8)
    pf, pt, pp, px, py_, pz = [], [], [], [], [], []
    for i, ts in enumerate(ts_sorted):
        m = frames[ts]
        period[i], clock[i] = m[0], m[2]
        shot[i] = np.nan if m[3] is None else m[3]
        for e in m[5]:
            if e[0] == -1:  # ball
                ball[i] = (e[2], e[3], e[4])
                has_ball[i] = True
            else:
                pf.append(i); pt.append(e[0]); pp.append(e[1]); px.append(e[2]); py_.append(e[3]); pz.append(e[4])
                n_players[i] += 1

    ts_arr = np.array(ts_sorted, dtype=np.int64)
    dt = np.full(n, np.nan, np.float32)
    if n > 1:
        dt[1:] = np.diff(ts_arr)
    gid_col = np.full(n, gid, np.int32)
    frames_df = pd.DataFrame(dict(
        game_id=gid_col, frame_id=np.arange(n, dtype=np.int32), ts_ms=ts_arr, period=period,
        game_clock=clock, shot_clock=shot, dt_ms=dt, has_ball=has_ball, n_players=n_players,
        ball_x=ball[:, 0], ball_y=ball[:, 1], ball_z=ball[:, 2]))

    px_a, py_a = np.array(px, np.float32), np.array(py_, np.float32)
    players_df = pd.DataFrame(dict(
        game_id=np.full(len(pf), gid, np.int32), frame_id=np.array(pf, np.int32),
        team_id=np.array(pt, np.int64), player_id=np.array(pp, np.int64),
        x=px_a, y=py_a, z=np.array(pz, np.float32)))

    ef_df = pd.DataFrame(links, columns=["event_id", "ts_ms"])
    ef_df["frame_id"] = ef_df["ts_ms"].map(frame_of).astype(np.int32)
    ef_df.insert(0, "game_id", np.int32(gid))
    ef_df = ef_df[["game_id", "event_id", "frame_id"]]

    ev_df = pd.DataFrame(ev_rows)
    ev_df.insert(0, "game_id", np.int32(gid))
    ev_df["empty"] = ev_df["n_moments"] == 0
    n_pbp_rows = 0
    pbp_nums: set[int] = set()
    if pbp is not None:
        g = pbp[pbp["GAME_ID"] == gid].drop(columns=["GAME_ID", "PCTIMESTRING"])
        n_pbp_rows = len(g)
        pbp_nums = set(g["EVENTNUM"].astype(int))
        g = g.rename(columns={"EVENTNUM": "event_id", "PERIOD": "pbp_period"})
        ev_df = ev_df.merge(g, on="event_id", how="left")
        ev_df["pbp_matched"] = ev_df["EVENTMSGTYPE"].notna()
        for c in ("PLAYER1_TEAM_ID", "PLAYER2_TEAM_ID", "PLAYER3_TEAM_ID"):
            ev_df[c] = pd.to_numeric(ev_df[c], errors="coerce").astype("Int64")
        same_period = ev_df["pbp_period"] == ev_df["period"]
        gap = np.maximum.reduce([ev_df["clock_lo"] - ev_df["pbp_clock_s"],
                                 ev_df["pbp_clock_s"] - ev_df["clock_hi"],
                                 np.zeros(len(ev_df))])
        ev_df["period_agrees"] = same_period
        ev_df["clock_gap_s"] = np.where(same_period & ~ev_df["empty"], gap, np.nan)
        ev_df["clock_agrees"] = same_period & (ev_df["clock_gap_s"] <= CLOCK_TOL_S)
    else:
        ev_df["pbp_matched"] = False
        ev_df["clock_agrees"] = False

    roster_df = pd.DataFrame(list(roster.values()))
    pairs = players_df[["team_id", "player_id"]].drop_duplicates()
    unknown = sum((t, p) not in roster for t, p in zip(pairs["team_id"], pairs["player_id"]))

    dx = np.maximum.reduce([-px_a, px_a - COURT_X, np.zeros_like(px_a)])
    dy = np.maximum.reduce([-py_a, py_a - COURT_Y, np.zeros_like(py_a)])
    out = np.hypot(dx, dy)
    gaps = dt[1:] if n > 1 else np.array([], np.float32)
    nonempty = ~ev_df["empty"]
    qa = dict(
        game_id=gid_str, n_events=len(ev_df), n_empty_events=int(ev_df["empty"].sum()),
        n_moments_raw=n_raw, n_frames=n, n_dup_conflicts=conflicts,
        n_frames_no_ball=int((~has_ball).sum()), n_frames_not_10_players=int((n_players != 10).sum()),
        n_gaps_gt_100ms=int((gaps > 100).sum()), n_gaps_gt_5s=int((gaps > 5000).sum()),
        max_gap_ms=float(gaps.max()) if len(gaps) else 0.0,
        n_positions=len(px_a), n_oob=int((out > 0).sum()), n_oob_gt3ft=int((out > 3).sum()),
        n_unknown_players=int(unknown), n_pbp_rows=n_pbp_rows,
        n_events_pbp_matched=int((ev_df["pbp_matched"] & nonempty).sum()),
        n_events_clock_agree=int((ev_df["clock_agrees"] & nonempty).sum()),
        n_tracking_no_pbp=int((~ev_df["pbp_matched"] & nonempty).sum()),
        n_pbp_no_tracking=len(pbp_nums - set(ev_df["event_id"])),
    )
    tables = dict(frames=frames_df, players=players_df, events=ev_df, event_frames=ef_df, roster=roster_df)
    return tables, qa


# ---------------------------------------------------------------------------- IO
def convert_archive(archive: Path, pbp: pd.DataFrame | None, games_dir: Path, tmp_root: Path) -> dict:
    t0 = time.time()
    with py7zr.SevenZipFile(archive) as z:
        gid = Path(z.getnames()[0]).stem
        final = games_dir / gid
        if (final / "qa.json").exists():
            return dict(game_id=gid, status="skipped", seconds=0)
        tmp = Path(tempfile.mkdtemp(prefix=f"{gid}_", dir=tmp_root))
        try:
            z.extractall(tmp)
            d = json.loads(next(p for p in tmp.rglob("*.json")).read_text())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # JSON is in memory now
    tables, qa = parse_game(d, pbp)
    part = games_dir / f"{gid}.partial"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(part / f"{name}.parquet", index=False, compression="zstd")
    qa.update(status="ok", message="", seconds=round(time.time() - t0, 1))
    (part / "qa.json").write_text(json.dumps(qa, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    part.rename(final)
    return qa


_PBP: pd.DataFrame | None = None
_DIRS: tuple[Path, Path] | None = None


def _init(pbp_path: str, games_dir: str, tmp_root: str) -> None:
    global _PBP, _DIRS
    _PBP = load_pbp(Path(pbp_path)) if pbp_path else None
    _DIRS = (Path(games_dir), Path(tmp_root))


def _work(archive: str) -> dict:
    try:
        return convert_archive(Path(archive), _PBP, *_DIRS)
    except Exception as e:  # keep going; the failure is logged
        return dict(game_id=Path(archive).stem, status="failed",
                    message=f"{type(e).__name__}: {e}", seconds=0,
                    traceback=traceback.format_exc(limit=3))


def main() -> int:
    from tqdm import tqdm

    from .config import ARCHIVE_DIR, INTERIM_DIR, PBP_DIR, QA_DIR, ensure_dirs

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only the first N archives")
    ap.add_argument("--game", help="only archives whose file name contains this text")
    ap.add_argument("--workers", type=int, default=1, help="parallel games (each needs ~1.5 GB RAM)")
    ap.add_argument("--pbp", default=str(PBP_DIR / "2015-16_pbp.csv"))
    args = ap.parse_args()

    ensure_dirs()
    games_dir, tmp_root = INTERIM_DIR / "games", INTERIM_DIR / "_tmp"
    games_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    archives = sorted(ARCHIVE_DIR.glob("*.7z"))
    if args.game:
        archives = [a for a in archives if args.game in a.name]
    if args.limit:
        archives = archives[: args.limit]
    print(f"{len(archives)} archives, {args.workers} worker(s)")

    log_path = QA_DIR / "convert_log.csv"
    new = not log_path.exists()
    counts: dict[str, int] = {}
    with log_path.open("a", newline="") as lf, ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(args.pbp, str(games_dir), str(tmp_root))
    ) as ex:
        w = csv.DictWriter(lf, fieldnames=["utc_time", *QA_FIELDS], extrasaction="ignore")
        if new:
            w.writeheader()
        futs = [ex.submit(_work, str(a)) for a in archives]
        for f in tqdm(as_completed(futs), total=len(futs), unit="game"):
            r = f.result()
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if r["status"] == "failed":
                print("FAILED", r["game_id"], r["message"])
            if r["status"] != "skipped":
                r["utc_time"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
                w.writerow(r)
                lf.flush()
    print("summary:", counts)
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
