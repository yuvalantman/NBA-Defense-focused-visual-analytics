"""Read-only checks on one raw SportVU game: duplicates, frame spacing, entries per
frame, coordinate ranges, and the join to the play-by-play CSV."""
import json, shutil, statistics, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path

import py7zr

archive, workdir, pbp_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tmp = Path(tempfile.mkdtemp(prefix="inspect_", dir=workdir))
try:
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(tmp)
    d = json.loads(next(p for p in tmp.rglob("*") if p.is_file()).read_text())
finally:
    shutil.rmtree(tmp, ignore_errors=True)

gid = d["gameid"]
events = d["events"]
print("game:", gid, d["gamedate"], "| events:", len(events))

# --- duplicates keyed by timestamp ------------------------------------------------
sig_by_ts, conflicts, total = {}, 0, 0
clock_to_ts = defaultdict(set)
entries, quarters, shot_none = Counter(), Counter(), 0
xs, ys, zs = [], [], []
ball_first, teams_per_frame = 0, Counter()
for ev in events:
    for m in ev["moments"]:
        total += 1
        q, ts, clock, shot, _, ents = m
        quarters[q] += 1
        shot_none += shot is None
        entries[len(ents)] += 1
        clock_to_ts[(q, clock)].add(ts)
        ball_first += bool(ents) and ents[0][0] == -1
        teams_per_frame[len({e[0] for e in ents if e[0] != -1})] += 1
        sig = tuple((e[0], e[1], e[2], e[3], e[4]) for e in ents)
        old = sig_by_ts.get(ts)
        if old is None:
            sig_by_ts[ts] = sig
            for e in ents:
                if e[0] == -1:
                    zs.append(e[4])
                else:
                    xs.append(e[2]); ys.append(e[3])
        elif old != sig:
            conflicts += 1
print("total moments:", total, "| distinct timestamps:", len(sig_by_ts))
print("duplicate moments whose coordinates DIFFER from the first copy:", conflicts)
print("distinct (quarter, clock):", len(clock_to_ts),
      "| clock values shared by >1 timestamp (stopped clock):",
      sum(len(v) > 1 for v in clock_to_ts.values()))

# --- spacing -------------------------------------------------------------------
ts_sorted = sorted(sig_by_ts)
diffs = Counter(b - a for a, b in zip(ts_sorted, ts_sorted[1:]))
print("frame spacing ms, most common:", diffs.most_common(6))
print("gaps > 100 ms:", sum(c for k, c in diffs.items() if k > 100),
      "| largest gap ms:", max(diffs))

# --- structure -----------------------------------------------------------------
print("entries per moment:", dict(entries))
print("moments whose first entry is the ball:", ball_first, "of", total)
print("teams per frame:", dict(teams_per_frame))
print("moments per quarter:", dict(sorted(quarters.items())))
print("shot_clock is None:", shot_none)
print(f"x range {min(xs):.1f}..{max(xs):.1f} | y range {min(ys):.1f}..{max(ys):.1f} | "
      f"ball z max {max(zs):.1f}")
mpe = [len(e["moments"]) for e in events]
print("moments per event min/median/max:", min(mpe), statistics.median(mpe), max(mpe))
ids = [e["eventId"] for e in events]
print("eventId types:", {type(i).__name__ for i in ids}, "| unique:", len(set(ids)),
      "| range:", min(map(int, ids)), "..", max(map(int, ids)))

# --- play-by-play join ------------------------------------------------------------
import pandas as pd

pbp = pd.read_csv(pbp_csv, low_memory=False)
print("\nPBP shape:", pbp.shape)
print("PBP columns:", list(pbp.columns))
if {"GAME_ID", "EVENTNUM"} <= set(pbp.columns):
    print("GAME_ID dtype:", pbp["GAME_ID"].dtype, "| sample:", pbp["GAME_ID"].iloc[0])
    g = pbp[pbp["GAME_ID"].astype(str).str.lstrip("0") == str(gid).lstrip("0")]
    print("PBP rows for this game:", len(g), "| unique EVENTNUM:", g["EVENTNUM"].nunique())
    track = set(map(int, ids))
    pb = set(g["EVENTNUM"].astype(int))
    print("tracking eventIds found in PBP:", len(track & pb), "of", len(track))
    print("PBP EVENTNUM missing from tracking:", len(pb - track), "of", len(pb))
    print(g.head(4).to_string(max_colwidth=40))
else:
    print("GAME_ID / EVENTNUM columns not found; check the column list above")
