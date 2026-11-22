"""Read-only checks 2: does the PBP join agree on period AND clock? Plus gaps,
missing-ball runs, empty events and out-of-bounds coordinates."""
import json, shutil, sys, tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import py7zr

archive, workdir, pbp_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tmp = Path(tempfile.mkdtemp(prefix="inspect_", dir=workdir))
try:
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(tmp)
    d = json.loads(next(p for p in tmp.rglob("*") if p.is_file()).read_text())
finally:
    shutil.rmtree(tmp, ignore_errors=True)

gid, events = d["gameid"], d["events"]

# ---- PBP numbering ---------------------------------------------------------------
pbp = pd.read_csv(pbp_csv, low_memory=False)
g = pbp[pbp["GAME_ID"].astype(str).str.lstrip("0") == str(gid).lstrip("0")].copy()
en = g["EVENTNUM"].astype(int).sort_values().to_numpy()
print("PBP EVENTNUM min/max:", en.min(), en.max(), "| n:", len(en),
      "| gaps (missing numbers inside range):", (en.max() - en.min() + 1) - len(en))
print("PBP EVENTNUM equals 0..n-1 row counter?", bool((en == range(len(en))).all()))

# ---- join by clock -----------------------------------------------------------------
def clock_s(s):
    m, sec = str(s).split(":")
    return int(m) * 60 + int(sec)

g["clk"] = g["PCTIMESTRING"].map(clock_s)
pb = g.set_index(g["EVENTNUM"].astype(int))
ok = bad = 0
bad_ex, empty_ids, unmatched = [], [], []
for e in events:
    eid = int(e["eventId"])
    ms = e["moments"]
    if not ms:
        empty_ids.append(eid); continue
    if eid not in pb.index:
        unmatched.append(eid); continue
    qs = {m[0] for m in ms}
    lo, hi = min(m[2] for m in ms), max(m[2] for m in ms)
    row = pb.loc[eid]
    good = int(row["PERIOD"]) in qs and lo - 1 <= row["clk"] <= hi + 1
    ok += good; bad += (not good)
    if not good and len(bad_ex) < 5:
        bad_ex.append((eid, sorted(qs), round(lo, 1), round(hi, 1), int(row["PERIOD"]), row["PCTIMESTRING"]))
print(f"\nmatched events where PERIOD and PBP clock fall inside the event's tracked clock window: {ok} ok, {bad} not")
print("examples not agreeing (eventId, tracking quarters, clock lo, hi, PBP period, PBP clock):", bad_ex)
print("events with 0 moments:", len(empty_ids), empty_ids[:10])
print("tracking events with no PBP row (non-empty):", len(unmatched), unmatched[:10])
print("PBP rows with no tracking event:", sorted(set(en) - {int(e['eventId']) for e in events})[:10])

# ---- gaps, missing ball, out of bounds -------------------------------------------------
seen = {}
for e in events:
    for m in e["moments"]:
        seen.setdefault(m[1], m)
ts = sorted(seen)
gaps = sorted(((b - a, a, b) for a, b in zip(ts, ts[1:]) if b - a > 100), reverse=True)
print("\n10 largest gaps (ms, quarter, clock before, clock after):")
for gap, a, b in gaps[:10]:
    print("  ", gap, seen[a][0], seen[a][2], seen[b][2])
print("gap size buckets (ms):", Counter("100-500" if x[0] <= 500 else "500-5000" if x[0] <= 5000 else ">5000" for x in gaps))

run = longest = 0
no_ball = 0
for t in ts:
    nb = seen[t][5][0][0] != -1
    no_ball += nb
    run = run + 1 if nb else 0
    longest = max(longest, run)
print("\nunique frames without ball:", no_ball, "| longest consecutive run (frames):", longest)

n = oob = far = 0
for t in ts:
    for en_ in seen[t][5]:
        if en_[0] == -1:
            continue
        n += 1
        x, y = en_[2], en_[3]
        oob += not (0 <= x <= 94 and 0 <= y <= 50)
        far += not (-3 <= x <= 97 and -3 <= y <= 53)
print(f"player positions outside 0..94 x 0..50: {oob} of {n} ({100*oob/n:.2f}%) | more than 3 ft outside: {far}")
