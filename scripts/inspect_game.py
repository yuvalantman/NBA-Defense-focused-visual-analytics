"""Print the structure of one raw SportVU game archive (read-only)."""
import json, shutil, sys, tempfile
from pathlib import Path

import py7zr

archive, workdir = Path(sys.argv[1]), Path(sys.argv[2])
tmp = Path(tempfile.mkdtemp(prefix="inspect_", dir=workdir))
try:
    with py7zr.SevenZipFile(archive) as z:
        print("members:", z.getnames()[:5])
        z.extractall(tmp)
    files = [p for p in tmp.rglob("*") if p.is_file()]
    print("files:", [(p.name, round(p.stat().st_size / 1e6, 1)) for p in files], "(MB)")
    d = json.loads(files[0].read_text())
    print("top-level keys:", list(d))
    ev = d["events"]
    print("n events:", len(ev), "| event keys:", list(ev[0]))
    e = ev[0]
    for k, v in e.items():
        if k != "moments":
            print(f"  {k}:", str(v)[:200])
    print("moments in event 0:", len(e["moments"]))
    for m in e["moments"][:2]:
        print("  moment:", str(m)[:300])
    total = sum(len(x["moments"]) for x in ev)
    print("total moments (all events):", total)
    keys = {(m[0], m[2]) for x in ev for m in x["moments"]}
    print("distinct (quarter, game_clock):", len(keys))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
