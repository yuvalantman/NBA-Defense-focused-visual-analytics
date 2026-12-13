#!/usr/bin/env python3
"""Fetch NBA broadcast video clips for the play-by-play events of one game.

Runs on any machine with Python 3.9+ and no extra packages (standard library only),
so it can be run from a laptop when the university network cannot reach stats.nba.com.

How it links to our data
------------------------
SportVU `eventId` in the raw tracking JSON == play-by-play `EVENTNUM` == `event_id`
in data/interim/games/<GAME_ID>/events.parquet. The NBA video endpoints take the same
number as `GameEventID`, so each clip maps back to a tracking event and, through
`outcome_event`, to one of our half-court possessions.

Input: an events CSV made on the VM by scripts/export_game_events.py
       (columns: game_id, event_id, period, pbp_clock_s, EVENTMSGTYPE, description, poss_id, ...).
       Without --events-csv, pass event numbers with --event-ids.

Endpoints tried for each event, in order (GET, JSON):
  1. https://stats.nba.com/stats/videoeventsasset?GameID=<GAME_ID>&GameEventID=<EVENT_ID>
  2. https://stats.nba.com/stats/videoevents?GameID=<GAME_ID>&GameEventID=<EVENT_ID>
GameID is the 10-character id with leading zeros, e.g. 0021500002.

Expected response (from client-library documentation, still to be confirmed on a live call):
  resultSets.Meta.videoUrls[]: uuid, surl/sdur/sth (small), murl/mdur/mth (medium),
                               lurl/ldur/lth (large) -> .mp4 URL, duration (ms), thumbnail
  resultSets.playlist[]:       gi (game id), ei (event id), p (period), gc (game clock), dsc (description)
The parser also collects any '.mp4' URL anywhere in the response, in case the layout differs.

Outputs (under --out-dir, default video/<GAME_ID>/):
  raw/<EVENT_ID>.json   the full response, kept for reproducibility
  manifest.csv          one row per event: status, URLs, durations, local file
  clips/<GAME_ID>_<EVENT_ID>_<size>.mp4   only with --download

Examples:
  python3 fetch_video_clips.py --game-id 0021500002 --event-ids 4 --probe
  python3 fetch_video_clips.py --game-id 0021500002 --events-csv events_0021500002.csv --limit 20
  python3 fetch_video_clips.py --game-id 0021500002 --events-csv events_0021500002.csv --download --size m
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://stats.nba.com/stats/"
ENDPOINTS = ("videoeventsasset", "videoevents")

# Headers that the NBA stats site expects from a browser (as used by nba_api).
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
}

# EVENTMSGTYPE codes in the NBA play-by-play.
EVENT_TYPES = {
    1: "made_fg", 2: "missed_fg", 3: "free_throw", 4: "rebound", 5: "turnover",
    6: "foul", 7: "violation", 8: "substitution", 9: "timeout", 10: "jump_ball",
    11: "ejection", 12: "period_start", 13: "period_end", 18: "instant_replay",
}
DEFAULT_TYPES = (1, 2, 5, 6)  # possession-ending events: made/missed shot, turnover, foul

SIZES = {"s": "small", "m": "medium", "l": "large"}

MANIFEST_COLS = [
    "game_id", "event_id", "period", "pbp_clock_s", "event_type", "description", "poss_id",
    "endpoint", "http_status", "n_videos", "uuid",
    "url_small", "url_medium", "url_large", "dur_small_ms", "dur_medium_ms", "dur_large_ms",
    "thumbnail", "other_mp4", "local_file", "error",
]


# ----------------------------------------------------------------------------- http
def get_json(endpoint: str, game_id: str, event_id: int, timeout: float):
    """Return (status, parsed_json_or_None, error_text)."""
    url = BASE + endpoint + "?" + urllib.parse.urlencode({"GameID": game_id, "GameEventID": event_id})
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, json.loads(body.decode("utf-8")), ""
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTP {e.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, None, f"{type(e).__name__}: {e}"
    except json.JSONDecodeError as e:
        return -1, None, f"not JSON: {e}"


def download(url: str, path: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"],
                                               "Referer": "https://www.nba.com/"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(path + ".part", "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(path + ".part", path)
        return ""
    except Exception as e:  # noqa: BLE001 - report any download failure in the manifest
        if os.path.exists(path + ".part"):
            os.remove(path + ".part")
        return f"download failed: {type(e).__name__}: {e}"


# ----------------------------------------------------------------------------- parsing
def find_mp4(obj, out: list) -> list:
    """Collect every string that looks like an .mp4 URL, anywhere in the response."""
    if isinstance(obj, dict):
        for v in obj.values():
            find_mp4(v, out)
    elif isinstance(obj, list):
        for v in obj:
            find_mp4(v, out)
    elif isinstance(obj, str) and obj.startswith("http") and ".mp4" in obj:
        out.append(obj)
    return out


def parse_videos(js) -> dict:
    """Pull the documented fields out of a videoeventsasset / videoevents response."""
    rs = js.get("resultSets", {}) if isinstance(js, dict) else {}
    meta = rs.get("Meta", {}) if isinstance(rs, dict) else {}
    urls = meta.get("videoUrls", []) if isinstance(meta, dict) else []
    first = urls[0] if urls and isinstance(urls[0], dict) else {}
    known = {first.get(k) for k in ("surl", "murl", "lurl")}
    other = [u for u in dict.fromkeys(find_mp4(js, [])) if u not in known]
    return {
        "n_videos": len(urls),
        "uuid": first.get("uuid", ""),
        "url_small": first.get("surl") or "", "url_medium": first.get("murl") or "",
        "url_large": first.get("lurl") or "",
        "dur_small_ms": first.get("sdur", ""), "dur_medium_ms": first.get("mdur", ""),
        "dur_large_ms": first.get("ldur", ""),
        "thumbnail": first.get("mth") or first.get("sth") or first.get("lth") or "",
        "other_mp4": " ".join(other),
    }


# ----------------------------------------------------------------------------- inputs
def read_events(path: str, game_id: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gid = int(game_id)
    return [r for r in rows if int(float(r["game_id"])) == gid]


def as_int(x, default=-1):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-id", required=True, help="10-digit NBA game id, e.g. 0021500002")
    ap.add_argument("--events-csv", help="events CSV from scripts/export_game_events.py")
    ap.add_argument("--event-ids", help="comma-separated event numbers (instead of, or filtering, the CSV)")
    ap.add_argument("--types", default=",".join(map(str, DEFAULT_TYPES)),
                    help="EVENTMSGTYPE codes to fetch (default 1,2,5,6); 'all' for every event")
    ap.add_argument("--possessions-only", action="store_true",
                    help="only events that end one of our half-court possessions (needs poss_id in the CSV)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many events (0 = no limit)")
    ap.add_argument("--out-dir", help="output folder (default video/<GAME_ID>)")
    ap.add_argument("--download", action="store_true", help="also download the .mp4 files")
    ap.add_argument("--size", choices=sorted(SIZES), default="m", help="clip size to download: s, m or l")
    ap.add_argument("--sleep", type=float, default=1.5, help="seconds between requests (be polite)")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds per request")
    ap.add_argument("--probe", action="store_true",
                    help="fetch only the first event, print the raw response, write nothing")
    a = ap.parse_args(argv)

    game_id = a.game_id.zfill(10)
    if len(game_id) != 10 or not game_id.isdigit():
        ap.error("game id must be 10 digits, e.g. 0021500002")

    # --- which events
    if a.events_csv:
        events = read_events(a.events_csv, game_id)
        if not events:
            print(f"No rows for game {game_id} in {a.events_csv}", file=sys.stderr)
            return 1
    else:
        if not a.event_ids:
            ap.error("give --events-csv or --event-ids")
        events = [{"game_id": game_id, "event_id": e} for e in a.event_ids.split(",")]
    if a.event_ids and a.events_csv:
        keep = {int(e) for e in a.event_ids.split(",")}
        events = [r for r in events if as_int(r["event_id"]) in keep]
    if a.types != "all" and a.events_csv:
        types = {int(t) for t in a.types.split(",")}
        events = [r for r in events if as_int(r.get("EVENTMSGTYPE")) in types]
    if a.possessions_only:
        events = [r for r in events if as_int(r.get("poss_id")) >= 0]
    if a.limit:
        events = events[: a.limit]
    if a.probe:
        events = events[:1]
    if not events:
        print("No events left after filtering.", file=sys.stderr)
        return 1

    out_dir = a.out_dir or os.path.join("video", game_id)
    raw_dir, clip_dir = os.path.join(out_dir, "raw"), os.path.join(out_dir, "clips")
    if not a.probe:
        os.makedirs(raw_dir, exist_ok=True)
        if a.download:
            os.makedirs(clip_dir, exist_ok=True)

    print(f"Game {game_id}: {len(events)} events -> {out_dir if not a.probe else '(probe, nothing saved)'}")
    rows, n_ok = [], 0
    for i, ev in enumerate(events, 1):
        eid = as_int(ev["event_id"])
        row = {c: "" for c in MANIFEST_COLS}
        row.update(game_id=game_id, event_id=eid, period=ev.get("period", ""),
                   pbp_clock_s=ev.get("pbp_clock_s", ""), description=ev.get("description", ""),
                   poss_id=ev.get("poss_id", ""),
                   event_type=EVENT_TYPES.get(as_int(ev.get("EVENTMSGTYPE")), ev.get("EVENTMSGTYPE", "")))

        js, errors = None, []
        for ep in ENDPOINTS:
            status, js, err = get_json(ep, game_id, eid, a.timeout)
            row.update(endpoint=ep, http_status=status)
            if js is not None and parse_videos(js)["n_videos"] + len(find_mp4(js, [])) > 0:
                break
            errors.append(f"{ep}: {err or 'no videos in response'}")
            if status == 0:      # network failure: the second endpoint is on the same host
                break
            time.sleep(a.sleep)

        if a.probe:
            print(f"\nendpoint: {row['endpoint']}  HTTP {row['http_status']}")
            print(json.dumps(js, indent=2)[:4000] if js is not None else "; ".join(errors))
            return 0 if js is not None else 2

        if js is not None:
            with open(os.path.join(raw_dir, f"{eid}.json"), "w", encoding="utf-8") as f:
                json.dump(js, f)
            row.update(parse_videos(js))
        if row["n_videos"] in ("", 0) and not row["other_mp4"]:
            row["error"] = "; ".join(errors)
        else:
            n_ok += 1
            if a.download:
                url = row[f"url_{SIZES[a.size]}"] or (row["other_mp4"].split() or [""])[0]
                if url:
                    path = os.path.join(clip_dir, f"{game_id}_{eid}_{a.size}.mp4")
                    err = "" if os.path.exists(path) else download(url, path, a.timeout * 4)
                    row["local_file"] = path if not err else ""
                    row["error"] = err

        rows.append(row)
        flag = "ok " if not row["error"] else "-- "
        print(f"[{i:>3}/{len(events)}] {flag} event {eid:>4} {row['event_type']!s:<10} "
              f"HTTP {row['http_status']}  {row['error'] or row['url_medium'] or row['other_mp4'][:60]}")
        if row["http_status"] == 0 and i == 1:
            print("\nFirst request could not reach stats.nba.com; stopping. "
                  "Check the network (VPN off?) and try --probe.", file=sys.stderr)
            break
        time.sleep(a.sleep)

    man = os.path.join(out_dir, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{n_ok}/{len(rows)} events with video. Manifest: {man}")
    return 0 if n_ok else 2


if __name__ == "__main__":
    sys.exit(main())
