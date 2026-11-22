"""Tests for nba_defense.convert on a small synthetic game with known properties."""
import copy
import json

import numpy as np
import pandas as pd
import py7zr
import pytest

from nba_defense.convert import convert_archive, load_pbp, parse_game

TS0 = 1_451_695_252_003


def moment(i, period=1, clock=None, ball=True):
    """Frame i: 10 players on a grid, ball at (20, 20, 3)."""
    ents = [[-1, -1, 20.0, 20.0, 3.0]] if ball else []
    for t in (1, 2):
        for p in range(5):
            ents.append([t, t * 100 + p, 5.0 + 10 * p + i * 0.01, 10.0 * t, 0.0])
    return [period, TS0 + i * 40, 700.0 - i * 0.04 if clock is None else clock,
            None if i % 5 == 0 else 12.0, None, ents]


def make_game():
    """Frames 0..199. Events overlap (60..99 in two events), one event is empty."""
    team = lambda tid, base: dict(name="T", teamid=tid, abbreviation="T%d" % tid, players=[
        dict(lastname="L", firstname="F", playerid=tid * 100 + p, jersey=str(p), position="G")
        for p in range(5)])
    mk = lambda eid, a, b: dict(eventId=str(eid), visitor=team(1, 0), home=team(2, 0),
                                moments=[moment(i, ball=(i != 70)) for i in range(a, b)])
    events = [mk(1, 0, 100), mk(2, 60, 160), mk(3, 150, 200), mk(4, 0, 0)]
    return dict(gameid="0021500492", gamedate="2016-01-01", events=events)


def make_pbp(tmp_path):
    # event 1 window clock 696.04..700 -> 698 inside; event 2 window 693.6..697.6 -> 701 outside by 3.4
    # event 3 PBP period 2 -> period disagrees; EVENTNUM 9 exists only in PBP; other game row ignored
    rows = [
        (21500492, 1, 1, 0, 1, "11:38", "a", None, None, 1, 0, 0, 1, 0, 0, None, None),
        (21500492, 2, 2, 0, 1, "11:41", "b", None, None, 1, 0, 0, 1, 0, 0, None, None),
        (21500492, 3, 4, 0, 2, "11:50", "c", None, None, 1, 0, 0, 1, 0, 0, None, None),
        (21500492, 9, 4, 0, 1, "11:00", "d", None, None, 1, 0, 0, 1, 0, 0, None, None),
        (21500001, 1, 4, 0, 1, "11:00", "x", None, None, 1, 0, 0, 1, 0, 0, None, None),
    ]
    cols = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING",
            "HOMEDESCRIPTION", "NEUTRALDESCRIPTION", "VISITORDESCRIPTION", "PLAYER1_ID", "PLAYER2_ID",
            "PLAYER3_ID", "PLAYER1_TEAM_ID", "PLAYER2_TEAM_ID", "PLAYER3_TEAM_ID", "SCORE", "SCOREMARGIN"]
    p = tmp_path / "pbp.csv"
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    return load_pbp(p)


def test_frames_are_deduplicated_by_timestamp():
    t, qa = parse_game(make_game(), None)
    assert qa["n_moments_raw"] == 100 + 100 + 50
    assert qa["n_frames"] == 200
    assert qa["n_dup_conflicts"] == 0
    f = t["frames"]
    assert f["ts_ms"].is_monotonic_increasing and f["ts_ms"].is_unique
    assert (f["dt_ms"].dropna() == 40).all()
    assert len(t["event_frames"]) == 250  # every (event, moment) link is kept


def test_conflicting_duplicate_is_counted_not_hidden():
    g = make_game()
    g["events"][1]["moments"][5][5][3][2] += 1.0  # frame 65 copy in event 2 differs
    _, qa = parse_game(g, None)
    assert qa["n_dup_conflicts"] == 1


def test_missing_ball_is_flagged_not_filled():
    t, qa = parse_game(make_game(), None)
    f = t["frames"]
    assert qa["n_frames_no_ball"] == 1
    row = f[~f["has_ball"]].iloc[0]
    assert row["frame_id"] == 70 and np.isnan(row["ball_x"])


def test_every_frame_has_ten_players_and_roster_matches():
    t, qa = parse_game(make_game(), None)
    assert len(t["players"]) == 10 * qa["n_frames"]
    assert qa["n_frames_not_10_players"] == 0 and qa["n_unknown_players"] == 0
    assert len(t["roster"]) == 10


def test_out_of_bounds_counts():
    g = make_game()
    g["events"][0]["moments"][0][5][1][2] = -2.0    # 2 ft outside
    g["events"][0]["moments"][1][5][1][2] = 100.0   # 6 ft outside
    _, qa = parse_game(g, None)
    assert qa["n_oob"] == 2 and qa["n_oob_gt3ft"] == 1


def test_pbp_join_and_clock_gap(tmp_path):
    t, qa = parse_game(make_game(), make_pbp(tmp_path))
    e = t["events"].set_index("event_id")
    assert qa["n_pbp_rows"] == 4  # the other game's row is excluded
    assert bool(e.loc[1, "clock_agrees"]) and e.loc[1, "clock_gap_s"] == 0
    assert e.loc[2, "clock_gap_s"] == pytest.approx(3.4, abs=0.05) and not e.loc[2, "clock_agrees"]
    assert not e.loc[3, "period_agrees"] and np.isnan(e.loc[3, "clock_gap_s"])
    assert bool(e.loc[4, "empty"]) and not bool(e.loc[4, "pbp_matched"])
    assert qa["n_events_pbp_matched"] == 3 and qa["n_tracking_no_pbp"] == 0
    assert qa["n_pbp_no_tracking"] == 1 and qa["n_empty_events"] == 1
    assert qa["n_events_clock_agree"] == 1


def test_convert_archive_writes_tables_and_resumes(tmp_path):
    raw = tmp_path / "0021500492.json"
    raw.write_text(json.dumps(make_game()))
    arc = tmp_path / "01.01.2016.AAA.at.BBB.7z"
    with py7zr.SevenZipFile(arc, "w") as z:
        z.write(raw, "0021500492.json")
    games, tmp = tmp_path / "games", tmp_path / "tmp"
    games.mkdir(); tmp.mkdir()
    qa = convert_archive(arc, make_pbp(tmp_path), games, tmp)
    assert qa["status"] == "ok"
    out = games / "0021500492"
    for name in ("frames", "players", "events", "event_frames", "roster"):
        assert (out / f"{name}.parquet").exists()
    assert (out / "qa.json").exists() and not list(tmp.iterdir()) and not list(games.glob("*.partial"))
    assert len(pd.read_parquet(out / "frames.parquet")) == 200
    assert convert_archive(arc, None, games, tmp)["status"] == "skipped"
