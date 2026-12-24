# Viewer data

Written on the VM into `viewer/data/` (not in git). Two separate steps:

| Step | Script | Files | When to run it again |
|---|---|---|---|
| Games and measures | `scripts/export_viewer.py` | `games.json`, `<game>/index.json`, `<game>/<possession>.json` | positions, matchups, expected positions, threat or exposure changed |
| Breakdowns and RRV | `scripts/export_rrv.py` | `<game>/rrv.json` | only the breakdown or RRV rule changed |

## Changing breakdowns or RRV

1. Edit the rule in `src/nba_defense/breakdowns.py` (or only the thresholds: `run_breakdowns.py --high 90 --low 50`).
2. `uv run python scripts/run_breakdowns.py`, then `uv run python scripts/export_rrv.py`.
3. Reload the page. New measures appear by themselves if they are added to `COLUMNS` in `export_rrv.py`.

In the viewer only `rrv.js` reads this file. Without `rrv.json` everything else still works.

## One possession

Coordinates in feet, turned so the offense attacks the hoop at (88.75, 25). Arrays have one entry per moment (5 per second).
Offenders k = 0..4 and defenders j = 0..4 follow `players.off` and `players.def`. `null` = not measured (after a shot).

| Field | Meaning |
|---|---|
| `meta` | game, possession, teams, period, outcome |
| `players` | id, name, number, position, `height_in` (NBA players file; used in 3D) |
| `t`, `frame_id`, `game_clock`, `shot_clock` | seconds since all ten players were in the half court, raw frame, clocks |
| `handler` | offender holding the ball, −1 = in the air |
| `ball`, `off`, `def` | positions; the ball has a height, players do not |
| `ep`, `p` | expected position of each defender; matchup probabilities p[t][j][k] |
| `A`, `V`, `T`, `T_ep` | ball access, shot value, threat, threat with all defenders at their expected positions |
| `E_team`, `E_def`, `d_def` | exposure of the team, of each defender alone, distance from the expected position in spreads |
| `fine` | `off`, `def`, `ball` at 25 per second, for smooth animation; entry 5i is moment i |
| `events` | passes (`t`, `t1`, `off`, `to`) and shots (`t`, `off`, `made`, `value`) |

## rrv.json

`definition` (thresholds, settling time, one-paragraph text), `columns` (key, label, type, digits, help),
`breakdowns` (`poss` = "possession_segment", `start`, `peak`, `end` in seconds, `build` = RRV built up at each moment from the peak to 2 s after it, `values` in column order). Columns: RRV, share of October - December breakdowns with a lower RRV, length, peak, how the breakdown ended, result of the possession, when it came, defender with the largest own recovery.
`signal` (the smoothed curve the rule was applied to, per possession).

## Two versions

`viewer/data/` uses matchups with the cover rule (default). `viewer/data_franks/` has the same format with Franks' original matchups; choose it in the page under "Matchups". It is written by the same scripts with
`NBA_DATA_DIR=~/nba_project/data_franks VIEWER_DATA=viewer/data_franks`.

`viewer/future/` holds the court heatmap that was taken out for now. The page does not load it.

## Opening the viewer

On the VM: `cd viewer && python3 -m http.server 8765 --bind 127.0.0.1`, then from the laptop
`ssh -L 8765:127.0.0.1:8765 <user>@<vm>` and open http://localhost:8765. The folder with its `data/` also works copied to a laptop, with the same command.
The 3D view shows measured positions, heights and ball; body movements are drawn for illustration.
