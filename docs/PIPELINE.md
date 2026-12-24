# Pipeline as of 24 December 2026

What every step does, the exact formula or model, its parameters, how it was fitted and checked, how it differs from the papers, and what is missing.

- Data: SportVU 2015-16, 25 Hz, 631 games, 27 Oct 2015 - 23 Jan 2016. Models run at 5 Hz.
- Split used today: **train 27 Oct - 31 Dec (480 games), test 1 - 23 Jan (151 games)**.
- How choices were made: the shot-value shape and the access power c were chosen on December. The expected-position version (15 situations) and the switch from the formula to boosted trees were first chosen from **January** results, so January was not a clean test for those two choices. They were then re-checked by fitting on Oct - Nov only:

| Fit on Oct - Nov (made with Franks' own matchups) | training games | December | January |
|---|---|---|---|
| Expected position, Franks' weights (log-likelihood) | | -24.943 | -24.947 |
| Expected position, 15 situations | | -24.498 | -24.517 |
| Ball access, formula (error) | 1.041 | 1.045 | 1.019 |
| Ball access, boosted trees | 0.920 | 0.970 | 0.946 |

  Expected position: the December column is fitted on Oct - Nov, the January column on every 2nd game of Oct - Dec, both with Franks' matchups fixed. Both choices hold on both months. The trees do fit their training games somewhat better than new ones. Shot value: 0.656 in training, 0.658 in January.
- Coordinates: 94 x 50 ft, turned so the offense attacks H = (88.75, 25).
- Notation: t moment, j defender, k offender, O_tk / D_tj positions, B_t ball, p_tjk matchup probability, s situation.

| Step | Code | Output |
|---|---|---|
| 1 Possessions | `possessions.py`, `run_possessions.py` | `processed/possessions/` |
| 2 Matchups | `matchups.py`, `run_matchups.py` | `processed/matchups/` |
| 3 Expected position | `expected.py`, `fit_expected.py` | `processed/expected/expected_model.json` |
| Event tables | `tables.py`, `build_tables.py` | `processed/tables/` |
| 4-5 Threat | `threat.py`, `fit_threat.py` | `processed/threat/` |
| 6 Exposure | `exposure.py`, `run_exposure.py` | `processed/exposure/<game>.parquet` |
| 7 Breakdowns, RRV | `breakdowns.py`, `run_breakdowns.py` | `processed/breakdowns/` |
| Viewer | `export_viewer.py`, `export_rrv.py`, `viewer/` | `viewer/data/` (`viewer/data_franks/` with Franks' own matchups) |
| Checks | `check_exposure.py`, `check_exposure_zero.py`, `compare_expected_versions.py`, `tests/` | `processed/exposure_check.json` |

## 1. Possessions
- Handler: closest player to the ball (2D) within 3 ft, ball below 10 ft. The 3 ft follows Wu et al. (2023).
- Control changes team after the other team has had the handler for 0.5 s. A gap over 1 s resets it.
- Start: first frame with all ten players in the attacking half and the clock running. Minimum length 2 s. Result: 115,329 possessions.
- **Settled play** = from 3 s after the start. Handler's space is 7.3 ft before that and 5.2 ft after (24 January games).
- **After a shot** nothing is measured for 3 s from the last touch before the release: the ball is in the air or loose, and near the rim it was linked to whoever stood under it. If the offense keeps the ball, moments count again after the 3 s. Found today: these moments were 7% of the counted time but held most of the extreme exposure values. About 5% of shots have no release time and are not covered.
- Paper: Franks et al. (2015, sec. 2.2) also use only the time with all players in the offensive half court. The 3-second rule is ours.
- Missing: zone defense is not removed. A first zone score (90 games) was not reliable.

## 2. Matchups
Base: hidden Markov model, as in Franks et al. (2015, sec. 2.1):

    D_tj | I_tj = k  ~  N(mu_tk, sigma^2 I),     mu_tk = 0.617 O_tk + 0.111 B_t + 0.273 H,   sigma = 3.11 ft
    P(stay on k) = rho = 0.982 per 0.2 s,        P(switch to each other offender) = (1 - rho) / 4,   uniform start

**The cover rule (our addition, not in the paper; used by default since 24 December).** Franks solves every defender alone, so two defenders can get the same offender while another offender has nobody. That happens in about 36% of January moments. We keep Franks' numbers and solve the five defenders together. A = (I_t1, ..., I_t5) is one full assignment, and there are 5^5 = 3,125 of them:

    weight(A at t) = prod_j N(D_tj; mu_t,A(j), sigma^2) x exp( - price x number of offenders nobody guards in A ),   price = 4

The transitions stay Franks'. Double teams are still possible, they only have to fit the positions well enough to pay the price. Output p_tjk = P(I_tj = k | the whole possession), from an exact scaled forward-backward over the 3,125 assignments (`forward_backward_cover` in `matchups.py`). Price 0 gives exactly Franks (unit test).

**Test.** The defender closest to a shooter at release (within 8 ft): was he already assigned to him 0 - 2 s earlier? The price was chosen on December (17 or 19 games, best = 4) and checked on 17 January games:

| January | Franks | **price 4** | exactly one each |
|---|---|---|---|
| all, mean over five lags | 72.0% | **76.3%** | 74.9% |
| 1 s before, shooter had nobody within 8 ft | 48.7% | **74.5%** | 82.2% |
| at release | 90.6% | 87.9% | 82.5% |
| moments with somebody uncovered | 35.9% | 11.9% | 0.1% |

Against: at the release itself Franks is a little better, and defenders fit their assigned man's usual spot a little less well (3.37 against 3.19 ft, section 3). This is a check with later positions, not with human labels: **accuracy on real games is still unknown.**

**Franks' version stays available.** In the viewer: "Matchups: Franks, original". In the code: `run_matchups.py --uncovered-price 0`; its data are in `data_franks/` (`NBA_DATA_DIR=~/nba_project/data_franks`) and `viewer/data_franks/` (`VIEWER_DATA`). Section 8 compares the two.

Also tried: the situation weights of step 3 inside the matchup model. 5% of matchups changed, and there the new version chose a man 13.5 ft away on average, against 8.0 ft (10 January games). Without labels we cannot tell whether that is help defense or a mistake, so it is not used.

Note: the `hmm_def_id` columns in the shot and pass tables were made earlier with Franks' matchups. No later step uses them.

## 3. Expected position

    mu_tk = g_o[s] O_tk + g_b[s] B_t + g_h[s] H,     g_o + g_b + g_h = 1
    EP_tj = sum_k p_tjk mu_tk

**15 situations**: ball handler x his distance to the hoop (under 10, 10-22, over 22 ft) = 3; off-ball: man's distance to the hoop (3) x man further than 20 ft from the ball (2) x ball within 15 ft of the hoop (2) = 12. The last two carry the team movement: far-side defenders sag, and everyone collapses when the ball gets deep. The cut-offs are our choice.

**Fit.** The matchups p_tjk are fixed (step 2). The weights maximise the expected complete-data log-likelihood, which is the M-step of EM, done once:

    Q = sum_t,j,k p_tjk [ -|D_tj - mu_tk|^2 / (2 sigma_s^2) - log(2 pi sigma_s^2) ]

Put g_h = 1 - g_o - g_b, x1 = O - H, x2 = B - H, y = D - H. Each (t, k) belongs to one situation, so Q splits into one weighted least-squares problem per situation:

    [ sum p x1.x1   sum p x1.x2 ] [g_o]   [ sum p x1.y ]
    [ sum p x1.x2   sum p x2.x2 ] [g_b] = [ sum p x2.y ]
    sigma_s^2 = sum p |y - g_o x1 - g_b x2|^2 / (2 sum p)

For the handler O and B almost coincide, so g_b = 0 and g_o = sum p x1.y / sum p x1.x1.
The solution is exact, so there are no rounds and no starting values.

Data: every 2nd training game (240 games, 1,163,656 moments), settled play, not after a shot, last known handler while the ball is in the air.

| Situation (near / middle / far from hoop) | man | ball | hoop | spread (ft) |
|---|---|---|---|---|
| handler | .79 / .80 / .79 | 0 | .21 / .20 / .21 | 2.7 / 2.8 / 3.1 |
| off-ball, ball outside, close to ball | .57 / .62 / .62 | .11 / .11 / .12 | .32 / .27 / .26 | 2.6 / 2.8 / 3.3 |
| off-ball, ball outside, far from ball | .59 / .60 / .57 | .09 / .09 / .12 | .32 / .31 / .31 | 2.5 / 2.6 / 3.0 |
| off-ball, ball deep, close to ball | .57 / .55 / .53 | .17 / .21 / .25 | .26 / .24 / .22 | 2.7 / 3.2 / 3.1 |
| off-ball, ball deep, far from ball | .59 / .52 / .54 | .13 / .13 / .18 | .29 / .35 / .28 | 2.3 / 3.0 / 4.1 |

When the expected position is computed, weights are blended linearly within 2 ft (hoop) or 3 ft (ball) of a cut-off, so the spot does not jump.

**Proof that the change helps** (76 January games, 357,400 moments; same matchups for all):

| Version | log-likelihood per moment (higher is better) | average distance to real position (ft) |
|---|---|---|
| Franks' single weights, refitted | -25.357 | 3.55 |
| handler separate | -25.147 | 3.43 |
| + zones | -25.041 | 3.41 |
| **+ team movement (used)** | **-24.869** | **3.37** |

Fitted on October - November only and scored on December the order is the same (-25.342 to -24.841). With Franks' own matchups the order is also the same (-24.947 to -24.517; 3.34 to 3.19 ft).

Most of the gain is in describing how much defenders spread in each situation; the average spot itself moves closer by about 0.17 ft.

**Papers.** Franks: one set, (0.62, 0.11, 0.27); our single-set refit gave (0.61, 0.12, 0.27). Keshri (2019, ch. 3) already lets the weights depend on the player and the 2 x 2 ft court location; ours is a coarser version without player identity, plus two ball conditions. Our near / middle / far cut-offs are not Keshri's learned zones.

**Limits.** The largest spread (4.1 ft) is the far-side defender of a three-point player when the ball is deep: some help, some stay, and one average spot describes neither. Who the offender is, and defender height and weight, are not used.

## 4. Ball access
A_k = P(offender k has the ball 1.5 s from now). Training label: who has it 1.5 s later (a shot in between counts for the shooter).

    f_k = boosted-trees probability for offender k,     A_k = f_k^c / sum_m f_m^c,     c = 1.02

- scikit-learn HistGradientBoostingClassifier, binary log-loss, 150 trees, learning rate 0.1, at most 31 leaves. c chosen on December.
- 15 inputs: is handler; distance to ball; lane openness (nearest defender to the ball-player segment, max 10 ft); own openness (nearest defender, max 15 ft); distance to hoop; speed toward hoop; x, y; ranks among the four without the ball (ball distance, hoop distance, speed); handler's distance, speed, x, y.
- Rule: a larger lane or own openness can never lower f_k. Needed because exposure moves defenders. After dividing by the sum, A_k can still fall if someone else gains more.
- Train 424,552 moments, test 128,265. Moments where the next holder is not in the lineup are dropped (about 0.02%).

| January | error (log-loss) | right receiver when the ball moves |
|---|---|---|
| blind guess (20% each) | 1.609 | 25% |
| knows only the handler | 1.094 | - |
| simple formula (conditional logit) | 1.022 | 46% |
| **boosted trees** | **0.941** | **55%** |

Off-ball gap between predicted and actual rates: 0.9 points (simple formula 0.4). No paper is the source of this model; the horizon of 1.5 s is ours.

## 5. Shot value

    V_k = P(make | distance, openness) x (3 if behind the line, else 2)
    P(make) = 1 / (1 + exp(-w.x))

- 13 inputs: 1; d/10 and hinges max(d - c, 0)/10 for c = 2, 4, 7, 10, 22; three; u = log(1 + min(openness, 10)); u near10; u near5; u three; max(u - log 5, 0) near10, with nearX = max(1 - d/X, 0).
- w = -0.896, 1.448, 0.215, -3.901, 2.520, -0.482, -0.556, -0.063, 0.393, -0.220, 1.027, 0.027, 4.629.
- 64,209 training shots, 20,233 test shots. Excluded: no release found (11%), distance over 4 ft away from the shot chart (`suspect`), over 35 ft. Used shots go in 44.7% of the time, all shots 44.8%.
- January: log-loss 0.658; without openness 0.669 (gain 0.011, 95% interval 0.009-0.013); constant 0.688. Points per shot: predicted 1.005, actual 1.008. Average calibration gap 1.6 points.
- Shape chosen on December (January had been seen for a first version, but not used to choose). V never falls as openness grows (checked at nine distances).
- Boosted trees with shot angle improved December log-loss only from 0.6554 to 0.6526, so the formula stays.
- Not used: who shoots, last season, dribbles, fouls. Franks' LGCP + NMF shot model is not used. Our defender distances run shorter than the NBA's published ones.
- Limit: learned from shots players chose to take, applied to every position.

## 6. Exposure

    T_k = A_k V_k,     T_team = sum_k T_k          (0-3 points; since sum A = 1 it is an average shot value)
    E_team = T_team(D) - T_team(EP)                all five defenders moved
    E_j    = T_team(D) - T_team(D, only j at EP_j)
    d_j    = |D_j - EP_j| / sigma_j                for the viewer

The offense, the ball and the handler stay fixed; openness and lanes are recomputed. The five E_j need not add up to E_team, because defenders cover for each other. This is our own definition, not from a paper. The threat is also not Cervone's EPV: EPV values the whole possession, ours only a shot soon.

All 631 games: 5,389,626 moments, no failures. While the ball is in the air between touches values are interpolated (`live` = False); after a shot or the last touch there is no value (16% of moments).

**Checks**
1. Unit tests: exposure is 0 when defenders stand at EP; moving one defender is credited to him only. 31 tests pass in total.
2. *Zero level.* Settled play on 151 January games: mean +0.013, median +0.013, above zero 59%; percentiles 90th 0.089, 95th 0.118, 99th 0.228. "Unusual" is read from percentiles, not from zero.
3. *Meaning.* January, not used in any fit:
   - +0.1 exposure goes with +0.136 points on a shot 0.6 s later (95% interval 0.117-0.155), at the same T_team(EP); 1 s later +0.081 (0.057-0.103); 2 s later +0.026 (0.001-0.052).
   - Points from a shot in the next 3 s, by fifth of exposure: 0.180, 0.226, 0.253, 0.271, 0.463.
4. *Does it rise before the shot?* For open catch-and-shoot shots (defender over 6 ft away) mean E_team is 0.005 at 2.8 s before release, 0.028 at 2.0 s, 0.051 at 1.2 s, 0.086 at 0.4 s, 0.083 at release.
5. **Not in our favour.** With Franks' single weights as the reference, exposure still predicts the next 3 s slightly better: per +0.1 exposure 0.137 against 0.126 points (38 January games). We keep the 15 situations because exposure is defined against typical defense and they describe it better, but we have not shown that they make exposure a better predictor.

## 7. Breakdowns and RRV

    S(t)      = mean of E_team over 0.6 s around t, settled play only, not after a shot
    start     S rises above HIGH = 0.113 (95th percentile of S, October - December)
    end       S falls below LOW = 0.050 (75th percentile) and stays there for 1 s;
              or a shot is released; or the possession ends
    kept      if it lasts at least 0.6 s

    peak      highest S between start and end

    RRV       = S(peak) - mean of S over the 2 s after the peak          one number per breakdown, in points

**How to read it.** RRV is the average exposure removed during the 2 s after the peak: the green area in the viewer divided by 2 s. It is large when much is removed and early, 0 when nothing is removed, negative when it gets worse. If a shot is released (or the possession ends) inside the 2 s, S keeps its last value, so what was not repaired before the shot is not counted as recovery. A team's RRV is the mean over its breakdowns. The definition is ours; the 2 s, the 1 s and the thresholds are first choices.

**Also tried:** the start line minus the average exposure since the breakdown started. It only looks back, but it is below 0 in 54% of breakdowns and mostly says how high the exposure was (correlation with the peak -0.93), not how well it was repaired. Not used.

All 631 games: 25,880 breakdowns, 26.1 per 100 possessions. Ended by a shot 44%, recovered 39%, possession ended 17%. Median length 1.2 s. RRV: median 0.060 (5th to 95th percentile 0.000 to 0.183), above 0 in 86%; mean 0.103 when recovered, 0.048 before a shot, 0.054 when the possession ended.

**Checks**
- January, 6,006 breakdowns: at the same peak, +0.1 RRV goes with -0.069 points in the rest of the possession (95% range -0.108 to -0.034).
- Odd against even games, 30 teams: RRV 0.36, breakdowns per possession 0.71. One game is too little to judge a team.
- January shots during a breakdown: 1.15 points (2,920), other shots 0.94 (13,242); at a similar distance and situation +0.146 (0.108 - 0.185), partly by construction.
- **A recovery is not the end of the danger.** 52 January games (with Franks' matchups): in the 2 s after a recovery the offense scores 0.29 points, against 0.16 after ordinary quiet moments. A closeout that arrives fast can be beaten by a drive, and the model does not see this: it knows where the defender is, not how fast he moves or whether he is set. Example: BOS at DAL 18 Jan 2016, Q2 10:29.
- Not known: how many of these a coach would call a breakdown. This needs labels.

**Result of the possession.** Each breakdown also gets what happened next (basket, missed shot, steal, turnover, foul) from the play-by-play and the shot table, and when: during the breakdown, or how many seconds after its end. For turnovers and fouls the time is the end of the possession. If no event is found the viewer says so.

**Left open (viewer mark, not used in any number).** A player without the ball is marked when all three hold: the closest defender is at least 8 ft away; he has at least 4 ft more space than if all defenders stood at their expected positions; his shot is worth at least 1 point. The first version had only the first and the third rule and marked about 20% of off-ball players, mostly players who are normally left alone. The new one marks about 4% (13 January games). They shoot within 3 s in 5.1% of moments, against 2.1% for all off-ball players. The 8 ft, 4 ft and 1 point are our choice.

**Changing this step.** `breakdowns.py` (rule, `rrv_curve`), `run_breakdowns.py` (thresholds: `--high`, `--low`) and `export_rrv.py` (columns). The viewer reads one separate file per game; see `viewer/DATA_FORMAT.md`.

## 8. Franks' matchups against the cover rule, whole season

Weights, exposure and breakdowns were recalculated for both. January checks, 151 games:

| | Franks | cover rule (used) |
|---|---|---|
| everybody has a defender, share of moments | 64% | 88% |
| points on a shot 0.6 s later, per +0.1 exposure | 0.108 (0.086 - 0.129) | 0.136 (0.117 - 0.155) |
| the same, 2 s later | 0.019 (-0.006 - 0.045) | 0.026 (0.001 - 0.052) |
| points in the next 3 s, lowest and highest fifth of exposure | 0.20, 0.41 | 0.18, 0.46 |
| shots in a breakdown against similar shots | +0.090 (0.050 - 0.129) | +0.146 (0.108 - 0.185) |
| start line / end line | 0.094 / 0.041 | 0.113 / 0.050 |
| recovered / shot / ended | 49 / 35 / 15% | 39 / 44 / 17% |
| breakdowns per possession, odd against even games | 0.50 | 0.71 |
| average distance to the expected position (76 games) | 3.19 ft | 3.37 ft |

Against the cover rule: defenders stand a little further from their expected positions and mean exposure is further from zero (0.013 against 0.004). The intervals of the two versions overlap; the difference itself was not tested.

## 9. Known limits found today
- **Zone defense.** The model assumes man-to-man defense. Zone possessions are not yet filtered; detecting them is future work.
- **Blocked paths.** Space is the straight-line distance to the closest defender. An offender (for example a screener) standing between a defender and his man does not make the man more exposed, although the defender cannot reach him directly. The shot value was fitted with straight-line distance, so this needs a new distance and a new fit.
- **Low threat of open corner players is real behaviour, not a bug.** January, offenders in the corner three without the ball and 8 - 15 ft of space: they have the ball 1.5 s later in 2 - 3% of moments (model 3.5%) and at some time within 3 s in about 8%, while a shot there is worth 1.30 points. Ball chance says what usually happens, not what a good pass could do. The viewer therefore marks players who are left open, with their shot value.
- **Very open players are underestimated.** With over 15 ft of space: corner 6.9% predicted, 9.6% real; other threes 13.9% against 25.0%. Space above 15 ft and lanes above 10 ft count the same in the model.

## 10. Next
1. Hand labels for matchups and breakdowns, the only way to give a real accuracy.
2. Blocked path: a distance that counts an offender or a screen in the way, then refit ball access and shot value.
3. Closeouts: speed and balance of the arriving defender, and the value of a drive, in the threat model.
4. A second threat number for "if the pass is made", and no space limit for very open players.
5. RRV against similar moments that did not break down.
6. Zone detection.
7. Court heatmap (shot value, ball chance or exposure at every spot). A first version was built and taken out, because what it should show is not defined well enough. The code is in `viewer/future/`.
8. Player skill (shot maps, last season), defender size, Keshri's transitions, two spots (help or stay), drives, fouls and turnovers.

## Sources
Franks, Miller, Bornn, Goldsberry (2015); Keshri (2019, thesis); Cervone et al. (2016); Mas Tena (2023); Wu et al. (2023); Dempster et al. (1977); Rabiner (1989).
