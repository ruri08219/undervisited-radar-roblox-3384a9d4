# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ruri08219/undervisited-radar-roblox-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ruri08219/undervisited-radar-roblox-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python forecaster that ranks the Roblox games under 25,000 total visits
most likely to pass 100,000 visits within 30 days of a snapshot. Built for
make.fun's [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty ($500 in USDC).

## Run it

```sh
python3 main.py
```

The program reads the single snapshot at `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`. It takes no arguments and reads
nothing from standard input. Standard library only; runs in ~0.06 s per
snapshot.

## Method

- **Eligibility:** a game is eligible while its total visits are below
  25,000.
- **Week kind:** the median second-half / first-half daily-visits ratio
  across all games in the snapshot classifies the week — below 0.94
  nothing breaks out (answer an empty list), below 1.03 quiet (pick 3),
  below 1.18 normal (pick 6), otherwise viral (pick 10). On the practice
  snapshots the four kinds separate cleanly (nothing 0.885–0.912, quiet
  0.966–1.000, normal 1.077–1.089, viral 1.258–1.326).
- **Breakout probability:** for games with at least 4 days of history, a
  log-linear fit on log(daily visits + 1) over the active window; the
  effective slope is the slope times the adjusted R², the level is
  projected 30 days forward with a damping factor of 0.8, and the
  probability is the normal CDF of (log projected total − log 100,000) /
  sigma, where sigma grows with the slope's standard error (weight 22),
  so a fit driven by a single spike day is distrusted. Games with only
  1–3 days of history use a small logistic prior fitted on the practice
  snapshots' new launches (a new launch's true breakout rate is only
  ~5%, so its probability stays well below an established grower's).
- Games are ranked by that probability, highest first.

## Practice results

On the kit's 12 practice snapshots (score 0–1 each, pass ≥ 0.4):
**8.596 / 12, 10 of 12 passed** — the three nothing weeks all score 1.0
(empty list), and the worked example scores 1.0. Per snapshot: p01 0.296,
p02 0.765, p03 0.765, p04 0.624, p05 0.494, p06 0.398, p07 0.731, p08 0.839,
p09 0.684, p10–p12 1.000. The two weak weeks (p01, p06) are hurt by "late
bloomer" breakouts whose 14-day series is flat or declining — nothing in
the snapshot shows them coming. Leave-one-snapshot-out refitting holds
8.596, and reversing the daily series collapses the score to 0.000, so the
model keys on the trend itself. Simple baselines on the same scorer: rank
by recent growth 0.77, rank by absolute visits 0.77, a 5-feature logistic
ranker 2.52.

---

<sub>Entered on [make.fun](https://make.fun/?ref=e2sxs7f4&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
