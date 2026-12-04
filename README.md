# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox game records and writes a
ranked shortlist of the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

1. **Week kind.** The kind of week is not in the file, but it shows in the
   platform drift: for every eligible game, take (visits in the last 7
   days) / (visits in the 7 days before that) and take the median. Nothing
   weeks sit near 0.9, quiet weeks near 0.98, normal weeks near 1.08 and
   viral weeks near 1.28. How many games to name follows the kind:
   nothing 0 (an empty list is the only passing answer), quiet 2, normal
   5, viral 10.
2. **Slope path (established games).** Fit log daily visits against day by
   least squares on the days with visits. Project the fitted level 30 days
   forward with the slope damped to 0.8, sum the projected daily visits,
   and compare with the visits still needed to reach 100,000 through a
   normal CDF whose spread combines a base 0.7 with 22 times the slope's
   standard error. Multiply by the fit's adjusted R-squared, so a one-day
   spike the trend line cannot explain is discounted.
3. **New-launch prior (young games).** Games with only a few days of
   history cannot carry a trend, so they are scored by a small logistic
   model over launch features (recent level, early growth, favourite
   share, session length, days of history), fitted by IRLS with an L2
   penalty of 1 on the 12 practice snapshots. Its log-odds are shifted by
   +1.0 so the best new launch can compete with slope-path scores. In
   quiet and normal weeks games with up to 4 active days use the prior;
   in viral weeks only up to 3 do, because 4-day breakouts rank well on
   the slope path when the whole platform is rising.

## Running it

Python 3.13, standard library only. The program reads its case from
`MAKEFUN_INPUT_DIR` (falling back to `/input`) and writes the answer to
`MAKEFUN_OUTPUT_DIR` (falling back to `/output`), one `.out` file per
`.in` file:

```sh
python3.13 main.py
```

Output is `{"ranked": ["g123", "g45", ...]}` — at most 10 ids, each an
eligible game in the snapshot, likeliest first, or an empty list on a
week where nothing is expected to break out.

## Validation

Checked against the kit's 12 practice snapshots with the official
checker: 9.055 / 12 in total, 12 / 12 cases passing at 0.4, and the
worked example scores 1.000. Reversing every game's daily series drops
the total to 0.000 / 12, as a trend-based forecaster should.

<sub>Entered on [make.fun](https://make.fun/?ref=e2sxs7f4&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
