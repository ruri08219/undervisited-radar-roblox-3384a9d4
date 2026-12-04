# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://img.shields.io/badge/built%20with-make.fun-blue)](https://make.fun/r/e2sxs7f4)

Entry for the make.fun bounty
**u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4**
— a program that reads a snapshot of Roblox game records and ranks
the new titles under 25,000 visits most likely to pass 100,000 visits
within the following 30 days.

Referral code: `e2sxs7f4`

## How it works

- **Week kind.** The median eligible game’s second-half / first-half
  visit ratio classifies the week as nothing, quiet, normal, or viral,
  which sets how many picks are listed (0 / 3 / 6 / 10). Nothing weeks
  answer with an empty list.
- **Slope path.** For games with enough history, a log-linear fit on
  active days only projects the next 30 days (anchored at the last
  active day, damped by 0.8). The score is
  Φ((log projected − log need) / σ) × adjusted R², tilted by favorites
  share and level.
- **New-launch prior.** For games with at most 3 active days (4 in
  quiet/normal weeks), a logistic prior re-fit by IRLS on the practice
  breakout weeks, on launch intensity (log10 of average daily visits),
  growth, favorites share, and session length, with a +1.0 logit shift.
- Only picks scoring at least 0.6 are listed.

## Run it

```sh
python3.13 main.py
```

It reads every `<id>.in` in `MAKEFUN_INPUT_DIR` (default `/input`)
and writes `<id>.out` with `{"ranked": [...]}` into
`MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13, stdlib only,
deterministic, no network.

## Files

- `main.py` — the forecaster (the entrypoint)
- `README.md` — this file
- `LICENSE` — MIT

## Practice results (official kit scorer)

Dev grade 100/100 (13/13 at bar 0.4); practice-12 total 9.329/12
(official kit checker); reversed-series total 0.000/12.
