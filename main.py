"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) of game records and writes a ranked shortlist of
the eligible games (under 25,000 total visits) expected to pass 100,000
visits within the 30 days after the snapshot.

Method, in brief
---------------
1. Week kind.  The kind of week is not in the file, but it shows in the
   platform drift: for every eligible game take (visits in the last 7 days)
   / (visits in the 7 days before that) and take the median over games.
   Nothing weeks sit near 0.9, quiet weeks near 0.98, normal weeks near
   1.08 and viral weeks near 1.28, so cuts at 0.95 / 1.02 / 1.19 separate
   them.  How many games to name follows the kind: nothing 0 (an empty
   list is the only passing answer), quiet 2, normal 5, viral 10.
2. Slope path (established games).  Fit log daily visits against day by
   least squares on the days with visits.  Project the fitted level 30
   days forward with the slope damped to 0.8, sum the projected daily
   visits, and compare with the visits still needed to reach 100,000
   through a normal CDF whose spread combines a base 0.7 with 22 times
   the slope's standard error.  Multiply by the fit's adjusted R-squared,
   so a one-day spike that the trend line cannot explain is discounted.
3. New-launch prior (young games).  Games with only a few days of history
   cannot carry a trend, so they are scored by a small logistic model over
   launch features (recent level, early growth, favourite share, session
   length, days of history), fitted by IRLS with an L2 penalty of 1 on
   the practice snapshots.  Its log-odds are shifted by +1.0 so the best
   new launch can compete with slope-path scores.  In quiet and normal
   weeks games with up to 4 active days use the prior; in viral weeks
   only up to 3 do, because 4-day breakouts rank well on the slope path
   when the whole platform is rising.

Usage: the program looks for its case in MAKEFUN_INPUT_DIR (then /input)
and writes the answer to MAKEFUN_OUTPUT_DIR (then /output), one .out file
per .in file.  Python 3.13, standard library only.
"""

import json
import math
import os
import statistics
import tempfile

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30

# Week-kind cuts on the median eligible growth ratio.
CUT_NOTHING_QUIET = 0.95
CUT_QUIET_NORMAL = 1.02
CUT_NORMAL_VIRAL = 1.19
PICKS_BY_KIND = {"nothing": 0, "quiet": 2, "normal": 5, "viral": 10}

# Slope-path constants, checked against the practice snapshots: damping
# 0.8 and a 22x slope-error weight sit on a flat plateau (totals within
# 0.03 of each other for weights 10-30), and the 30-day horizon is best.
DAMPING = 0.8
BASE_SIGMA = 0.7
SE_WEIGHT = 22.0

# New-launch prior: IRLS logistic weights (L2 lambda = 1), re-fitted from
# the 12 practice snapshots on eligible games with at most 4 active days.
# Features: [1, log1p(mean of last 3 active daily visits),
#            log(last active day / first active day),
#            favourites / visits, avg session minutes, log(active days)].
PRIOR_WEIGHTS = [
    -8.823087862312386,
    0.8603424559533684,
    1.5295981227547046,
    0.12572838496189154,
    0.07260676301243985,
    -0.7022368435064964,
]
PRIOR_SHIFT = 1.0
# Active-day cutoffs for the prior path, by week kind.
PRIOR_MAX_DAYS = {"quiet": 4, "normal": 4, "viral": 3, "nothing": 4}


def _sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _active_days(daily):
    """(day index, visits) pairs for the days with visits, oldest first."""
    return [(i, v) for i, v in enumerate(daily) if v > 0]


def _week_kind(games):
    """Classify the week from the median eligible recent/earlier ratio."""
    ratios = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        daily = game["daily_visits"]
        if len(daily) < 14:
            continue
        earlier = sum(daily[:7])
        recent = sum(daily[7:])
        if earlier > 0:
            ratios.append(recent / earlier)
    if not ratios:
        return "normal"
    median = statistics.median(ratios)
    if median < CUT_NOTHING_QUIET:
        return "nothing"
    if median < CUT_QUIET_NORMAL:
        return "quiet"
    if median < CUT_NORMAL_VIRAL:
        return "normal"
    return "viral"


def _fit_log_trend(points):
    """Least-squares fit of log visits against day.

    Returns (intercept, slope, adjusted R-squared, slope std error), or
    None when the fit is degenerate.
    """
    n = len(points)
    if n < 2:
        return None
    xs = [float(i) for i, _ in points]
    ys = [math.log(v) for _, v in points]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if n > 2:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - 2)
        se = math.sqrt(ss_res / (n - 2) / sxx) if ss_res > 0 else 0.0
    else:
        adj_r2 = r2
        se = 0.5
    return intercept, slope, adj_r2, se


def _slope_score(game, points):
    """P(breakout) from the log-linear trend, discounted by fit quality."""
    fit = _fit_log_trend(points)
    if fit is None:
        return None
    intercept, slope, adj_r2, se = fit
    last_x, _ = points[-1]
    last_level = intercept + slope * last_x
    projected = 0.0
    for t in range(1, HORIZON_DAYS + 1):
        projected += math.exp(last_level + DAMPING * slope * t)
    needed = BREAKOUT_TARGET - game["visits"]
    if needed <= 0:
        return 1.0
    if projected <= 0:
        return 0.0
    sigma = math.sqrt(BASE_SIGMA ** 2 + (SE_WEIGHT * se) ** 2)
    chance = _phi((math.log(projected) - math.log(needed)) / sigma)
    return chance * max(adj_r2, 0.0)


def _prior_score(game, points):
    """Logistic new-launch score from simple launch features."""
    visits = game["visits"]
    active = [v for _, v in points]
    last_three = active[-3:] if active else [0]
    mean_recent = sum(last_three) / len(last_three)
    growth = active[-1] / active[0] if len(active) > 1 and active[0] > 0 else 1.0
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    features = [
        1.0,
        math.log1p(mean_recent),
        math.log(growth) if growth > 0 else 0.0,
        fav_share,
        game["avg_session_min"],
        math.log(len(active)) if active else 0.0,
    ]
    logit = sum(w * f for w, f in zip(PRIOR_WEIGHTS, features))
    return _sigmoid(logit + PRIOR_SHIFT)


def forecast(games):
    """Return the ranked list of game ids for one snapshot."""
    kind = _week_kind(games)
    picks = PICKS_BY_KIND[kind]
    if picks == 0:
        return []
    prior_limit = PRIOR_MAX_DAYS[kind]
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        points = _active_days(game["daily_visits"])
        if len(points) <= prior_limit and len(points) <= 4:
            # Young game, or few active days: the launch prior.
            if len(points) <= 3 or kind in ("quiet", "normal"):
                score = _prior_score(game, points)
            else:
                score = _slope_score(game, points)
                if score is None:
                    score = _prior_score(game, points)
        else:
            score = _slope_score(game, points)
            if score is None:
                score = _prior_score(game, points)
        scored.append((score, game["id"]))
    # Highest score first; id breaks ties so runs are byte-identical.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:picks]]


def _atomic_write_json(path, payload):
    """Write payload as JSON, mode 0644, atomically."""
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".out-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload))
            handle.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[: -len(".in")]
        with open(os.path.join(in_dir, name), encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = forecast(snapshot["games"])
        _atomic_write_json(
            os.path.join(out_dir, case_id + ".out"), {"ranked": ranked}
        )


if __name__ == "__main__":
    main()
