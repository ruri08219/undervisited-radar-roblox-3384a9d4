#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (games with 14 days of daily visits) and writes a ranked
list of the eligible games (< 25,000 visits) most likely to pass 100,000
visits within the next 30 days.

Method (fitted and tuned on the 12 public practice snapshots):
  1. Week kind from the median growth ratio of the snapshot's eligible games
     (sum of the later half of daily visits / sum of the earlier half).
     cleanly: nothing ~0.88-0.93, quiet ~0.97-0.99, normal ~1.05-1.13,
     viral ~1.26-1.33. Picks per kind: nothing 0, quiet 2, normal 5, viral 10.
  2. Established games (enough days of history) are scored by a log-linear
     trend fit to daily visits on active days only: the score is
     Phi((log projected 30-day total - log visits still needed) / sigma)
     times the fit's adjusted R^2, with sigma = sqrt(0.7^2 + (22*SE)^2)
     and the projection damped by 0.8 on the slope.
  3. Young games (few active days) are scored by a logistic prior over
     launch features (average daily visits, favourite rate, session length,
     early growth), fitted by IRLS with L2 penalty on the practice snapshots'
     breakout weeks. Its log-odds get a +1.0 shift so the best new launch
     can compete with trend scores.
  4. Routing: in quiet and normal weeks games with <= 4 active days use the
     prior; in viral weeks only <= 3 active days do. Everything else uses
     the trend score. Games are ranked by score, best first.

Paths: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR are honoured first (the
process driver hands the case over through them); otherwise /input and
/output are used. Standard library only; deterministic.
"""

import json
import math
import os
import statistics
import sys

# --- tuned constants -------------------------------------------------------

# Week-kind cuts on the median growth ratio.
CUT_NOTHING_QUIET = 0.95
CUT_QUIET_NORMAL = 1.02
CUT_NORMAL_VIRAL = 1.19

# Picks per week kind.
PICKS = {"nothing": 0, "quiet": 2, "normal": 5, "viral": 10}

# Active-day cut for the prior path, per week kind.
PRIOR_MAX_ACTIVE = {"quiet": 4, "normal": 4, "viral": 3}

# Trend-score constants.
DAMP = 0.8        # slope damping applied to the 30-day projection
SIGMA0 = 0.7      # base projection uncertainty (log scale)
SE_MULT = 22.0    # multiplier on the slope's standard error

# Prior-path log-odds shift.
PRIOR_SHIFT = 1.0

# Logistic prior weights, fitted by IRLS (L2 lambda = 1) on the young games
# (<= 3 active days) of the nine practice snapshots that had breakouts.
# Features: [1, log10(avg daily visits), 10 * favourites/visits,
#            avg_session_min / 10, log(last / first active-day visits)].
PRIOR_WEIGHTS = [-7.938478, 1.348776, 0.848447, 0.787460, 0.094626]

TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
HORIZON_DAYS = 30


# --- small numeric helpers -------------------------------------------------

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def log_sum_exp(terms):
    """log(sum(exp(t))) computed without overflow."""
    top = max(terms)
    if top == -math.inf:
        return -math.inf
    return top + math.log(sum(math.exp(t - top) for t in terms))


# --- per-game scoring ------------------------------------------------------

def active_days(daily):
    return sum(1 for v in daily if v > 0)


def log_trend_fit(daily):
    """Least-squares fit of log(visits) ~ a + b * day over active days.

    Returns (slope, slope_se, adjusted_r2, intercept, last_active_day)
    or None when fewer than two active days exist.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    n = len(pts)
    if n < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in pts)
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot > 0:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = 0.0
    if n > 2:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - 2)
    else:
        adj_r2 = r2
    adj_r2 = max(0.0, min(1.0, adj_r2))
    if n > 2 and ss_res > 0:
        se = math.sqrt(ss_res / (n - 2) / sxx)
    else:
        se = 0.0
    last_day = max(p[0] for p in pts)
    return slope, se, adj_r2, intercept, last_day


def trend_score(game):
    """Probability-flavoured score from the game's visit trend."""
    fit = log_trend_fit(game["daily_visits"])
    if fit is None:
        return None
    slope, se, adj_r2, intercept, last_day = fit
    need = TARGET_VISITS - game["visits"]
    if need <= 0:
        return None
    # Project the next 30 days from the fitted level at the last active
    # day, with the slope damped: the projected curve keeps the fitted
    # level at last_day and then grows at DAMP * slope.
    damped = slope * DAMP
    level = intercept + (slope - damped) * last_day
    terms = [level + damped * t
             for t in range(last_day + 1, last_day + 1 + HORIZON_DAYS)]
    log_proj = log_sum_exp(terms)
    sigma = math.sqrt(SIGMA0 ** 2 + (SE_MULT * se) ** 2)
    z = (log_proj - math.log(need)) / sigma
    return norm_cdf(z) * adj_r2


def prior_features(game):
    """Launch features for a young game."""
    daily = game["daily_visits"]
    active = [v for v in daily if v > 0]
    n_active = len(active)
    avg_daily = game["visits"] / n_active if n_active else 0.0
    fav_rate = game["favorites"] / game["visits"] if game["visits"] > 0 else 0.0
    first = active[0] if active else 0
    last = daily[-1] if daily else 0
    growth = (last / first) if first > 0 else 1.0
    return [
        1.0,
        math.log10(max(avg_daily, 1.0)),
        10.0 * fav_rate,
        game["avg_session_min"] / 10.0,
        math.log(max(growth, 0.05)),
    ]


def prior_score(game):
    """Sigmoid of the fitted log-odds, shifted so a strong launch competes."""
    feats = prior_features(game)
    logit = sum(w * x for w, x in zip(PRIOR_WEIGHTS, feats))
    return sigmoid(logit + PRIOR_SHIFT)


# --- week classification ---------------------------------------------------

def median_growth_ratio(games):
    """Median over eligible games of (later half) / (earlier half) of daily visits.

    The snapshot's series are 14 days long, so this is last-7 / first-7;
    splitting in half keeps the same ratio for shorter series (the brief's
    example has 7 days) instead of dividing by an empty second half.
    """
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        daily = g["daily_visits"]
        half = len(daily) // 2
        if half == 0:
            continue
        early = sum(daily[:half])
        late = sum(daily[half:])
        if early > 0:
            ratios.append(late / early)
    if not ratios:
        return None
    return statistics.median(ratios)


def classify_week(median_ratio):
    if median_ratio is None or median_ratio < CUT_NOTHING_QUIET:
        return "nothing"
    if median_ratio < CUT_QUIET_NORMAL:
        return "quiet"
    if median_ratio < CUT_NORMAL_VIRAL:
        return "normal"
    return "viral"


# --- ranking ----------------------------------------------------------------

def rank_games(snapshot):
    games = snapshot.get("games") or []
    kind = classify_week(median_growth_ratio(games))
    n_picks = PICKS[kind]
    if n_picks == 0:
        return []
    prior_cut = PRIOR_MAX_ACTIVE[kind]
    scored = []
    for g in games:
        try:
            visits = g["visits"]
            if visits >= ELIGIBLE_BELOW:
                continue
            if active_days(g["daily_visits"]) <= prior_cut:
                score = prior_score(g)
            else:
                score = trend_score(g)
        except (KeyError, TypeError, ValueError):
            continue
        if score is None:
            continue
        scored.append((score, str(g["id"])))
    # Best score first; id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:n_picks]]


# --- file handling -----------------------------------------------------------

def resolve_dirs():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    return in_dir, out_dir


def find_case(in_dir):
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        return None
    return names[0] if names else None


def main():
    in_dir, out_dir = resolve_dirs()
    case = find_case(in_dir)
    if case is None:
        return 0
    in_path = os.path.join(in_dir, case)
    out_path = os.path.join(out_dir, case[:-3] + ".out")
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
    except (OSError, ValueError):
        snapshot = {"games": []}
    ranked = rank_games(snapshot)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
