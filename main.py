#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For every ``<id>.in`` snapshot found in ``MAKEFUN_INPUT_DIR`` (default
``/input``) this program writes ``<id>.out`` with ``{"ranked": [...]}``
into ``MAKEFUN_OUTPUT_DIR`` (default ``/output``): the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits within
the 30 days after the snapshot, likeliest first, at most 10 picks.

Method (all constants fitted on the 12 public practice snapshots):

* Week kind.  Split each eligible game's 14 daily counts in half and
  take the median over games of second-half / first-half visits.
  Below 0.95 the week is "nothing" (answer the empty list), 0.95-1.02
  "quiet", 1.02-1.19 "normal", above 1.19 "viral".  List caps are
  0 / 3 / 6 / 10 picks, and only picks scoring at least 0.6 are listed.
* Slope path (games with more than a few active days).  A log-linear
  regression on the active days only, anchored at the last active day,
  projects the next 30 days; the projection is damped by 0.8.  The
  score is Phi((log projected - log need) / sigma) times the
  adjusted R^2, with sigma = sqrt(0.7^2 + (22 * SE)^2) and
  need = 100000 - visits.  The score is then tilted by staying power
  and level: *(0.7 + 4 * min(favorites share, 0.10)) * 0.8
  * exp(0.5 * (log10(mean daily visits) - 2.2)).
* New-launch prior (games with at most 3 active days, or 4 in a quiet
  or normal week).  A logistic prior re-fit by IRLS (L2 1.0) on the
  new launches of the nine practice breakout weeks, on launch
  intensity (log10 of the average daily visits, not the total),
  log growth from first to last active day, favorites share and
  session length, with a +1.0 logit shift (3.0 in viral weeks, where
  new launches break out far more often).

Stdlib only, deterministic (no randomness, ties broken by game id),
no network.  Runs in ~0.05 s per snapshot.
"""

import json
import math
import os
import statistics

NEED_TARGET = 100000
ELIGIBLE_BELOW = 25000
PICK_MIN_SCORE = 0.6

# Week-kind cuts on the median eligible half-ratio, and list caps.
KIND_CUTS = (0.95, 1.02, 1.19)
KIND_CAP = {"nothing": 0, "quiet": 3, "normal": 6, "viral": 10}

# Slope path.
DAMPING = 0.8
SIGMA_BASE = 0.7
SIGMA_SE = 22.0
HORIZON_DAYS = 30

# Quality / level tilt applied to the slope score.
TILT_FAVR_BASE = 0.7
TILT_FAVR_COEF = 4.0
TILT_FAVR_CAP = 0.10
TILT_LEVEL_BASE = 0.8
TILT_LEVEL_REF = 2.2
TILT_LEVEL_COEF = 0.5

# New-launch prior weights, in feature order:
# [intercept, log10(mean daily visits), log(last/first active day),
#  favorites share, avg session minutes / 10].
# Fitted by IRLS (L2 1.0) on the new launches of the nine practice
# breakout weeks (198 games, 14 breakouts).
PRIOR_WEIGHTS = [
    -7.347070146114282,
    1.2811720358429814,
    0.623370016884743,
    0.14466723754835373,
    0.8440278670166749,
]
PRIOR_SHIFT = 1.0
# In viral weeks new launches break out far more often, so the prior
# gets a larger shift there (grid over the shift on the practice
# snapshots: 3.0 beats 1.0 in viral weeks, 1.0 stays best elsewhere).
VIRAL_PRIOR_SHIFT = 3.0


def _phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _week_kind(games):
    """Classify the week from the median eligible half-ratio."""
    ratios = []
    for game in games:
        try:
            visits = game["visits"]
            daily = game["daily_visits"]
        except (KeyError, TypeError):
            continue
        if visits >= ELIGIBLE_BELOW:
            continue
        half = len(daily) // 2
        first = sum(daily[:half])
        if first <= 0:
            continue
        ratios.append(sum(daily[half:]) / first)
    if not ratios:
        return "normal"
    median = statistics.median(ratios)
    if median < KIND_CUTS[0]:
        return "nothing"
    if median < KIND_CUTS[1]:
        return "quiet"
    if median < KIND_CUTS[2]:
        return "normal"
    return "viral"


def _ols_log(active):
    """Log-linear OLS on (day, visits) for active days.

    Returns (slope, intercept, slope standard error, adjusted R^2).
    """
    n = len(active)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    xs = [float(t) for t, _ in active]
    ys = [math.log(v) for _, v in active]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    sse = sum(r * r for r in resid)
    sst = sum((y - my) ** 2 for y in ys)
    if sst == 0:
        r2 = 1.0
    else:
        r2 = 1.0 - sse / sst
    if n > 2:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - 2)
    else:
        adj_r2 = r2
    if n > 2 and sse > 0:
        se = math.sqrt(sse / (n - 2) / sxx)
    else:
        se = 0.0
    return slope, intercept, se, adj_r2


def _features(game):
    """Per-game features shared by both paths."""
    daily = game["daily_visits"]
    active = [(i, v) for i, v in enumerate(daily) if v > 0]
    values = [v for _, v in active]
    visits = game["visits"]
    if values:
        avg = sum(values) / len(values)
        first = values[0]
        last = values[-1]
        growth = math.log(last / first) if first > 0 and last > 0 else 0.0
    else:
        avg = 0.0
        growth = 0.0
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    return {
        "active": active,
        "nact": len(active),
        "avg": avg,
        "growth": growth,
        "fav_share": fav_share,
        "session": game["avg_session_min"],
        "visits": visits,
    }


def _slope_score(feat):
    """Projected-breakout score for a game with enough history."""
    active = feat["active"]
    slope, intercept, se, adj_r2 = _ols_log(active)
    need = NEED_TARGET - feat["visits"]
    if need <= 0:
        return 1.0
    last_day = active[-1][0]
    projected = 0.0
    for k in range(1, HORIZON_DAYS + 1):
        projected += math.exp(intercept + slope * (last_day + k))
    projected *= DAMPING
    if projected <= 0:
        return 0.0
    sigma = math.sqrt(SIGMA_BASE ** 2 + (SIGMA_SE * se) ** 2)
    z = (math.log(projected) - math.log(need)) / sigma
    score = _phi(z) * max(0.0, adj_r2)
    # Staying-power and level tilt, fitted on the practice snapshots.
    favr = min(feat["fav_share"], TILT_FAVR_CAP)
    level = math.log10(feat["avg"]) if feat["avg"] > 0 else 0.0
    tilt = (
        (TILT_FAVR_BASE + TILT_FAVR_COEF * favr)
        * TILT_LEVEL_BASE
        * math.exp(TILT_LEVEL_COEF * (level - TILT_LEVEL_REF))
    )
    return score * tilt


def _prior_score(feat, shift):
    """New-launch prior probability of breaking out."""
    level = math.log10(feat["avg"]) if feat["avg"] > 0 else 0.0
    x = (1.0, level, feat["growth"], feat["fav_share"], feat["session"] / 10.0)
    z = sum(w * xi for w, xi in zip(PRIOR_WEIGHTS, x)) + shift
    return _sigmoid(z)


def forecast(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    kind = _week_kind(games)
    cap = KIND_CAP[kind]
    if cap == 0:
        return []
    cut = 4 if kind in ("quiet", "normal") else 3
    scored = []
    for game in games:
        try:
            if game["visits"] >= ELIGIBLE_BELOW:
                continue
            feat = _features(game)
        except (KeyError, TypeError, ValueError):
            continue
        if feat["nact"] <= cut:
            shift = VIRAL_PRIOR_SHIFT if kind == "viral" else PRIOR_SHIFT
            score = _prior_score(feat, shift)
        else:
            score = _slope_score(feat)
        if score >= PICK_MIN_SCORE:
            scored.append((score, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:cap]]


def _write_answer(out_dir, case_id, picks):
    """Write one answer file with mode 0644, atomically."""
    import tempfile

    payload = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    fd, tmp_path = tempfile.mkstemp(prefix="." + case_id + ".", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, os.path.join(out_dir, case_id + ".out"))
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            picks = forecast(snapshot)
        except Exception:
            picks = []
        try:
            _write_answer(out_dir, case_id, picks)
        except OSError:
            continue


if __name__ == "__main__":
    main()
