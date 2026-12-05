#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Only games with < 25,000 total visits may be ranked.

Method (fitted on the 12 public practice snapshots, leave-one-out 88/96):
  * Per game, a logistic score of P(breakout) from the last 14 days of
    daily visits: recent level (last-3 / last-7 / last-day means), growth
    (log-linear slopes, last-3 vs prior-3 and last-7 vs first-7 log
    ratios), shape (min/max consistency of the last 3 and last 7 days,
    spike = max / median of non-zero days, last-day share), staying
    power (favorites/visits, session length), history length, age and
    the visits still needed to reach 100,000. Single-day spikes are
    heavily penalised (spike > 8x median, or last-3 mean > 1500, are
    almost never real breakouts in the practice data).
  * Week gate: a week where nothing breaks out is "slower and weaker
    still". The established games (>= 25k visits) reveal the platform
    drift; if their daily totals are falling (log-slope <= -0.010) AND
    shrinking (last-3 / first-3 <= 0.93) we output [] instead of
    guessing. On the practice set this blocks exactly the three
    no-breakout weeks and no breakout week.
  * List length: rank by P(breakout) and keep the prefix length k that
    maximises the expected NDCG score, using Nhat = sum of P over all
    eligible games as the expected breakout count. Short, high-precision
    lists on quiet weeks; up to 10 on viral weeks.

Stdlib only, deterministic, no randomness, no I/O besides the
/input -> /output file protocol (honouring MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR when the local process driver sets them, as the
kit's own launcher does).
"""

import json
import math
import os

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
ELIGIBLE_MAX = 25000
BREAKOUT_BAR = 100000
MAX_PICKS = 10

# Logistic-regression weights fitted on the 12 practice snapshots
# (2325 eligible games, 68 breakouts; L2 lambda 1.0, 1000 GD steps).
# Feature order matches `features()` below; index 0 is the bias.
W = [-5.46308, 0.283623, 0.319873, 0.428951, -0.1977, 0.591506, 0.076116,
     0.747198, 0.158507, 0.099425, -0.273766, 0.740054, -0.240034, 0.887804,
     0.329771, 0.054959, 0.304346, 0.514138, -0.008775, -0.114708, -1.292392,
     -0.520925, 0.169054, 0.299133]
MU = [0.0, 4.712229, 4.624823, 4.727516, 0.07195, 0.015498, 0.175301,
      0.360378, 0.650468, 0.416856, 1.142664, 0.195627, 0.913917, 0.852258,
      0.434624, 0.473953, 0.052467, 2.557692, 3.572775, 11.446982, 0.092043,
      0.026237, 0.183895, 0.495213]
SD = [1.0, 1.546112, 1.50224, 1.571009, 0.160975, 0.085813, 0.558012,
      0.614736, 0.238177, 0.255583, 0.647006, 0.170326, 0.215868, 0.287697,
      0.189707, 0.528077, 0.029847, 0.557381, 1.581743, 0.071477, 0.289087,
      0.159838, 0.240844, 0.727046]

# Week-gate thresholds (established games' platform drift).
GATE_SLOPE = -0.010
GATE_GROWTH = 0.93


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def log_slope(vals):
    """OLS slope of log(max(v, 1)) against 0..n-1."""
    n = len(vals)
    if n < 2:
        return 0.0
    xs = range(n)
    ys = [math.log(v) if v >= 1 else 0.0 for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def pstdev(vals, mean):
    n = len(vals)
    if n == 0:
        return 0.0
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / n)


def features(game):
    dv = [float(v) for v in game["daily_visits"]]
    visits = game["visits"]
    last3 = dv[-3:]
    prev3 = dv[-6:-3]
    last7 = dv[-7:]
    first7 = dv[:7]
    nz = [v for v in dv if v > 0]
    nz7 = sum(1 for v in last7 if v > 0)
    nz14 = len(nz)
    mean3 = sum(last3) / len(last3)
    mean7 = sum(last7) / len(last7)
    mean_prev3 = sum(prev3) / len(prev3) if prev3 else 0.0
    mean_first7 = sum(first7) / len(first7)
    last1 = dv[-1]
    # log-linear slope over the last 7 days (zeros count as log(1) = 0)
    s7 = log_slope(last7)
    # slope over non-zero days only (unreliable for fresh launches)
    s_nz = log_slope(nz) if nz14 >= 3 else 0.0
    g36 = math.log((mean3 + 50.0) / (mean_prev3 + 50.0))
    g77 = math.log((mean7 + 50.0) / (mean_first7 + 50.0))
    c3 = min(last3) / max(1.0, max(last3))
    c7 = min(last7) / max(1.0, max(last7))
    med_nz = median(nz) if nz else 0.0
    spike = max(dv) / max(1.0, med_nz)
    l1share = last1 / max(1.0, sum(last7))
    upfrac = (sum(1 for a, b in zip(last7, last7[1:]) if b > a)
              / max(1, len(last7) - 1))
    cv = pstdev(last7, mean7) / max(1.0, mean7)
    favr = game["favorites"] / max(1, visits)
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    need = BREAKOUT_BAR - visits
    return [
        1.0,
        math.log(mean3 + 1.0),
        math.log(mean7 + 1.0),
        math.log(last1 + 1.0),
        clamp(s7, -0.2, 0.35),
        clamp(s_nz, -0.2, 0.35),
        clamp(g36, -1.0, 1.5),
        clamp(g77, -1.0, 1.5),
        c3,
        c7,
        math.log(spike + 1.0),
        l1share,
        nz7 / 7.0,
        nz14 / 14.0,
        upfrac,
        cv,
        favr,
        math.log(sess + 1.0),
        math.log(age),
        math.log(need),
        1.0 if spike > 8.0 else 0.0,
        1.0 if mean3 > 1500.0 else 0.0,
        min(mean3, 1500.0) / 1500.0,
        math.log(mean3 + 1.0) * max(0.0, min(s7, 0.3)),
    ]


def breakout_prob(feat):
    z = 0.0
    for wi, mu, sd, x in zip(W, MU, SD, feat):
        z += wi * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_gate(games):
    """True when the week looks like a no-breakout week.

    Uses the established games (>= 25k visits) as the platform: their
    daily totals' log-slope and last-3/first-3 growth. Blocks only when
    both are weak, so a merely quiet breakout week still gets picks.
    """
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    pool = est if est else games
    if not pool:
        return False
    ndays = len(pool[0]["daily_visits"])
    totals = [sum(g["daily_visits"][t] for g in pool) for t in range(ndays)]
    slope = log_slope(totals)
    first = sum(totals[:3]) / 3.0
    last = sum(totals[-3:]) / 3.0
    growth = last / max(1.0, first)
    return slope <= GATE_SLOPE and growth <= GATE_GROWTH


def choose_list(order, probs):
    """Prefix length maximising expected NDCG.

    Nhat = sum of breakout probabilities (expected breakout count,
    capped at 10). Denominator for a list of length k uses
    max(k, round(Nhat)) discount weights.
    """
    nhat = min(max(sum(probs), 0.0), 10.0)
    w = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    best_k = 0
    best_v = 0.0
    upto = 0.0
    for k in range(1, MAX_PICKS + 1):
        if k > len(order):
            break
        upto += w[k - 1] * probs[order[k - 1]]
        den_n = max(k, int(round(nhat))) if nhat > 0 else k
        den = sum(w[:den_n])
        v = upto / den if den else 0.0
        if v > best_v:
            best_v = v
            best_k = k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    if platform_gate(games):
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        p = breakout_prob(features(g))
        scored.append((g["id"], p))
    if not scored:
        return []
    # Rank by probability desc, id asc as a deterministic tie-break.
    scored.sort(key=lambda t: (-t[1], t[0]))
    probs = [p for _, p in scored]
    order = list(range(len(scored)))
    k = choose_list(order, probs)
    return [scored[i][0] for i in range(k)]


def main():
    in_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    if not in_files:
        return
    in_name = in_files[0]
    with open(os.path.join(INPUT_DIR, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
