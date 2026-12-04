#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days.

Method (see METHOD.md): per-game logistic-regression scores from 16 snapshot
features (recent rate, fitted trend level/slope on nonzero days, growth,
favorites share, session length, age, spike-ness, volatility, smoothness).
Two models share the features: lr1 (plain) calibrates the expected number of
breakouts Bhat; lr2 (positives upweighted x2) ranks the games. Output the top
k = round(Bhat) picks (at least 1), or [] when the week looks like a
no-breakout week (platform drift and established-games drift both below 1).

Pure Python 3.13 stdlib. Deterministic: fixed weights, fixed tie-break by id.
Reads every *.in in INPUT_DIR (default /input), writes *.out to OUTPUT_DIR
(default /output). Input: {"snapshot_date": ..., "games": [...]}.
Output: {"ranked": ["g123", ...]} with at most 10 eligible ids, or [].
"""
import json, math, os, statistics, sys
from pathlib import Path

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("INPUT_DIR") or "/input"
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR") or "/output"

MEANS = [4.712229, 4.726893, 0.015102, 0.016262, 0.261048, 0.052467, 13.898710, 3.572775, 8.060291, 0.677940, -3.363907, 0.088478, 0.389075, 0.700128, 2.466810, 0.010287]
SDS = [1.546112, 1.559208, 0.146721, 0.099371, 0.708051, 0.029847, 7.748136, 1.581743, 1.314990, 0.802604, 1.621746, 0.403347, 0.441532, 0.185588, 0.510765, 0.340293]
W1 = [0.484863, 0.551856, 0.019682, 0.444967, 0.404040, 0.399602, 0.192078, 0.068971, 0.099084, -0.462441, 0.405937, 0.911024, -0.034577, 0.232347, 0.891336, 0.952164, -5.001781]   # plain logistic regression (Bhat calibration)
W3 = [0.578531, 0.641896, -0.092368, 0.440149, 0.434861, 0.458923, 0.221701, 0.073979, 0.068144, -0.589457, 0.472676, 1.287701, -0.034690, 0.139450, 1.202312, 1.181278, -4.791192]   # positives x3 (ranking)
NFEAT = 16

def logfit(vals):
    if len(vals) < 2:
        return 0.0, (vals[-1][1] if vals else 1.0)
    xs = [float(i) for i, _ in vals]
    ys = [math.log(max(v, 1)) for _, v in vals]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    return slope, math.exp(my + slope * (xs[-1] - mx))

def features(g):
    d = g["daily_visits"]
    visits = g["visits"]
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    n_nz = len(nz)
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    slope_all, level_all = logfit(nz)
    nz7 = [(i, v) for i, v in enumerate(d[-7:], start=len(d) - 7) if v > 0]
    slope7, level7 = logfit(nz7)
    nzvals = [v for _, v in nz]
    med = statistics.median(nzvals) if nzvals else 0.0
    spike = math.log(max(d) / med) if med > 0 else 0.0
    need = max(1.0, (100000 - visits) / 30.0)
    fav = g["favorites"] / visits if visits > 0 else 0.0
    cv = (statistics.pstdev(nzvals) / (sum(nzvals) / len(nzvals))) if len(nzvals) > 1 and sum(nzvals) > 0 else 0.0
    last3nz = nzvals[-3:] if len(nzvals) >= 3 else nzvals
    smooth = (min(last3nz) / max(last3nz)) if last3nz and max(last3nz) > 0 else 0.0
    return [
        math.log(m3 + 1),
        math.log(level7 + 1),
        max(-0.5, min(0.5, slope7)),
        max(-0.5, min(0.5, slope_all)),
        math.log((m7 / first7) if first7 > 0 else 1.0),
        fav,
        g["avg_session_min"],
        math.log(g["days_since_release"]),
        math.log(visits + 1),
        spike,
        math.log((m3 / need) + 1e-6),
        math.log((m3 / m7) if m7 > 0 else 1.0),
        cv,
        smooth,
        math.log(n_nz + 1),
        math.log((level_all / m3) if m3 > 0 else 1.0),
    ]

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def predict(games):
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = features(g)
        z1 = sum(w * (xi - m) / s for w, xi, m, s in zip(W1, x, MEANS, SDS)) + W1[-1]
        z3 = sum(w * (xi - m) / s for w, xi, m, s in zip(W3, x, MEANS, SDS)) + W3[-1]
        scored.append((g["id"], sigmoid(z1), sigmoid(z3)))
    return scored

def rank_snapshot(snap):
    games = snap["games"]
    # week drifts: platform (all games) and established (visits >= 25000)
    def drift(sub):
        f7 = sum(sum(g["daily_visits"][:7]) for g in sub)
        l7 = sum(sum(g["daily_visits"][-7:]) for g in sub)
        return (l7 / f7) if f7 else 1.0
    plat = drift(games)
    est = [g for g in games if g["visits"] >= 25000]
    est_d = drift(est) if est else 1.0
    if plat < 1.075 and est_d < 1.0:
        return []  # no-breakout week: an empty list scores 1, any pick scores 0
    scored = predict(games)
    if not scored:
        return []
    b_hat = sum(p1 for _, p1, _ in scored)
    k = max(1, min(10, int(round(b_hat))))
    ranked = sorted(scored, key=lambda t: (-t[2], t[0]))
    return [gid for gid, _, _ in ranked[:k]]

def main():
    in_dir = Path(sys.argv[1] if len(sys.argv) > 1 else INPUT_DIR)
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.in")):
        snap = json.loads(path.read_text(encoding="utf-8-sig"))
        picks = rank_snapshot(snap)
        (out_dir / (path.stem + ".out")).write_text(
            json.dumps({"ranked": picks}) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
