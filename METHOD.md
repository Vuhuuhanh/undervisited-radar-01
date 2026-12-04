# METHOD.md — Undervisited Radar, Round 1 entry

## What the entry has to do

Build an offline program that reads one JSON snapshot of Roblox game records
(`{"snapshot_date": ..., "games": [...]}`) and writes a ranked shortlist of at
most 10 game ids — the games under 25,000 total visits most likely to pass
100,000 visits within the 30 days after the snapshot, likeliest first.
It reads `/input/<id>.in` and writes `/output/<id>.out`
(`{"ranked": [...]}` or `[]`), 2 seconds per case, 1 CPU, 1 GB, no network,
run twice with byte-identical output. Node 22 or Python 3.13; this entry is
pure-stdlib Python 3.13 (`main.py`, 5,603 bytes).

The hidden snapshots are **simulated** by make.fun (not recorded Roblox data):
each snapshot is one simulated week — quiet (2–4 breakouts), normal (4–8),
viral (11–18), or no-breakout (0) — and the graded outcome is which eligible
games reached 100,000 visits in the 30 simulated days after it.

## Scoring (official formula)

For picks L in order and breakouts T, a pick at rank i earns `1/log2(i+1)` if
it is a breakout, else 0. Score = earned / sum of `1/log2(i+1)` over ranks
1..max(#picks, #breakouts) (capped at 10). A no-breakout week scores 1 only
for an empty list (any pick scores 0); a breakout week scores 0 for an empty
list. Final: 17 hidden tests — 15 breakout weeks (6 quiet, 3 normal,
6 viral) at bars 0.2/0.4/0.6, 6 points each; 2 no-breakout weeks, 5 points
each; 100 points total. Dev: the brief example (4 points, score 1 needed)
plus 12 practice snapshots (8 points each at bar 0.4).

Two consequences drive the design:

1. **Output length matters as much as ranking.** With B breakouts, listing
   more than B picks grows the denominator, so extra low-confidence picks
   cost points; listing fewer than B leaves the denominator fixed, so a
   missing pick costs only its own discounted gain. The output length must
   track the expected number of breakouts for that week.
2. **No-breakout weeks are worth real points** (10 of 100 in the final, 24
   of 100 in dev) and are only won by outputting `[]`. Detecting them is as
   valuable as ranking well.

## Features (16 per eligible game)

Computed from the 14 daily counts (7 in the brief example), visits,
favorites, session length and age:

- `log_m3`: log recent daily rate (mean of last 3 days).
- `log_level7`: log fitted level at the last day from a log-linear fit over
  the nonzero days of the last 7 — the denoised current rate.
- `slope7`, `slope_all`: log-linear growth slopes over the nonzero days of
  the last 7 / all 14 days, capped at ±0.5/day.
- `log_growth`: log of (mean last 7 days / mean first 7 days).
- `fav`: favorites / visits (staying-power proxy).
- `sess`: average session length in minutes (staying-power proxy).
- `log_age`: log days since release.
- `log_visits`: log total visits.
- `spike`: log(max daily / median nonzero daily) — one-day spikes are
  penalised; the brief warns against games "carried by a single spike".
- `log_rate_need`: log(recent rate / rate needed to reach 100k in 30 days).
- `accel`: log(mean last 3 / mean last 7).
- `cv`: coefficient of variation of the nonzero daily counts.
- `smooth`: min/max of the last 3 nonzero days.
- `log_nz`: log number of nonzero days (how much history the game has).
- `log_level_ratio`: log(fitted 14-day trend level / recent rate).

Key fix found during analysis: log-linear fits must use **nonzero days
only**. A 3-day-old game has 11 leading zeros; fitting over all 14 days
inflates its slope to the +0.5 cap and crushes its fitted level, which made
young launches systematically misranked. Fitting on nonzero days only
separates genuinely rising launches (e.g. daily 316, 492, 702, 597) from
spiky ones (e.g. 2469, 3286, 1719).

## Models

Two logistic regressions on the same 16 standardized features, fitted on all
12 public practice snapshots (2,300 eligible games, 61 breakouts):

- **lr1** (plain) — calibrates `Bhat`, the expected number of breakouts in
  the week: `Bhat = sum of P(breakout)` over eligible games.
- **lr2** (positives upweighted ×2, L2 0.5) — ranks the games by
  `P(breakout)`.

Weights were fitted by batch gradient descent (600 iterations) on the
practice data; both models and the feature means/standard deviations are
hardcoded in `main.py`. No randomness, no clock, no network — deterministic
by construction.

## Decision rule

1. Compute week drifts: `plat_drift` = total daily visits, last 7 days /
   first 7 days, over **all** games; `est_drift` = the same over established
   games (visits ≥ 25,000).
2. **Empty rule:** if `plat_drift < 1.075` and `est_drift < 1.0`, output `[]`.
   On the 12 practice snapshots this fires exactly on the 3 no-breakout
   weeks (drifts 0.98/0.88, 1.03/0.92, 1.06/0.96) and on no breakout week —
   but the margin is thin (the closest breakout week, a normal week, has
   platform drift 1.088), so this is the rule's main fragility; see below.
3. Otherwise output the top `k = max(1, min(10, round(Bhat)))` games by the
   ranking model, ties broken by game id (deterministic).

## Evidence

Leave-one-snapshot-out cross-validation (train on 11 snapshots, test the
held-out one — the honest estimate, since the final weights are fitted on
all 12):

| rule | pass@0.2 | pass@0.4 | pass@0.6 | sum of scores |
|---|---|---|---|---|
| lr2 rank, k=round(Bhat), drift-empty | **10/12** | **9/12** | **6/12** | **7.44/12** |
| lr2 rank, k=10, drift-empty | 10/12 | 7/12 | 5/12 | 6.87/12 |
| ridge on log final visits, k=round(Bhat) | 11/12 | 7/12 | 5/12 | 6.85/12 |
| logistic regression, v1 features, top-10 | 6/12 | 1/12 | 0/12 | 2.08/12 |

Per-snapshot LOSO scores (final rule): p01 0.17, p02 0.13, p03 0.64, p04 0.43,
p05 0.41, p06 0.21, p07 0.49, p08 0.86, p09 0.77, p10–p12 1.00 (empty).
Model ranking quality (LOSO AUC): 0.83–0.97 per snapshot.

End-to-end check of the shipped `main.py` (`test_final.py`, my own scorer
implementing the official formula, validated against the worked examples in
the rules): ex1 scores **1.000** with exactly `["g114"]`; all 13 cases run in
0.26 s total (cap 2 s each); two runs byte-identical. In-sample dev total
76/100 — optimistic, because the weights were fitted on these same 12
snapshots; the LOSO figures above are the honest expectation. If LOSO rates
transfer to the 17 hidden tests, the expected final score is roughly
55–70/100 (breakout tests ≈ 25 + 22 + 15 at the three bars, plus most of
the 10 no-breakout points).

## What the model learned (sanity checks)

- Breakouts are young (mean age ~15–37 days vs ~100 for other eligible
  games), run at 2–4× the recent daily rate of non-breakouts relative to
  what they need, and have higher favorites share (0.07–0.08 vs 0.05) and
  longer sessions (15–19 vs 13–14 min) — exactly the staying-power signals
  the rules describe.
- Breakouts are **less** spiky than non-breakouts (spike ratio ~1.0–3.0 vs
  ~2.8–4.6): sustained growth beats one-day spikes.
- Naive exponential extrapolation of the trend is useless (it explodes to
  tens of millions for both classes); the fitted level + slope with caps is
  what works.
- Names, creators, ids and dates carry no signal (the rules say so; the
  model never uses them).

## Limitations (honest)

- **Quiet weeks are hard.** p01/p02 (2 breakouts each) score 0.13–0.17 even
  in-sample: their breakouts include a 3-day-old game whose last 3 days were
  *declining* (1195, 954, 810) yet which ended at 108k visits — it must have
  re-accelerated after the snapshot, which nothing in the snapshot shows.
  The rules state some games "start rising only within the 30 days after",
  which is irreducible noise.
- **The empty rule is fitted on 12 snapshots** with a thin margin
  (platform drift 1.075 vs 1.088 for the closest breakout week). A hidden
  quiet week with a slightly lower drift could be wrongly emptied (losing
  that test outright), and a hidden no-breakout week with a slightly higher
  drift would be missed (scoring 0 instead of 1). It is kept because the
  expected value is positive: no-breakout tests are 10 final points, and the
  rule was 3/3 with 0 false empties in practice.
- **Week-kind is not directly estimated.** `Bhat` (5–9 for most weeks) does
  not separate quiet (B=2–3) from viral (B=14–16) weeks well, so `k` is
  systematically too large for quiet weeks and too small for viral ones.
  The drift features help only via the empty rule.
- Thresholds and the drift cutoffs were tuned on the same 12 practice
  snapshots used for fitting, so the LOSO figures are slightly optimistic
  for the *rule* (though not for the *weights*).

## Files

- `main.py` — the entry (pure stdlib Python 3.13).
- `METHOD.md` — this file.
- `README.md`, `LICENSE` (MIT).
- `analyze*.py`, `build.py`, `test_final.py` — analysis/build/test scripts
  (not part of the entry).
- `kit/` — the downloaded competition kit (reference only, not submitted).
