# undervisited-radar-01

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Vuhuuhanh/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Vuhuuhanh/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, 15 places).

`main.py` (pure Python 3.13 stdlib, no dependencies) reads one JSON snapshot of
Roblox game records from `/input/<id>.in` and writes a ranked shortlist of at
most 10 game ids to `/output/<id>.out` — the eligible games (under 25,000 total
visits) most likely to pass 100,000 visits within the following 30 days.

Method: two logistic-regression models over 16 snapshot features (recent daily
rate, fitted trend level/slope on nonzero days only, growth, favorites share,
session length, age, spike-ness, volatility, launch smoothness). One model
calibrates the expected number of breakouts; the other ranks the games. The
output length adapts to the expected breakout count, and a week whose platform
drift and established-games drift both fall below 1 is answered with an empty
list (a no-breakout week scores 1 only when empty). See [METHOD.md](METHOD.md)
for the full reasoning, evidence and test results.

Run locally:

```sh
INPUT_DIR=examples/input OUTPUT_DIR=/tmp/out python3 main.py
```
