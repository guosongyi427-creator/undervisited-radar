# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guosongyi427-creator/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/guosongyi427-creator/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the eligible Roblox games (< 25,000 visits) most likely to pass
100,000 visits within 30 days, from one snapshot's 14 days of daily
visits.

Approach: a logistic score of P(breakout) per game, fitted on the 12
public practice snapshots (2,325 eligible games, 68 breakouts).
Features: recent daily level (last-3 / last-7 / last-day means), growth
(log-linear slopes over the last 7 days and over non-zero days, last-3
vs prior-3 and last-7 vs first-7 log ratios), shape (consistency of the
last 3 and last 7 days, spike = max / median of non-zero days,
last-day share of the last week), staying power (favorites/visits
ratio, session length), history length, age, and visits still needed
to reach 100,000. One-day spikes are heavily penalised: a spike over
8x the median, or a last-3 mean over 1,500, almost never breaks out in
the practice data. A week gate reads the platform drift from the
established games (>= 25k visits): if their daily totals are both
falling and shrinking, the week looks like a no-breakout week and the
program outputs an empty list. The list length is chosen to maximise
expected NDCG, using the summed breakout probabilities as the expected
breakout count — short high-precision lists on quiet weeks, up to 10
on viral weeks.

Leave-one-snapshot-out on the practice set: 88/96 dev points
(11 of 12 cases pass at the 0.4 bar; the one miss is a 2-breakout
quiet week). Stdlib only, deterministic, ~0.1 s per case.

---

<sub>Entered on [make.fun](https://make.fun/?ref=q706rq75&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
