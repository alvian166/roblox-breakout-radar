[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alvian166/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alvian166/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

An entry for the make.fun bounty **"Undervisited Radar: Rank the Next
Roblox Breakout"** (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
The program reads one snapshot of Roblox game records per test from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids
to `/output/<id>.out`: the games under 25,000 visits it expects to
pass 100,000 visits within the 30 days after the snapshot, likeliest
first.

## Model

Each eligible game is scored by a gradient-boosted ensemble — five
sets of 150 small trees, fitted on the twelve public practice
snapshots with their known 30-day outcomes — that estimates the
game's breakout probability from 21 features:

- growth: log-linear slope of daily visits over the full 14 days and
  over the last 7 days, plus geometric growth projections of the
  current level at three saturation caps;
- level and pace: recent daily volume (last 3 / last 7 days), total
  visits, and how far the current pace falls short of the 100k line;
- staying power: favorites ratio and average session length, the
  snapshot's noisy window on how long growth can last;
- shape and age: spike ratio (peak day over median day), days since
  release, new-launch and old-game flags;
- the week itself: platform drift, the median last-3-days /
  first-3-days volume ratio of established games, which separates
  quiet, normal, viral and no-breakout weeks.

## Validation

On the thirteen public examples the program passes every one: the
brief example scores 1.0 (it names g114 alone), and the twelve
practice snapshots score between 0.61 and 1.0 against the official
checker, against a pass bar of 0.4. Leave-one-snapshot-out
cross-validation during development — each practice snapshot scored
by a model that never saw it — averaged 0.75 with no week below 0.39.
Two consecutive runs write byte-identical answers, and a full pass
over all thirteen examples takes well under a second.

## Pick policy

A week whose platform drift falls below the fitted threshold is read
as a no-breakout week and gets an empty list, the only answer that
scores there. In any other week the games are ranked by estimated
probability and the list length is chosen to maximise the expected
contest score (rank weights 1/log2(i+1)) given the expected number of
breakouts in the snapshot — short lists in quiet weeks, a full ten in
viral weeks. The program is fully deterministic: no randomness, no
clock, no network.
