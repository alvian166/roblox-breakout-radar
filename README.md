[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alvian166/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alvian166/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout (v2)

An entry for the make.fun bounty **"Undervisited Radar: Rank the Next
Roblox Breakout"** (u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
The program (`main.ts`, with fitted weights in `model.json`) reads one
snapshot of Roblox game records per test from `/input/<id>.in` and
writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`:
the games under 25,000 visits it expects to pass 100,000 visits within
the 30 days after the snapshot, likeliest first.

## What changed in v2

Version 1 ranked games with a single gradient-boosted classifier, a
hard platform-drift gate for dead weeks, and an analytic pick-count
rule. Version 2 keeps the boosted-trees core but rebuilds everything
around it:

- **Two-model probability blend.** Each eligible game is scored by an
  equal blend of (a) a logistic gradient-boosted ensemble (2 seeds ×
  200 depth-4 trees) trained on the breakout label, and (b) a
  regression ensemble (2 seeds × 250 depth-3 trees) trained on
  log(final visits), converted into a crossing probability through the
  fitted residual spread (σ ≈ 0.36 in log space). The regression half
  uses the full outcome information of every training game, not just
  the 68 binary breakouts.
- **Richer, simulator-aware features (37).** Recent level and pace
  toward the 100k line; log-linear growth slopes over 14 days, 7 days,
  the last 5 days and the first half (plus acceleration); growth
  consistency (fraction of up days); duration-aware projections —
  growth continuing 7, 14 or 21 days and then going flat, the shape
  the simulator's "grows for how long" behaviour takes; staying power
  (favorites ratio, favorites per day, session length and their
  product); spike shape (peak over median, peak share, last day over
  median); age and new-launch flag; and the week's platform drift
  measured three ways.
- **Kind-aware Monte-Carlo pick policy.** Instead of a hard drift
  gate, the policy simulates the contest's rank-weighted score
  directly, the way the snapshots are actually made: it draws the
  kind of week (dead / quiet / normal / viral) from a Gaussian
  naive-Bayes posterior over the platform drift — the simulator only
  keeps weeks whose breakout count lands in the kind's range (0,
  2–4, 4–8, 11–18) — then draws that many breakouts by successive
  weighted sampling from the model probabilities, and scores every
  list length 0–10 over 3,000 fixed-seed draws. The empty list
  competes on equal footing: in a week read as dead it wins on the
  maths alone, and in a quiet week the guaranteed 2–4 breakouts keep
  it from winning. Pick counts adapt the same way (3 in quiet weeks,
  a full 10 in viral weeks).

## Validation

Leave-one-week-out cross-validation on the twelve practice snapshots
(each week scored by a model fitted on the other eleven, through the
full shipped policy): **mean contest score 0.729, worst week 0.469,
all 12 weeks at or above the 0.4 bar, 8 of 12 at or above 0.6** —
including a perfect 1.0 (empty list) on all three no-breakout weeks.
For scale, a naive top-10-by-growth-slope ranking averages 0.08 on
the same weeks and a top-10-by-recent-volume ranking 0.04.

On the thirteen public examples with the official checker the fitted
program passes all 13 (the brief's example scores 1.0, naming g114
alone; the practice snapshots score 0.72–1.0). Two consecutive runs
write byte-identical answers — the only randomness is a fixed-seed
PRNG inside the policy — and a full pass over all thirteen examples
takes about 0.6 s locally, far inside the 2 s per-case cap.

## Layout

- `main.ts` — the program: feature extraction, model inference, the
  kind-aware Monte-Carlo policy, and the file driver.
- `model.json` — the fitted ensembles, residual spread and week-kind
  parameters, as plain data.
