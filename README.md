# Undervisited Radar — Roblox Breakout Ranker

`main.ts` reads one snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`: the games under 25,000 visits it
judges most likely to reach 100,000 total visits within the next 30 days,
likeliest first, at most ten of them. It runs offline on Node.js 22 with no
dependencies, and it is deterministic — the same snapshot always produces the
same answer, byte for byte.

## How it works

**Trajectory model.** A gradient-boosted tree ensemble (300 depth-3 trees,
fitted on the twelve public practice snapshots and shipped as data in
`model.json`) predicts each eligible game's total visits 30 days after the
snapshot. Its 22 features per game describe the recent trajectory: current
daily level, log-linear growth slopes over the full window and the last week,
the smoothness (R²) of that growth, growth projections that keep the fitted
slope running for 7, 14 or 30 more days, the multiple of the current daily
rate the game still needs, staying power (favorites share and average session
length), and spike traps (one-day jump size, biggest day's share of the
fortnight). A fitted residual spread (σ = 0.8 in log space) converts each
prediction into a probability of crossing 100,000.

**Reading the week.** The median week-over-week drift of established games
(25,000+ visits) exposes the kind of week the simulation drew: dead, quiet,
normal or viral. A dead week is answered with an empty list — the only answer
that scores when nothing breaks out. Otherwise the probabilities are
recalibrated so their sum equals the week's expected breakout count for its
kind (3, 6 or 14.5).

**Choosing the list.** Ranking is by calibrated probability, but the length
is not fixed at ten. For every candidate length 0–10 the program computes the
exact expected contest score (discounted-rank gains against the true breakout
count, whose distribution it builds from all the games' probabilities,
restricted to the week's plausible range) and keeps the length with the
highest expectation. Quiet weeks therefore get short, careful lists and viral
weeks get full ones.

## Validation

Leave-one-week-out cross-validation over the twelve practice snapshots (the
model refitted on eleven weeks and scored on the held-out week through the
full pipeline): mean score 0.719, worst week 0.469, and all three
no-breakout weeks answered with an empty list for a perfect 1.0. On the
public examples with the final model, all 13 pass their bars. Each run takes
well under half a second.
