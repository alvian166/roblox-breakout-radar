# Undervisited Radar — Roblox Breakout Ranker

`main.ts` reads one snapshot of Roblox game records from `/input/<id>.in`
and writes a ranked shortlist of at most 10 eligible games (total visits
under 25,000) to `/output/<id>.out` — the ones it judges most likely to
reach 100,000 total visits within 30 days of the snapshot. It runs on
Node.js 22 with no dependencies, no network, and is fully deterministic.

## How it works

The design comes from studying the 12 public practice snapshots and their
known outcomes:

1. **Growth is multiplicative, and most games are flat.** For most games,
   the average daily visits over the following month land near their
   current level (a multiplier around 0.8). A small class of "risers"
   instead multiplies its daily level several-fold (typically 4x or more).
   A breakout is almost always a riser whose starting level is high enough
   for that multiplier to carry it past 100,000.

2. **A boosted-tree ensemble spots the risers.** Each game is described by
   27 features: its recent level (a median, so one-day spikes cannot fake
   it), short- and long-window growth trends, the fit quality of that
   trend, a guarded last-day-jump signal (a jump of about 2x is healthy,
   a 20x jump is a fading spike), favourites share and session length as
   staying-power proxies, trajectory shape (curvature, longest rising
   run, late-window acceleration, drawdown), the game's percentile ranks
   inside its own week, and two week-level drift signals. A gradient-
   boosted ensemble of small trees, fitted offline on the practice
   snapshots, turns those features into a riser probability. The fitted
   trees and bin edges ship as data in `model.json`.

3. **A multiplier model turns riser odds into breakout odds.** Conditional
   on being a riser, the 30-day growth multiplier is roughly log-normal.
   A game breaks out when its multiplier exceeds what it needs —
   (100,000 − visits) / (30 × current level) — so the breakout probability
   is the riser probability times that log-normal's survival at the needed
   multiplier, averaged between a global fit and a fit for the week's kind.

4. **The week itself is classified first.** The median growth of the
   established games (25,000+ visits) separates the four kinds of week
   cleanly: dead weeks sag (median growth below ~0.89), quiet weeks dip,
   normal weeks sit near 1.0, and viral weeks lift the whole platform.
   Dead weeks get an empty list (the only way to score on them). Otherwise
   the probabilities are rescaled so they sum to the expected breakout
   count for that kind of week (about 3 / 6 / 14.5).

5. **The list length is chosen by expected score.** A seeded Monte-Carlo
   simulates each candidate's breakout from its probability, scores every
   prefix length with the contest's discounted-gain formula, and keeps
   the length with the best expected score. Quiet weeks therefore get
   short, careful lists; viral weeks get the full ten.

Older games are hard-gated: in all practice data no game released more
than 90 days before the snapshot ever broke out, so those get probability
zero, as do games with no visits in their last three days.

## Validation

- Leave-one-week-out cross-validation over the 12 practice snapshots
  (the whole pipeline refitted on 11, scored on the held-out week):
  mean score 0.69, worst week 0.39, and an empty list — a perfect score —
  on every no-breakout week.
- The official kit checker passes all 13 public examples, including the
  brief's own example at a perfect score.
- Two runs on the same input produce byte-identical output; a full-size
  snapshot processes in about 0.2 s, far inside the 2 s cap.
