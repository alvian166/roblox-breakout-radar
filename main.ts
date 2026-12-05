// Undervisited Radar — Rank the Next Roblox Breakout (v2).
//
// Reads one snapshot of Roblox game records per test from
// /input/<id>.in and writes a ranked shortlist of at most 10 game ids
// (only games under 25,000 visits) to /output/<id>.out: the small
// games most likely to pass 100,000 visits within 30 days.
//
// Method (fitted on the twelve public practice snapshots and shipped
// as data in model.json):
//   * Each eligible game gets a breakout probability from an equal
//     blend of two gradient-boosted ensembles: a logistic booster
//     trained on the breakout label, and a regression booster trained
//     on log(final visits) whose prediction is turned into a crossing
//     probability with the fitted residual spread. Features cover the
//     recent level and pace toward the 100k line, log-linear growth
//     slopes over several windows, duration-aware projections (growth
//     that stops after 7/14/21 days, then flat), staying power
//     (favorites ratio, favorites per day, session length), spike
//     shape, age, and the week's platform drift.
//   * The pick list is chosen by Monte-Carlo expected-score
//     maximisation under the contest's rank-weighted formula. The
//     simulation is faithful to how the snapshots are made: it first
//     draws the kind of week (dead / quiet / normal / viral) from a
//     drift-based posterior — the simulator only keeps weeks whose
//     breakout count lands in the kind's range — then draws that many
//     breakouts weighted by the model probabilities. The empty list
//     competes on equal footing, so a week read as dead gets an empty
//     list (the only answer that scores there) with no hard gate.
// Fully deterministic: fixed-seed PRNG, no clock, no network.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

type Tree = [number, number, Tree | number, Tree | number] | [number, number];
interface GbmModel {
  base: number;
  lr: number;
  trees: Tree[];
}
interface KindClass {
  prior: number;
  muEst: number;
  muTot: number;
  lo: number;
  hi: number;
}
interface ModelFile {
  keys: string[];
  clf: GbmModel[];
  reg: GbmModel[];
  sigma: number;
  kind: { sigEst: number; sigTot: number; classes: KindClass[] };
}

const MODEL: ModelFile = JSON.parse(
  readFileSync(new URL("./model.json", import.meta.url), "utf8")
) as ModelFile;

// ---------- per-game features (order given by MODEL.keys) ----------

function slopeOf(win: number[]): number {
  const m = win.length;
  if (m < 2) return 0;
  const mx = (m - 1) / 2;
  let my = 0;
  for (const v of win) my += Math.log(v + 1);
  my /= m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - mx) * (Math.log(win[i] + 1) - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function gameFeatures(g: Game, driftEst: number, driftTot: number, driftElig: number): Record<string, number> {
  let d = Array.isArray(g.daily_visits) ? g.daily_visits.map((v) => Number(v) || 0) : [];
  while (d.length < 7) d = [0, ...d]; // younger than the window: leading zeros
  const n = d.length;
  const visits = Number(g.visits) || 0;
  const fav = Number(g.favorites) || 0;
  const sess = Number(g.avg_session_min) || 0;
  const age = Math.max(1, Number(g.days_since_release) || 1);

  const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);
  const sum14 = sum(d);
  const last1 = d[n - 1];
  const last3 = sum(d.slice(n - 3)) / 3;
  const last7 = sum(d.slice(n - 7)) / 7;
  const first7 = sum(d.slice(0, 7)) / 7;
  const first3 = sum(d.slice(0, 3)) / 3;
  const prev7 = n >= 14 ? sum(d.slice(n - 14, n - 7)) / 7 : first7;

  const slope14 = slopeOf(d);
  const slope7 = slopeOf(d.slice(n - 7));
  const slopeLast5 = slopeOf(d.slice(n - 5));
  const slopeFirst = slopeOf(d.slice(0, Math.max(2, n - 7)));
  const accel = slope7 - slopeFirst;

  let upPairs = 0;
  let totPairs = 0;
  for (let i = 1; i < n; i++) {
    if (d[i] + d[i - 1] > 0) {
      totPairs++;
      if (d[i] > d[i - 1]) upPairs++;
    }
  }
  const upFrac = totPairs ? upPairs / totPairs : 0;

  const sorted = [...d].sort((a, b) => a - b);
  const median = sorted[Math.floor(n / 2)];
  const peak = Math.max(...d);
  const spike = peak / Math.max(1, median);
  const peakShare = peak / Math.max(1, sum14);
  const lastVsMed = last1 / Math.max(1, median);
  const medLast5 = [...d.slice(n - 5)].sort((a, b) => a - b)[2];
  const medFirstArr = [...d.slice(0, n - 5)].sort((a, b) => a - b);
  const medFirst = medFirstArr[Math.floor((n - 5) / 2)];

  const need = Math.max(0, 100000 - visits);
  const needPerDay = Math.max(1, need / 30);
  const pace = last3 / needPerDay;
  const pace7 = last7 / needPerDay;

  const proj = (s: number, damp: number): number => {
    const f = Math.exp(s * damp);
    let tot = 0;
    let lvl = last3;
    for (let t = 0; t < 30; t++) {
      lvl *= f;
      tot += lvl;
    }
    return tot;
  };
  const projRatio = (visits + proj(slope7, 0.5)) / 100000;
  const projRatioFull = (visits + proj(slope7, 1)) / 100000;
  const projDur = (days: number, damp: number): number => {
    const f = Math.exp(slope7 * damp);
    let lvl = last3;
    let tot = 0;
    for (let t = 0; t < 30; t++) {
      if (t < days) lvl *= f;
      tot += lvl;
    }
    return (visits + tot) / 100000;
  };

  let leadZeros = 0;
  while (leadZeros < n && d[leadZeros] === 0) leadZeros++;

  const favRatio = fav / Math.max(1, visits);
  return {
    logVisits: Math.log(visits + 1),
    favRatio,
    sess,
    logAge: Math.log(age),
    isNew: age <= 14 ? 1 : 0,
    last1,
    last3,
    last7,
    logLast3: Math.log(last3 + 1),
    logLast7: Math.log(last7 + 1),
    slope14,
    slope7,
    slopeLast5,
    slopeFirst,
    accel,
    upFrac,
    ratio77: (last7 + 1) / (prev7 + 1),
    ratioMid: (last3 + 1) / (first3 + 1),
    spike,
    peakShare,
    lastVsMed,
    medRatio: (medLast5 + 1) / (medFirst + 1),
    lastVsAvg: last3 / Math.max(1, sum14 / n),
    pace,
    pace7,
    logProjRatio: Math.log(Math.max(1e-6, projRatio)),
    logProjRatioFull: Math.log(Math.max(1e-6, projRatioFull)),
    logProjD7: Math.log(Math.max(1e-6, projDur(7, 0.7))),
    logProjD14: Math.log(Math.max(1e-6, projDur(14, 0.7))),
    logProjD21: Math.log(Math.max(1e-6, projDur(21, 0.7))),
    sessXfav: sess * favRatio,
    favPerDay: fav / age,
    leadZeros,
    recentZero: d.slice(n - 3).filter((v) => v === 0).length,
    driftEst,
    driftTot,
    driftElig,
  };
}

// ---------- week features: platform drift ----------

function weekDrift(games: Game[]): { driftEst: number; driftTot: number; driftElig: number } {
  const ratiosEst: number[] = [];
  const ratiosElig: number[] = [];
  let totLast = 0;
  let totFirst = 0;
  for (const g of games) {
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    if (d.length < 3) continue;
    const f3 = (d[0] + d[1] + d[2]) / 3;
    const l3 = (d[d.length - 3] + d[d.length - 2] + d[d.length - 1]) / 3;
    totFirst += f3;
    totLast += l3;
    if ((Number(g.visits) || 0) >= 25000) ratiosEst.push((l3 + 1) / (f3 + 1));
    else ratiosElig.push((l3 + 1) / (f3 + 1));
  }
  const med = (a: number[]) => {
    if (!a.length) return 1;
    const s = [...a].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
  };
  return {
    driftEst: med(ratiosEst),
    driftTot: (totLast + 1) / (totFirst + 1),
    driftElig: med(ratiosElig),
  };
}

// ---------- model inference ----------

function treeValue(node: Tree, x: number[]): number {
  let cur: Tree = node;
  for (;;) {
    if (cur[0] < 0) return cur[1];
    cur = (x[cur[0]] <= cur[1] ? cur[2] : cur[3]) as Tree;
  }
}

function gbmRaw(m: GbmModel, x: number[]): number {
  let f = m.base;
  for (const t of m.trees) f += m.lr * treeValue(t, x);
  return f;
}

function phi(z: number): number {
  const t = 1 / (1 + (0.2316419 * Math.abs(z)) / Math.SQRT2);
  const poly =
    t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const erf = 1 - poly * Math.exp(-(z * z) / 2);
  return 0.5 * (1 + (z < 0 ? -erf : erf));
}

function breakoutProbability(x: number[]): number {
  let pc = 0;
  for (const m of MODEL.clf) pc += 1 / (1 + Math.exp(-gbmRaw(m, x)));
  pc /= MODEL.clf.length;
  let mu = 0;
  for (const m of MODEL.reg) mu += gbmRaw(m, x);
  mu /= MODEL.reg.length;
  const pr = 1 - phi((Math.log(100000) - mu) / MODEL.sigma);
  const p = 0.5 * pc + 0.5 * pr;
  return Math.min(0.999, Math.max(0.0002, p));
}

// ---------- kind-aware Monte-Carlo pick policy ----------

const RANK_W: number[] = [];
for (let i = 1; i <= 10; i++) RANK_W.push(1 / Math.log2(i + 1));
const DEN: number[] = [0];
for (let i = 1; i <= 10; i++) DEN.push(DEN[i - 1] + RANK_W[i - 1]);

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function choosePicks(
  cands: { id: string; p: number }[],
  driftEst: number,
  driftTot: number
): string[] {
  const sorted = [...cands].sort(
    (a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
  );
  const top = sorted.slice(0, 10);
  const K = top.length;
  if (K === 0) return [];
  const km = MODEL.kind;
  const posts = km.classes.map((c) => {
    const ze = (driftEst - c.muEst) / km.sigEst;
    const zt = (driftTot - c.muTot) / km.sigTot;
    return c.prior * Math.exp(-0.5 * (ze * ze + zt * zt));
  });
  const ps = posts.reduce((a, b) => a + b, 0) || 1;
  const post = posts.map((p) => p / ps);

  const SAMPLES = 3000;
  const rnd = mulberry32(987654321);
  const expScore = new Array(K + 1).fill(0);
  const n = sorted.length;
  const weights = sorted.map((c) => Math.max(1e-9, c.p));
  for (let s = 0; s < SAMPLES; s++) {
    let r = rnd();
    let ki = 0;
    while (ki < post.length - 1 && r > post[ki]) {
      r -= post[ki];
      ki++;
    }
    const cls = km.classes[ki];
    let tau = cls.lo === cls.hi ? cls.lo : cls.lo + Math.floor(rnd() * (cls.hi - cls.lo + 1));
    if (tau > n) tau = n;
    if (tau === 0) {
      expScore[0] += 1;
      continue;
    }
    const alive = weights.slice();
    let totalW = 0;
    for (const w of alive) totalW += w;
    const hit = new Array(K).fill(0);
    for (let draw = 0; draw < tau; draw++) {
      let x = rnd() * totalW;
      let j = 0;
      while (j < n - 1 && x > alive[j]) {
        x -= alive[j];
        j++;
      }
      if (j < K) hit[j] = 1;
      totalW -= alive[j];
      alive[j] = 0;
    }
    const denIdx = Math.min(tau, 10);
    let num = 0;
    for (let k = 1; k <= K; k++) {
      num += hit[k - 1] * RANK_W[k - 1];
      expScore[k] += num / DEN[Math.max(k, denIdx)];
    }
  }
  let bestK = 0;
  let bestE = -1;
  for (let k = 0; k <= K; k++) {
    const e = expScore[k] / SAMPLES;
    if (e > bestE + 1e-12) {
      bestE = e;
      bestK = k;
    }
  }
  return top.slice(0, bestK).map((c) => c.id);
}

// ---------- driver ----------

function rankSnapshot(games: Game[]): string[] {
  if (!Array.isArray(games) || games.length === 0) return [];
  const { driftEst, driftTot, driftElig } = weekDrift(games);
  const cands: { id: string; p: number }[] = [];
  for (const g of games) {
    if (!g || typeof g.id !== "string") continue;
    if ((Number(g.visits) || 0) >= 25000) continue;
    const f = gameFeatures(g, driftEst, driftTot, driftElig);
    const x = MODEL.keys.map((k) => f[k] ?? 0);
    cands.push({ id: g.id, p: breakoutProbability(x) });
  }
  return choosePicks(cands, driftEst, driftTot);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const file of files) {
    const snap = JSON.parse(readFileSync(join(inputDir, file), "utf8")) as { games: Game[] };
    const picks = rankSnapshot(snap.games);
    const outName = file.slice(0, -3) + ".out";
    writeFileSync(join(outputDir, outName), JSON.stringify({ ranked: picks }) + "\n");
  }
}

main();
