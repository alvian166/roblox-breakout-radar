// Undervisited Radar: rank the Roblox games most likely to break out.
//
// Reads every snapshot in /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out for each: the eligible games (visits < 25,000) most likely to reach
// 100,000 total visits within 30 days, likeliest first, at most 10 of them.
//
// Method: a gradient-boosted tree ensemble (fitted offline on the twelve
// public practice snapshots, shipped as data in model.json) predicts each
// eligible game's total visits 30 days out from trajectory features: recent
// level, growth slopes and their smoothness, growth projections, staying
// power (favorites share, session length) and spike traps. A residual spread
// turns the prediction into a breakout probability. The platform-wide drift
// of established games reveals the kind of week (dead / quiet / normal /
// viral); a dead week is answered with an empty list. Probabilities are
// recalibrated so their sum matches the week's expected breakout count, and
// the list length maximises the exact expected contest score under an
// independence model of the other games' outcomes.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface TreeNode {
  v?: number;
  f?: number;
  b?: number;
  l?: TreeNode;
  r?: TreeNode;
}

interface Model {
  init: number;
  lr: number;
  sigma: number;
  edges: number[][];
  trees: TreeNode[];
}

const W: number[] = [];
const S: number[] = [0];
for (let i = 1; i <= 10; i++) {
  W.push(1 / Math.log2(i + 1));
  S.push(S[i - 1] + W[i - 1]);
}
const LOG100K = Math.log(100000);

function driftOf(games: Game[]): number {
  const est: number[] = [];
  for (const g of games) {
    const dv = g.daily_visits;
    if (g.visits >= 25000 && dv.length >= 14) {
      const a = dv.slice(0, 7).reduce((s, v) => s + v, 0);
      const b = dv.slice(7, 14).reduce((s, v) => s + v, 0);
      if (a > 0) est.push(b / a);
    }
  }
  if (est.length === 0) return 1.0;
  est.sort((x, y) => x - y);
  return est[Math.floor(est.length / 2)];
}

function kindOf(drift: number): { name: string; lo: number; hi: number; target: number } {
  if (drift < 0.89) return { name: 'dead', lo: 0, hi: 0, target: 0 };
  if (drift < 0.985) return { name: 'quiet', lo: 2, hi: 4, target: 3 };
  if (drift < 1.10) return { name: 'normal', lo: 4, hi: 8, target: 6 };
  return { name: 'viral', lo: 11, hi: 18, target: 14.5 };
}

function slopeOf(dv: number[], lo: number, hi: number): [number, number] {
  const seg = dv.slice(lo, hi);
  const xs: number[] = [];
  for (let i = 0; i < seg.length; i++) if (seg[i] > 0) xs.push(i);
  if (xs.length < 3) return [0, 0];
  const ys = xs.map((i) => Math.log(seg[i] + 1));
  const xm = xs.reduce((s, v) => s + v, 0) / xs.length;
  const ym = ys.reduce((s, v) => s + v, 0) / ys.length;
  let den = 0;
  let num = 0;
  for (let t = 0; t < xs.length; t++) {
    den += (xs[t] - xm) * (xs[t] - xm);
    num += (xs[t] - xm) * (ys[t] - ym);
  }
  if (den === 0) return [0, 0];
  const sl = num / den;
  let ssRes = 0;
  let ssTot = 0;
  for (let t = 0; t < xs.length; t++) {
    const pred = ym + sl * (xs[t] - xm);
    ssRes += (ys[t] - pred) * (ys[t] - pred);
    ssTot += (ys[t] - ym) * (ys[t] - ym);
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  return [sl, r2];
}

function gameFeatures(g: Game, drift: number): number[] {
  const dv = g.daily_visits;
  const n = dv.length;
  const visits = g.visits;
  const m3 = dv.slice(-3).reduce((s, v) => s + v, 0) / Math.min(3, n);
  const slopeRes = slopeOf(dv, 0, n);
  const slope = slopeRes[0];
  const r2 = slopeRes[1];
  const slope7 = slopeOf(dv, Math.max(0, n - 7), n)[0];
  const slopeF7 = n >= 10 ? slopeOf(dv, 0, 7)[0] : 0;
  const tot = dv.reduce((s, v) => s + v, 0);
  const nz = dv.filter((v) => v > 0).length;
  let upCount = 0;
  for (let i = 1; i < n; i++) if (dv[i] > dv[i - 1]) upCount++;
  const up = upCount / Math.max(n - 1, 1);
  const prev7 = n >= 8 ? dv.slice(n - 8, n - 1) : dv.slice(0, n - 1);
  const medPrev = prev7.length
    ? [...prev7].sort((a, b) => a - b)[Math.floor(prev7.length / 2)]
    : 0;
  const jump = dv[n - 1] / Math.max(medPrev, 1);
  const proj = (r: number, D: number): number => {
    const rr = Math.max(-0.05, Math.min(0.3, r));
    let s = 0;
    for (let t = 1; t <= 30; t++) s += m3 * Math.exp(rr * Math.min(t, D));
    return Math.log(Math.max(visits + s, 1) / 100000);
  };
  const clampProj = (r: number, D: number) => Math.max(-4, Math.min(3, proj(r, D)));
  const req = (100000 - visits) / 30 / Math.max(m3, 1);
  return [
    Math.log1p(m3),
    Math.log1p(dv[n - 1]),
    Math.max(-0.1, Math.min(0.4, slope)),
    Math.max(-0.1, Math.min(0.4, slope7)),
    slope7 - slopeF7,
    r2,
    up,
    Math.log(visits + 1),
    g.favorites / Math.max(visits, 1),
    Math.min(g.avg_session_min, 40),
    Math.log1p(g.days_since_release),
    Math.max(-2, Math.min(6, Math.log(Math.max(req, 0.01)))),
    clampProj(slope, 7),
    clampProj(slope, 14),
    clampProj(slope, 30),
    clampProj(slope * 0.7, 14),
    tot > 0 ? Math.max(...dv) / tot : 0,
    Math.max(0, Math.min(30, jump)),
    nz / n,
    g.days_since_release <= 2 && nz <= 2 ? 1 : 0,
    drift,
    slope * Math.max(0, drift - 1) * 5,
  ];
}

function binOf(edges: number[], x: number): number {
  let lo = 0;
  let hi = edges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (edges[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function predict(model: Model, feats: number[]): number {
  const bins = model.edges.map((e, j) => binOf(e, feats[j]));
  let out = model.init;
  for (const tree of model.trees) {
    let node: TreeNode = tree;
    while (node.v === undefined) {
      node = bins[node.f!] <= node.b! ? node.l! : node.r!;
    }
    out += model.lr * node.v;
  }
  return out;
}

function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
    t * (-1.453152027 + t * 1.061405429))));
  return s * (1 - poly * Math.exp(-ax * ax));
}

function normCdf(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

function calibrate(p: number[], target: number): number[] {
  if (target <= 0) return p.map(() => 0);
  let loA = 1e-4;
  let hiA = 1e4;
  const apply = (a: number) => p.map((v) => (a * v) / (1 - v + a * v));
  for (let i = 0; i < 60; i++) {
    const a = Math.sqrt(loA * hiA);
    const sum = apply(a).reduce((s, v) => s + v, 0);
    if (sum < target) loA = a;
    else hiA = a;
  }
  return apply(Math.sqrt(loA * hiA));
}

function pbDist(probs: number[], cap = 24): number[] {
  const d = new Array(cap + 1).fill(0);
  d[0] = 1;
  for (const pr of probs) {
    const nd = d.map((v) => v * (1 - pr));
    for (let b = 1; b <= cap; b++) nd[b] += d[b - 1] * pr;
    nd[cap] += d[cap] * pr;
    for (let b = 0; b <= cap; b++) d[b] = nd[b];
  }
  return d;
}

function expectedScores(pSorted: number[], lo: number, hi: number): number[] {
  const top = pSorted.slice(0, 10);
  const rest = pSorted.slice(10);
  const out: number[] = [];
  for (let k = 0; k <= 10; k++) {
    const picks = top.slice(0, k);
    const others = k < 10 ? top.slice(k).concat(rest) : rest;
    const rd = pbDist(others);
    let totMass = 0;
    let ev = 0;
    const nMasks = 1 << k;
    for (let mask = 0; mask < nMasks; mask++) {
      let c = 0;
      let wsum = 0;
      let pm = 1;
      for (let i = 0; i < k; i++) {
        if (mask & (1 << i)) {
          c++;
          wsum += W[i];
          pm *= picks[i];
        } else {
          pm *= 1 - picks[i];
        }
      }
      if (pm === 0) continue;
      for (let b = 0; b < rd.length; b++) {
        const B = c + b;
        if (B < lo || B > hi) continue;
        const pr = pm * rd[b];
        if (pr === 0) continue;
        totMass += pr;
        if (B === 0) ev += pr * (k === 0 ? 1 : 0);
        else ev += pr * (wsum / S[Math.max(k, Math.min(B, 10))]);
      }
    }
    out.push(totMass > 0 ? ev / totMass : 0);
  }
  return out;
}

function rank(games: Game[], model: Model): string[] {
  const drift = driftOf(games);
  const kind = kindOf(drift);
  if (kind.name === 'dead') return [];
  const elig = games.filter((g) => g.visits < 25000);
  if (elig.length === 0) return [];
  let p = elig.map((g) => {
    const mu = predict(model, gameFeatures(g, drift));
    const v = 1 - normCdf((LOG100K - mu) / model.sigma);
    return Math.min(0.999, Math.max(1e-6, v));
  });
  p = calibrate(p, kind.target);
  const order = elig.map((_, i) => i);
  order.sort((a, b) => p[b] - p[a] || (elig[a].id < elig[b].id ? -1 : 1));
  const pSorted = order.map((i) => p[i]);
  const lo = Math.min(kind.lo, elig.length);
  const hi = Math.min(kind.hi, elig.length);
  const es = expectedScores(pSorted, lo, hi);
  let k = 0;
  for (let i = 1; i < es.length; i++) if (es[i] > es[k]) k = i;
  return order.slice(0, k).map((i) => elig[i].id);
}

function processOne(inDir: string, outDir: string, inFile: string, model: Model): void {
  const snap = JSON.parse(readFileSync(join(inDir, inFile), 'utf8'));
  const games: Game[] = (snap.games || []).map((g: any) => ({
    id: String(g.id),
    visits: Number(g.visits) || 0,
    favorites: Number(g.favorites) || 0,
    avg_session_min: Number(g.avg_session_min) || 0,
    days_since_release: Number(g.days_since_release) || 0,
    daily_visits: Array.isArray(g.daily_visits) && g.daily_visits.length
      ? g.daily_visits.map((v: any) => Number(v) || 0)
      : [0],
  }));
  const picks = rank(games, model);
  const outName = inFile.replace(/\.in$/, '.out');
  writeFileSync(join(outDir, outName), JSON.stringify({ ranked: picks }) + '\n');
}

function main(): void {
  const modelPath = process.env.MAKEFUN_BOT_DIR
    ? join(process.env.MAKEFUN_BOT_DIR, 'model.json')
    : new URL('./model.json', import.meta.url);
  const modelText = readFileSync(modelPath, 'utf8');
  const model: Model = JSON.parse(modelText);
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let inFiles: string[];
  try {
    inFiles = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
  } catch {
    return;
  }
  if (inFiles.length === 0) return;
  try {
    mkdirSync(outDir, { recursive: true });
  } catch {
    return;
  }
  for (const inFile of inFiles) {
    try {
      processOne(inDir, outDir, inFile, model);
    } catch {
      // A single unreadable or malformed input must not abort the batch.
    }
  }
}

main();
