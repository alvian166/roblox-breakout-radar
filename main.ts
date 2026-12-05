// Undervisited Radar: rank the Roblox games most likely to break out.
//
// Approach (designed and fitted on the 12 public practice snapshots):
//   A game "breaks out" when its total visits reach 100,000 within 30 days.
//   Looking at the practice outcomes, future growth is multiplicative: most
//   games keep roughly their current daily level, while a small class of
//   "risers" multiplies its daily level several-fold over the month. So the
//   program (1) scores every eligible game with a gradient-boosted tree
//   ensemble (fitted offline, shipped as model.json) that estimates the
//   chance the game is a riser, from trend, level, staying-power and
//   trajectory-shape features; (2) turns that into a breakout probability
//   with a log-normal model of the risers' growth multiplier, averaged
//   between a global fit and a fit for the snapshot's kind of week;
//   (3) classifies the week itself (dead / quiet / normal / viral) from how
//   the established games are drifting, answers an empty list for dead
//   weeks, rescales the probabilities so they sum to the expected number
//   of breakouts for that kind of week, and (4) picks the list length that
//   maximises the expected contest score under a seeded Monte-Carlo of the
//   pick outcomes. Everything is deterministic: no clock, no Math.random.

const fs = require("fs");
const path = require("path");

// ---------- small numeric helpers ----------

function medianOf(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

function upperMedian(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  if (s.length === 0) return 0;
  return s[Math.floor(s.length / 2)];
}

function log1p(x: number): number {
  return Math.log(1 + x);
}

// Least-squares slope of ys against 0..n-1.
function lineSlope(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2;
  let my = 0;
  for (const y of ys) my += y;
  my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den > 0 ? num / den : 0;
}

function normCdf(z: number): number {
  // Standard normal CDF, Abramowitz & Stegun 26.2.17 polynomial (|err| < 7.5e-8).
  const a = Math.abs(z);
  const t = 1 / (1 + 0.2316419 * a);
  const poly =
    t *
    (0.319381530 +
      t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const upperTail = 0.3989422804014327 * Math.exp(-(a * a) / 2) * poly;
  return z >= 0 ? 1 - upperTail : upperTail;
}

// ---------- game records ----------

interface GameRec {
  id: string;
  visits: number;
  favorites: number;
  sess: number;
  age: number;
  daily: number[]; // always length 14 after normalisation
}

function normaliseGame(raw: any): GameRec {
  let daily: number[] = Array.isArray(raw?.daily_visits)
    ? raw.daily_visits.map((x: any) => (typeof x === "number" && isFinite(x) ? x : 0))
    : [];
  if (daily.length > 14) daily = daily.slice(daily.length - 14);
  while (daily.length < 14) daily.unshift(0); // days before release read as 0
  return {
    id: String(raw?.id ?? ""),
    visits: typeof raw?.visits === "number" ? raw.visits : 0,
    favorites: typeof raw?.favorites === "number" ? raw.favorites : 0,
    sess: typeof raw?.avg_session_min === "number" ? raw.avg_session_min : 0,
    age: typeof raw?.days_since_release === "number" ? raw.days_since_release : 0,
    daily,
  };
}

// ---------- features ----------
// Feature layout (must match the fitted model):
//   0 log1p(level)            level = median of the last 3 daily counts
//   1 trend13                 log-linear slope over the first 13 days
//   2 trend5                  log-linear slope over the last 5 days
//   3 log growth              level vs first-half median, clipped
//   4 favorites share         favorites / visits
//   5 session length          avg_session_min
//   6 log age                 log1p(days_since_release)
//   7 leading zero days       days before the first nonzero count
//   8 jump bump               gaussian bump around a last-day jump of ~2.2x
//   9 log jump                last day vs the median of days 7..13
//  10 log last day
//  11 log visits
//  12 fit R^2 of trend13
//  13 coefficient of variation of the active days
//  14 log platform drift (all games, second half vs first half)
//  15..19 within-week percentile ranks of features 2,1,4,5,0 among the
//         young eligible games (0 for games outside that pool)
//  20 established median growth (week kind signal)
//  21 established drift
//  22 curvature of the log series
//  23 longest non-decreasing run in the second half
//  24 log growth of the last 3 days vs the 3 before them
//  25 recent-days share of total visits
//  26 max drawdown inside the second half, relative to its peak

function baseFeatures(g: GameRec, logDrift: number): number[] {
  const d = g.daily;
  const v = g.visits;
  const level = medianOf(d.slice(11));
  const ys13 = d.slice(0, 13).map(log1p);
  const trend13 = lineSlope(ys13);
  const trend5 = lineSlope(d.slice(9).map(log1p));
  const base = medianOf(d.slice(0, 7));
  let lead0 = 0;
  while (lead0 < 14 && d[lead0] === 0) lead0++;
  const prevMed = medianOf(d.slice(6, 13));
  const jump = d[13] / Math.max(prevMed, 1);
  const logJump = Math.log(Math.max(jump, 0.05));
  const bump = Math.exp(-(((logJump - Math.log(2.2)) ** 2) / (2 * 0.55 * 0.55)));
  // R^2 of the trend13 fit
  let my = 0;
  for (const y of ys13) my += y;
  my /= ys13.length;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < ys13.length; i++) {
    ssTot += (ys13[i] - my) ** 2;
    ssRes += (ys13[i] - (my + trend13 * (i - 6))) ** 2;
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  const active = d.filter((x) => x > 0);
  let cv = 0;
  if (active.length >= 3) {
    let ma = 0;
    for (const x of active) ma += x;
    ma /= active.length;
    let va = 0;
    for (const x of active) va += (x - ma) ** 2;
    cv = Math.sqrt(va / active.length) / ma;
  }
  const growth = Math.max(-3, Math.min(3, Math.log(Math.max(level / Math.max(base, 1), 0.05))));
  return [
    log1p(level),
    trend13,
    trend5,
    growth,
    g.favorites / Math.max(v, 1),
    g.sess,
    log1p(g.age),
    lead0,
    bump,
    logJump,
    log1p(d[13]),
    log1p(v),
    r2,
    cv,
    logDrift,
  ];
}

function shapeFeatures(g: GameRec): number[] {
  const d = g.daily;
  const ys = d.map(log1p);
  let curv = 0;
  for (let i = 0; i + 2 < 14; i++) curv += ys[i + 2] - 2 * ys[i + 1] + ys[i];
  curv /= 12;
  let best = 0;
  let run = 0;
  for (let i = 7; i < 13; i++) {
    if (d[i + 1] >= d[i]) {
      run++;
      if (run > best) best = run;
    } else {
      run = 0;
    }
  }
  const last3 = (d[11] + d[12] + d[13]) / 3;
  const prev3 = (d[8] + d[9] + d[10]) / 3;
  const g3 = Math.log(Math.max(last3 / Math.max(prev3, 1), 0.05));
  let total = 0;
  for (const x of d) total += x;
  const recentShare = (d[5] + d[6] + d[12] + d[13]) / Math.max(total, 1);
  let peak = 0;
  let dd = 0;
  for (let i = 7; i < 14; i++) {
    if (d[i] > peak) peak = d[i];
    if (peak - d[i] > dd) dd = peak - d[i];
  }
  const drawdown = dd / Math.max(peak, 1);
  return [curv, best, g3, recentShare, drawdown];
}

// Week-level signals from the established games (visits >= 25,000): in a
// viral week the whole platform drifts up, in a dead week it sags.
function weekStats(games: GameRec[]): { driftAll: number; estDrift: number; estMedGrowth: number } {
  let firstAll = 0;
  let secondAll = 0;
  let firstEst = 0;
  let secondEst = 0;
  const growths: number[] = [];
  for (const g of games) {
    let a = 0;
    let b = 0;
    for (let j = 0; j < 7; j++) a += g.daily[j];
    for (let j = 7; j < 14; j++) b += g.daily[j];
    firstAll += a;
    secondAll += b;
    if (g.visits >= 25000) {
      firstEst += a;
      secondEst += b;
      if (a > 0) growths.push(b / a);
    }
  }
  const driftAll = secondAll / Math.max(firstAll, 1);
  let estDrift = driftAll;
  let estMedGrowth = 1;
  if (growths.length > 0) {
    estDrift = secondEst / Math.max(firstEst, 1);
    estMedGrowth = upperMedian(growths);
  }
  return { driftAll, estDrift, estMedGrowth };
}

type WeekKind = "dead" | "quiet" | "normal" | "viral";

function kindOfWeek(estMedGrowth: number): WeekKind {
  if (estMedGrowth < 0.89) return "dead";
  if (estMedGrowth < 0.99) return "quiet";
  if (estMedGrowth < 1.1) return "normal";
  return "viral";
}

// ---------- the fitted model ----------

interface Tree {
  leaf?: number;
  f?: number;
  thr?: number;
  l?: Tree;
  r?: Tree;
}

interface Model {
  base: number;
  lr: number;
  edges: number[][];
  trees: Tree[];
  survGlobal: { mu: number; sd: number };
  survKind: Record<string, { mu: number; sd: number }>;
  ehat: Record<string, number>;
}

function loadModel(): Model {
  const p = path.join(__dirname, "model.json");
  return JSON.parse(fs.readFileSync(p, "utf8"));
}

function binIndex(edges: number[], v: number): number {
  let b = 0;
  while (b < edges.length && v > edges[b]) b++;
  return b;
}

function treeValue(t: Tree, bins: number[]): number {
  let node = t;
  while (node.leaf === undefined) {
    node = bins[node.f as number] <= (node.thr as number) ? (node.l as Tree) : (node.r as Tree);
  }
  return node.leaf as number;
}

function riserProb(model: Model, x: number[]): number {
  const bins = x.map((v, f) => binIndex(model.edges[f], v));
  let s = model.base;
  for (const t of model.trees) s += model.lr * treeValue(t, bins);
  const c = Math.max(-30, Math.min(30, s));
  return 1 / (1 + Math.exp(-c));
}

// ---------- breakout probability ----------

function survival(needM: number, mu: number, sd: number): number {
  const z = (Math.log(Math.max(needM, 0.05)) - mu) / sd;
  return 1 - normCdf(z);
}

function breakoutProb(model: Model, kind: WeekKind, pr: number, g: GameRec, level: number): number {
  if (g.age > 90 || level <= 0) return 0;
  const needM = (100000 - g.visits) / (30 * level);
  const sg = survival(needM, model.survGlobal.mu, model.survGlobal.sd);
  const sk = model.survKind[kind];
  const sKind = sk ? survival(needM, sk.mu, sk.sd) : sg;
  return pr * 0.5 * (sg + sKind);
}

// ---------- list-length choice ----------
// Seeded Monte-Carlo: simulate each game's breakout from its probability,
// score every prefix length with the contest formula, keep the best.

class Lcg {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (1664525 * this.s + 1013904223) >>> 0;
    return this.s / 4294967296;
  }
}

const RANK_W: number[] = [];
for (let i = 0; i < 10; i++) RANK_W.push(1 / Math.log2(i + 2));

function choosePicks(ids: string[], ps: number[], samples = 400): string[] {
  const rng = new Lcg(123456789);
  const acc = new Array(11).fill(0);
  const n = ps.length;
  for (let s = 0; s < samples; s++) {
    const hits = new Array(n);
    let total = 0;
    for (let i = 0; i < n; i++) {
      hits[i] = rng.next() < ps[i] ? 1 : 0;
      total += hits[i];
    }
    for (let k = 0; k <= 10; k++) {
      let sc: number;
      if (total === 0) {
        sc = k === 0 ? 1 : 0;
      } else if (k === 0) {
        sc = 0;
      } else {
        let num = 0;
        for (let i = 0; i < k; i++) if (hits[i]) num += RANK_W[i];
        const m = Math.max(k, Math.min(total, 10));
        let den = 0;
        for (let i = 0; i < m; i++) den += RANK_W[i];
        sc = num / den;
      }
      acc[k] += sc;
    }
  }
  let bestK = 0;
  for (let k = 1; k <= 10; k++) if (acc[k] > acc[bestK]) bestK = k;
  return ids.slice(0, bestK);
}

// ---------- main ----------

function solve(snapshot: any, model: Model): string[] {
  const games: GameRec[] = (Array.isArray(snapshot?.games) ? snapshot.games : []).map(normaliseGame);
  if (games.length === 0) return [];
  const ws = weekStats(games);
  const kind = kindOfWeek(ws.estMedGrowth);
  if (kind === "dead") return [];
  const logDrift = Math.log(Math.max(ws.driftAll, 1e-9));

  const eligible = games.filter((g) => g.visits < 25000);
  const feats = eligible.map((g) => baseFeatures(g, logDrift));
  const levels = eligible.map((g) => medianOf(g.daily.slice(11)));

  // within-week percentile ranks among young eligible games
  const youngIdx: number[] = [];
  eligible.forEach((g, i) => {
    if (g.age <= 90 && levels[i] > 0) youngIdx.push(i);
  });
  const pct = new Map<number, number[]>();
  const pctSrc = [2, 1, 4, 5, 0];
  for (const fi of pctSrc) {
    const sorted = [...youngIdx].sort((a, b) => feats[a][fi] - feats[b][fi]);
    sorted.forEach((gi, rank) => {
      if (!pct.has(gi)) pct.set(gi, [0, 0, 0, 0, 0]);
    });
    sorted.forEach((gi, rank) => {
      const arr = pct.get(gi) as number[];
      arr[pctSrc.indexOf(fi)] = sorted.length > 1 ? rank / (sorted.length - 1) : 0;
    });
  }

  const scored: { id: string; p: number }[] = [];
  eligible.forEach((g, i) => {
    const p5 = pct.get(i) ?? [0, 0, 0, 0, 0];
    const x = [...feats[i], ...p5, ws.estMedGrowth, ws.estDrift, ...shapeFeatures(g)];
    const pr = riserProb(model, x);
    const pb = breakoutProb(model, kind, pr, g, levels[i]);
    scored.push({ id: g.id, p: pb });
  });

  let sum = 0;
  for (const s of scored) sum += s.p;
  if (sum <= 0) return [];
  const target = model.ehat[kind] ?? 3;
  const factor = target / sum;
  for (const s of scored) s.p = Math.min(s.p * factor, 0.95);
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return choosePicks(
    scored.map((s) => s.id),
    scored.map((s) => s.p),
  );
}

function main(): void {
  const model = loadModel();
  let inPath = process.argv[2];
  let outPath = process.argv[3];
  if (!inPath) {
    const files = fs.readdirSync("/input").filter((f: string) => f.endsWith(".in"));
    if (files.length === 0) return;
    inPath = path.join("/input", files[0]);
    outPath = path.join("/output", files[0].replace(/\.in$/, ".out"));
  }
  let text = fs.readFileSync(inPath as string, "utf8");
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const snapshot = JSON.parse(text);
  const picks = solve(snapshot, model);
  if (outPath) {
    const dir = path.dirname(outPath);
    if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify({ ranked: picks }) + "\n");
  }
}

main();
