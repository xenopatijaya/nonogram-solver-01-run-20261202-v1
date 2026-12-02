// Nonogram solver for make.fun nonogram-solver-01.
// Exact line-DP propagation + belief-propagation decimation (with
// contradiction bisection) + failed-literal probing + DFS branching on the
// most constrained line, with deterministic restarts. Budgets count work
// units (line solves), never the clock, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const UNK = 0, FIL = 1, EMP = 2;

function parse(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashText(t) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

class Solver {
  constructor(p, text) {
    this.W = p.W; this.H = p.H; this.N = p.W * p.H;
    this.seed = hashText(text);
    this.lines = [];
    const mk = (cells, clue) => {
      const k = clue.length;
      const off = []; let S = 0;
      for (let j = 0; j < k; j++) { off.push(S); S += clue[j] + 1; }
      const DONE = S; S += 1;
      const tF = new Int32Array(S).fill(-1), tE = new Int32Array(S).fill(-1);
      for (let j = 0; j < k; j++) {
        const len = clue[j], o = off[j];
        tE[o] = o; tF[o] = o + 1;
        for (let r = 1; r < len; r++) tF[o + r] = o + r + 1;
        tE[o + len] = j + 1 < k ? off[j + 1] : DONE;
      }
      tE[DONE] = DONE;
      const accept = new Uint8Array(S);
      accept[DONE] = 1;
      if (k > 0) accept[off[k - 1] + clue[k - 1]] = 1;
      return { cells, clue, L: cells.length, k, S, tF, tE, accept, s0: k === 0 ? DONE : off[0] };
    };
    for (let y = 0; y < p.H; y++) {
      const cells = new Int32Array(p.W);
      for (let x = 0; x < p.W; x++) cells[x] = y * p.W + x;
      this.lines.push(mk(cells, p.rows[y]));
    }
    for (let x = 0; x < p.W; x++) {
      const cells = new Int32Array(p.H);
      for (let y = 0; y < p.H; y++) cells[y] = y * p.W + x;
      this.lines.push(mk(cells, p.cols[x]));
    }
    this.NL = this.lines.length;
    this.cellRow = new Int32Array(this.N); this.cellCol = new Int32Array(this.N);
    for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) { const i = y * p.W + x; this.cellRow[i] = y; this.cellCol[i] = p.H + x; }
    const maxL = Math.max(p.W, p.H);
    let maxK = 0, maxS = 0;
    for (const ln of this.lines) { maxK = Math.max(maxK, ln.k); maxS = Math.max(maxS, ln.S); }
    this.buf = new Int8Array(maxL); this.out = new Int8Array(maxL);
    this.eb = new Int32Array(maxL + 1); this.fb = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canE = new Uint8Array(maxL); this.fillM = new Int32Array(maxL + 1);
    this.cnt = new Float64Array((maxK + 1) * (maxL + 1));
    this.alpha = new Float64Array((maxL + 1) * maxS);
    this.beta = new Float64Array((maxL + 1) * maxS);
    this.ali = new Int32Array((maxL + 1) * maxS);
    this.bei = new Int32Array((maxL + 1) * maxS);
    this.beta2 = new Float64Array(maxS);
    this.bei2 = new Int32Array(maxS);
    this.lsGrid = new Int8Array(this.N);
    this.lsBest = new Int8Array(this.N);
    this.lineCost = new Int32Array(this.NL);
    this.lineDelta = this.lines.map((ln) => new Int32Array(ln.L));
    this.tabu = new Int32Array(this.N);
    this.reach = new Uint8Array((maxL + 1) * maxS);
    this.aBuf = new Float64Array(maxL); this.mBuf = new Float64Array(maxL);
    this.inQ = new Uint8Array(this.NL); this.queue = new Int32Array(this.NL + 5);
    this.parent = new Int32Array(this.N);
    this.msgR = new Float64Array(this.N).fill(0.5);
    this.msgC = new Float64Array(this.N).fill(0.5);
    this.bel = new Float64Array(this.N).fill(0.5);
    this.grid = new Int8Array(this.N);
    this.trail = new Int32Array(this.N + 5); this.trailLen = 0;
    this.unk = this.N;
    this.work = 0; this.budget = Infinity; this.outOfBudget = false;
    this.solution = null;
    this.conflictLine = -1; this.touchedLines = [];
    this.reason = new Int32Array(this.N).fill(-1);
    // CDCL state
    this.level = new Int32Array(this.N).fill(-1);
    this.tpos = new Int32Array(this.N).fill(-1);
    this.rType = new Int8Array(this.N).fill(-1); // 0 decision, 1 line, 2 clause
    this.rRef = new Int32Array(this.N).fill(-1);
    this.ant = new Array(this.N).fill(null);
    this.act = new Float64Array(this.N);
    this.phase = new Int8Array(this.N).fill(FIL);
    this.clauses = []; // {lits: Int32Array, act: number}
    this.watch = Array.from({ length: this.N * 2 }, () => []);
    this.decLevel = 0;
    this.cellQ = [];
    this.varInc = 1;
    this.lineVer = new Int32Array(this.NL);
    this.cntCache = new Float64Array(this.NL);
    this.cntVer = new Int32Array(this.NL).fill(-1);
    this.lineUnk = new Int32Array(this.NL);
    for (let li = 0; li < this.NL; li++) this.lineUnk[li] = this.lines[li].L;
  }

  reset() {
    this.grid.fill(UNK); this.trailLen = 0; this.unk = this.N;
    this.reason.fill(-1);
    this.msgR.fill(0.5); this.msgC.fill(0.5); this.bel.fill(0.5);
    this.solution = null; this.outOfBudget = false;
  }
  clearGrid() {
    this.grid.fill(UNK); this.trailLen = 0; this.unk = this.N;
    this.reason.fill(-1);
    this.solution = null;
  }
  setCell(c, v, reason = -2) {
    if (this.grid[c] === UNK) { this.grid[c] = v; this.reason[c] = reason; this.trail[this.trailLen++] = c; this.unk--; }
  }
  checkpoint() { return this.trailLen; }
  undo(cp) { while (this.trailLen > cp) { const c = this.trail[--this.trailLen]; this.grid[c] = UNK; this.reason[c] = -1; this.unk++; } }

  solveLine(ln) {
    const { L, k, clue, cells } = ln;
    const grid = this.grid, buf = this.buf, out = this.out, eb = this.eb, fb = this.fb;
    let unk = 0;
    for (let i = 0; i < L; i++) { const v = grid[cells[i]]; buf[i] = v; if (v === UNK) unk++; }
    if (unk === 0) {
      let j = 0, run = 0;
      for (let i = 0; i < L; i++) {
        if (buf[i] === FIL) run++;
        else if (run > 0) { if (j >= k || clue[j] !== run) return false; j++; run = 0; }
      }
      if (run > 0) { if (j >= k || clue[j] !== run) return false; j++; }
      return j === k;
    }
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (buf[i] === EMP ? 1 : 0);
      fb[i + 1] = fb[i] + (buf[i] === FIL ? 1 : 0);
    }
    const W1 = L + 1, fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && buf[i - 1] !== FIL;
        const s = i - len;
        if (!ok && s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && buf[s - 1] !== FIL && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2, bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let ok = buf[i] !== FIL && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && eb[e] - eb[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && buf[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    const canE = this.canE, fillM = this.fillM;
    fillM.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      canE[c] = 0;
      if (buf[c] === FIL) continue;
      for (let j = 0; j <= k; j++) if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && buf[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && buf[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillM[s]++; fillM[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillM[c];
      const f = run > 0, e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNK : f ? FIL : EMP;
    }
    return true;
  }

  lineCount(ln, cap) {
    const { L, k, clue, cells } = ln;
    const grid = this.grid, buf = this.buf, eb = this.eb, fb = this.fb, F = this.cnt;
    for (let i = 0; i < L; i++) buf[i] = grid[cells[i]];
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (buf[i] === EMP ? 1 : 0);
      fb[i + 1] = fb[i] + (buf[i] === FIL ? 1 : 0);
    }
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) F[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      F[j * W1] = 0;
      for (let i = 1; i <= L; i++) {
        let v = buf[i - 1] !== FIL ? F[j * W1 + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) v += F[s];
          else if (s >= 1 && buf[s - 1] !== FIL) v += F[(j - 1) * W1 + s - 1];
        }
        F[j * W1 + i] = v > cap ? cap : v;
      }
    }
    return F[k * W1 + L];
  }

  arrangements(ln, limit) {
    const { L, S, tF, tE, accept, s0, cells } = ln;
    const grid = this.grid, buf = this.buf, reach = this.reach;
    for (let i = 0; i < L; i++) buf[i] = grid[cells[i]];
    for (let s = 0; s < S; s++) reach[L * S + s] = accept[s];
    for (let i = L - 1; i >= 0; i--) {
      for (let s = 0; s < S; s++) {
        let ok = 0;
        if (tF[s] >= 0 && buf[i] !== EMP && reach[(i + 1) * S + tF[s]]) ok = 1;
        else if (tE[s] >= 0 && buf[i] !== FIL && reach[(i + 1) * S + tE[s]]) ok = 1;
        reach[i * S + s] = ok;
      }
    }
    const res = [];
    const cur = new Int8Array(L);
    const gen = (i, s) => {
      if (res.length >= limit) return;
      if (i === L) { if (accept[s]) res.push(Int8Array.from(cur)); return; }
      if (tF[s] >= 0 && buf[i] !== EMP && reach[(i + 1) * S + tF[s]]) { cur[i] = FIL; gen(i + 1, tF[s]); }
      if (res.length >= limit) return;
      if (tE[s] >= 0 && buf[i] !== FIL && reach[(i + 1) * S + tE[s]]) { cur[i] = EMP; gen(i + 1, tE[s]); }
    };
    gen(0, s0);
    return res;
  }

  // 1 solved, 0 stuck, -1 contradiction. dirty: array of line idx or null.
  propagate(dirty) {
    const inQ = this.inQ, q = this.queue, cap = q.length;
    let qh = 0, qt = 0;
    this.conflictLine = -1;
    this.touchedLines.length = 0;
    const push = (li) => { if (!inQ[li]) { inQ[li] = 1; q[qt] = li; qt = (qt + 1) % cap; } };
    if (dirty) for (const li of dirty) push(li); else for (let li = 0; li < this.NL; li++) push(li);
    const drain = () => { while (qh !== qt) { inQ[q[qh]] = 0; qh = (qh + 1) % cap; } };
    while (qh !== qt) {
      const li = q[qh]; qh = (qh + 1) % cap; inQ[li] = 0;
      const ln = this.lines[li];
      if (++this.work > this.budget) { this.outOfBudget = true; drain(); return 0; }
      if (!this.solveLine(ln)) { this.conflictLine = li; drain(); return -1; }
      const isRow = li < this.H;
      let touched = false;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.cells[i], v = this.out[i];
        if (v !== UNK && this.grid[c] === UNK) {
          this.setCell(c, v, li);
          touched = true;
          push(isRow ? this.cellCol[c] : this.cellRow[c]);
        }
      }
      if (touched) this.touchedLines.push(li);
    }
    if (this.unk > 0) return 0;
    if (this.verify()) return 1;
    // find a violated line for conflict reporting
    for (let li = 0; li < this.NL; li++) if (this.lineCostDP0(li) > 0) { this.conflictLine = li; break; }
    return -1;
  }

  // line cost on current grid (full assignment assumed): min flips to satisfy
  lineCostDP0(li) {
    const ln = this.lines[li];
    let j = 0, run = 0, bad = 0;
    for (let i = 0; i < ln.L; i++) {
      if (this.grid[ln.cells[i]] === FIL) run++;
      else if (run > 0) { if (j >= ln.k || ln.clue[j] !== run) bad = 1; j++; run = 0; }
    }
    if (run > 0) { if (j >= ln.k || ln.clue[j] !== run) bad = 1; j++; }
    if (j !== ln.k) bad = 1;
    return bad;
  }

  verify() {
    const grid = this.grid;
    for (const ln of this.lines) {
      let j = 0, run = 0;
      for (let i = 0; i < ln.L; i++) {
        if (grid[ln.cells[i]] === FIL) run++;
        else if (run > 0) { if (j >= ln.k || ln.clue[j] !== run) return false; j++; run = 0; }
      }
      if (run > 0) { if (j >= ln.k || ln.clue[j] !== run) return false; j++; }
      if (j !== ln.k) return false;
    }
    return true;
  }

  lineMsg(ln, a) {
    const { L, S, tF, tE, accept, s0 } = ln;
    const al = this.alpha, be = this.beta, m = this.mBuf;
    al.fill(0, 0, (L + 1) * S);
    al[s0] = 1;
    for (let i = 0; i < L; i++) {
      const ai = a[i], ei = 1 - ai, base = i * S, nb = (i + 1) * S;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        const v = al[base + s]; if (v === 0) continue;
        if (tF[s] >= 0) al[nb + tF[s]] += v * ai;
        if (tE[s] >= 0) al[nb + tE[s]] += v * ei;
      }
      for (let s = 0; s < S; s++) sum += al[nb + s];
      if (sum === 0) return false;
      for (let s = 0; s < S; s++) al[nb + s] /= sum;
    }
    // backward pass with rolling beta rows; marginals computed on the fly
    const bN = be, bC = this.beta2;
    for (let s = 0; s < S; s++) bN[s] = accept[s];
    for (let i = L - 1; i >= 0; i--) {
      const ai = a[i], ei = 1 - ai, base = i * S;
      let f = 0, e = 0;
      for (let s = 0; s < S; s++) {
        const v = al[base + s]; if (v === 0) continue;
        if (tF[s] >= 0) f += v * bN[tF[s]];
        if (tE[s] >= 0) e += v * bN[tE[s]];
      }
      const t = f + e;
      m[i] = t > 0 ? f / t : 0.5;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (tF[s] >= 0) v += ai * bN[tF[s]];
        if (tE[s] >= 0) v += ei * bN[tE[s]];
        bC[s] = v; sum += v;
      }
      if (sum === 0) return false;
      for (let s = 0; s < S; s++) bN[s] = bC[s] / sum;
    }
    return true;
  }

  runBP(iters, damp, gmax = 0) {
    const { H, lines, msgR, msgC, aBuf, grid } = this;
    for (let it = 0; it < iters; it++) {
      let maxd = 0;
      const gamma = gmax * ((it + 1) / iters);
      for (let li = 0; li < lines.length; li++) {
        const ln = lines[li], isRow = li < H;
        const src = isRow ? msgC : msgR, dst = isRow ? msgR : msgC;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.cells[i], g = grid[c];
          if (g === FIL) aBuf[i] = 1;
          else if (g === EMP) aBuf[i] = 0;
          else if (gamma === 0) aBuf[i] = src[c];
          else {
            const s = Math.min(1 - 1e-9, Math.max(1e-9, src[c]));
            const o = Math.min(1 - 1e-9, Math.max(1e-9, dst[c]));
            const odds = Math.pow(s / (1 - s), 1 + gamma) * Math.pow(o / (1 - o), gamma);
            aBuf[i] = odds / (1 + odds);
          }
        }
        this.work += 10;
        if (this.work > this.budget) { this.outOfBudget = true; return false; }
        if (!this.lineMsg(ln, aBuf)) return false;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.cells[i];
          const nv = (1 - damp) * this.mBuf[i] + damp * dst[c];
          const d = Math.abs(nv - dst[c]); if (d > maxd) maxd = d;
          dst[c] = nv;
        }
      }
      if (maxd < 2e-4 && it > iters * 0.7) break;
    }
    this.beliefs();
    return true;
  }

  beliefs() {
    const { msgR, msgC, bel, grid } = this;
    for (let i = 0; i < this.N; i++) {
      const g = grid[i];
      if (g === FIL) bel[i] = 1;
      else if (g === EMP) bel[i] = 0;
      else {
        const r = msgR[i], c = msgC[i];
        const a = r * c, b = (1 - r) * (1 - c);
        bel[i] = a / (a + b);
      }
    }
  }

  // Min-plus line DP on a full 0/1 assignment: cost = min flips to satisfy
  // the line; per-cell flip deltas written into this.lineDelta[li].
  lineCostDP(li) {
    const ln = this.lines[li];
    const { L, S, tF, tE, accept, s0, cells } = ln;
    const al = this.ali, be = this.bei, g = this.lsGrid, INF = 1e9;
    al.fill(INF, 0, (L + 1) * S);
    al[s0] = 0;
    for (let i = 0; i < L; i++) {
      const cur = g[cells[i]], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const v = al[base + s]; if (v >= INF) continue;
        if (tF[s] >= 0) { const nv = v + (cur === 1 ? 0 : 1); if (nv < al[nb + tF[s]]) al[nb + tF[s]] = nv; }
        if (tE[s] >= 0) { const nv = v + (cur === 1 ? 1 : 0); if (nv < al[nb + tE[s]]) al[nb + tE[s]] = nv; }
      }
    }
    const bN = be, bC = this.bei2;
    for (let s = 0; s < S; s++) bN[s] = accept[s] ? 0 : INF;
    const delta = this.lineDelta[li];
    let cost = 0;
    for (let i = L - 1; i >= 0; i--) {
      const cur = g[cells[i]], base = i * S;
      let cF = INF, cE = INF;
      for (let s = 0; s < S; s++) {
        const v = al[base + s]; if (v >= INF) continue;
        if (tF[s] >= 0) cF = Math.min(cF, v + (cur === 1 ? 0 : 1) + bN[tF[s]]);
        if (tE[s] >= 0) cE = Math.min(cE, v + (cur === 1 ? 1 : 0) + bN[tE[s]]);
      }
      delta[i] = Math.min(cF, cE); // provisional: min cost through cell i (both values); fixed below
      const cSame = cur === 1 ? cF : cE, cDiff = cur === 1 ? cE : cF;
      delta[i] = Math.min(cSame + 1, cDiff - 1);
      if (i === 0) cost = Math.min(cF, cE);
      for (let s = 0; s < S; s++) {
        let v = INF;
        if (tF[s] >= 0) v = Math.min(v, (cur === 1 ? 0 : 1) + bN[tF[s]]);
        if (tE[s] >= 0) v = Math.min(v, (cur === 1 ? 1 : 0) + bN[tE[s]]);
        bC[s] = v;
      }
      for (let s = 0; s < S; s++) bN[s] = bC[s];
    }
    for (let i = 0; i < L; i++) delta[i] -= cost;
    this.lineCost[li] = cost;
    return cost;
  }

  // Min-conflicts local search on lsGrid. Returns best total cost found;
  // best assignment left in lsBest. Work-counted, deterministic.
  localSearch(maxSteps, rnd, noise, tabuCell = -1, tabuSteps = 0) {
    let total = 0;
    for (let li = 0; li < this.NL; li++) total += this.lineCostDP(li);
    this.work += this.NL * 10;
    let best = total;
    this.lsBest.set(this.lsGrid);
    this.tabu.fill(-1e9);
    let sinceBest = 0, kicks = 0;
    for (let step = 0; step < maxSteps && total > 0; step++) {
      this.work += 20;
      if (this.work > this.budget) { this.outOfBudget = true; break; }
      if (best <= 2 && sinceBest > 600) break;
      // pick a random violated line
      let li = -1, tries = 0;
      while (tries++ < 40) { const c = (rnd() * this.NL) | 0; if (this.lineCost[c] > 0) { li = c; break; } }
      if (li < 0) { for (let i = 0; i < this.NL; i++) if (this.lineCost[i] > 0) { li = i; break; } }
      if (li < 0) break;
      const ln = this.lines[li];
      let bc = -1, bd = Infinity;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.cells[i];
        if (c === tabuCell && step < tabuSteps) continue;
        const other = li < this.H ? this.cellCol[c] : this.cellRow[c];
        const oi = li < this.H ? ((c / this.W) | 0) : c % this.W;
        const d = this.lineDelta[li][i] + this.lineDelta[other][oi];
        if (step - this.tabu[c] < 7 && total + d >= best) continue;
        if (d < bd) { bd = d; bc = c; }
      }
      const T = 1.6 * (1 - step / maxSteps) + 0.05;
      if (bc < 0 || (bd > 0 && rnd() < Math.exp(-bd / T)) || rnd() < noise * 0.3) bc = ln.cells[(rnd() * ln.L) | 0];
      if (bc === tabuCell && step < tabuSteps) bc = ln.cells[(((rnd() * ln.L) | 0) + 1) % ln.L];
      this.lsGrid[bc] ^= 1;
      this.tabu[bc] = step;
      const r1 = this.cellRow[bc], c1 = this.cellCol[bc];
      total -= this.lineCost[r1] + this.lineCost[c1];
      total += this.lineCostDP(r1) + this.lineCostDP(c1);
      if (total < best) { best = total; this.lsBest.set(this.lsGrid); sinceBest = 0; }
      else if (++sinceBest > 800) {
        // kick: restart from best, flip a few cells in violated lines
        kicks++;
        this.lsGrid.set(this.lsBest);
        const viol = [];
        for (let i = 0; i < this.NL; i++) if (this.lineCost[i] > 0) viol.push(i);
        const k = [6, 14, 30, 60][kicks % 4];
        for (let j = 0; j < k; j++) {
          const vl = viol.length ? viol[(rnd() * viol.length) | 0] : (rnd() * this.NL) | 0;
          const ln2 = this.lines[vl];
          this.lsGrid[ln2.cells[(rnd() * ln2.L) | 0]] ^= 1;
        }
        total = 0;
        for (let i = 0; i < this.NL; i++) total += this.lineCostDP(i);
        this.work += this.NL * 10;
        sinceBest = 0;
      }
    }
    return best;
  }

  // BP + local search + large-neighborhood exact repair.
  lns(rnd, bpIters, damp, noise, gmax = 0.6) {
    this.reset();
    let st = this.propagate(null);
    if (st === 1) { this.solution = this.grid.slice(); return true; }
    if (st === -1) return false;
    // consensus BP: several runs with different damping/initialization;
    // average beliefs guide the search, per-cell variance flags suspects
    const belSum = new Float64Array(this.N), belSq = new Float64Array(this.N);
    const runs = [
      { damp: 0.4, gmax: 0, jit: 0, iters: 38, reset: true },
      { damp: 0.4, gmax: 0.7, jit: 0, iters: 38, reset: false },
      { damp: 0.55, gmax: 0, jit: 0.3, iters: 32, reset: true },
    ];
    const roundingCost = () => {
      for (let i = 0; i < this.N; i++) this.lsGrid[i] = this.bel[i] >= 0.5 ? 1 : 0;
      let cst = 0;
      for (let li = 0; li < this.NL; li++) cst += this.lineCostDP(li);
      this.work += this.NL * 10;
      return cst;
    };
    let bestRunBel = null, bestRunR = null, bestRunC = null, rc = Infinity;
    let K = 0;
    for (let ri = 0; ri < runs.length; ri++) {
      const run = runs[ri];
      if (ri === 1 && rc <= 25) continue;
      if (ri === 2 && rc <= 10) break;
      if (run.reset) for (let i = 0; i < this.N; i++) {
        const j = run.jit ? (rnd() - 0.5) * run.jit : 0;
        this.msgR[i] = Math.min(0.95, Math.max(0.05, 0.5 + j));
        this.msgC[i] = Math.min(0.95, Math.max(0.05, 0.5 - j));
      }
      if (!this.runBP(run.iters, run.damp, run.gmax)) return false;
      K++;
      for (let i = 0; i < this.N; i++) { belSum[i] += this.bel[i]; belSq[i] += this.bel[i] * this.bel[i]; }
      const rcRun = roundingCost();
      if (rcRun < rc) { rc = rcRun; bestRunBel = this.bel.slice(); bestRunR = this.msgR.slice(); bestRunC = this.msgC.slice(); }
    }
    const belVar = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) {
      const avg = belSum[i] / K;
      belVar[i] = Math.max(0, belSq[i] / K - avg * avg);
    }
    this.bel.set(bestRunBel); this.msgR.set(bestRunR); this.msgC.set(bestRunC);
    for (let i = 0; i < this.N; i++) this.lsGrid[i] = this.bel[i] >= 0.5 ? 1 : 0;
    let best = this.localSearch(3500, rnd, noise);
    if (best === 0) { this.solution = this.lsBest.map((v) => (v ? FIL : EMP)); return true; }
    if (best > 6) {
      // second LS restart from a perturbed rounding; keep the better best
      const savedBest = this.lsBest.slice();
      for (let i = 0; i < this.N; i++) this.lsGrid[i] = this.bel[i] >= 0.5 ? 1 : 0;
      for (let j = 0; j < 40; j++) { const c = (rnd() * this.N) | 0; if (Math.abs(this.bel[c] - 0.5) < 0.3) this.lsGrid[c] ^= 1; }
      const b2 = this.localSearch(2600, rnd, Math.min(0.2, noise + 0.06));
      if (b2 === 0) { this.solution = this.lsBest.map((v) => (v ? FIL : EMP)); return true; }
      if (b2 >= best) this.lsBest.set(savedBest); else best = b2;
      if (this.outOfBudget) return false;
    }
    const P = { decThresh: 1e9, bpIters: 16, damp: 0.4, conf: 0.997, batchCap: 100, lineBranch: 48, rnd };
    // initial neighborhood: violated lines of best + uncertain cells
    this.lsGrid.set(this.lsBest);
    const R = new Set();
    const viol = [];
    for (let li = 0; li < this.NL; li++) { const cst = this.lineCostDP(li); if (cst > 0) viol.push([cst, li]); }
    viol.sort((a, b) => b[0] - a[0]);
    for (const [, li] of viol) { if (R.size > 1100) break; for (const c of this.lines[li].cells) R.add(c); }
    this.work += this.NL * 10;
    const unc = [];
    for (let i = 0; i < this.N; i++) if (!R.has(i)) unc.push(i);
    unc.sort((x, y) => Math.abs(this.bel[x] - 0.5) - Math.abs(this.bel[y] - 0.5));
    for (let i = 0; i < Math.min(240, unc.length); i++) R.add(unc[i]);
    // cells where consensus BP runs disagree (high belief variance)
    const dis = [];
    for (let i = 0; i < this.N; i++) if (!R.has(i) && belVar[i] > 0.012) dis.push(i);
    dis.sort((x, y) => belVar[y] - belVar[x]);
    for (let i = 0; i < Math.min(500, dis.length); i++) R.add(dis[i]);
    // clamped-BP suspect detection: clamp complement cells (outside R and
    // outside violated lines) to lsBest, run BP, and free the complement
    // cells whose own line messages most oppose their clamped value.
    this.suspect = new Float64Array(this.N);
    {
      const violSet = new Set();
      for (const [, li] of viol) for (const c of this.lines[li].cells) violSet.add(c);
      this.clearGrid();
      const clamped = [];
      for (let i = 0; i < this.N; i++) if (!R.has(i) && !violSet.has(i)) { this.grid[i] = this.lsBest[i] ? FIL : EMP; clamped.push(i); }
      if (this.runBP(18, 0.4, 0)) {
        for (const c of clamped) this.suspect[c] = this.lsBest[c] ? 1 - this.bel[c] : this.bel[c];
        clamped.sort((x, y) => this.suspect[y] - this.suspect[x]);
        for (let i = 0; i < Math.min(140, clamped.length); i++) if (this.suspect[clamped[i]] > 0.25) R.add(clamped[i]);
      }
      this.clearGrid();
    }
    // Assumption-based CDCL: complement cells (outside R) are pushed as
    // decision assumptions; learned clauses persist across neighborhood
    // changes; an unsat core frees its assumption cells into R.
    this.clearGrid();
    this.cellQ.length = 0;
    this.clauses = [];
    this.watch = Array.from({ length: this.N * 2 }, () => []);
    this.decLevel = 0; this.varInc = 1;
    this.level.fill(-1); this.tpos.fill(-1); this.rType.fill(-1);
    for (let li = 0; li < this.NL; li++) this.lineUnk[li] = this.lines[li].L;
    this.cntVer.fill(-1);
    for (let i = 0; i < this.N; i++) {
      this.act[i] = Math.abs(this.bel[i] - 0.5) * 400 + rnd() * 1.5;
      this.phase[i] = this.bel[i] >= 0.5 ? FIL : EMP;
    }
    const attemptBudget = this.budget;
    const rebuildR = () => {
      R.clear();
      this.lsGrid.set(this.lsBest);
      const viol2 = [];
      for (let li = 0; li < this.NL; li++) { const cst = this.lineCostDP(li); if (cst > 0) viol2.push([cst, li]); }
      viol2.sort((a, b) => b[0] - a[0]);
      for (const [, li] of viol2) { if (R.size > 1100) break; for (const c of this.lines[li].cells) R.add(c); }
      this.work += this.NL * 10;
      for (let i = 0; i < Math.min(240, unc.length); i++) R.add(unc[i]);
      for (let i = 0; i < Math.min(500, dis.length); i++) R.add(dis[i]);
    };
    // nogood-guided repair: flip the core cell whose flip least hurts line
    // cost, then local-search with that cell tabu; rebuild neighborhood.
    // Core cells freed into R accumulate across repairs (never re-fixed).
    const freedCore = new Set();
    const lastFlips = [];
    const repair = (coreCells) => {
      this.lsGrid.set(this.lsBest);
      let total = 0;
      for (let li = 0; li < this.NL; li++) total += this.lineCostDP(li);
      this.work += this.NL * 10;
      const cand = coreCells.slice();
      cand.sort((x, y) => (this.suspect[y] - this.suspect[x]) || (Math.abs(this.bel[x] - 0.5) - Math.abs(this.bel[y] - 0.5)));
      let bc = -1, bd = Infinity;
      const lim = Math.min(220, cand.length);
      for (let i = 0; i < lim; i++) {
        const c = cand[i];
        if (lastFlips.includes(c)) continue;
        const r1 = this.cellRow[c], c1 = this.cellCol[c];
        const old = this.lineCost[r1] + this.lineCost[c1];
        this.lsGrid[c] ^= 1;
        const nw = this.lineCostDP(r1) + this.lineCostDP(c1);
        this.lsGrid[c] ^= 1;
        this.lineCostDP(r1); this.lineCostDP(c1);
        this.work += 40;
        const d = nw - old;
        if (d < bd) { bd = d; bc = c; }
      }
      if (bc < 0) return false;
      lastFlips.push(bc);
      if (lastFlips.length > 3) lastFlips.shift();
      let added = 0;
      for (const c of cand) { if (added >= 60) break; if (!freedCore.has(c)) { freedCore.add(c); added++; } }
      this.lsGrid[bc] ^= 1;
      const b2 = this.localSearch(900, rnd, noise, bc, 400);
      if (b2 === 0) { this.solution = this.lsBest.map((v) => (v ? FIL : EMP)); return true; }
      if (b2 < best) best = b2;
      rebuildR();
      for (const c of freedCore) R.add(c);
      return false;
    };
    // Near-solved mode: free only the minimized conflict core (no flips).
    const freeCoreMin = (conf, coreCells) => {
      const before = R.size;
      if (conf && conf.clause === -1 && conf.line >= 0) {
        const ln = this.lines[conf.line];
        const core = [];
        for (const c of conf.cells) {
          if (this.rType[c] !== 0) continue;
          const saved = this.grid[c];
          this.grid[c] = UNK;
          this.work++;
          const stillBad = !this.solveLine(ln);
          this.grid[c] = saved;
          if (!stillBad) core.push(c);
        }
        for (const c of core) { R.add(c); freedCore.add(c); }
        if (core.length === 0) {
          let freed = 0;
          for (const c of conf.cells) {
            if (freed >= 120) break;
            if (this.rType[c] === 0) continue;
            for (const x of this.antecedentsOf(c)) {
              if (freed >= 120) break;
              if (this.rType[x] === 0 && !R.has(x)) { R.add(x); freedCore.add(x); freed++; }
            }
          }
        }
      } else {
        const cand = (coreCells || []).slice();
        cand.sort((x, y) => (this.suspect[y] - this.suspect[x]) || (Math.abs(this.bel[x] - 0.5) - Math.abs(this.bel[y] - 0.5)));
        let added = 0;
        for (const c of cand) { if (added >= 120) break; if (!R.has(c)) { R.add(c); freedCore.add(c); added++; } }
      }
      if (R.size === before) for (let j = 0; j < 60; j++) R.add((rnd() * this.N) | 0);
    };
    for (let iter = 0; iter < 200; iter++) {
      if (this.outOfBudget || this.work >= attemptBudget) return false;
      this.undoToLevel(0);
      // push assumptions in batches, most confident first
      const assumptions = [];
      for (let i = 0; i < this.N; i++) if (!R.has(i)) assumptions.push(i);
      assumptions.sort((x, y) => Math.abs(this.bel[y] - 0.5) - Math.abs(this.bel[x] - 0.5));
      let core = null, coreConf = null;
      let assumptionLevel = 0;
      for (let bi = 0; bi < assumptions.length && !core; bi += 250) {
        const end = Math.min(assumptions.length, bi + 250);
        for (let i = bi; i < end; i++) {
          const c = assumptions[i];
          if (this.grid[c] !== UNK) continue;
          this.decLevel++;
          this.setCellC(c, this.lsBest[c] ? FIL : EMP, 0, -1, null);
        }
        assumptionLevel = this.decLevel;
        const conf = this.propagateC([]);
        if (this.outOfBudget) return false;
        if (conf) {
          coreConf = conf;
          const a = this.analyze(conf);
          core = a.cells.filter((c) => this.rType[c] === 0);
          if (core.length === 0) {
            for (const c of a.cells) for (const x of this.antecedentsOf(c)) if (this.rType[x] === 0) core.push(x);
          }
        }
      }
      if (core) {
        if (best <= 6) { freeCoreMin(coreConf, core); if (R.size >= this.N) return false; continue; }
        if (repair(core)) return true;
        if (this.outOfBudget) return false;
        continue;
      }
      if (this.unk === 0) { if (this.verify()) { this.solution = this.grid.slice(); return true; } return false; }
      let subBudget = best <= 6 ? 40000 : 130000;
      let res = 'budget';
      while (res === 'budget') {
        this.budget = Math.min(attemptBudget, this.work + subBudget);
        this.outOfBudget = false;
        res = this.cdclLoop(assumptionLevel);
        if (res === 'solved') return true;
        if (this.work >= attemptBudget) return false;
        if (res === 'budget') {
          subBudget = Math.floor(subBudget * 1.8);
          if (subBudget > (best <= 6 ? 80000 : 300000)) break;
        }
      }
      this.budget = attemptBudget;
      this.outOfBudget = false;
      if (R.size >= this.N) return false;
      if (res === 'unsat0') {
        if (best <= 6) { freeCoreMin(null, this.lastNogoodCells || []); if (R.size >= this.N) return false; continue; }
        if (repair(this.lastNogoodCells || [])) return true;
        if (this.outOfBudget) return false;
        continue;
      }
      if (best <= 6) {
        // near-solved but search timed out: free top suspect complement cells
        const cand = [];
        for (let i = 0; i < this.N; i++) if (!R.has(i)) cand.push(i);
        cand.sort((x, y) => (this.suspect[y] - this.suspect[x]) || (Math.abs(this.bel[x] - 0.5) - Math.abs(this.bel[y] - 0.5)));
        for (let i = 0; i < Math.min(120, cand.length); i++) { R.add(cand[i]); freedCore.add(cand[i]); }
        if (R.size >= this.N) return false;
        continue;
      }
      // search timed out: perturb best, re-run local search, rebuild R
      this.lsGrid.set(this.lsBest);
      for (let j = 0; j < 12; j++) { const c = unc[(rnd() * Math.min(400, unc.length)) | 0]; this.lsGrid[c] ^= 1; }
      const b2 = this.localSearch(2500, rnd, noise);
      if (b2 === 0) { this.solution = this.lsBest.map((v) => (v ? FIL : EMP)); return true; }
      if (b2 < best) best = b2;
      rebuildR();
      for (const c of freedCore) R.add(c);
    }
    return false;
  }

  // Apply a batch of decimation assignments (cells+vals parallel arrays).
  // On contradiction, bisect: culprit cells flip (forced given the rest).
  // Returns propagate status (1/0/-1); on -1 the grid is restored to entry.
  applyBatch(cells, vals, lo, hi) {
    const cp = this.checkpoint();
    const dirty = [];
    for (let i = lo; i < hi; i++) {
      if (this.grid[cells[i]] === UNK) { this.setCell(cells[i], vals[i]); dirty.push(this.cellRow[cells[i]], this.cellCol[cells[i]]); }
    }
    const st = this.propagate(dirty);
    if (st !== -1) return st;
    this.undo(cp);
    if (hi - lo === 1) {
      const c = cells[lo];
      if (this.grid[c] !== UNK) return -1;
      this.setCell(c, vals[lo] === FIL ? EMP : FIL);
      const s2 = this.propagate([this.cellRow[c], this.cellCol[c]]);
      if (s2 === -1) { this.undo(cp); return -1; }
      return s2;
    }
    const mid = (lo + hi) >> 1;
    const r1 = this.applyBatch(cells, vals, lo, mid);
    if (r1 === -1) { this.undo(cp); return -1; }
    if (r1 === 1) return 1;
    const r2 = this.applyBatch(cells, vals, mid, hi);
    if (r2 === -1) { this.undo(cp); return -1; }
    return r2;
  }

  // One probing trial: set c=v, propagate. Returns {st, changed:[cells]} and undoes.
  trial(c, v) {
    const cp = this.checkpoint();
    this.setCell(c, v);
    const st = this.propagate([this.cellRow[c], this.cellCol[c]]);
    const changed = [];
    for (let i = cp; i < this.trailLen; i++) changed.push(this.trail[i]);
    const vals = changed.map((x) => this.grid[x]);
    const sol = st === 1 ? this.grid.slice() : null;
    this.undo(cp);
    return { st, changed, vals, sol };
  }

  probe(rnd) {
    for (;;) {
      if (this.outOfBudget) return 0;
      const lineUnk = new Int32Array(this.NL);
      for (let li = 0; li < this.NL; li++) {
        const ln = this.lines[li]; let n = 0;
        for (let i = 0; i < ln.L; i++) if (this.grid[ln.cells[i]] === UNK) n++;
        lineUnk[li] = n;
      }
      const cells = [];
      for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) cells.push(i);
      const jit = new Float64Array(this.N);
      for (const c of cells) jit[c] = rnd() * 3;
      cells.sort((x, y) => (lineUnk[this.cellRow[x]] + lineUnk[this.cellCol[x]] + jit[x]) - (lineUnk[this.cellRow[y]] + lineUnk[this.cellCol[y]] + jit[y]));
      let progress = false;
      for (const c of cells) {
        if (this.grid[c] !== UNK) continue;
        if (this.outOfBudget) return 0;
        const a = this.trial(c, FIL);
        if (a.st === 1) { this.solution = a.sol; return 1; }
        const b = this.trial(c, EMP);
        if (b.st === 1 && a.st === -1) { this.solution = b.sol; return 1; }
        if (a.st === -1 && b.st === -1) return -1;
        if (a.st === -1 || b.st === -1) {
          const win = a.st === -1 ? b : a;
          for (let i = 0; i < win.changed.length; i++) this.setCell(win.changed[i], win.vals[i]);
          const s = this.propagate(null);
          if (s !== 0) { if (s === 1) this.solution = this.grid.slice(); return s; }
          progress = true;
          continue;
        }
        // agreements between the two trials
        const bmap = new Map();
        for (let i = 0; i < b.changed.length; i++) bmap.set(b.changed[i], b.vals[i]);
        const dirty = [];
        let changed = false;
        for (let i = 0; i < a.changed.length; i++) {
          const cell = a.changed[i];
          if (this.grid[cell] === UNK && bmap.get(cell) === a.vals[i]) {
            this.setCell(cell, a.vals[i]);
            dirty.push(this.cellRow[cell], this.cellCol[cell]);
            changed = true;
          }
        }
        if (changed) {
          const s = this.propagate(dirty);
          if (s !== 0) { if (s === 1) this.solution = this.grid.slice(); return s; }
          progress = true;
        }
      }
      if (!progress) return 0;
    }
  }

  smallestComponent() {
    const parent = this.parent;
    for (let i = 0; i < this.N; i++) parent[i] = i;
    const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    for (const ln of this.lines) {
      let first = -1;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.cells[i];
        if (this.grid[c] !== UNK) continue;
        if (first < 0) first = c;
        else { const ra = find(first), rb = find(c); if (ra !== rb) parent[ra] = rb; }
      }
    }
    const sizes = new Map();
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) { const r = find(i); sizes.set(r, (sizes.get(r) || 0) + 1); }
    let bestRoot = -1, bestSize = Infinity;
    for (const [r, s] of sizes) if (s < bestSize) { bestSize = s; bestRoot = r; }
    const comp = new Set();
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK && find(i) === bestRoot) comp.add(i);
    return comp;
  }

  dfs(depth, P) {
    if (this.outOfBudget) return false;
    let st = this.propagate(null);
    if (st === -1) return false;
    if (st === 1) { this.solution = this.grid.slice(); return true; }
    if (this.unk > P.decThresh) {
      // BP decimation rounds, as a branch: failure falls back to cell branching.
      const cp0 = this.checkpoint();
      const unk0 = this.unk;
      let decOk = true;
      for (let round = 0; round < 200; round++) {
        if (this.unk <= P.decThresh || this.outOfBudget) break;
        if (!this.runBP(P.bpIters, P.damp, P.gmax ?? 0)) { decOk = false; break; }
        const order = [];
        for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) order.push(i);
        order.sort((x, y) => Math.abs(this.bel[y] - 0.5) - Math.abs(this.bel[x] - 0.5));
        const cap = Math.max(4, Math.min(P.batchCap, (this.unk / 14) | 0));
        const batch = [];
        for (const c of order) {
          if (this.bel[c] >= P.conf || this.bel[c] <= 1 - P.conf) batch.push(c);
          if (batch.length >= cap) break;
        }
        if (batch.length === 0) { decOk = false; break; }
        const vals = batch.map((c) => (this.bel[c] >= 0.5 ? FIL : EMP));
        const s = this.applyBatch(batch, vals, 0, batch.length);
        if (s === 1) { this.solution = this.grid.slice(); return true; }
        if (s === -1) { decOk = false; break; }
      }
      if (this.unk >= unk0) decOk = false;
      if (decOk && !this.outOfBudget && this.dfs(depth + 1, P)) return true;
      if (this.outOfBudget) return false;
      this.undo(cp0);
      // branch on most confident cell (fresh BP beliefs)
      this.runBP(P.bpIters, P.damp, P.gmax ?? 0);
      let bc = -1, bd = -1;
      for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) { const d = Math.abs(this.bel[i] - 0.5); if (d > bd) { bd = d; bc = i; } }
      const v0 = this.bel[bc] >= 0.5 ? FIL : EMP;
      for (const v of [v0, v0 === FIL ? EMP : FIL]) {
        const cp = this.checkpoint();
        this.setCell(bc, v);
        if (this.dfs(depth + 1, P)) return true;
        if (this.outOfBudget) return false;
        this.undo(cp);
      }
      return false;
    }
    // probing phase
    st = this.probe(P.rnd);
    if (st === 1) return true;
    if (st === -1 || this.outOfBudget) return false;
    st = this.propagate(null);
    if (st === 1) { this.solution = this.grid.slice(); return true; }
    if (st === -1) return false;
    // branch on the most constrained line of the smallest component
    const comp = this.smallestComponent();
    let bestLine = -1, bestCnt = Infinity;
    for (let li = 0; li < this.NL; li++) {
      const ln = this.lines[li];
      let inComp = false, hasUnk = false;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.cells[i];
        if (this.grid[c] === UNK) { hasUnk = true; if (comp.has(c)) { inComp = true; break; } }
      }
      if (!hasUnk || !inComp) continue;
      const cnt = this.lineCount(ln, 100000);
      this.work += 1;
      if (cnt > 1 && cnt < bestCnt) { bestCnt = cnt; bestLine = li; if (cnt === 2) break; }
    }
    if (bestLine < 0) return false;
    const ln = this.lines[bestLine];
    this.beliefs();
    if (bestCnt <= P.lineBranch) {
      const arrs = this.arrangements(ln, P.lineBranch);
      const score = (a) => { let s = 0; for (let i = 0; i < ln.L; i++) { const c = ln.cells[i]; if (this.grid[c] === UNK) s += a[i] === FIL ? this.bel[c] : 1 - this.bel[c]; } return s; };
      arrs.sort((x, y) => score(y) - score(x));
      for (const a of arrs) {
        const cp = this.checkpoint();
        for (let i = 0; i < ln.L; i++) this.setCell(ln.cells[i], a[i]);
        if (this.dfs(depth + 1, P)) return true;
        if (this.outOfBudget) return false;
        this.undo(cp);
      }
      return false;
    }
    let bc = -1, bd = Infinity;
    for (let i = 0; i < ln.L; i++) {
      const c = ln.cells[i];
      if (this.grid[c] !== UNK) continue;
      const d = Math.abs(this.bel[c] - 0.5);
      if (d < bd) { bd = d; bc = c; }
    }
    const v0 = this.bel[bc] >= 0.5 ? FIL : EMP;
    for (const v of [v0, v0 === FIL ? EMP : FIL]) {
      const cp = this.checkpoint();
      this.setCell(bc, v);
      if (this.dfs(depth + 1, P)) return true;
      if (this.outOfBudget) return false;
      this.undo(cp);
    }
    return false;
  }

  // ---- CDCL search: line-DP propagation (GAC) + nogood learning ----
  setCellC(c, v, rType, rRef, ant) {
    this.grid[c] = v;
    this.reason[c] = rType === 1 ? rRef : -2;
    this.rType[c] = rType; this.rRef[c] = rRef; this.ant[c] = ant;
    this.level[c] = this.decLevel;
    this.tpos[c] = this.trailLen;
    this.trail[this.trailLen++] = c;
    this.unk--;
    this.phase[c] = v;
    this.lineVer[this.cellRow[c]]++;
    this.lineVer[this.cellCol[c]]++;
    this.lineUnk[this.cellRow[c]]--;
    this.lineUnk[this.cellCol[c]]--;
    this.cellQ.push(c);
  }
  undoToLevel(lv) {
    while (this.trailLen > 0) {
      const c = this.trail[this.trailLen - 1];
      if (this.level[c] <= lv) break;
      this.trailLen--;
      this.grid[c] = UNK; this.reason[c] = -1;
      this.level[c] = -1; this.tpos[c] = -1; this.rType[c] = -1; this.ant[c] = null;
      this.unk++;
      this.lineVer[this.cellRow[c]]++;
      this.lineVer[this.cellCol[c]]++;
      this.lineUnk[this.cellRow[c]]++;
      this.lineUnk[this.cellCol[c]]++;
    }
    this.decLevel = lv;
    this.cellQ.length = 0;
  }
  lineCountC(li) {
    if (this.cntVer[li] === this.lineVer[li]) return this.cntCache[li];
    const cnt = this.lineCount(this.lines[li], 100000);
    this.work++;
    this.cntCache[li] = cnt; this.cntVer[li] = this.lineVer[li];
    return cnt;
  }
  litVal(lit) {
    const c = lit >> 1, g = this.grid[c];
    if (g === UNK) return 0;
    return (g === FIL) === ((lit & 1) === 1) ? 1 : -1; // 1 = lit true (bad assignment present)
  }
  addClause(lits, uipLit) {
    const cl = { lits: Int32Array.from(lits), act: 0 };
    const idx = this.clauses.length;
    this.clauses.push(cl);
    if (lits.length === 1) {
      this.watch[lits[0]].push(idx);
    } else {
      // watch uipLit and the lit with highest level among the rest
      let wi = lits.indexOf(uipLit);
      let tmp = cl.lits[0]; cl.lits[0] = cl.lits[wi]; cl.lits[wi] = tmp;
      let best = 1, bestLv = -1;
      for (let i = 1; i < cl.lits.length; i++) {
        const lv = this.level[cl.lits[i] >> 1];
        if (lv > bestLv) { bestLv = lv; best = i; }
      }
      tmp = cl.lits[1]; cl.lits[1] = cl.lits[best]; cl.lits[best] = tmp;
      this.watch[cl.lits[0]].push(idx);
      this.watch[cl.lits[1]].push(idx);
    }
    return idx;
  }
  // Process watch list for lit that just became true. Returns conflict clause idx or -1.
  processWatch(lit) {
    const wl = this.watch[lit];
    this.work += wl.length >> 3;
    let i = 0;
    while (i < wl.length) {
      const ci = wl[i];
      const cl = this.clauses[ci];
      const lits = cl.lits;
      if (lits.length === 1) {
        // unit nogood: its only lit is true -> conflict
        return ci;
      }
      // ensure the triggered lit is at position 0
      if (lits[0] !== lit) { const t = lits[0]; lits[0] = lits[1]; lits[1] = t; }
      const other = lits[1];
      const ov = this.litVal(other);
      if (ov === -1) { i++; continue; } // clause satisfied
      // find a replacement watch: a lit that is not true
      let moved = false;
      for (let k = 2; k < lits.length; k++) {
        if (this.litVal(lits[k]) !== 1) {
          const t = lits[0]; lits[0] = lits[k]; lits[k] = t;
          this.watch[lits[0]].push(ci);
          wl[i] = wl[wl.length - 1]; wl.pop();
          moved = true;
          break;
        }
      }
      if (moved) continue;
      if (ov === 0) {
        // unit: force other cell to opposite of its lit value
        const c = other >> 1;
        const v = (other & 1) === 1 ? EMP : FIL;
        this.setCellC(c, v, 2, ci, null);
        i++;
        continue;
      }
      return ci; // all lits true: conflict
    }
    return -1;
  }
  // Propagate lines + nogoods. Returns null (ok) or conflict {cells:[...]}.
  propagateC(dirtyLines) {
    const inQ = this.inQ, q = this.queue, cap = q.length;
    let qh = 0, qt = 0;
    const push = (li) => { if (!inQ[li]) { inQ[li] = 1; q[qt] = li; qt = (qt + 1) % cap; } };
    if (dirtyLines) for (const li of dirtyLines) push(li);
    else for (let li = 0; li < this.NL; li++) push(li);
    const drainQ = () => { while (qh !== qt) { inQ[q[qh]] = 0; qh = (qh + 1) % cap; } };
    let cqHead = 0;
    for (;;) {
      // nogood watches for newly assigned cells
      while (cqHead < this.cellQ.length) {
        const c = this.cellQ[cqHead++];
        const lit = c * 2 + (this.grid[c] === FIL ? 1 : 0);
        const conf = this.processWatch(lit);
        if (conf >= 0) {
          drainQ();
          const cells = [];
          for (const l of this.clauses[conf].lits) cells.push(l >> 1);
          return { cells, clause: conf };
        }
        // enqueue lines of this cell, except the line that forced it
        if (!(this.rType[c] === 1 && this.rRef[c] === this.cellRow[c])) push(this.cellRow[c]);
        if (!(this.rType[c] === 1 && this.rRef[c] === this.cellCol[c])) push(this.cellCol[c]);
      }
      if (qh === qt) break;
      const li = q[qh]; qh = (qh + 1) % cap; inQ[li] = 0;
      const ln = this.lines[li];
      if (++this.work > this.budget) { this.outOfBudget = true; drainQ(); return null; }
      // antecedents snapshot: assigned cells in this line
      let ant = null;
      if (!this.solveLine(ln)) {
        drainQ();
        const cells = [];
        for (const c of ln.cells) if (this.grid[c] !== UNK) cells.push(c);
        return { cells, clause: -1, line: li };
      }
      const isRow = li < this.H;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.cells[i], v = this.out[i];
        if (v !== UNK && this.grid[c] === UNK) {
          if (!ant) { ant = []; for (const cc of ln.cells) if (this.grid[cc] !== UNK) ant.push(cc); }
          this.setCellC(c, v, 1, li, ant);
          push(isRow ? this.cellCol[c] : this.cellRow[c]);
        }
      }
    }
    this.cellQ.length = 0;
    return null;
  }
  bumpAct(c) {
    this.act[c] += this.varInc;
    if (this.act[c] > 1e100) {
      for (let i = 0; i < this.N; i++) this.act[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
  }
  antecedentsOf(c) {
    if (this.rType[c] === 1) return this.ant[c] || [];
    if (this.rType[c] === 2) {
      const cl = this.clauses[this.rRef[c]];
      cl.act += 1;
      const out = [];
      for (const l of cl.lits) { const cc = l >> 1; if (cc !== c) out.push(cc); }
      return out;
    }
    return [];
  }
  analyze(conflict) {
    let cells = conflict.cells;
    if (conflict.clause === -1 && conflict.line >= 0) {
      // minimize the line conflict core over decision cells: drop a decision
      // cell if the line stays unsatisfiable without it
      const ln = this.lines[conflict.line];
      const core = new Set(cells);
      const decs = cells.filter((d) => this.rType[d] === 0).sort((a, b) => this.tpos[a] - this.tpos[b]);
      let tests = 0;
      for (const d of decs) {
        if (tests++ >= 28) break;
        const saved = this.grid[d];
        this.grid[d] = UNK;
        this.work++;
        const stillBad = !this.solveLine(ln);
        this.grid[d] = saved;
        if (stillBad) core.delete(d);
      }
      cells = [...core];
    }
    const S = new Set(cells);
    let targetLevel = 0;
    for (const c of S) if (this.level[c] > targetLevel) targetLevel = this.level[c];
    for (;;) {
      let cnt = 0, latest = -1, latestPos = -1;
      for (const c of S) {
        if (this.level[c] === targetLevel) {
          cnt++;
          if (this.tpos[c] > latestPos) { latestPos = this.tpos[c]; latest = c; }
        }
      }
      if (cnt <= 1) break;
      S.delete(latest);
      this.bumpAct(latest);
      for (const a of this.antecedentsOf(latest)) S.add(a);
    }
    // clause minimization: a lit is removable if its cell's antecedents are
    // recursively in S (or level 0)
    const inS = S;
    const memo = new Map();
    const removable = (c, depth) => {
      if (this.level[c] === 0) return true;
      if (inS.has(c)) return true;
      if (this.rType[c] === 0 || depth > 60) return false;
      if (memo.has(c)) return memo.get(c);
      memo.set(c, false);
      let ok = true;
      for (const a of this.antecedentsOf(c)) if (!removable(a, depth + 1)) { ok = false; break; }
      memo.set(c, ok);
      return ok;
    };
    const lits = [];
    let uip = -1, backLevel = 0;
    for (const c of S) {
      this.bumpAct(c);
      if (this.level[c] === targetLevel) { uip = c; continue; }
      if (this.rType[c] !== 0 && removable(c, 0) && this.level[c] > 0) {
        // check antecedents all in S or removable: removable(c) true means
        // c is implied by S\{c} closure... require strict: all antecedents in S/removable and c not needed
        let allIn = true;
        for (const a of this.antecedentsOf(c)) if (!inS.has(a) && !removable(a, 0)) { allIn = false; break; }
        if (allIn) continue;
      }
      lits.push(c * 2 + (this.grid[c] === FIL ? 1 : 0));
      if (this.level[c] > backLevel) backLevel = this.level[c];
    }
    lits.push(uip * 2 + (this.grid[uip] === FIL ? 1 : 0));
    this.varInc *= 1.03;
    this.work += 3 + (S.size >> 2);
    return { lits, uip, backLevel, cells: [...S] };
  }
  pickBranchCell() {
    let bc = -1, ba = -1;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] !== UNK) continue;
      if (this.act[i] > ba) { ba = this.act[i]; bc = i; }
    }
    return bc;
  }
  // Decision: a whole line arrangement when some line is constrained
  // enough, else the most confident cell.
  decide() {
    // candidate lines: fewest unknowns first; exact counts only for those
    const cand = [];
    for (let li = 0; li < this.NL; li++) if (this.lineUnk[li] > 0) cand.push(li);
    cand.sort((a, b) => this.lineUnk[a] - this.lineUnk[b]);
    let bestLine = -1, bestCnt = Infinity;
    const nCand = Math.min(cand.length, 12);
    for (let i = 0; i < nCand; i++) {
      const li = cand[i];
      const cnt = this.lineCountC(li);
      if (cnt > 1 && cnt < bestCnt) { bestCnt = cnt; bestLine = li; if (cnt === 2) break; }
    }
    this.decLevel++;
    if (bestLine >= 0 && bestCnt <= 600) {
      const ln = this.lines[bestLine];
      const arrs = this.arrangements(ln, 600);
      this.work += 4;
      let bestA = null, bestScore = -Infinity;
      for (const a of arrs) {
        let s = 0;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.cells[i];
          if (this.grid[c] === UNK) s += a[i] === FIL ? this.bel[c] : 1 - this.bel[c];
        }
        if (s > bestScore) { bestScore = s; bestA = a; }
      }
      if (bestA) {
        // decide the arrangement cell where BP is most uncertain (the
        // choice that discriminates arrangements most), one cell per level
        let bc = -1, bd = Infinity;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.cells[i];
          if (this.grid[c] !== UNK) continue;
          const d = Math.abs(this.bel[c] - 0.5);
          if (d < bd) { bd = d; bc = c; }
        }
        const bi = ln.cells.indexOf(bc);
        this.setCellC(bc, bestA[bi], 0, -1, null);
        return;
      }
    }
    const bc = this.pickBranchCell();
    this.setCellC(bc, this.phase[bc], 0, -1, null);
  }
  cdcl(rnd) {
    this.reset();
    this.cellQ.length = 0;
    this.clauses = [];
    this.watch = Array.from({ length: this.N * 2 }, () => []);
    this.decLevel = 0; this.varInc = 1;
    this.level.fill(-1); this.tpos.fill(-1); this.rType.fill(-1);
    for (let li = 0; li < this.NL; li++) this.lineUnk[li] = this.lines[li].L;
    this.cntVer.fill(-1);
    let conf = this.propagateC(null);
    if (conf) return false;
    if (this.unk === 0) { this.solution = this.grid.slice(); return this.verify(); }
    if (!this.runBP(42, 0.4, 0)) return false;
    // if plain BP polarizes poorly, continue with reinforcement
    let pol = 0;
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK && (this.bel[i] > 0.99 || this.bel[i] < 0.01)) pol++;
    if (pol < this.unk * 0.6) this.runBP(60, 0.4, 0.7);
    for (let i = 0; i < this.N; i++) {
      this.act[i] = Math.abs(this.bel[i] - 0.5) * 400 + rnd() * 1.5;
      this.phase[i] = this.bel[i] >= 0.5 ? FIL : EMP;
    }
    return this.cdclLoop(0) === 'solved';
  }
  cdclLoop(assumptionLevel = 0) {
    const luby = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
    let conflicts = 0, restartIdx = 0, sinceRestart = 0;
    for (;;) {
      if (this.outOfBudget) return 'budget';
      const conf = this.propagateC([]);
      if (this.outOfBudget) return 'budget';
      if (conf) {
        const { lits, uip, backLevel, cells } = this.analyze(conf);
        let hasSearchCell = false;
        for (const c of cells) if (this.level[c] > assumptionLevel) { hasSearchCell = true; break; }
        if (!hasSearchCell) {
          const assumptions = [];
          for (const c of cells) if (this.rType[c] === 0) assumptions.push(c);
          if (assumptions.length === 0) {
            for (const c of cells) {
              if (assumptions.length >= 160) break;
              for (const x of this.antecedentsOf(c)) {
                if (assumptions.length >= 160) break;
                if (this.rType[x] === 0) assumptions.push(x);
              }
            }
          }
          this.lastNogoodCells = assumptions;
          return 'unsat0';
        }
        const uipLit = uip * 2 + (this.grid[uip] === FIL ? 1 : 0);
        const ci = this.addClause(lits, uipLit);
        this.undoToLevel(Math.max(backLevel, assumptionLevel));
        const v = (uipLit & 1) === 1 ? EMP : FIL;
        this.setCellC(uip, v, 2, ci, null);
        conflicts++; sinceRestart++;
        if (sinceRestart >= luby[restartIdx % luby.length] * 100) {
          restartIdx++; sinceRestart = 0;
          this.undoToLevel(assumptionLevel);
          // refresh BP guidance periodically; decay activity toward confidence
          if (restartIdx % 3 === 0) this.runBP(14, 0.4, 0.3);
          for (let i = 0; i < this.N; i++) {
            this.act[i] = this.act[i] * 0.4 + Math.abs(this.bel[i] - 0.5) * 240;
            if (this.grid[i] === UNK) this.phase[i] = this.bel[i] >= 0.5 ? FIL : EMP;
          }
          this.varInc = 1;
          if (this.clauses.length > 100000) {
            // delete half of the learned clauses with lowest activity (keep short ones)
            const keep = this.clauses.filter((cl, i) => cl.lits.length <= 3 || cl.act > 2 || i % 2 === 0);
            this.clauses = keep;
            this.watch = Array.from({ length: this.N * 2 }, () => []);
            // reasons referencing clauses are stale after deletion: rebuild watch
            // (cells currently assigned keep rRef into old array; remap by
            // re-adding clauses is complex, so instead only delete on restart
            // when trail is at level 0 and fix rRef of level-0 cells below)
            for (let i = 0; i < this.N; i++) if (this.rType[i] === 2) { this.rType[i] = 0; this.rRef[i] = -1; }
            this.clauses.forEach((cl, idx) => {
              this.watch[cl.lits[0]].push(idx);
              if (cl.lits.length > 1) this.watch[cl.lits[1]].push(idx);
            });
          }
        }
        continue;
      }
      if (this.unk === 0) {
        if (this.verify()) { this.solution = this.grid.slice(); return 'solved'; }
        return 'unsat0';
      }
      this.decide();
    }
  }

  lineAuto(clue) {
    const k = clue.length;
    const off = []; let S = 0;
    for (let j = 0; j < k; j++) { off.push(S); S += clue[j] + 1; }
    const DONE = S; S += 1;
    const tF = new Int32Array(S).fill(-1), tE = new Int32Array(S).fill(-1);
    for (let j = 0; j < k; j++) {
      const len = clue[j], o = off[j];
      tE[o] = o; tF[o] = o + 1;
      for (let r = 1; r < len; r++) tF[o + r] = o + r + 1;
      tE[o + len] = j + 1 < k ? off[j + 1] : DONE;
    }
    tE[DONE] = DONE;
    const accept = new Uint8Array(S);
    accept[DONE] = 1;
    if (k > 0) accept[off[k - 1] + clue[k - 1]] = 1;
    return { clue, k, S, tF, tE, accept, s0: k === 0 ? DONE : off[0] };
  }

  // Top-T patterns for one band row given column states, by total score
  // (row weight + column completion heuristic). Returns [{pat, ns, w, heur}].
  rowPatterns(rowLn, states, colLines, colSuf, r, cellAt, wF, wE, T, C) {
    const S = rowLn.S;
    if (!this.rpScratch || this.rpScratch.S < S || this.rpScratch.C < C) {
      this.rpScratch = {
        S, C,
        allowedF: new Uint8Array(C), allowedE: new Uint8Array(C),
        suf: new Float64Array((C + 1) * S),
        csF: new Float64Array(C), csE: new Float64Array(C),
        colBestSuf: new Float64Array(C + 1),
        seen: new Uint8Array(S),
        ndC: new Int32Array(32768), ndS: new Int32Array(32768), ndV: new Int32Array(32768),
        ndP: new Int32Array(32768), ndW: new Float64Array(32768), ndH: new Float64Array(32768), ndB: new Float64Array(32768),
        heap: new Int32Array(32768),
      };
    }
    const sc = this.rpScratch;
    const allowedF = sc.allowedF, allowedE = sc.allowedE;
    for (let c = 0; c < C; c++) {
      const cs = states[c], cell = cellAt(r, c), g = this.grid[cell];
      allowedF[c] = colLines[c].tF[cs] >= 0 && g !== EMP ? 1 : 0;
      allowedE[c] = colLines[c].tE[cs] >= 0 && g !== FIL ? 1 : 0;
    }
    const reach = new Array(C + 1);
    reach[0] = [rowLn.s0];
    const seen = sc.seen;
    for (let c = 0; c < C; c++) {
      const nxt = [];
      seen.fill(0);
      for (const s of reach[c]) {
        if (allowedF[c]) { const ns = rowLn.tF[s]; if (ns >= 0 && !seen[ns]) { seen[ns] = 1; nxt.push(ns); } }
        if (allowedE[c]) { const ns = rowLn.tE[s]; if (ns >= 0 && !seen[ns]) { seen[ns] = 1; nxt.push(ns); } }
      }
      reach[c + 1] = nxt;
      if (nxt.length === 0) return [];
    }
    const suf = sc.suf;
    suf.fill(-Infinity, 0, (C + 1) * S);
    for (const s of reach[C]) if (rowLn.accept[s]) suf[C * S + s] = 0;
    for (let c = C - 1; c >= 0; c--) {
      const cell = cellAt(r, c), wf = wF[cell], we = wE[cell];
      const aF = allowedF[c], aE = allowedE[c];
      for (const s of reach[c]) {
        let best = -Infinity;
        if (aF) { const ns = rowLn.tF[s]; if (ns >= 0) { const v = wf + suf[(c + 1) * S + ns]; if (v > best) best = v; } }
        if (aE) { const ns = rowLn.tE[s]; if (ns >= 0) { const v = we + suf[(c + 1) * S + ns]; if (v > best) best = v; } }
        suf[c * S + s] = best;
      }
    }
    if (suf[rowLn.s0] === -Infinity) return [];
    const csF = sc.csF, csE = sc.csE;
    const colBestSuf = sc.colBestSuf;
    for (let c = C - 1; c >= 0; c--) {
      const cs = states[c];
      csF[c] = allowedF[c] ? colSuf[c][(r + 1) * colLines[c].S + colLines[c].tF[cs]] : -Infinity;
      csE[c] = allowedE[c] ? colSuf[c][(r + 1) * colLines[c].S + colLines[c].tE[cs]] : -Infinity;
      colBestSuf[c] = colBestSuf[c + 1] + Math.max(csF[c], csE[c]);
    }
    if (colBestSuf[0] === -Infinity) return [];
    const { ndC, ndS, ndV, ndP, ndW, ndH, ndB, heap } = sc;
    let nNodes = 0, hLen = 0;
    const hpush = (id) => {
      heap[hLen] = id;
      let i = hLen++;
      while (i > 0) { const p = (i - 1) >> 1; if (ndB[heap[p]] >= ndB[heap[i]]) break; const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p; }
    };
    const hpop = () => {
      const top = heap[0];
      heap[0] = heap[--hLen];
      let i = 0;
      for (;;) {
        let m = i; const l = 2 * i + 1, rr = l + 1;
        if (l < hLen && ndB[heap[l]] > ndB[heap[m]]) m = l;
        if (rr < hLen && ndB[heap[rr]] > ndB[heap[m]]) m = rr;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
      return top;
    };
    const addNode = (c, s, w, h, b, parent, v) => {
      const id = nNodes++;
      ndC[id] = c; ndS[id] = s; ndW[id] = w; ndH[id] = h; ndB[id] = b; ndP[id] = parent; ndV[id] = v;
      hpush(id);
    };
    addNode(0, rowLn.s0, 0, 0, suf[rowLn.s0] + colBestSuf[0], -1, 0);
    const out = [];
    let pops = 0;
    while (hLen && out.length < T && pops < 3000 + T * 400 && nNodes < 32000) {
      const node = hpop();
      pops++;
      const nc = ndC[node];
      if (nc === C) {
        if (!rowLn.accept[ndS[node]]) continue;
        const pat = new Uint8Array(C);
        for (let nd = node; ndP[nd] >= 0; nd = ndP[nd]) pat[ndC[nd] - 1] = ndV[nd];
        const ns = new Uint8Array(C);
        for (let c = 0; c < C; c++) ns[c] = pat[c] ? colLines[c].tF[states[c]] : colLines[c].tE[states[c]];
        out.push({ pat, ns, w: ndW[node], heur: ndH[node] });
        continue;
      }
      const c = nc, cell = cellAt(r, c), s0 = ndS[node], w0 = ndW[node], h0 = ndH[node];
      if (allowedF[c] && csF[c] > -Infinity) {
        const ns = rowLn.tF[s0];
        if (ns >= 0 && suf[(c + 1) * S + ns] > -Infinity) {
          const w2 = w0 + wF[cell], h2 = h0 + csF[c];
          addNode(c + 1, ns, w2, h2, w2 + suf[(c + 1) * S + ns] + h2 + colBestSuf[c + 1], node, 1);
        }
      }
      if (allowedE[c] && csE[c] > -Infinity) {
        const ns = rowLn.tE[s0];
        if (ns >= 0 && suf[(c + 1) * S + ns] > -Infinity) {
          const w2 = w0 + wE[cell], h2 = h0 + csE[c];
          addNode(c + 1, ns, w2, h2, w2 + suf[(c + 1) * S + ns] + h2 + colBestSuf[c + 1], node, 0);
        }
      }
    }
    return out;
  }

  // Band beam search: exact column-automaton DP across rows, beam-pruned,
  // guided by BP belief weights. dir=0: rows are band rows; dir=1: columns.
  // rev=true runs the band from the far edge with reversed column clues.
  bandCore(K, T, jitter, rnd, dir = 0, rev = false, maxRows = Infinity) {
    const W = this.W, H = this.H;
    const R = dir === 0 ? H : W, C = dir === 0 ? W : H;
    const baseCellAt = dir === 0 ? (r, c) => r * W + c : (r, c) => c * W + r;
    const cellAt = rev ? (r, c) => baseCellAt(R - 1 - r, c) : baseCellAt;
    const rowLinesBase = [], colLinesBase = [];
    for (let r = 0; r < R; r++) rowLinesBase.push(this.lines[dir === 0 ? r : H + r]);
    for (let c = 0; c < C; c++) colLinesBase.push(this.lines[dir === 0 ? H + c : c]);
    const rowLines = rev ? rowLinesBase.slice().reverse() : rowLinesBase;
    const colLines = rev ? colLinesBase.map((ln) => this.lineAuto(ln.clue.slice().reverse())) : colLinesBase;
    const wF = new Float64Array(this.N), wE = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) {
      const b = Math.min(0.97, Math.max(0.03, this.bel[i]));
      wF[i] = Math.log(b); wE[i] = Math.log(1 - b);
      if (jitter) { wF[i] += (rnd() - 0.5) * jitter; wE[i] += (rnd() - 0.5) * jitter; }
    }
    const minNeed = colLines.map((ln) => {
      const need = new Float64Array(ln.S).fill(Infinity);
      for (let s = 0; s < ln.S; s++) if (ln.accept[s]) need[s] = 0;
      for (let it = 0; it < ln.S + 2; it++) {
        let changed = false;
        for (let s = 0; s < ln.S; s++) {
          if (need[s] === 0) continue;
          let best = Infinity;
          const a = ln.tF[s], b = ln.tE[s];
          if (a >= 0 && a !== s) best = Math.min(best, need[a]);
          if (b >= 0 && b !== s) best = Math.min(best, need[b]);
          if (best + 1 < need[s]) { need[s] = best + 1; changed = true; }
        }
        if (!changed) break;
      }
      return need;
    });
    // column completion heuristic: colSuf[c][r][s] = best weight to finish
    // column c from band-row r in state s (ignoring row clues)
    const colSuf = colLines.map((ln, c) => {
      const arr = new Float64Array((R + 1) * ln.S).fill(-Infinity);
      for (let s = 0; s < ln.S; s++) if (ln.accept[s]) arr[R * ln.S + s] = 0;
      for (let r = R - 1; r >= 0; r--) {
        const cell = cellAt(r, c), g = this.grid[cell];
        for (let s = 0; s < ln.S; s++) {
          let best = -Infinity;
          if (g !== EMP) { const ns = ln.tF[s]; if (ns >= 0) { const v = wF[cell] + arr[(r + 1) * ln.S + ns]; if (v > best) best = v; } }
          if (g !== FIL) { const ns = ln.tE[s]; if (ns >= 0) { const v = wE[cell] + arr[(r + 1) * ln.S + ns]; if (v > best) best = v; } }
          arr[r * ln.S + s] = best;
        }
      }
      return arr;
    });
    const initStates = new Uint8Array(C);
    for (let c = 0; c < C; c++) initStates[c] = colLines[c].s0;
    const ladd = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b)));
    let beam = [{ states: initStates, w: 0, alpha: 0, parent: -1, pat: null }];
    const allRows = [beam];
    const allTrans = [];
    const rowLimit = Math.min(R, maxRows);
    for (let r = 0; r < rowLimit; r++) {
      const rowLn = rowLines[r], S = rowLn.S;
      const nextMap = new Map();
      const rowTrans = [];
      for (let bi = 0; bi < beam.length; bi++) {
        const entry = beam[bi];
        const pats = this.rowPatterns(rowLn, entry.states, colLines, colSuf, r, cellAt, wF, wE, T, C);
        for (const p of pats) {
          const nw = entry.w + p.w;
          let hash = 2166136261;
          for (let c = 0; c < C; c++) hash = Math.imul(hash ^ p.ns[c], 16777619);
          hash >>>= 0;
          let bucket = nextMap.get(hash);
          let ex = null;
          if (bucket) {
            for (const cand of bucket) {
              let eq = true;
              for (let c = 0; c < C; c++) if (cand.states[c] !== p.ns[c]) { eq = false; break; }
              if (eq) { ex = cand; break; }
            }
          }
          if (!ex) {
            ex = { states: p.ns, w: nw, score: nw + p.heur, alpha: entry.alpha + p.w, parent: bi, pat: p.pat };
            if (bucket) bucket.push(ex); else nextMap.set(hash, [ex]);
          } else {
            ex.alpha = ladd(ex.alpha, entry.alpha + p.w);
            if (nw > ex.w) { ex.w = nw; ex.score = nw + p.heur; ex.parent = bi; ex.pat = p.pat; }
          }
          rowTrans.push({ p: bi, e: ex, pat: p.pat, pw: p.w });
        }
      }
      this.work += Math.floor((beam.length * C * S) / 400) + 200;
      if (this.work > this.budget) {
        this.outOfBudget = true;
        this.bandRowsDone = allRows.length - 1;
        return { solved: false, rowsDone: allRows.length - 1, beam: allRows[allRows.length - 1], allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
      }
      beam = [];
      for (const bucket of nextMap.values()) for (const e of bucket) beam.push(e);
      beam = this.selectBeam(beam, K, rnd);
      if (beam.length === 0) {
        this.bandRowsDone = allRows.length - 1;
        if (!rev && maxRows >= R) this.computeBandMarginals(allRows, allTrans, cellAt, colLines, false);
        return { solved: false, rowsDone: allRows.length - 1, beam: allRows[allRows.length - 1], allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
      }
      const keep = new Set(beam);
      allTrans.push(rowTrans.filter((t) => keep.has(t.e)));
      allRows.push(beam);
    }
    this.bandRowsDone = allRows.length - 1;
    if (rowLimit < R) {
      return { solved: false, rowsDone: rowLimit, beam, allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
    }
    let idx = -1;
    for (let i = 0; i < beam.length; i++) {
      let ok = true;
      for (let c = 0; c < C; c++) if (!colLines[c].accept[beam[i].states[c]]) { ok = false; break; }
      if (ok) { idx = i; break; }
    }
    if (idx < 0) {
      if (!rev) this.computeBandMarginals(allRows, allTrans, cellAt, colLines, true);
      return { solved: false, rowsDone: R, beam, allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
    }
    const sol = new Int8Array(this.N);
    for (let r = R - 1; r >= 0; r--) {
      const e = allRows[r + 1][idx];
      for (let c = 0; c < C; c++) sol[cellAt(r, c)] = e.pat[c] ? FIL : EMP;
      idx = e.parent;
    }
    const savedGrid = this.grid.slice();
    this.grid.set(sol);
    if (!this.verify()) {
      this.grid.set(savedGrid);
      if (!rev) this.computeBandMarginals(allRows, allTrans, cellAt, colLines, true);
      return { solved: false, rowsDone: R, beam, allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
    }
    this.solution = sol.slice();
    return { solved: true, rowsDone: R, beam, allRows, allTrans, cellAt, colLines, colLinesBase, R, C, dir, rev };
  }

  // Beam selection: top half by score, remainder sampled (Gumbel top-k)
  // proportional to exp(score/12) to preserve state diversity.
  selectBeam(entries, K, rnd) {
    entries.sort((a, b) => b.score - a.score);
    if (entries.length <= K) return entries;
    const half = K >> 1;
    const top = entries.slice(0, half);
    const rest = entries.slice(half);
    for (const e of rest) e.key = e.score / 12 - Math.log(-Math.log(rnd() + 1e-12));
    rest.sort((a, b) => b.key - a.key);
    return top.concat(rest.slice(0, K - half));
  }

  bandBeam(K, T, jitter, rnd, dir = 0) {
    return this.bandCore(K, T, jitter, rnd, dir, false, Infinity).solved;
  }

  bandDescriptor(clue, state, rev) {
    const m = clue.length;
    const autoClue = rev ? clue.slice().reverse() : clue;
    let off = 0, k = m, r = 0;
    for (let j = 0; j < m; j++) {
      if (state >= off && state <= off + autoClue[j]) { k = j; r = state - off; break; }
      off += autoClue[j] + 1;
    }
    if (!rev) {
      if (r === 0) return k * 128;
      if (r === clue[k]) return (k + 1) * 128;
      return k * 128 + r;
    }
    if (r === 0) return (m - k) * 128;
    const fk = m - 1 - k;
    if (r === clue[fk]) return fk * 128;
    return fk * 128 + (clue[fk] - r);
  }

  bandMeet(K, T, jitter, rnd, dir = 0) {
    const R0 = dir === 0 ? this.H : this.W;
    const maxRows = Math.ceil(R0 * 0.75);
    const top = this.bandCore(K, T, jitter, rnd, dir, false, maxRows);
    if (top.solved) return true;
    if (this.outOfBudget) return false;
    const bot = this.bandCore(K, T, jitter, rnd, dir, true, maxRows);
    if (bot.solved) return true;
    if (this.outOfBudget) return false;
    const R = top.R, C = top.C;
    const lo = Math.max(1, R - bot.rowsDone), hi = Math.min(R - 1, top.rowsDone);
    if (lo > hi) return this.bandGap(top, bot, rnd);
    let best = null;
    for (let meet = lo; meet <= hi; meet++) {
      const botBeam = bot.allRows[R - meet];
      const botMap = new Map();
      for (let bi = 0; bi < botBeam.length; bi++) {
        const e = botBeam[bi];
        const codes = new Array(C);
        for (let c = 0; c < C; c++) codes[c] = this.bandDescriptor(top.colLinesBase[c].clue, e.states[c], true);
        const key = String.fromCharCode(...codes);
        const ex = botMap.get(key);
        if (!ex || e.w > botBeam[ex].w) botMap.set(key, bi);
      }
      const topBeam = top.allRows[meet];
      for (let ti = 0; ti < topBeam.length; ti++) {
        const e = topBeam[ti];
        const codes = new Array(C);
        for (let c = 0; c < C; c++) codes[c] = this.bandDescriptor(top.colLinesBase[c].clue, e.states[c], false);
        const bi = botMap.get(String.fromCharCode(...codes));
        if (bi === undefined) continue;
        const score = e.w + botBeam[bi].w;
        if (!best || score > best.score) best = { score, meet, ti, bi };
      }
      this.work += Math.floor(((botBeam.length + topBeam.length) * C) / 4);
      if (this.work > this.budget) { this.outOfBudget = true; return false; }
    }
    if (!best) return this.bandGap(top, bot, rnd);
    const sol = new Int8Array(this.N);
    let idx = best.ti;
    for (let r = best.meet - 1; r >= 0; r--) {
      const e = top.allRows[r + 1][idx];
      for (let c = 0; c < C; c++) sol[top.cellAt(r, c)] = e.pat[c] ? FIL : EMP;
      idx = e.parent;
    }
    idx = best.bi;
    for (let r = R - best.meet - 1; r >= 0; r--) {
      const e = bot.allRows[r + 1][idx];
      for (let c = 0; c < C; c++) sol[bot.cellAt(r, c)] = e.pat[c] ? FIL : EMP;
      idx = e.parent;
    }
    const savedGrid = this.grid.slice();
    this.grid.set(sol);
    if (!this.verify()) { this.grid.set(savedGrid); return false; }
    this.solution = sol.slice();
    return true;
  }

  // Exact DFS over the uncovered middle band between the two beams.
  bandGap(top, bot, rnd) {
    const R = top.R, C = top.C, dir = top.dir;
    const bRows = bot.rowsDone;
    if (R - top.rowsDone - bRows > 30) return false;
    const W = this.W, H = this.H;
    const cellAt = top.cellAt;
    const rowLines = [], colLines = top.colLines;
    for (let r = 0; r < R; r++) rowLines.push(this.lines[dir === 0 ? r : H + r]);
    const wF = new Float64Array(this.N), wE = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) {
      const b = Math.min(0.97, Math.max(0.03, this.bel[i]));
      wF[i] = Math.log(b); wE[i] = Math.log(1 - b);
    }
    const botIdx = bot.allRows[bRows].map((e, i) => i).sort((x, y) => bot.allRows[bRows][y].w - bot.allRows[bRows][x].w).slice(0, 8);
    const aCands = [0, -2, -4, -7, -11, -16, -22].map((o) => top.rowsDone + o).filter((x) => x >= 1);
    for (const a of aCands) {
      const gap = R - a - bRows;
      if (gap < 1 || gap > 30) continue;
      for (const bi of botIdx) {
        if (this.outOfBudget) return false;
        const be = bot.allRows[bRows][bi];
        // target-directed column heuristic over the gap
        const gapColSuf = colLines.map((ln, c) => {
          const target = this.bandDescriptor(ln.clue, be.states[c], true);
          const arr = new Float64Array((R + 1) * ln.S).fill(-Infinity);
          for (let s = 0; s < ln.S; s++) if (this.bandDescriptor(ln.clue, s, false) === target) arr[(a + gap) * ln.S + s] = 0;
          for (let r = a + gap - 1; r >= a; r--) {
            const cell = cellAt(r, c), g = this.grid[cell];
            for (let s = 0; s < ln.S; s++) {
              let best = -Infinity;
              if (g !== EMP) { const ns = ln.tF[s]; if (ns >= 0) { const v = wF[cell] + arr[(r + 1) * ln.S + ns]; if (v > best) best = v; } }
              if (g !== FIL) { const ns = ln.tE[s]; if (ns >= 0) { const v = wE[cell] + arr[(r + 1) * ln.S + ns]; if (v > best) best = v; } }
              arr[r * ln.S + s] = best;
            }
          }
          return arr;
        });
        let beam = [];
        const topBeam = top.allRows[a];
        for (let i = 0; i < topBeam.length; i++) {
          const e = topBeam[i];
          let ok = true;
          for (let c = 0; c < C; c++) if (gapColSuf[c][a * colLines[c].S + e.states[c]] === -Infinity) { ok = false; break; }
          if (ok) beam.push({ states: e.states, w: e.w, parent: -1, pat: null, topIdx: i });
        }
        if (beam.length === 0) continue;
        const gapRows = [beam];
        let died = false;
        for (let r = a; r < a + gap; r++) {
          const nextMap = new Map();
          for (let bidx = 0; bidx < beam.length; bidx++) {
            const entry = beam[bidx];
            const pats = this.rowPatterns(rowLines[r], entry.states, colLines, gapColSuf, r, cellAt, wF, wE, 12, C);
            for (const p of pats) {
              const nw = entry.w + p.w;
              let hash = 2166136261;
              for (let c = 0; c < C; c++) hash = Math.imul(hash ^ p.ns[c], 16777619);
              hash >>>= 0;
              let bucket = nextMap.get(hash);
              let ex = null;
              if (bucket) {
                for (const cand of bucket) {
                  let eq = true;
                  for (let c = 0; c < C; c++) if (cand.states[c] !== p.ns[c]) { eq = false; break; }
                  if (eq) { ex = cand; break; }
                }
              }
              if (!ex) {
                ex = { states: p.ns, w: nw, score: nw + p.heur, parent: bidx, pat: p.pat, topIdx: entry.topIdx };
                if (bucket) bucket.push(ex); else nextMap.set(hash, [ex]);
              } else if (nw > ex.w) {
                ex.w = nw; ex.score = nw + p.heur; ex.parent = bidx; ex.pat = p.pat; ex.topIdx = entry.topIdx;
              }
            }
          }
          this.work += Math.floor((beam.length * C * rowLines[r].S) / 400) + 200;
          if (this.work > this.budget) { this.outOfBudget = true; return false; }
          beam = [];
          for (const bucket of nextMap.values()) for (const e of bucket) beam.push(e);
          beam = this.selectBeam(beam, 6000, rnd);
          if (beam.length === 0) { died = true; break; }
          gapRows.push(beam);
        }
        if (died) continue;
        let bestIdx = 0;
        for (let i = 1; i < beam.length; i++) if (beam[i].w > beam[bestIdx].w) bestIdx = i;
        const sol = new Int8Array(this.N);
        let idx = bestIdx;
        const gapPats = [];
        for (let r = a + gap - 1; r >= a; r--) {
          const e = gapRows[r - a + 1][idx];
          gapPats[r - a] = e.pat;
          idx = e.parent;
        }
        const ti = gapRows[0][idx].topIdx;
        idx = ti;
        for (let r = a - 1; r >= 0; r--) {
          const e = top.allRows[r + 1][idx];
          for (let c = 0; c < C; c++) sol[top.cellAt(r, c)] = e.pat[c] ? FIL : EMP;
          idx = e.parent;
        }
        for (let gi = 0; gi < gap; gi++) {
          for (let c = 0; c < C; c++) sol[cellAt(a + gi, c)] = gapPats[gi][c] ? FIL : EMP;
        }
        idx = bi;
        for (let r = bRows - 1; r >= 0; r--) {
          const e = bot.allRows[r + 1][idx];
          for (let c = 0; c < C; c++) sol[bot.cellAt(r, c)] = e.pat[c] ? FIL : EMP;
          idx = e.parent;
        }
        const savedGrid = this.grid.slice();
        this.grid.set(sol);
        if (!this.verify()) { this.grid.set(savedGrid); continue; }
        this.solution = sol.slice();
        return true;
      }
    }
    return false;
  }

  // Forward-backward marginals over the beam graph (for decimation).
  computeBandMarginals(allRows, allTrans, cellAt, colLines, completed) {
    const ladd = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b)));
    const lastRow = allRows.length - 1;
    const marg = new Float64Array(this.N).fill(-1);
    this.bandMarg = marg;
    this.bandRowsDone = lastRow;
    if (lastRow < 1) return;
    const C = colLines.length;
    // beta per entry, backward
    const betas = allRows.map((b) => new Float64Array(b.length).fill(-Infinity));
    const lastBeam = allRows[lastRow];
    for (let i = 0; i < lastBeam.length; i++) {
      if (!completed) { betas[lastRow][i] = 0; continue; }
      let ok = true;
      for (let c = 0; c < C; c++) if (!colLines[c].accept[lastBeam[i].states[c]]) { ok = false; break; }
      betas[lastRow][i] = ok ? 0 : -Infinity;
    }
    const idxOf = allRows.map((b) => { const m = new Map(); b.forEach((e, i) => m.set(e, i)); return m; });
    for (let r = lastRow - 1; r >= 0; r--) {
      const trans = allTrans[r] || [];
      for (const t of trans) {
        const ci = idxOf[r + 1].get(t.e);
        if (ci === undefined) continue;
        const b = betas[r + 1][ci];
        if (b === -Infinity) continue;
        betas[r][t.p] = ladd(betas[r][t.p], t.pw + b);
      }
    }
    // cell marginals
    for (let r = 0; r < lastRow; r++) {
      const trans = allTrans[r] || [];
      const fW = new Float64Array(C).fill(-Infinity), eW = new Float64Array(C).fill(-Infinity);
      for (const t of trans) {
        const ci = idxOf[r + 1].get(t.e);
        if (ci === undefined) continue;
        const b = betas[r + 1][ci];
        if (b === -Infinity) continue;
        const tot = allRows[r][t.p].alpha + t.pw + b;
        for (let c = 0; c < C; c++) {
          if (t.pat[c]) fW[c] = ladd(fW[c], tot); else eW[c] = ladd(eW[c], tot);
        }
      }
      for (let c = 0; c < C; c++) {
        if (fW[c] === -Infinity && eW[c] === -Infinity) continue;
        marg[cellAt(r, c)] = fW[c] === -Infinity ? 0 : eW[c] === -Infinity ? 1 : 1 / (1 + Math.exp(eW[c] - fW[c]));
      }
    }
    this.work += lastRow * 3000;
  }

  bandAttempt(rnd) {
    this.reset();
    const st = this.propagate(null);
    if (st === 1) { this.solution = this.grid.slice(); return true; }
    if (st === -1) return false;
    if (!this.runBP(45, 0.4, 0)) return false;
    const rcOf = () => {
      for (let i = 0; i < this.N; i++) this.lsGrid[i] = this.bel[i] >= 0.5 ? 1 : 0;
      let cst = 0;
      for (let li = 0; li < this.NL; li++) cst += this.lineCostDP(li);
      this.work += this.NL * 10;
      return cst;
    };
    let rc = rcOf();
    if (rc > 25) {
      const sR = this.msgR.slice(), sC = this.msgC.slice(), sB = this.bel.slice();
      if (this.runBP(45, 0.4, 0.7)) {
        const rc2 = rcOf();
        if (rc2 >= rc) { this.msgR.set(sR); this.msgC.set(sC); this.bel.set(sB); } else rc = rc2;
      } else { this.msgR.set(sR); this.msgC.set(sC); this.bel.set(sB); }
    }
    const dirs = this.W <= this.H ? [0, 1] : [1, 0];
    const meets = [
      { K: 2200, T: 8, jitter: 0 },
      { K: 3400, T: 10, jitter: 0.25 },
    ];
    for (const t of meets) {
      for (const d of dirs) {
        if (this.outOfBudget) return false;
        if (this.bandMeet(t.K, t.T, t.jitter, rnd, d)) return true;
      }
    }
    // beam + marginal decimation rounds as a last resort
    for (const d of dirs) {
      if (this.outOfBudget) return false;
      this.reset();
      const st3 = this.propagate(null);
      if (st3 === 1) { this.solution = this.grid.slice(); return true; }
      if (st3 === -1) return false;
      if (!this.runBP(45, 0.4, 0)) return false;
      for (let round = 0; round < 4; round++) {
        if (this.bandBeam(2200, 8, 0, rnd, d)) return true;
        if (this.outOfBudget) return false;
        const marg = this.bandMarg;
        if (!marg || this.bandRowsDone < 6) break;
        const cand = [];
        for (let i = 0; i < this.N; i++) {
          if (this.grid[i] !== UNK || marg[i] < 0) continue;
          if (marg[i] >= 0.999) cand.push([marg[i], i, FIL]);
          else if (marg[i] <= 0.001) cand.push([1 - marg[i], i, EMP]);
        }
        cand.sort((a, b) => b[0] - a[0]);
        const cells = [], vals = [];
        for (let i = 0; i < Math.min(600, cand.length); i++) { cells.push(cand[i][1]); vals.push(cand[i][2]); }
        if (cells.length === 0) break;
        const st2 = this.applyBatch(cells, vals, 0, cells.length);
        if (st2 === 1) { this.solution = this.grid.slice(); return true; }
        if (st2 === -1) break;
        if (this.outOfBudget) return false;
        if (!this.runBP(25, 0.4, 0)) break;
      }
    }
    return false;
  }

  solve(budgetCap) {
    const big = this.N > 2500;
    const attempts = big && budgetCap >= 1600000 ? [
      { kind: 'lns', share: 0.22, bpIters: 90, damp: 0.4, noise: 0.08, gmax: 0.6 },
      { kind: 'cdcl', share: 0.30 },
      { kind: 'band', share: 0.32 },
      { kind: 'lns', share: 0.16, bpIters: 90, damp: 0.5, noise: 0.14, gmax: 0.8 },
    ] : big ? [
      { kind: 'lns', share: 0.20, bpIters: 90, damp: 0.4, noise: 0.08, gmax: 0.6 },
      { kind: 'cdcl', share: 0.62 },
      { kind: 'lns', share: 0.18, bpIters: 90, damp: 0.5, noise: 0.14, gmax: 0.8 },
    ] : [
      { kind: 'lns', share: 0.52, bpIters: 90, damp: 0.4, noise: 0.08, gmax: 0.6 },
      { kind: 'cdcl', share: 0.28 },
      { kind: 'band', share: 0.20 },
    ];
    for (let ai = 0; ai < attempts.length; ai++) {
      if (this.work >= budgetCap) break;
      const A = attempts[ai];
      const rnd = rng((this.seed ^ Math.imul(ai + 1, 2654435761)) >>> 0);
      this.budget = Math.min(budgetCap, this.work + Math.floor(budgetCap * A.share));
      this.outOfBudget = false;
      let ok = false;
      if (A.kind === 'cdcl') {
        const attemptBudget = this.budget;
        for (let k = 0; k < 8 && !ok; k++) {
          this.budget = Math.min(attemptBudget, this.work + 95000);
          this.outOfBudget = false;
          ok = this.cdcl(rng((this.seed ^ Math.imul(k + 1, 2654435761)) >>> 0));
          if (this.work >= attemptBudget) break;
        }
        this.budget = attemptBudget;
      } else if (A.kind === 'lns') {
        ok = this.lns(rnd, A.bpIters, A.damp, A.noise, A.gmax);
      } else if (A.kind === 'band') {
        ok = this.bandAttempt(rnd);
      } else {
        this.reset();
        this.outOfBudget = false;
        A.P.rnd = rnd;
        ok = this.dfs(0, A.P);
      }
      if (ok && this.solution) {
        const sol = this.solution;
        this.grid.set(sol);
        if (this.verify()) return sol;
      }
    }
    return null;
  }

  fallback() {
    this.reset();
    this.budget = this.work + 300000; this.outOfBudget = false;
    this.propagate(null);
    this.runBP(60, 0.4, 0.6);
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) this.grid[i] = this.bel[i] >= 0.5 ? FIL : EMP;
    return this.grid.slice();
  }
}

function gridText(W, H, grid) {
  const rows = [];
  for (let y = 0; y < H; y++) {
    let r = '';
    for (let x = 0; x < W; x++) r += grid[y * W + x] === FIL ? '#' : '.';
    rows.push(r);
  }
  return rows.join('\n') + '\n';
}

const TOTAL_BUDGET = 2800000;

function main() {
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    return { id, text, p: parse(text) };
  });
  const order = [...puzzles].sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H);
  for (const q of order) q.base = 20000 + q.p.W * q.p.H * 55 + (q.p.W * q.p.H > 2500 ? 250000 : 0);
  let spent = 0;
  let remainingBase = order.reduce((s, q) => s + q.base, 0);
  const results = new Map();
  for (const q of order) {
    const cells = q.p.W * q.p.H;
    const remaining = TOTAL_BUDGET - spent;
    const cap = Math.min(remaining, Math.floor((remaining * q.base * 1.15) / remainingBase));
    let out = null;
    try {
      const solver = new Solver(q.p, q.text);
      const sol = solver.solve(cap);
      out = sol ?? solver.fallback();
      spent += solver.work;
      remainingBase -= q.base;
    } catch (e) {
      out = new Int8Array(cells).fill(EMP);
    }
    results.set(q.id, gridText(q.p.W, q.p.H, out));
  }
  for (const id of ids) {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), results.get(id));
  }
}
main();
