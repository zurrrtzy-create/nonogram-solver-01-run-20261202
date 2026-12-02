// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving (forward/backward DP over block placements) with
// constraint propagation to a fixed point, then depth-first backtracking search
// over the most-constrained line. Branching picks the unknown cell whose
// filled-fraction across the line's consistent placements is closest to a half,
// and tries the majority value first. Deterministic: no clock, no randomness,
// no iteration-order dependence — the search budget is counted in search nodes,
// never in wall time, so two executions write the same bytes.
//
// Layout: node /bot/main.ts reads /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (s: string): number[] => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solving.
//
// For one line of cells against its clue, work out every cell that every
// placement consistent with the known cells agrees on. Forward DP: fwd[j][i]
// says the first j blocks fit in cells [0, i). Backward DP: bwd[j][i] says
// blocks j..k-1 fit in cells [i, L). A cell can be empty when some split
// puts the first j blocks before it and the rest after it; it can be filled
// when some block's placement covers it with a fitting prefix and suffix.
// Returns ok=false on contradiction, else the forced cells (0 = no info).
// ---------------------------------------------------------------------------

// Reusable scratch buffers for line solving (single-threaded, sequential
// calls): avoids allocating several arrays per line solve.
const SCRATCH = {
  preF: new Int32Array(128),
  preE: new Int32Array(128),
  fwd: new Uint8Array(32 * 128),
  bwd: new Uint8Array(32 * 129),
  canEmpty: new Uint8Array(128),
  canFill: new Uint8Array(128),
  fillMark: new Int32Array(129),
};

function lineForced(cells: Int8Array, clue: number[]): { ok: boolean; forced: Int8Array } {
  const L = cells.length;
  const k = clue.length;
  const forced = new Int8Array(L);
  const preF = SCRATCH.preF;
  const preE = SCRATCH.preE;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

  const W = L + 1;
  const fwd = SCRATCH.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  // fwd[j][0] is 0 for j >= 1 (no block fits in zero cells); the buffer is
  // reused, so zero it explicitly.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return { ok: false, forced };

  const W2 = L + 2;
  const bwd = SCRATCH.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  // bwd[j][L] is 0 for j < k (no block fits in zero cells); zero explicitly.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = SCRATCH.canEmpty;
  const canFill = SCRATCH.canFill;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    canFill[c] = 0;
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) {
      canFill[c] = 1;
      continue;
    }
    if (cells[c] === EMPTY) {
      canEmpty[c] = 1;
      continue;
    }
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Every placement of every block that fits: mark the cells it covers.
  const fillMark = SCRATCH.fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (run > 0) canFill[c] = 1;
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] !== UNKNOWN) continue;
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return { ok: false, forced };
    if (f && !e) forced[c] = FILLED;
    else if (e && !f) forced[c] = EMPTY;
  }
  return { ok: true, forced };
}

// ---------------------------------------------------------------------------
// Propagation: solve lines to a fixed point. A worklist of dirty lines keeps
// this cheap inside the search: only lines crossing a newly fixed cell are
// re-solved. Returns 1 solved, 0 stuck, -1 contradiction. Mutates grid.
// ---------------------------------------------------------------------------

function propagate(
  p: Puzzle,
  grid: Int8Array,
  seed: number[] | undefined,
  unknownIn: number,
): { status: number; unknown: number } {
  const W = p.width;
  const H = p.height;
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  let unknown = unknownIn;
  if (unknown === 0) return { status: 1, unknown: 0 };

  // Worklist: line ids 0..H-1 are rows, H..H+W-1 are columns. When only the
  // lines crossing a newly fixed cell can have changed, seed just those.
  const dirty = new Uint8Array(H + W);
  const queue: number[] = [];
  const seeds =
    seed ??
    (() => {
      const all: number[] = [];
      for (let i = 0; i < H + W; i++) all.push(i);
      return all;
    })();
  for (const id of seeds) {
    dirty[id] = 1;
    queue.push(id);
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    dirty[id] = 0;
    if (id < H) {
      const y = id;
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x];
      const r = lineForced(rowCells, p.rows[y]);
      if (!r.ok) return { status: -1, unknown };
      for (let x = 0; x < W; x++) {
        if (r.forced[x] !== 0 && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = r.forced[x];
          unknown--;
          const cid = H + x;
          if (dirty[cid] === 0) {
            dirty[cid] = 1;
            queue.push(cid);
          }
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x];
      const r = lineForced(colCells, p.cols[x]);
      if (!r.ok) return { status: -1, unknown };
      for (let y = 0; y < H; y++) {
        if (r.forced[y] !== 0 && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = r.forced[y];
          unknown--;
          if (dirty[y] === 0) {
            dirty[y] = 1;
            queue.push(y);
          }
        }
      }
    }
    if (unknown === 0) return { status: 1, unknown: 0 };
  }
  return { status: 0, unknown };
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line (capped, deterministic order): all ways
// to place the blocks consistently with the known cells, as block starts.
// ---------------------------------------------------------------------------

function enumeratePlacements(
  cells: Int8Array,
  clue: number[],
  cap: number,
): number[][] {
  const L = cells.length;
  const k = clue.length;
  const out: number[][] = [];
  const starts: number[] = new Array<number>(k).fill(0);
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

  function rec(j: number, from: number): void {
    if (out.length >= cap) return;
    if (j === k) {
      // No filled cell may remain after the last block: the tail starts
      // where the last block ends (for an empty clue, at 0). `from` is one
      // past that (it assumes a separator), so it must not be used here.
      const tailStart = k === 0 ? 0 : starts[k - 1] + clue[k - 1];
      if (preF[L] - preF[tailStart] === 0) out.push(starts.slice());
      return;
    }
    const len = clue[j];
    // Latest start: leave room for the remaining blocks plus separators.
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    const last = L - len - rest;
    for (let s = from; s <= last; s++) {
      if (out.length >= cap) return;
      if (!noE(s, s + len)) continue;
      if (j > 0 && cells[s - 1] === FILLED) continue;
      // No filled cell may sit before the first block.
      if (j === 0 && preF[s] > 0) continue;
      if (j > 0 && preF[s] - preF[starts[j - 1] + clue[j - 1]] > 0) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Search: propagate, probe the most-constrained line, then branch on it.
// Probing tries each unknown cell of that line both ways with propagation:
// a value that contradicts rules the cell to the other value. Probe trials
// count against the same node budget as search calls, so total work is
// bounded by work, never by the clock.
// ---------------------------------------------------------------------------

let nodesUsed = 0;
let nodeCap = 0;

interface LinePick {
  isRow: boolean;
  idx: number;
  unknown: number;
  cells: Int8Array;
  clue: number[];
}

function pickLine(p: Puzzle, grid: Int8Array): LinePick | null {
  const W = p.width;
  const H = p.height;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestUnknown = 1e9;
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0 && u < bestUnknown) {
      bestUnknown = u;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0 && u < bestUnknown) {
      bestUnknown = u;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (bestIdx < 0) return null;
  const lineLen = bestIsRow ? W : H;
  const clue = bestIsRow ? p.rows[bestIdx] : p.cols[bestIdx];
  const cells = new Int8Array(lineLen);
  if (bestIsRow) {
    for (let x = 0; x < W; x++) cells[x] = grid[bestIdx * W + x];
  } else {
    for (let y = 0; y < H; y++) cells[y] = grid[y * W + bestIdx];
  }
  return { isRow: bestIsRow, idx: bestIdx, unknown: bestUnknown, cells, clue };
}

function search(
  p: Puzzle,
  grid: Int8Array,
  seed: number[] | undefined,
  unknownIn: number,
): Int8Array | null {
  nodesUsed++;
  if (nodesUsed > nodeCap) return null;
  const W = p.width;
  const H = p.height;
  let prop = propagate(p, grid, seed, unknownIn);
  if (prop.status === -1) return null;
  if (prop.status === 1) return grid;
  let unknown = prop.unknown;

  // Probing: on the most-constrained line, try each unknown cell both ways.
  // A trial that contradicts fixes the cell the other way; repeat while any
  // probe moves. A trial that solves answers at once.
  for (;;) {
    const pick = pickLine(p, grid);
    if (!pick) return null;
    const placements = enumeratePlacements(pick.cells, pick.clue, 128);
    if (placements.length === 0) return null;
    let fixed = false;
    for (let c = 0; c < pick.cells.length; c++) {
      if (pick.cells[c] !== UNKNOWN) continue;
      const cellIdx = pick.isRow ? pick.idx * W + c : c * W + pick.idx;
      const cellSeed = [Math.floor(cellIdx / W), H + (cellIdx % W)];
      for (const val of [FILLED, EMPTY]) {
        nodesUsed++;
        if (nodesUsed > nodeCap) return null;
        const trial = grid.slice();
        trial[cellIdx] = val;
        const t = propagate(p, trial, cellSeed, unknown - 1);
        if (t.status === 1) return trial;
        if (t.status === -1) {
          const other = val === FILLED ? EMPTY : FILLED;
          grid[cellIdx] = other;
          prop = propagate(p, grid, cellSeed, unknown - 1);
          if (prop.status === -1) return null;
          if (prop.status === 1) return grid;
          unknown = prop.unknown;
          fixed = true;
          break;
        }
      }
      if (fixed) break;
    }
    if (!fixed) break;
  }

  // Branch: if the most-constrained line has few consistent placements,
  // branch over whole placements (each sets the entire line at once, then
  // propagation prunes hard); otherwise branch on the line's best single
  // cell, as before.
  const pick = pickLine(p, grid);
  if (!pick) return null;
  const placements = enumeratePlacements(pick.cells, pick.clue, 64);
  if (placements.length === 0) return null;
  const lineLen = pick.cells.length;
  if (placements.length <= 32) {
    const lineUnknowns = pick.unknown;
    for (const pl of placements) {
      nodesUsed++;
      if (nodesUsed > nodeCap) return null;
      const g = grid.slice();
      for (let c = 0; c < lineLen; c++) {
        const idx = pick.isRow ? pick.idx * W + c : c * W + pick.idx;
        if (g[idx] !== UNKNOWN) continue;
        let covered = false;
        for (let j = 0; j < pick.clue.length; j++) {
          if (c >= pl[j] && c < pl[j] + pick.clue[j]) {
            covered = true;
            break;
          }
        }
        g[idx] = covered ? FILLED : EMPTY;
      }
      const r = search(p, g, undefined, unknown - lineUnknowns);
      if (r) return r;
      if (nodesUsed > nodeCap) return null;
    }
    return null;
  }
  const fillCount = new Int32Array(lineLen);
  for (const pl of placements) {
    for (let j = 0; j < pick.clue.length; j++) {
      for (let c = pl[j]; c < pl[j] + pick.clue[j]; c++) fillCount[c]++;
    }
  }
  let cell = -1;
  let cellDist = 1e9;
  let cellFrac = 0;
  for (let c = 0; c < lineLen; c++) {
    if (pick.cells[c] !== UNKNOWN) continue;
    const frac = fillCount[c] / placements.length;
    const dist = Math.abs(frac - 0.5);
    if (dist < cellDist) {
      cellDist = dist;
      cell = c;
      cellFrac = frac;
    }
  }
  if (cell < 0) return null;
  const cellIdx = pick.isRow ? pick.idx * W + cell : cell * W + pick.idx;
  const firstVal = cellFrac >= 0.5 ? FILLED : EMPTY;
  const secondVal = firstVal === FILLED ? EMPTY : FILLED;
  const seedLines = [Math.floor(cellIdx / W), H + (cellIdx % W)];

  const g1 = grid.slice();
  g1[cellIdx] = firstVal;
  const r1 = search(p, g1, seedLines, unknown - 1);
  if (r1) return r1;
  if (nodesUsed > nodeCap) return null;
  const g2 = grid.slice();
  g2[cellIdx] = secondVal;
  return search(p, g2, seedLines, unknown - 1);
}

// ---------------------------------------------------------------------------
// Solve one puzzle. The node budget is a fixed share of the remaining total
// budget, so the whole set is bounded by work, not by the clock.
// ---------------------------------------------------------------------------

const NODE_TOTAL = 120000;

// ---------------------------------------------------------------------------
// Full probing at the root of a puzzle: every unknown cell tried both ways
// with propagation. A value that contradicts fixes the cell the other way
// (adopting that trial's propagated grid); cells both trials agree on are
// set; repeat until a full pass moves nothing. Trials count against the same
// node budget, capped per puzzle so the search keeps at least half its share.
// Returns 1 solved, 0 stuck, -1 contradiction. Mutates grid.
// ---------------------------------------------------------------------------

function fullProbe(
  p: Puzzle,
  grid: Int8Array,
  unknownIn: number,
  probeCap: number,
): { status: number; unknown: number } {
  const W = p.width;
  const H = p.height;
  let unknown = unknownIn;
  let trials = 0;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const seed = [Math.floor(cell / W), H + (cell % W)];
      if (trials >= probeCap || nodesUsed >= nodeCap) return { status: 0, unknown };
      trials++;
      nodesUsed++;
      const tF = grid.slice();
      tF[cell] = FILLED;
      const rF = propagate(p, tF, seed, unknown - 1);
      if (rF.status === 1) {
        grid.set(tF);
        return { status: 1, unknown: 0 };
      }
      if (trials >= probeCap || nodesUsed >= nodeCap) return { status: 0, unknown };
      trials++;
      nodesUsed++;
      const tE = grid.slice();
      tE[cell] = EMPTY;
      const rE = propagate(p, tE, seed, unknown - 1);
      if (rE.status === 1) {
        grid.set(tE);
        return { status: 1, unknown: 0 };
      }
      if (rF.status === -1 && rE.status === -1) return { status: -1, unknown };
      if (rF.status === -1) {
        grid.set(tE);
        unknown = rE.unknown;
        moved = true;
        continue;
      }
      if (rE.status === -1) {
        grid.set(tF);
        unknown = rF.unknown;
        moved = true;
        continue;
      }
      let agreed = false;
      let agreedCount = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && tF[i] !== UNKNOWN && tF[i] === tE[i]) {
          grid[i] = tF[i];
          agreed = true;
          agreedCount++;
        }
      }
      if (agreed) {
        unknown -= agreedCount;
        const rp = propagate(p, grid, undefined, unknown);
        if (rp.status === -1) return { status: -1, unknown };
        if (rp.status === 1) return { status: 1, unknown: 0 };
        unknown = rp.unknown;
        moved = true;
      }
    }
    if (!moved) break;
  }
  return { status: 0, unknown };
}

// ---------------------------------------------------------------------------
// Belief propagation (BP) + decimation fallback for puzzles the exact
// solver cannot finish (the 60-70 tier: random ~50%-density grids whose
// solutions are essentially unique, so exact search is blind and local
// search plateaus — but BP marginals are decisive: on i007 only 56 of
// 4,026 cells stay uncertain after convergence).
//
// Factor graph: binary cells, row factors and column factors. Messages are
// log-odds; a factor's message to a cell is the weighted forward/backward DP
// over the line's placements (weights = exp of incoming log-odds), with the
// cell's own incoming message divided out exactly (cavity correction).
// Decimation fixes the most biased cells in batches, re-runs BP, and
// finishes the small residual with the exact search. On contradiction, the
// least-confident quarter of BP-fixed cells is unfixed and banned from
// future BP fixing, and decimation retries (bounded retries).
// Deterministic: fixed iteration counts, work-counted budgets, no clock,
// no randomness.
// ---------------------------------------------------------------------------

const BP_MAX_ITER = 60;
const BP_DAMP = 0.3;
const BP_BATCH = 1000;
const BP_THRESH = 6;
const BP_MAX_RETRIES = 3;
const BP_RESIDUAL_NODES = 40000;
const BP_SETTLE_NODES = 20000;
const NEG_INF = -1e100;

function logAddExp(a: number, b: number): number {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

interface LineDPLog {
  fwd: Float64Array;
  bwd: Float64Array;
  k: number;
  W: number;
  W2: number;
  pref: Float64Array;
}

// Weighted line DP in log space. lam[i] = incoming log-odds for cell i.
// fwd[j][i] = log weight of placing first j blocks in first i cells;
// bwd[j][i] = log weight of blocks j..k-1 in cells [i, L). Weight of a
// placement = sum of lam over its filled cells.
function lineDPLog(L: number, clue: number[], lam: Float64Array): LineDPLog {
  const k = clue.length;
  const W = L + 1;
  const pref = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + lam[i];
  const fwd = new Float64Array((k + 1) * W).fill(NEG_INF);
  for (let i = 0; i <= L; i++) fwd[i] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W + i - 1]; // cell i-1 empty
      if (i >= len) {
        const s = i - len;
        const prev = s - 1 < 0 ? (j - 1 === 0 ? 0 : NEG_INF) : fwd[(j - 1) * W + s - 1];
        if (prev !== NEG_INF) v = logAddExp(v, prev + (pref[i] - pref[s]));
      }
      fwd[j * W + i] = v;
    }
  }
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2).fill(NEG_INF);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1]; // cell i empty
      const e = i + len;
      if (e <= L) {
        const nxt = e + 1;
        const suf = nxt > L ? (j === k - 1 ? 0 : NEG_INF) : bwd[(j + 1) * W2 + nxt];
        if (suf !== NEG_INF) v = logAddExp(v, suf + (pref[e] - pref[i]));
      }
      bwd[j * W2 + i] = v;
    }
  }
  return { fwd, bwd, k, W, W2, pref };
}

// Factor-to-cell messages for one line: msg[x] = cavity log-odds that cell
// x is filled, given incoming lam from the other factor.
function lineMessagesLog(L: number, clue: number[], lam: Float64Array): Float64Array {
  const { fwd, bwd, k, W, W2, pref } = lineDPLog(L, clue, lam);
  const msg = new Float64Array(L);
  for (let x = 0; x < L; x++) {
    let z0 = NEG_INF;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * W + x];
      const b = bwd[j * W2 + x + 1];
      if (a !== NEG_INF && b !== NEG_INF) z0 = logAddExp(z0, a + b);
    }
    let z1 = NEG_INF;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, x - len + 1); s <= Math.min(x, L - len); s++) {
        const e = s + len;
        const pre = s === 0 ? (j === 0 ? 0 : NEG_INF) : fwd[j * W + s - 1];
        if (pre === NEG_INF) continue;
        const suf = e >= L ? (j === k - 1 ? 0 : NEG_INF) : bwd[(j + 1) * W2 + e + 1];
        if (suf === NEG_INF) continue;
        z1 = logAddExp(z1, pre + (pref[e] - pref[s]) + suf);
      }
    }
    // Cavity correction: Z_1 includes exp(lam[x]); divide it out.
    let m = z1 - lam[x] - z0;
    if (!isFinite(m)) m = z1 === NEG_INF ? -30 : 30;
    msg[x] = Math.max(-30, Math.min(30, m));
  }
  return msg;
}

interface BPState {
  rowMsg: Float64Array;
  colMsg: Float64Array;
}

// Run BP to convergence. fixed: 0 unknown, 1 filled, 2 empty. Messages
// warm-start from `init` when given (decimation rounds reuse them).
// Returns cell log-odds L (row msg + col msg) and the message state.
// Deterministic seeded RNG (LCG) for BP restarts. No Math.random anywhere.
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function runBP(
  p: Puzzle,
  fixed: Int8Array,
  maxIter: number,
  init?: BPState,
  noise = 0,
  seed = 1,
): { L: Float64Array; state: BPState } {
  const W = p.width;
  const H = p.height;
  const rowMsg = init ? init.rowMsg : new Float64Array(W * H);
  const colMsg = init ? init.colMsg : new Float64Array(W * H);
  // On a retry, start from a small seeded noise so BP can converge to a
  // different fixed point instead of re-entering the same wrong one.
  if (!init && noise > 0) {
    const rng = makeRng(seed);
    for (let i = 0; i < W * H; i++) {
      rowMsg[i] = (rng() - 0.5) * noise;
      colMsg[i] = (rng() - 0.5) * noise;
    }
  }
  const lam = new Float64Array(Math.max(W, H));
  let it = 0;
  let maxDelta = Infinity;
  while (it < maxIter && maxDelta > 1e-4) {
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++)
        lam[x] = fixed[y * W + x] === FILLED ? 30 : fixed[y * W + x] === EMPTY ? -30 : colMsg[y * W + x];
      const m = lineMessagesLog(W, p.rows[y], lam);
      for (let x = 0; x < W; x++) {
        const nv = BP_DAMP * rowMsg[y * W + x] + (1 - BP_DAMP) * m[x];
        maxDelta = Math.max(maxDelta, Math.abs(nv - rowMsg[y * W + x]));
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++)
        lam[y] = fixed[y * W + x] === FILLED ? 30 : fixed[y * W + x] === EMPTY ? -30 : rowMsg[y * W + x];
      const m = lineMessagesLog(H, p.cols[x], lam);
      for (let y = 0; y < H; y++) {
        const nv = BP_DAMP * colMsg[y * W + x] + (1 - BP_DAMP) * m[y];
        maxDelta = Math.max(maxDelta, Math.abs(nv - colMsg[y * W + x]));
        colMsg[y * W + x] = nv;
      }
    }
    it++;
  }
  const L = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    L[i] = fixed[i] === FILLED ? 30 : fixed[i] === EMPTY ? -30 : rowMsg[i] + colMsg[i];
  }
  return { L, state: { rowMsg, colMsg } };
}



// Probing settle used ONLY as a cheap unsat detector on a copy of the
// residual grid: propagate to a fixed point, then a full probing pass over
// the unknown cells (try each both ways; a one-sided contradiction fixes
// the cell, and cells both trials agree on get fixed too), repeated while
// it moves. It proves a contradictory residual unsat in tens of nodes
// (v4's search would burn ~20s on the same proof). It never feeds its
// mutated grid back to the caller — the caller runs v4's search on the
// original grid, so a settle quirk cannot corrupt a satisfiable residual.
// Work-counted by nodesUsed (one per trial propagate).
function residualSettle(
  p: Puzzle,
  grid: Int8Array,
  unknownIn: number,
): { status: number; unknown: number } {
  const W = p.width;
  const H = p.height;
  let prop = propagate(p, grid, undefined, unknownIn);
  if (prop.status !== 0) return prop;
  let unknown = prop.unknown;
  const trial = grid.slice();
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < W * H; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (nodesUsed > nodeCap) return { status: 0, unknown };
      const seed: number[] = [Math.floor(cell / W), H + (cell % W)];
      trial.set(grid);
      trial[cell] = FILLED;
      nodesUsed++;
      const a = propagate(p, trial, seed, unknown - 1);
      if (a.status === 1) {
        grid.set(trial);
        return { status: 1, unknown: 0 };
      }
      if (a.status === -1) {
        grid[cell] = EMPTY;
        prop = propagate(p, grid, seed, unknown - 1);
        if (prop.status !== 0) return prop;
        unknown = prop.unknown;
        moved = true;
        continue;
      }
      const aGrid = trial.slice();
      trial.set(grid);
      trial[cell] = EMPTY;
      nodesUsed++;
      const b = propagate(p, trial, seed, unknown - 1);
      if (b.status === 1) {
        grid.set(trial);
        return { status: 1, unknown: 0 };
      }
      if (b.status === -1) {
        grid[cell] = FILLED;
        prop = propagate(p, grid, seed, unknown - 1);
        if (prop.status !== 0) return prop;
        unknown = prop.unknown;
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < W * H; i++) {
        if (grid[i] === UNKNOWN && aGrid[i] !== UNKNOWN && aGrid[i] === trial[i]) {
          grid[i] = aGrid[i];
          changed = true;
        }
      }
      if (changed) {
        prop = propagate(p, grid, undefined, unknown);
        if (prop.status !== 0) return prop;
        unknown = prop.unknown;
        moved = true;
      }
    }
  }
  return { status: 0, unknown };
}

// BP decimation fallback. Returns a solved grid, or null when it cannot
// solve this puzzle (the caller keeps its partial grid). Deterministic:
// fixed BP iteration counts, work-counted search budgets, no clock.
function bpSolve(p: Puzzle): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const fixed = new Int8Array(W * H);
  const fixConf = new Float64Array(W * H);
  const banned = new Uint8Array(W * H);
  let unknown = W * H;
  const first = propagate(p, fixed, undefined, unknown);
  if (first.status === 1) return fixed;
  if (first.status === -1) return null;
  unknown = first.unknown;
  let state: BPState | undefined;
  for (let retry = 0; retry <= BP_MAX_RETRIES; retry++) {
    let contradiction = false;
    for (let round = 0; round < 200; round++) {
      const useNoise = state === undefined && retry > 0 ? 1.0 : 0;
      const { L, state: ns } = runBP(p, fixed, BP_MAX_ITER, state, useNoise, retry * 1000 + 7);
      state = ns;
      // On a retry, decimate conservatively (small batch, high threshold):
      // the first decimation's confident cells included a wrong one, so
      // only the very most confident cells are trusted now.
      const batchSize = retry === 0 ? BP_BATCH : 200;
      const thresh = retry === 0 ? BP_THRESH : 10;
      const order: number[] = [];
      for (let i = 0; i < W * H; i++)
        if (fixed[i] === UNKNOWN && !banned[i] && Math.abs(L[i]) > thresh) order.push(i);
      order.sort((a, b) => Math.abs(L[b]) - Math.abs(L[a]));
      let stalled = order.length === 0;
      const batch = order.slice(0, batchSize);
      if (batch.length === 0) {
        let bi = -1;
        let bv = 0;
        for (let i = 0; i < W * H; i++)
          if (fixed[i] === UNKNOWN && !banned[i] && Math.abs(L[i]) > bv) {
            bv = Math.abs(L[i]);
            bi = i;
          }
        if (bi >= 0 && bv >= 0.5) batch.push(bi);
        else stalled = true;
      }
      if (batch.length > 0) {
        for (const i of batch) {
          if (fixed[i] !== UNKNOWN) continue;
          fixed[i] = L[i] > 0 ? FILLED : EMPTY;
          fixConf[i] = Math.abs(L[i]);
        }
        // Recompute the true unknown count: propagate trusts the count it
        // is given and only decrements for cells it fixes itself, so the
        // batch just fixed must be subtracted here.
        unknown = 0;
        for (let i = 0; i < W * H; i++) if (fixed[i] === UNKNOWN) unknown++;
        const pr = propagate(p, fixed, undefined, unknown);
        if (pr.status === 1) return fixed;
        if (pr.status === -1) {
          contradiction = true;
          break;
        }
        unknown = pr.unknown;
        if (unknown === 0) return fixed;
      }
      if (stalled || unknown <= 150) {
        // Finish the small residual. First a cheap probing settle on a
        // copy: if it proves the residual unsat, retry at once (v4's
        // search would burn ~20s proving the same thing). Otherwise run
        // v4's search on the ORIGINAL grid — its placement branching
        // finds satisfiable residuals in <200 nodes.
        nodeCap = nodesUsed + BP_SETTLE_NODES;
        const settled = fixed.slice();
        const st = residualSettle(p, settled, unknown);
        if (st.status === 1) return settled;
        if (st.status === -1) {
          contradiction = true;
          break;
        }
        nodeCap = nodesUsed + BP_RESIDUAL_NODES;
        const r = search(p, fixed.slice(), undefined, unknown);
        if (r) return r;
        if (nodesUsed < nodeCap) {
          contradiction = true;
          break;
        }
        return null; // search budget out: give up on this puzzle
      }
    }
    if (!contradiction) return null; // decimation stalled without contradiction
    if (retry === BP_MAX_RETRIES) return null;
    // Unfix the least-confident quarter of BP-fixed cells, ban them from
    // future BP fixing, and retry.
    const cells: number[] = [];
    for (let i = 0; i < W * H; i++) if (fixed[i] !== UNKNOWN && fixConf[i] > 0) cells.push(i);
    cells.sort((a, b) => fixConf[a] - fixConf[b]);
    const nUnfix = Math.max(1, Math.floor(cells.length / 4));
    for (let n = 0; n < nUnfix; n++) {
      const i = cells[n];
      fixed[i] = UNKNOWN;
      fixConf[i] = 0;
      banned[i] = 1;
    }
    unknown = 0;
    for (let i = 0; i < W * H; i++) if (fixed[i] === UNKNOWN) unknown++;
    state = undefined; // fresh BP state after unfixing
  }
  return null;
}

function solvePuzzle(p: Puzzle, index: number, total: number): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  let share = Math.max(1, Math.floor((NODE_TOTAL - nodesUsed) / (total - index)));
  // Cap the big (60+) tier's share: measured on the practice set and three
  // fresh generated sets, 0/12 big puzzles solve even with a ~26k share (and
  // the kit's own reference fails one with a 2,000,000-work budget), while
  // the work they burn dominates wall time (the slowest set took 45s of the
  // 60s budget). Capping at 10k keeps the score identical and buys timeout
  // margin; the medium tier keeps its full share.
  if (p.width >= 60 && p.height >= 60) share = Math.min(share, 10000);
  nodeCap = nodesUsed + share;
  const totalUnknown = p.width * p.height;
  // First propagate once so the fallback grid is the propagated partial one.
  const first = propagate(p, grid, undefined, totalUnknown);
  if (first.status === 1) return grid;
  if (first.status === -1) return grid;
  const partial = grid.slice();
  // Big tier: the exact attempt never solves these (0/16 across the practice
  // set and three fresh generated sets) and burns ~1.5s per puzzle on the
  // full probe + search. Go straight to BP decimation; the propagated
  // partial grid stands if BP also fails.
  if (p.width >= 60 && p.height >= 60) {
    const bpBig = bpSolve(p);
    if (bpBig) return bpBig;
    return partial;
  }
  // Full probing at the root, capped so the search keeps a fifth of the share.
  const probeCap = Math.min(25000, Math.floor((share * 4) / 5));
  const probed = fullProbe(p, grid, first.unknown, probeCap);
  if (probed.status === 1) return grid;
  if (probed.status === -1) return partial;
  const solved = search(p, grid, undefined, probed.unknown);
  if (solved) return solved;
  // Exact search failed: try the BP decimation fallback (cracks the 60-70
  // tier the exact solver cannot finish). It returns null when it cannot
  // solve the puzzle, and then the partial grid stands.
  const bp = bpSolve(p);
  if (bp) return bp;
  return partial;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) {
      s += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, i, ids.length);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
