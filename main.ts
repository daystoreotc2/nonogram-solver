// Nonogram solver (original work): exact line solving by forward/backward
// placement DP, propagated to a fixed point; probing; depth-first search.
// Budgets are counted work (line solves), never wall-clock time, so two runs
// write the same bytes. puzzle.txt: "<w> <h>", then row clues, then column
// clues ("0" for an empty line). solution.txt: '#' filled, '.' empty, one row
// per line; an unsolved puzzle is answered with its partial grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** The clues puzzle.txt holds: {width, height, rows, cols}. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

/** A line's block lengths, from its cells (FILLED or not). */
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/**
 * Exact line solver by forward/backward placement DP.
 *
 * solve(line, clue, out): `line` is an Int8Array of 0/1/2 cells, `clue` the block
 * lengths. Writes into `out` the cells every placement of the blocks agrees
 * on (UNKNOWN where placements disagree) and returns true, or returns false
 * when no placement fits the known cells. Scratch buffers are reused across
 * calls; the caller must not interleave calls on one LineSolver.
 */
class LineSolver {
  constructor(maxLen, maxBlocks) {
    const W = maxLen + 1;
    const H = maxBlocks + 1;
    this.F = new Uint8Array(H * W); // F[j][i]: first j blocks fit in [0, i)
    this.B = new Uint8Array(H * W); // B[j][i]: blocks j.. fit in [i, L)
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }

  _prefix(line, L) {
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
  }
  _noEmpty(a, b) {
    return this.emptyBefore[b] - this.emptyBefore[a] === 0;
  }
  _noFilled(a, b) {
    return this.filledBefore[b] - this.filledBefore[a] === 0;
  }

  // Forward/backward feasibility tables for (line, clue); false when infeasible.
  _tables(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const F = this.F;
    const B = this.B;
    this._prefix(line, L);
    for (let i = 0; i <= L; i++) F[i] = this._noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      F[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (F[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && this._noEmpty(s, i)) {
            if (s === 0) {
              if (j === 1) ok = 1;
            } else if (line[s - 1] !== FILLED && F[prev + s - 1] === 1) ok = 1;
          }
        }
        F[base + i] = ok;
      }
    }
    if (F[k * W + L] !== 1) return false;
    for (let i = 0; i <= L; i++) B[k * W + i] = this._noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      B[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && B[base + i + 1] === 1) ok = 1;
        else {
          const e = i + len;
          if (e <= L && this._noEmpty(i, e)) {
            if (e === L) {
              if (j === k - 1) ok = 1;
            } else if (line[e] !== FILLED && B[next + e + 1] === 1) ok = 1;
          }
        }
        B[base + i] = ok;
      }
    }
    return true;
  }

  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    if (!this._tables(line, clue)) return false;
    const F = this.F;
    const B = this.B;
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (F[j * W + c] === 1 && B[j * W + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!this._noEmpty(s, s + len)) continue;
        const left = s === 0 ? (j === 0 ? 1 : 0) : line[s - 1] !== FILLED && F[j * W + s - 1] === 1 ? 1 : 0;
        if (!left) continue;
        const e = s + len;
        const right = e === L ? (j === k - 1 ? 1 : 0) : line[e] !== FILLED && B[(j + 1) * W + e + 1] === 1 ? 1 : 0;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

/** Grid solver for one puzzle: propagation, probing, depth-first search. */
class Solver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    const maxLen = Math.max(this.W, this.H);
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(maxLen, maxBlocks);
    this.lineBuf = new Int8Array(maxLen);
    this.outBuf = new Int8Array(maxLen);
    this.work = 0; // line solves spent
    this.limit = Infinity; // work cap for the current phase
  }

  // Propagate to a fixed point on `grid` (in place). dirtyRows/dirtyCols limit
  // the first pass (null = all dirty).
  propagate(grid, dirtyRows = null, dirtyCols = null) {
    const { W, H } = this;
    const { rows, cols } = this.p;
    const ls = this.ls;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.lineBuf[x] = grid[y * W + x];
          if (grid[y * W + x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.limit) return 'budget';
        if (!ls.solve(this.lineBuf.subarray(0, W), rows[y], this.outBuf.subarray(0, W))) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.outBuf[x] !== this.lineBuf[x] && this.outBuf[x] !== UNKNOWN) {
            grid[y * W + x] = this.outBuf[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.lineBuf[y] = grid[y * W + x];
          if (grid[y * W + x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.limit) return 'budget';
        if (!ls.solve(this.lineBuf.subarray(0, H), cols[x], this.outBuf.subarray(0, H))) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.outBuf[y] !== this.lineBuf[y] && this.outBuf[y] !== UNKNOWN) {
            grid[y * W + x] = this.outBuf[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  // First unknown cell of the line with the fewest unknown cells, or -1.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Probing on `grid` (in place, at a fixed point): each unknown cell tried
  // both ways with propagation; a contradicting value is ruled out, and cells
  // both trials agree on are set. Passes repeat until nothing moves.
  probe(grid, maxTrials) {
    const { W, H } = this;
    let trials = 0;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (trials >= maxTrials) return 'budget';
        const y = (cell / W) | 0;
        const x = cell % W;
        const results = [];
        for (const v of [FILLED, EMPTY]) {
          const g = grid.slice();
          g[cell] = v;
          const dr = new Uint8Array(H);
          dr[y] = 1;
          const dc = new Uint8Array(W);
          dc[x] = 1;
          const st = this.propagate(g, dr, dc);
          trials++;
          if (st === 'budget') return 'budget';
          if (st === 'solved') {
            grid.set(g);
            return 'solved';
          }
          results.push({ st, g });
        }
        const [a, b] = results;
        if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
        if (a.st === 'contradiction') {
          grid.set(b.g);
          moved = true;
        } else if (b.st === 'contradiction') {
          grid.set(a.g);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
              grid[i] = a.g[i];
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid);
            if (st === 'budget') return 'budget';
            if (st !== 'stuck') return st;
            moved = true;
          }
        }
      }
    }
    return 'stuck';
  }

  // Depth-first search for one solution, within work `limit` (probe included).
  solve(limit, probeTrials) {
    this.limit = limit;
    const { W, H } = this;
    const frames = [];
    let grid = new Int8Array(W * H);
    let dirty = null;
    for (;;) {
      let status = this.propagate(grid, dirty ? dirty.dr : null, dirty ? dirty.dc : null);
      dirty = null;
      if (status === 'budget' || this.work > this.limit) return { status: 'budget', grid };
      if (status === 'solved') return { status: 'solved', grid };
      if (status === 'stuck' && probeTrials > 0 && frames.length === 0) {
        status = this.probe(grid, probeTrials);
        if (status === 'budget' || this.work > this.limit) return { status: 'budget', grid };
        if (status === 'solved') return { status: 'solved', grid };
      }
      if (status === 'contradiction') {
        let back = false;
        while (frames.length > 0) {
          const fr = frames[frames.length - 1];
          if (!fr.triedSecond) {
            fr.triedSecond = true;
            grid = fr.grid.slice();
            grid[fr.cell] = fr.first === FILLED ? EMPTY : FILLED;
            const dr = new Uint8Array(H);
            dr[(fr.cell / W) | 0] = 1;
            const dc = new Uint8Array(W);
            dc[fr.cell % W] = 1;
            dirty = { dr, dc };
            back = true;
            break;
          }
          frames.pop();
        }
        if (!back) return { status: 'unsat', grid };
        continue;
      }
      if (status !== 'stuck') return { status, grid };
      const cell = this.branchCell(grid);
      if (cell < 0) return { status: 'unsat', grid };
      frames.push({ grid: grid.slice(), cell, first: FILLED, triedSecond: false });
      grid = grid.slice();
      grid[cell] = FILLED;
      const dr = new Uint8Array(H);
      dr[(cell / W) | 0] = 1;
      const dc = new Uint8Array(W);
      dc[cell % W] = 1;
      dirty = { dr, dc };
    }
  }
}

// Work budget for one puzzle, by size.
function puzzleBudget(area) {
  if (area < 1500) return { limit: 40000, probeTrials: 4000 };
  if (area < 2600) return { limit: 250000, probeTrials: 20000 };
  return { limit: 30000, probeTrials: 0 };
}

const GLOBAL_LIMIT = 700000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let spent = 0;
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const { limit, probeTrials } = puzzleBudget(puzzle.width * puzzle.height);
  const allowed = Math.min(limit, Math.max(0, GLOBAL_LIMIT - spent));
  const { grid } = solver.solve(allowed, allowed > 0 ? probeTrials : 0);
  spent += solver.work;
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
