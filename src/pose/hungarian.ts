/**
 * Exact Hungarian / Kuhn-Munkres (Jonker-Volgenant potentials) optimal bipartite assignment.
 * Runs in O(min(R, C)^2 * max(R, C)) with zero external dependencies.
 */

export interface AssignmentPair {
  row: number;
  col: number;
  cost: number;
}

/**
 * Solves the rectangular minimum-cost linear sum assignment problem on an `R x C` cost matrix.
 * Assigns `min(R, C)` disjoint `(row, col)` pairs minimizing total cost.
 */
export function solveLinearSumAssignment(costMatrix: readonly (readonly number[])[]): AssignmentPair[] {
  const nRows = costMatrix.length;
  if (nRows === 0) return [];
  const nCols = costMatrix[0]?.length ?? 0;
  if (nCols === 0) return [];

  const transposed = nRows > nCols;
  const n = transposed ? nCols : nRows;
  const m = transposed ? nRows : nCols;

  const getCost = transposed
    ? (r: number, c: number) => costMatrix[c][r]
    : (r: number, c: number) => costMatrix[r][c];

  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1);
  const way = new Int32Array(m + 1);

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1);
    minv.fill(Infinity);
    const used = new Uint8Array(m + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;

      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = getCost(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }

      for (let j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const out: AssignmentPair[] = [];
  for (let j = 1; j <= m; j++) {
    if (p[j] <= 0) continue;
    const r = p[j] - 1;
    const c = j - 1;
    if (transposed) {
      out.push({ row: c, col: r, cost: costMatrix[c][r] });
    } else {
      out.push({ row: r, col: c, cost: costMatrix[r][c] });
    }
  }
  out.sort((a, b) => a.row - b.row);
  return out;
}

export interface MaxWeightAssignmentOptions {
  /** Optional `R x C` boolean mask; `true` forbids assigning `(row, col)`. */
  forbidden?: readonly (readonly boolean[])[];
  /**
   * Minimum score required for an assignment to be preferred over leaving the row unmatched.
   * Defaults to `-1e3` (only forbidden/non-finite edges are left unmatched unless `R > C`).
   */
  unmatchedBaselineScore?: number;
}

export interface MaxWeightPair {
  row: number;
  col: number;
  score: number;
}

/**
 * Solves maximum-weight partial bipartite assignment on an `R x C` score matrix.
 * Pads each row with an unmatched dummy column so forbidden edges or excess rows never force
 * invalid matches or degrade globally optimal pairings.
 */
export function solveMaxWeightBipartiteAssignment(
  scoreMatrix: readonly (readonly number[])[],
  options: MaxWeightAssignmentOptions = {},
): MaxWeightPair[] {
  const nRows = scoreMatrix.length;
  if (nRows === 0) return [];
  const nCols = scoreMatrix[0]?.length ?? 0;
  if (nCols === 0) return [];

  let maxFinite = -Infinity;
  let minFinite = Infinity;
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      if (options.forbidden?.[r]?.[c]) continue;
      const val = scoreMatrix[r][c];
      if (!Number.isFinite(val)) continue;
      if (val > maxFinite) maxFinite = val;
      if (val < minFinite) minFinite = val;
    }
  }

  if (!Number.isFinite(maxFinite)) return [];

  const baselineScore = options.unmatchedBaselineScore ?? Math.min(-1e3, minFinite - 10);
  const forbiddenCost = Math.max(1e6, (maxFinite - baselineScore) * 100 + 1e5);
  const dummyCost = maxFinite - baselineScore;
  const totalCols = nCols + nRows;

  // Build R x (C + R) cost matrix with deterministic tiny row tie-breaking.
  const costMatrix: number[][] = Array.from({ length: nRows }, (_, r) => {
    const row = new Array<number>(totalCols);
    for (let c = 0; c < nCols; c++) {
      const val = scoreMatrix[r][c];
      const isForbidden = Boolean(options.forbidden?.[r]?.[c]) || !Number.isFinite(val);
      row[c] = isForbidden ? forbiddenCost : maxFinite - val + r * 1e-9 + c * 1e-12;
    }
    for (let k = 0; k < nRows; k++) {
      row[nCols + k] = k === r ? dummyCost : forbiddenCost;
    }
    return row;
  });

  const assigned = solveLinearSumAssignment(costMatrix);
  const out: MaxWeightPair[] = [];
  for (const a of assigned) {
    if (a.col >= nCols) continue;
    if (options.forbidden?.[a.row]?.[a.col]) continue;
    const score = scoreMatrix[a.row][a.col];
    if (!Number.isFinite(score)) continue;
    out.push({ row: a.row, col: a.col, score });
  }
  return out;
}
