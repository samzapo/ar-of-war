import {
  hammingDistance36,
  rotateCode90CW,
  TAG36H11_CODES,
} from '../board/apriltag36h11';

export interface Point2D {
  x: number;
  y: number;
}

export interface DetectedAprilTag {
  id: number;
  /**
   * 4 sub-pixel outer corners of the 8x8 black border square in clockwise canonical order:
   * [top-left, top-right, bottom-right, bottom-left].
   */
  corners: [Point2D, Point2D, Point2D, Point2D];
  center: Point2D;
  hamming: number;
  decisionMargin: number;
}

export interface DetectorOptions {
  maxHamming?: number;
  minQuadAreaPx?: number;
  minEdgePx?: number;
  subpixelRefine?: boolean;
}

interface RotatedCodeEntry {
  id: number;
  rotationsCW: number;
  code: bigint;
}

// Precompute exact lookup map and full rotated code table once.
const EXACT_LOOKUP = new Map<bigint, { id: number; rotationsCW: number }>();
const ALL_ROTATED_CODES: RotatedCodeEntry[] = [];

for (let id = 0; id < TAG36H11_CODES.length; id++) {
  let code = TAG36H11_CODES[id];
  for (let rot = 0; rot < 4; rot++) {
    EXACT_LOOKUP.set(code, { id, rotationsCW: rot });
    ALL_ROTATED_CODES.push({ id, rotationsCW: rot, code });
    code = rotateCode90CW(code);
  }
}

/**
 * Pure-TypeScript sub-pixel AprilTag (tag36h11) detector.
 * Uses integral-image adaptive thresholding, connected-component convex-hull quad extraction,
 * gradient edge-line fitting for sub-pixel corners, and homography-warped 6x6 decoding.
 */
export function detectAprilTags36h11(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: DetectorOptions = {},
): DetectedAprilTag[] {
  const maxHamming = options.maxHamming ?? 2;
  const minQuadAreaPx = options.minQuadAreaPx ?? 140;
  const minEdgePx = options.minEdgePx ?? 10;
  const subpixelRefine = options.subpixelRefine ?? true;

  const n = width * height;
  if (n === 0 || rgba.length < n * 4) return [];

  // 1. Grayscale luminance.
  const gray = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }

  // 2. Integral image for O(1) adaptive thresholding.
  const stride = width + 1;
  const integral = new Int32Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const rowOffset = y * width;
    const curIntRow = (y + 1) * stride;
    const prevIntRow = y * stride;
    for (let x = 0; x < width; x++) {
      rowSum += gray[rowOffset + x];
      integral[curIntRow + x + 1] = integral[prevIntRow + x + 1] + rowSum;
    }
  }

  const radius = Math.max(8, Math.min(28, Math.floor(Math.min(width, height) / 22)));
  const bias = 8;
  // binary[i] = 1 for dark pixel, 0 for bright pixel.
  const darkMask = new Uint8Array(n);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    const r0 = y0 * stride;
    const r1 = (y1 + 1) * stride;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const count = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        integral[r1 + x1 + 1] -
        integral[r0 + x1 + 1] -
        integral[r1 + x0] +
        integral[r0 + x0];
      if (gray[rowOff + x] * count < sum - bias * count) {
        darkMask[rowOff + x] = 1;
      }
    }
  }

  // 3. Connected-component flood fill on dark pixels to extract candidate tag squares.
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const maxArea = Math.floor(n * 0.65);
  const detections: DetectedAprilTag[] = [];

  for (let start = 0; start < n; start++) {
    if (darkMask[start] === 0 || visited[start] === 1) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;

    let minX = width;
    let maxX = 0;
    let minY = height;
    let maxY = 0;
    const boundary: Point2D[] = [];

    while (head < tail) {
      const idx = queue[head++];
      const y = (idx / width) | 0;
      const x = idx - y * width;

      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      let isBoundary = x === 0 || x === width - 1 || y === 0 || y === height - 1;

      // 4-connected neighbors.
      if (x > 0) {
        const nb = idx - 1;
        if (darkMask[nb] === 1) {
          if (visited[nb] === 0) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        } else {
          isBoundary = true;
        }
      }
      if (x < width - 1) {
        const nb = idx + 1;
        if (darkMask[nb] === 1) {
          if (visited[nb] === 0) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        } else {
          isBoundary = true;
        }
      }
      if (y > 0) {
        const nb = idx - width;
        if (darkMask[nb] === 1) {
          if (visited[nb] === 0) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        } else {
          isBoundary = true;
        }
      }
      if (y < height - 1) {
        const nb = idx + width;
        if (darkMask[nb] === 1) {
          if (visited[nb] === 0) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        } else {
          isBoundary = true;
        }
      }

      if (isBoundary) {
        boundary.push({ x, y });
      }
    }

    const pixelCount = tail;
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    if (pixelCount < minQuadAreaPx * 0.35 || pixelCount > maxArea) continue;
    if (bw < minEdgePx || bh < minEdgePx) continue;
    if (boundary.length < 16) continue;

    // 4. Convex hull -> quad simplification.
    const hull = convexHull(boundary);
    if (hull.length < 4) continue;
    const hullArea = polygonArea(hull);
    if (hullArea < minQuadAreaPx) continue;

    const quad = simplifyHullToQuad(hull);
    if (!quad) continue;
    const quadArea = polygonArea(quad);
    if (quadArea < minQuadAreaPx || quadArea / hullArea < 0.85) continue;

    // Ensure clockwise order in image coordinates (+X right, +Y down).
    const ordered = ensureClockwise(quad);
    if (!isValidQuad(ordered, minEdgePx)) continue;

    // 5. Optional sub-pixel gradient edge-line corner refinement.
    const corners = subpixelRefine
      ? refineQuadCornersSubpixel(gray, width, height, ordered)
      : ordered;

    // 6. Decode tag36h11 payload via unit-square homography.
    const decoded = decodeQuadTag36h11(gray, width, height, corners, maxHamming);
    if (!decoded) continue;

    // Canonicalize corners so index 0 is top-left of upright tag.
    // Because ALL_ROTATED_CODES stores canonical codewords rotated `rotationsCW` * 90 deg clockwise,
    // a tag rotated 90 deg CW (rotationsCW = 1) has its canonical top-left at observed corners[1].
    const shift = decoded.rotationsCW % 4;
    const canonicalCorners: [Point2D, Point2D, Point2D, Point2D] = [
      corners[(0 + shift) % 4],
      corners[(1 + shift) % 4],
      corners[(2 + shift) % 4],
      corners[(3 + shift) % 4],
    ];

    const center: Point2D = {
      x: 0.25 * (canonicalCorners[0].x + canonicalCorners[1].x + canonicalCorners[2].x + canonicalCorners[3].x),
      y: 0.25 * (canonicalCorners[0].y + canonicalCorners[1].y + canonicalCorners[2].y + canonicalCorners[3].y),
    };

    detections.push({
      id: decoded.id,
      corners: canonicalCorners,
      center,
      hamming: decoded.hamming,
      decisionMargin: decoded.margin,
    });
  }

  return deduplicateDetections(detections);
}

function convexHull(points: Point2D[]): Point2D[] {
  const pts = points.slice().sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  if (pts.length <= 3) return pts;

  const cross = (o: Point2D, a: Point2D, b: Point2D) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower: Point2D[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: Point2D[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }

  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function polygonArea(pts: Point2D[]): number {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    area += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area) * 0.5;
}

/** Iteratively removes the convex-hull vertex contributing the smallest triangle area until 4 corners remain. */
function simplifyHullToQuad(hull: Point2D[]): [Point2D, Point2D, Point2D, Point2D] | null {
  if (hull.length < 4) return null;
  const pts = hull.slice();
  while (pts.length > 4) {
    let minIdx = 0;
    let minArea = Infinity;
    const len = pts.length;
    for (let i = 0; i < len; i++) {
      const prev = pts[(i - 1 + len) % len];
      const curr = pts[i];
      const next = pts[(i + 1) % len];
      const triArea = Math.abs(
        (curr.x - prev.x) * (next.y - prev.y) - (curr.y - prev.y) * (next.x - prev.x),
      );
      if (triArea < minArea) {
        minArea = triArea;
        minIdx = i;
      }
    }
    pts.splice(minIdx, 1);
  }
  return [pts[0], pts[1], pts[2], pts[3]];
}

function ensureClockwise(quad: [Point2D, Point2D, Point2D, Point2D]): [Point2D, Point2D, Point2D, Point2D] {
  // Signed area in screen coordinates (+X right, +Y down): positive signed area = clockwise.
  let signed = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    signed += a.x * b.y - b.x * a.y;
  }
  if (signed < 0) {
    return [quad[0], quad[3], quad[2], quad[1]];
  }
  return quad;
}

function isValidQuad(quad: [Point2D, Point2D, Point2D, Point2D], minEdgePx: number): boolean {
  let minE = Infinity;
  let maxE = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    if (len < minE) minE = len;
    if (len > maxE) maxE = len;
  }
  if (minE < minEdgePx) return false;
  if (maxE / minE > 5.0) return false;

  // Check convexity and interior angle bounds.
  for (let i = 0; i < 4; i++) {
    const prev = quad[(i + 3) % 4];
    const curr = quad[i];
    const next = quad[(i + 1) % 4];
    const v1x = prev.x - curr.x;
    const v1y = prev.y - curr.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const cos = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9);
    if (Math.abs(cos) > 0.94) return false; // angle < ~20 deg or > ~160 deg
  }
  return true;
}

/**
 * Refines each quad edge by locating the peak dark-to-bright transition along normals perpendicular
 * to the edge, fitting a weighted straight line, and intersecting adjacent lines for sub-pixel corners.
 */
function refineQuadCornersSubpixel(
  gray: Uint8Array,
  width: number,
  height: number,
  quad: [Point2D, Point2D, Point2D, Point2D],
): [Point2D, Point2D, Point2D, Point2D] {
  // Fit line a*x + b*y + c = 0 to each of the 4 edges.
  const lines: [number, number, number][] = [];

  for (let e = 0; e < 4; e++) {
    const p0 = quad[e];
    const p1 = quad[(e + 1) % 4];
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy);
    if (len < 8) return quad;

    // Outward normal for clockwise quad in (+X right, +Y down): (+dy, -dx) / len.
    const nx = dy / len;
    const ny = -dx / len;

    const numSamples = Math.max(8, Math.min(28, Math.floor(len * 0.6)));
    const searchHalf = Math.min(3.0, Math.max(1.8, len * 0.04));

    const ptsX: number[] = [];
    const ptsY: number[] = [];
    const weights: number[] = [];

    for (let s = 0; s < numSamples; s++) {
      const t = 0.16 + (0.68 * s) / (numSamples - 1);
      const bx = p0.x + dx * t;
      const by = p0.y + dy * t;

      // Sample intensity along the normal in 0.5 px steps, find max positive outward gradient.
      let bestOffset = 0;
      let bestGrad = -Infinity;
      const steps = 11;
      for (let k = 0; k < steps; k++) {
        const off = -searchHalf + (2 * searchHalf * k) / (steps - 1);
        const sx = bx + nx * off;
        const sy = by + ny * off;
        const inner = sampleBilinear(gray, width, height, sx - nx * 0.75, sy - ny * 0.75);
        const outer = sampleBilinear(gray, width, height, sx + nx * 0.75, sy + ny * 0.75);
        const grad = outer - inner;
        if (grad > bestGrad) {
          bestGrad = grad;
          bestOffset = off;
        }
      }

      if (bestGrad > 18) {
        // Parabolic sub-step around bestOffset.
        const stepSize = (2 * searchHalf) / (steps - 1);
        const gMinus =
          sampleBilinear(gray, width, height, bx + nx * (bestOffset - stepSize + 0.75), by + ny * (bestOffset - stepSize + 0.75)) -
          sampleBilinear(gray, width, height, bx + nx * (bestOffset - stepSize - 0.75), by + ny * (bestOffset - stepSize - 0.75));
        const gPlus =
          sampleBilinear(gray, width, height, bx + nx * (bestOffset + stepSize + 0.75), by + ny * (bestOffset + stepSize + 0.75)) -
          sampleBilinear(gray, width, height, bx + nx * (bestOffset + stepSize - 0.75), by + ny * (bestOffset + stepSize - 0.75));
        const denom = 2 * (gMinus - 2 * bestGrad + gPlus);
        let refinedOff = bestOffset;
        if (Math.abs(denom) > 1e-3) {
          const delta = ((gMinus - gPlus) / denom) * stepSize;
          if (Math.abs(delta) < stepSize) {
            refinedOff += delta;
          }
        }
        ptsX.push(bx + nx * refinedOff);
        ptsY.push(by + ny * refinedOff);
        weights.push(bestGrad);
      }
    }

    const line = fitWeightedLine(ptsX, ptsY, weights);
    if (!line) return quad;
    lines.push(line);
  }

  // Intersect adjacent lines: corner i is intersection of edge (i-1) and edge i.
  const refined: Point2D[] = [];
  for (let i = 0; i < 4; i++) {
    const lPrev = lines[(i + 3) % 4];
    const lCurr = lines[i];
    const det = lPrev[0] * lCurr[1] - lCurr[0] * lPrev[1];
    if (Math.abs(det) < 1e-6) return quad;
    const x = (lPrev[1] * lCurr[2] - lCurr[1] * lPrev[2]) / det;
    const y = (lCurr[0] * lPrev[2] - lPrev[0] * lCurr[2]) / det;
    // Guard against wild jumps (> 4 px from coarse corner).
    if (Math.hypot(x - quad[i].x, y - quad[i].y) > 4.0) {
      return quad;
    }
    refined.push({ x, y });
  }

  return [refined[0], refined[1], refined[2], refined[3]];
}

function fitWeightedLine(xs: number[], ys: number[], ws: number[]): [number, number, number] | null {
  if (xs.length < 4) return null;
  let wSum = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < xs.length; i++) {
    wSum += ws[i];
    mx += ws[i] * xs[i];
    my += ws[i] * ys[i];
  }
  if (wSum <= 0) return null;
  mx /= wSum;
  my /= wSum;

  let cxx = 0;
  let cxy = 0;
  let cyy = 0;
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    cxx += ws[i] * dx * dx;
    cxy += ws[i] * dx * dy;
    cyy += ws[i] * dy * dy;
  }

  // Normal is eigenvector of smallest eigenvalue of 2x2 covariance.
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  // Tangent is (cos(theta), sin(theta)) for largest eigenvalue; normal is (-sin, cos).
  const a = -Math.sin(theta);
  const b = Math.cos(theta);
  const c = -(a * mx + b * my);
  return [a, b, c];
}

function decodeQuadTag36h11(
  gray: Uint8Array,
  width: number,
  height: number,
  corners: [Point2D, Point2D, Point2D, Point2D],
  maxHamming: number,
): { id: number; rotationsCW: number; hamming: number; margin: number } | null {
  // Homography mapping tag black-square coordinates (u, v) in [0, 8] x [0, 8] -> image (x, y).
  const H = computeSquareToQuadHomography(8, corners);
  if (!H) return null;

  const sampleTag = (u: number, v: number): number => {
    const w = H[6] * u + H[7] * v + H[8];
    const x = (H[0] * u + H[1] * v + H[2]) / w;
    const y = (H[3] * u + H[4] * v + H[5]) / w;
    return sampleBilinear(gray, width, height, x, y);
  };

  // Sample outer white quiet zone (just outside [0, 8]) vs inner black border ring ([0..1] and [7..8]).
  let blackSum = 0;
  let blackCount = 0;
  let whiteSum = 0;
  let whiteCount = 0;

  for (let i = 0; i < 8; i++) {
    const c = i + 0.5;
    // Black border cells: top, bottom, left, right.
    blackSum += sampleTag(c, 0.5) + sampleTag(c, 7.5);
    blackCount += 2;
    if (i > 0 && i < 7) {
      blackSum += sampleTag(0.5, c) + sampleTag(7.5, c);
      blackCount += 2;
    }
    // White quiet-zone samples just outside black square.
    whiteSum += sampleTag(c, -0.5) + sampleTag(c, 8.5) + sampleTag(-0.5, c) + sampleTag(8.5, c);
    whiteCount += 4;
  }

  const blackMean = blackSum / blackCount;
  const whiteMean = whiteSum / whiteCount;
  const contrast = whiteMean - blackMean;
  if (contrast < 22) return null;

  const threshold = 0.5 * (blackMean + whiteMean);

  // Quick verification that at least 85% of the black border cells are actually dark.
  let darkBorderOk = 0;
  for (let i = 0; i < 8; i++) {
    const c = i + 0.5;
    if (sampleTag(c, 0.5) < threshold) darkBorderOk++;
    if (sampleTag(c, 7.5) < threshold) darkBorderOk++;
    if (i > 0 && i < 7) {
      if (sampleTag(0.5, c) < threshold) darkBorderOk++;
      if (sampleTag(7.5, c) < threshold) darkBorderOk++;
    }
  }
  if (darkBorderOk < 24) return null; // out of 28 border cells

  // Sample 6x6 inner payload bits (average of 5 points per cell for noise robustness).
  let observed = 0n;
  let marginSum = 0;
  const offsets: [number, number][] = [
    [0.5, 0.5],
    [0.35, 0.35],
    [0.65, 0.35],
    [0.35, 0.65],
    [0.65, 0.65],
  ];

  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      let val = 0;
      for (const [du, dv] of offsets) {
        val += sampleTag(1 + c + du, 1 + r + dv);
      }
      val /= offsets.length;
      const bit = val >= threshold ? 1n : 0n;
      observed = (observed << 1n) | bit;
      marginSum += Math.abs(val - threshold);
    }
  }

  const margin = marginSum / 36;

  // O(1) exact lookup first.
  const exact = EXACT_LOOKUP.get(observed);
  if (exact) {
    return { id: exact.id, rotationsCW: exact.rotationsCW, hamming: 0, margin };
  }

  if (maxHamming <= 0) return null;

  // Bounded Hamming search across precomputed rotated codes.
  let best: { id: number; rotationsCW: number; hamming: number } | null = null;
  for (let i = 0; i < ALL_ROTATED_CODES.length; i++) {
    const entry = ALL_ROTATED_CODES[i];
    const d = hammingDistance36(observed, entry.code);
    if (d <= maxHamming && (best === null || d < best.hamming)) {
      best = { id: entry.id, rotationsCW: entry.rotationsCW, hamming: d };
      if (d === 1) break;
    }
  }

  if (!best) return null;
  return { ...best, margin };
}

/**
 * Closed-form homography mapping square [0, S] x [0, S] to arbitrary convex quad corners:
 *   (0, 0) -> q[0], (S, 0) -> q[1], (S, S) -> q[2], (0, S) -> q[3].
 */
export function computeSquareToQuadHomography(
  side: number,
  q: [Point2D, Point2D, Point2D, Point2D],
): number[] | null {
  const x0 = q[0].x;
  const y0 = q[0].y;
  const x1 = q[1].x;
  const y1 = q[1].y;
  const x2 = q[2].x;
  const y2 = q[2].y;
  const x3 = q[3].x;
  const y3 = q[3].y;

  const dx1 = x1 - x2;
  const dx2 = x3 - x2;
  const dx3 = x0 - x1 + x2 - x3;
  const dy1 = y1 - y2;
  const dy2 = y3 - y2;
  const dy3 = y0 - y1 + y2 - y3;

  const denom = dx1 * dy2 - dx2 * dy1;
  if (Math.abs(denom) < 1e-9) return null;

  const g = (dx3 * dy2 - dx2 * dy3) / denom;
  const h = (dx1 * dy3 - dx3 * dy1) / denom;

  const a = x1 - x0 + g * x1;
  const b = x3 - x0 + h * x3;
  const c = x0;
  const d = y1 - y0 + g * y1;
  const e = y3 - y0 + h * y3;
  const f = y0;

  const invS = 1 / side;
  return [a * invS, b * invS, c, d * invS, e * invS, f, g * invS, h * invS, 1];
}

function sampleBilinear(gray: Uint8Array, width: number, height: number, x: number, y: number): number {
  const cx = Math.max(0, Math.min(width - 1.001, x));
  const cy = Math.max(0, Math.min(height - 1.001, y));
  const x0 = cx | 0;
  const y0 = cy | 0;
  const fx = cx - x0;
  const fy = cy - y0;
  const row0 = y0 * width;
  const row1 = row0 + width;
  const v00 = gray[row0 + x0];
  const v10 = gray[row0 + x0 + 1];
  const v01 = gray[row1 + x0];
  const v11 = gray[row1 + x0 + 1];
  return (1 - fy) * ((1 - fx) * v00 + fx * v10) + fy * ((1 - fx) * v01 + fx * v11);
}

function deduplicateDetections(list: DetectedAprilTag[]): DetectedAprilTag[] {
  const out: DetectedAprilTag[] = [];
  for (const det of list) {
    const existingIdx = out.findIndex(
      (o) =>
        o.id === det.id &&
        Math.hypot(o.center.x - det.center.x, o.center.y - det.center.y) < 16,
    );
    if (existingIdx === -1) {
      out.push(det);
    } else if (
      det.hamming < out[existingIdx].hamming ||
      (det.hamming === out[existingIdx].hamming && det.decisionMargin > out[existingIdx].decisionMargin)
    ) {
      out[existingIdx] = det;
    }
  }
  return out;
}
