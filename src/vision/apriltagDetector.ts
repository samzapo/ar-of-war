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
 * Combines:
 *   1. Integral-image adaptive thresholding + connected-component convex-hull quad extraction.
 *   2. AprilTag 2/3-inspired (Wang & Olson 2016) Sobel edge-gradient clustering, line fitting, and
 *      clockwise 4-edge cycle quad assembly for tags touching dark mats, shadows, or model bases.
 *   3. Gradient edge-line fitting for sub-pixel corners and shadow-resilient homography 6x6 decoding.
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

  const tryDecodeCandidateQuad = (quad: [Point2D, Point2D, Point2D, Point2D]): void => {
    const ordered = ensureClockwise(quad);
    if (!isValidQuad(ordered, minEdgePx)) return;
    if (polygonArea(ordered) < minQuadAreaPx) return;

    const corners = subpixelRefine
      ? refineQuadCornersSubpixel(gray, width, height, ordered)
      : ordered;

    const decoded = decodeQuadTag36h11(gray, width, height, corners, maxHamming);
    if (!decoded) return;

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
  };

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

    tryDecodeCandidateQuad(quad);
  }

  // 5. AprilTag 2/3-inspired edge-gradient boundary quad extraction (Wang & Olson 2016):
  //    recovers tags whose black border is merged into dark cutting mats, shadows, or model bases.
  const gradQuads = extractEdgeGradientQuads(gray, width, height, minEdgePx, minQuadAreaPx);
  for (let i = 0; i < gradQuads.length; i++) {
    tryDecodeCandidateQuad(gradQuads[i]);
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

      if (bestGrad > 11) {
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
        weights.push(bestGrad * bestGrad);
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

  // Sample outer quiet zone (just outside [0, 8]) vs inner black border ring ([0..1] and [7..8]).
  const borderSamples: number[] = [];
  const quietSamples: number[] = [];
  // Also track per-side border/quiet medians for spatially adaptive shadow recovery.
  const sideBlack: [number[], number[], number[], number[]] = [[], [], [], []]; // top, right, bottom, left
  const sideWhite: [number[], number[], number[], number[]] = [[], [], [], []];

  for (let i = 0; i < 8; i++) {
    const c = i + 0.5;
    const bTop = sampleTag(c, 0.5);
    const bBot = sampleTag(c, 7.5);
    borderSamples.push(bTop, bBot);
    sideBlack[0].push(bTop);
    sideBlack[2].push(bBot);

    if (i > 0 && i < 7) {
      const bLeft = sampleTag(0.5, c);
      const bRight = sampleTag(7.5, c);
      borderSamples.push(bLeft, bRight);
      sideBlack[3].push(bLeft);
      sideBlack[1].push(bRight);
    }

    const qTop = sampleTag(c, -0.5);
    const qBot = sampleTag(c, 8.5);
    const qLeft = sampleTag(-0.5, c);
    const qRight = sampleTag(8.5, c);
    quietSamples.push(qTop, qBot, qLeft, qRight);
    sideWhite[0].push(qTop);
    sideWhite[2].push(qBot);
    sideWhite[3].push(qLeft);
    sideWhite[1].push(qRight);
  }

  // Trimmed lower 75% black border mean resists specular glare or partial model-base overlap.
  const blackSorted = borderSamples.slice().sort((a, b) => a - b);
  const blackKeep = Math.max(8, Math.floor(blackSorted.length * 0.75));
  let blackSum = 0;
  for (let i = 0; i < blackKeep; i++) blackSum += blackSorted[i];
  const blackMean = blackSum / blackKeep;

  // Top 50% quiet-zone mean ignores up to two sides touching a dark cutting mat or shadow.
  const quietSorted = quietSamples.slice().sort((a, b) => b - a);
  const quietKeep = Math.max(8, Math.floor(quietSorted.length * 0.5));
  let quietSum = 0;
  for (let i = 0; i < quietKeep; i++) quietSum += quietSorted[i];
  let whiteMean = quietSum / quietKeep;

  // Sample 6x6 inner payload bits (average of 5 points per cell for noise robustness).
  const offsets: [number, number][] = [
    [0.5, 0.5],
    [0.35, 0.35],
    [0.65, 0.35],
    [0.35, 0.65],
    [0.65, 0.65],
  ];
  const cellVals = new Float32Array(36);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      let val = 0;
      for (const [du, dv] of offsets) {
        val += sampleTag(1 + c + du, 1 + r + dv);
      }
      cellVals[r * 6 + c] = val / offsets.length;
    }
  }

  // If quiet zone is completely dark (e.g. printed tag cropped tight onto a dark mat),
  // estimate white level from the brightest quartile of inner payload cells.
  if (whiteMean - blackMean < 24) {
    const innerSorted = Array.from(cellVals).sort((a, b) => b - a);
    let topInnerSum = 0;
    const innerKeep = 9;
    for (let i = 0; i < innerKeep; i++) topInnerSum += innerSorted[i];
    const innerWhite = topInnerSum / innerKeep;
    if (innerWhite > whiteMean) whiteMean = innerWhite;
  }

  const contrast = whiteMean - blackMean;
  if (contrast < 20) return null;

  const lookupCode = (
    observed: bigint,
    margin: number,
  ): { id: number; rotationsCW: number; hamming: number; margin: number } | null => {
    const exact = EXACT_LOOKUP.get(observed);
    if (exact) {
      return { id: exact.id, rotationsCW: exact.rotationsCW, hamming: 0, margin };
    }
    if (maxHamming <= 0) return null;

    let best: { id: number; rotationsCW: number; hamming: number } | null = null;
    for (let i = 0; i < ALL_ROTATED_CODES.length; i++) {
      const entry = ALL_ROTATED_CODES[i];
      const d = hammingDistance36(observed, entry.code);
      if (d <= maxHamming && (best === null || d < best.hamming)) {
        best = { id: entry.id, rotationsCW: entry.rotationsCW, hamming: d };
        if (d === 1) break;
      }
    }
    return best ? { ...best, margin } : null;
  };

  // Pass 1: Global threshold.
  const threshold = 0.5 * (blackMean + whiteMean);
  let darkBorderOk = 0;
  for (let i = 0; i < borderSamples.length; i++) {
    if (borderSamples[i] < threshold) darkBorderOk++;
  }

  let pass1: { id: number; rotationsCW: number; hamming: number; margin: number } | null = null;
  if (darkBorderOk >= 22) {
    let observed = 0n;
    let marginSum = 0;
    for (let i = 0; i < 36; i++) {
      const val = cellVals[i];
      const bit = val >= threshold ? 1n : 0n;
      observed = (observed << 1n) | bit;
      marginSum += Math.abs(val - threshold);
    }
    pass1 = lookupCode(observed, marginSum / 36);
    if (pass1 && pass1.hamming === 0) {
      return pass1;
    }
  }

  // Pass 2: Spatially adaptive per-side threshold for uneven shadows across the tag.
  const medianOf = (arr: number[]) => {
    const s = arr.slice().sort((a, b) => a - b);
    return s[s.length >> 1];
  };
  const topHigh = quietSorted[0];
  const sideThresh = [0, 1, 2, 3].map((sIdx) => {
    const sb = medianOf(sideBlack[sIdx]);
    const swSorted = sideWhite[sIdx].slice().sort((a, b) => b - a);
    const sw = swSorted[Math.min(2, swSorted.length - 1)];
    if (sw - sb >= 18) return 0.5 * (sb + sw);
    // Fallback if this side's quiet zone is on a dark mat: scale global contrast around local black.
    return sb + 0.5 * Math.max(20, Math.min(contrast, topHigh - sb));
  });

  let darkBorderAdaptiveOk = 0;
  for (let i = 0; i < 8; i++) {
    if (sideBlack[0][i] < sideThresh[0]) darkBorderAdaptiveOk++;
    if (sideBlack[2][i] < sideThresh[2]) darkBorderAdaptiveOk++;
    if (i > 0 && i < 7) {
      if (sideBlack[1][i - 1] < sideThresh[1]) darkBorderAdaptiveOk++;
      if (sideBlack[3][i - 1] < sideThresh[3]) darkBorderAdaptiveOk++;
    }
  }
  if (darkBorderAdaptiveOk < 21) return pass1;

  let observed2 = 0n;
  let marginSum2 = 0;
  for (let r = 0; r < 6; r++) {
    const vNorm = (r + 0.5) / 6;
    const tVert = (1 - vNorm) * sideThresh[0] + vNorm * sideThresh[2];
    for (let c = 0; c < 6; c++) {
      const uNorm = (c + 0.5) / 6;
      const tHoriz = (1 - uNorm) * sideThresh[3] + uNorm * sideThresh[1];
      const localT = 0.5 * (tVert + tHoriz);
      const val = cellVals[r * 6 + c];
      const bit = val >= localT ? 1n : 0n;
      observed2 = (observed2 << 1n) | bit;
      marginSum2 += Math.abs(val - localT);
    }
  }

  const pass2 = lookupCode(observed2, marginSum2 / 36);
  if (!pass1) return pass2;
  if (!pass2) return pass1;
  if (pass2.hamming < pass1.hamming) return pass2;
  if (pass2.hamming === pass1.hamming && pass2.margin > pass1.margin) return pass2;
  return pass1;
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

interface EdgeSegment {
  /** Outward unit normal (pointing dark -> bright). */
  nx: number;
  ny: number;
  /** Line equation nx*x + ny*y + c = 0. */
  c: number;
  /** Clockwise perimeter tangent (-ny, nx) keeping dark interior on the right. */
  dx: number;
  dy: number;
  p0: Point2D;
  p1: Point2D;
  len: number;
}

/**
 * AprilTag 2/3-inspired edge-gradient boundary quad extractor (Wang & Olson 2016):
 *  1. Computes 3x3 Sobel gradients (gx, gy) and applies directional non-maximum suppression.
 *  2. Clusters 8-connected NMS edge pixels with consistent gradient orientation (breaking at corners).
 *  3. Fits weighted lines (splitting curved chains if needed) and merges collinear edge fragments
 *     caused by partial occlusion / shadows / model bases.
 *  4. Searches clockwise 4-edge cycles whose outward normals enclose a dark interior.
 */
function extractEdgeGradientQuads(
  gray: Uint8Array,
  width: number,
  height: number,
  minEdgePx: number,
  minQuadAreaPx: number,
): [Point2D, Point2D, Point2D, Point2D][] {
  if (width < 16 || height < 16) return [];
  const n = width * height;
  const gxArr = new Int16Array(n);
  const gyArr = new Int16Array(n);
  const magSqArr = new Int32Array(n);
  const minGradSq = 24 * 24; // corresponds to >= ~6 luma step across 3x3 Sobel (catches dark mats & shadows)

  for (let y = 1; y < height - 1; y++) {
    const r0 = (y - 1) * width;
    const r1 = y * width;
    const r2 = (y + 1) * width;
    for (let x = 1; x < width - 1; x++) {
      const gx =
        gray[r0 + x + 1] + 2 * gray[r1 + x + 1] + gray[r2 + x + 1] -
        (gray[r0 + x - 1] + 2 * gray[r1 + x - 1] + gray[r2 + x - 1]);
      const gy =
        gray[r2 + x - 1] + 2 * gray[r2 + x] + gray[r2 + x + 1] -
        (gray[r0 + x - 1] + 2 * gray[r0 + x] + gray[r0 + x + 1]);
      const m2 = gx * gx + gy * gy;
      if (m2 >= minGradSq) {
        const idx = r1 + x;
        gxArr[idx] = gx;
        gyArr[idx] = gy;
        magSqArr[idx] = m2;
      }
    }
  }

  // Directional non-maximum suppression along dominant gradient axis.
  const isEdge = new Uint8Array(n);
  for (let y = 1; y < height - 1; y++) {
    const r1 = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = r1 + x;
      const m2 = magSqArr[idx];
      if (m2 === 0) continue;

      const gx = gxArr[idx];
      const gy = gyArr[idx];
      const ax = gx < 0 ? -gx : gx;
      const ay = gy < 0 ? -gy : gy;

      let n1 = 0;
      let n2 = 0;
      if (ax * 1000 >= ay * 2414) {
        n1 = magSqArr[idx - 1];
        n2 = magSqArr[idx + 1];
      } else if (ay * 1000 >= ax * 2414) {
        n1 = magSqArr[idx - width];
        n2 = magSqArr[idx + width];
      } else if ((gx >= 0 && gy >= 0) || (gx < 0 && gy < 0)) {
        n1 = magSqArr[idx - width - 1];
        n2 = magSqArr[idx + width + 1];
      } else {
        n1 = magSqArr[idx - width + 1];
        n2 = magSqArr[idx + width - 1];
      }

      if (m2 >= n1 && m2 > n2) {
        isEdge[idx] = 1;
      }
    }
  }

  // Orientation-consistent 8-connected edge clustering.
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const minClusterPts = Math.max(5, Math.floor(minEdgePx * 0.45));
  const minSegLen = Math.max(6, minEdgePx * 0.5);
  const cosNbSq = 0.8; // ~26.5 deg neighbor tolerance
  const cosMeanSq = 0.77; // ~28.6 deg cluster mean tolerance
  const rawSegments: EdgeSegment[] = [];

  const dxOffsets = [-1, 0, 1, -1, 1, -1, 0, 1];
  const dyOffsets = [-1, -1, -1, 0, 0, 1, 1, 1];

  const emitLineSegments = (
    xs: number[],
    ys: number[],
    ws: number[],
    meanGx: number,
    meanGy: number,
    depth: number,
  ): void => {
    if (xs.length < minClusterPts) return;
    const line = fitWeightedLine(xs, ys, ws);
    if (!line) return;
    let [nx, ny, c] = line;
    if (nx * meanGx + ny * meanGy < 0) {
      nx = -nx;
      ny = -ny;
      c = -c;
    }
    const dx = -ny;
    const dy = nx;

    let tMin = Infinity;
    let tMax = -Infinity;
    let sumErrSq = 0;
    let maxErr = 0;
    let splitIdx = 0;

    for (let i = 0; i < xs.length; i++) {
      const t = xs[i] * dx + ys[i] * dy;
      if (t < tMin) tMin = t;
      if (t > tMax) tMax = t;
      const d = Math.abs(nx * xs[i] + ny * ys[i] + c);
      sumErrSq += d * d;
      if (d > maxErr) {
        maxErr = d;
        splitIdx = i;
      }
    }

    const len = tMax - tMin;
    if (maxErr > 2.2 && depth < 2 && xs.length >= minClusterPts * 2) {
      const splitT = xs[splitIdx] * dx + ys[splitIdx] * dy;
      const lxs: number[] = [];
      const lys: number[] = [];
      const lws: number[] = [];
      const rxs: number[] = [];
      const rys: number[] = [];
      const rws: number[] = [];
      for (let i = 0; i < xs.length; i++) {
        const t = xs[i] * dx + ys[i] * dy;
        if (t <= splitT) {
          lxs.push(xs[i]);
          lys.push(ys[i]);
          lws.push(ws[i]);
        } else {
          rxs.push(xs[i]);
          rys.push(ys[i]);
          rws.push(ws[i]);
        }
      }
      emitLineSegments(lxs, lys, lws, meanGx, meanGy, depth + 1);
      emitLineSegments(rxs, rys, rws, meanGx, meanGy, depth + 1);
      return;
    }

    const rms = Math.sqrt(sumErrSq / xs.length);
    if (rms > 1.65 || len < minSegLen) return;

    // Point on line closest to origin: (-nx*c, -ny*c). Plus t * (dx, dy).
    const ox = -nx * c;
    const oy = -ny * c;
    rawSegments.push({
      nx,
      ny,
      c,
      dx,
      dy,
      p0: { x: ox + dx * tMin, y: oy + dy * tMin },
      p1: { x: ox + dx * tMax, y: oy + dy * tMax },
      len,
    });
  };

  for (let start = 0; start < n; start++) {
    if (isEdge[start] === 0 || visited[start] === 1) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;

    let sumGx = gxArr[start];
    let sumGy = gyArr[start];
    const xs: number[] = [];
    const ys: number[] = [];
    const ws: number[] = [];

    while (head < tail) {
      const idx = queue[head++];
      const cy = (idx / width) | 0;
      const cx = idx - cy * width;
      xs.push(cx);
      ys.push(cy);
      ws.push(Math.sqrt(magSqArr[idx]));

      const cgx = gxArr[idx];
      const cgy = gyArr[idx];
      const cm2 = magSqArr[idx];
      const meanM2 = sumGx * sumGx + sumGy * sumGy;

      for (let k = 0; k < 8; k++) {
        const nx = cx + dxOffsets[k];
        const ny = cy + dyOffsets[k];
        if (nx <= 0 || nx >= width - 1 || ny <= 0 || ny >= height - 1) continue;
        const nb = ny * width + nx;
        if (isEdge[nb] === 0 || visited[nb] === 1) continue;

        const ngx = gxArr[nb];
        const ngy = gyArr[nb];
        const nm2 = magSqArr[nb];

        const dotNb = cgx * ngx + cgy * ngy;
        if (dotNb <= 0 || dotNb * dotNb < cosNbSq * cm2 * nm2) continue;

        const dotMean = sumGx * ngx + sumGy * ngy;
        if (dotMean <= 0 || dotMean * dotMean < cosMeanSq * meanM2 * nm2) continue;

        visited[nb] = 1;
        queue[tail++] = nb;
        sumGx += ngx;
        sumGy += ngy;
      }
    }

    if (xs.length >= minClusterPts) {
      emitLineSegments(xs, ys, ws, sumGx, sumGy, 0);
    }
  }

  if (rawSegments.length < 4) return [];

  // Keep strongest/longest segments if image is very noisy.
  rawSegments.sort((a, b) => b.len - a.len);
  const segs = rawSegments.slice(0, 180);

  // Merge collinear nearby fragments (e.g. an edge split in two by a model base or shadow bar).
  const merged: EdgeSegment[] = [];
  const usedSeg = new Uint8Array(segs.length);
  for (let i = 0; i < segs.length; i++) {
    if (usedSeg[i]) continue;
    let cur = segs[i];
    usedSeg[i] = 1;

    let changed = true;
    while (changed) {
      changed = false;
      for (let j = i + 1; j < segs.length; j++) {
        if (usedSeg[j]) continue;
        const oth = segs[j];
        if (cur.nx * oth.nx + cur.ny * oth.ny < 0.97) continue;

        const mx = 0.5 * (oth.p0.x + oth.p1.x);
        const my = 0.5 * (oth.p0.y + oth.p1.y);
        if (Math.abs(cur.nx * mx + cur.ny * my + cur.c) > 2.0) continue;

        const t0A = cur.p0.x * cur.dx + cur.p0.y * cur.dy;
        const t1A = cur.p1.x * cur.dx + cur.p1.y * cur.dy;
        const t0B = oth.p0.x * cur.dx + oth.p0.y * cur.dy;
        const t1B = oth.p1.x * cur.dx + oth.p1.y * cur.dy;
        const minA = Math.min(t0A, t1A);
        const maxA = Math.max(t0A, t1A);
        const minB = Math.min(t0B, t1B);
        const maxB = Math.max(t0B, t1B);
        const gap = Math.max(minB - maxA, minA - maxB);
        if (gap > Math.max(20, 0.8 * Math.max(cur.len, oth.len))) continue;

        // Weighted merge of normal & offset.
        const wA = cur.len;
        const wB = oth.len;
        let nx = wA * cur.nx + wB * oth.nx;
        let ny = wA * cur.ny + wB * oth.ny;
        const nLen = Math.hypot(nx, ny);
        if (nLen < 1e-6) continue;
        nx /= nLen;
        ny /= nLen;
        const dx = -ny;
        const dy = nx;
        const c = (wA * cur.c + wB * oth.c) / (wA + wB);

        const ts = [
          cur.p0.x * dx + cur.p0.y * dy,
          cur.p1.x * dx + cur.p1.y * dy,
          oth.p0.x * dx + oth.p0.y * dy,
          oth.p1.x * dx + oth.p1.y * dy,
        ];
        const tMin = Math.min(...ts);
        const tMax = Math.max(...ts);
        const ox = -nx * c;
        const oy = -ny * c;
        cur = {
          nx,
          ny,
          c,
          dx,
          dy,
          p0: { x: ox + dx * tMin, y: oy + dy * tMin },
          p1: { x: ox + dx * tMax, y: oy + dy * tMax },
          len: tMax - tMin,
        };
        usedSeg[j] = 1;
        changed = true;
      }
    }
    merged.push(cur);
  }

  if (merged.length < 4) return [];

  // Build directed clockwise corner adjacency between segments.
  const maxSpan = Math.max(width, height);
  const adj: { next: number; corner: Point2D }[][] = Array.from({ length: merged.length }, () => []);
  const adjMap: Map<number, Point2D>[] = Array.from({ length: merged.length }, () => new Map());

  for (let i = 0; i < merged.length; i++) {
    const A = merged[i];
    for (let j = 0; j < merged.length; j++) {
      if (i === j) continue;
      const B = merged[j];
      // Clockwise corner turn in Y-down image coordinates.
      const cross = A.nx * B.ny - A.ny * B.nx;
      if (cross < 0.2) continue;
      const dot = A.nx * B.nx + A.ny * B.ny;
      if (Math.abs(dot) > 0.94) continue;

      const cx = (A.ny * B.c - B.ny * A.c) / cross;
      const cy = (B.nx * A.c - A.nx * B.c) / cross;
      if (!Number.isFinite(cx) || !Number.isFinite(cy)) continue;
      if (cx < -16 || cx > width + 16 || cy < -16 || cy > height + 16) continue;

      const maxGap = Math.max(14, 0.9 * Math.max(A.len, B.len));
      const projA = (cx - A.p1.x) * A.dx + (cy - A.p1.y) * A.dy;
      if (projA < -0.4 * A.len - 4 || projA > maxGap) continue;

      const projB = (cx - B.p0.x) * B.dx + (cy - B.p0.y) * B.dy;
      if (projB < -maxGap || projB > 0.4 * B.len + 4) continue;

      const lenA = Math.hypot(cx - A.p0.x, cy - A.p0.y);
      const lenB = Math.hypot(B.p1.x - cx, B.p1.y - cy);
      if (lenA > maxSpan || lenB > maxSpan) continue;

      adj[i].push({ next: j, corner: { x: cx, y: cy } });
      adjMap[i].set(j, { x: cx, y: cy });
    }
  }

  // Search canonical 4-edge cycles i0 -> i1 -> i2 -> i3 -> i0 (with i0 smallest).
  const quads: [Point2D, Point2D, Point2D, Point2D][] = [];
  for (let i0 = 0; i0 < merged.length; i0++) {
    for (const e0 of adj[i0]) {
      const i1 = e0.next;
      if (i1 <= i0) continue;
      for (const e1 of adj[i1]) {
        const i2 = e1.next;
        if (i2 <= i0 || i2 === i1) continue;
        for (const e2 of adj[i2]) {
          const i3 = e2.next;
          if (i3 <= i0 || i3 === i1 || i3 === i2) continue;
          const c30 = adjMap[i3].get(i0);
          if (!c30) continue;
          const quad: [Point2D, Point2D, Point2D, Point2D] = [c30, e0.corner, e1.corner, e2.corner];
          if (polygonArea(quad) >= minQuadAreaPx && isValidQuad(quad, minEdgePx)) {
            quads.push(quad);
          }
        }
      }
    }
  }

  return quads;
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
