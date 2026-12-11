import {
  encodeBinaryMaskRle,
  ScanReconstructionDiagnostics,
  ScanViewDiagnostics,
} from '../debug/debugRecorder';
import { BoardCameraPose, BoardTagSpec, CameraIntrinsics, INCH_TO_M, SupportPlane } from '../types/game';
import { DetectedAprilTag } from '../vision/apriltagDetector';
import {
  estimateCameraIntrinsics,
  getCameraCenterInBoard,
  projectBoardPoint,
  solveBoardPoseFromTags,
} from '../vision/pnpSolver';

export type ScanTargetKind = 'mini' | 'terrain';

export interface ScanVolume {
  /** Center of the scan volume base in board/coaster coordinates (meters, Z-up). */
  centerXM: number;
  centerYM: number;
  baseZM: number;
  /** Horizontal half-extent (radius) in meters. */
  radiusM: number;
  /** Vertical height of the scan box in meters. */
  heightM: number;
}

export interface OrbitScanView {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** Raw AprilTag detections from this exact frame (enables automatic focal-length calibration). */
  detectedTags?: DetectedAprilTag[];
  /** Optional externally provided binary foreground mask (1 = object, 0 = background). */
  mask?: Uint8Array;
}

export interface ReconstructedMeshData {
  /** Interleaved xyz positions in object-local Z-up coordinates (meters, base centered at (0,0,0)). */
  positions: Float32Array;
  /** Interleaved unit normals. */
  normals: Float32Array;
  /** Interleaved linear RGB colors in [0, 1]. */
  colors: Float32Array;
  /** Triangle indices. */
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
  sizeM: [number, number, number];
  occupiedVoxels: number;
}

export interface OrbitScanResult {
  meshData: ReconstructedMeshData;
  glbBuffer: ArrayBuffer;
  supportPlanes: SupportPlane[];
  calibratedFovDeg: number;
  elapsedMs: number;
  diagnostics?: ScanReconstructionDiagnostics;
}

export class OrbitScanError extends Error {
  readonly diagnostics?: ScanReconstructionDiagnostics;
  constructor(message: string, diagnostics?: ScanReconstructionDiagnostics) {
    super(message);
    this.name = 'OrbitScanError';
    this.diagnostics = diagnostics;
  }
}

/**
 * Optional 1-page printable 360-degree Fiducial Scan Coaster tags (IDs 30..33), sized to fit
 * comfortably on standard US Letter (215.9x279.4 mm) and A4 (210x297 mm) paper at 100% scale:
 *  - Mini coaster (portrait 175x192 mm): 4 cardinal tags at r = 60 mm (80 mm open center stage)
 *  - Terrain coaster (landscape 228x182 mm): 4 corner tags at (+/-90 mm, +/-64 mm) (180x128 mm spacing, ~140 mm open center)
 */
export function getScanCoasterTags(kind: ScanTargetKind): BoardTagSpec[] {
  if (kind === 'mini') {
    const r = 0.06;
    return [
      { id: 30, xM: 0, yM: -r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-S' },
      { id: 31, xM: r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-E' },
      { id: 32, xM: 0, yM: r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-N' },
      { id: 33, xM: -r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-W' },
    ];
  }
  const rx = 0.09;
  const ry = 0.064;
  return [
    { id: 30, xM: -rx, yM: -ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-SW' },
    { id: 31, xM: rx, yM: -ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-SE' },
    { id: 32, xM: rx, yM: ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-NE' },
    { id: 33, xM: -rx, yM: ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-NW' },
  ];
}

/**
 * Automatically detects whether the user printed the current 60 mm ink-saver mini coaster
 * or the legacy 62 mm dark coaster, discovers the phone camera's true vertical FOV (focal length)
 * via 1D golden-section minimization of mean PnP reprojection error, and re-solves every captured
 * view's instantaneous 6-DoF pose with the calibrated intrinsics.
 */
export function autoCalibrateViewsFromTags(
  views: OrbitScanView[],
  tagSpecs: BoardTagSpec[],
  fallbackFovDeg = 60,
): { views: OrbitScanView[]; calibratedFovDeg: number; resolvedTagSpecs: BoardTagSpec[] } {
  const multiTagViews = views.filter((v) => (v.detectedTags?.length ?? 0) >= 2);
  if (multiTagViews.length < 2) {
    return { views, calibratedFovDeg: fallbackFovDeg, resolvedTagSpecs: tagSpecs };
  }

  const calibrateForSpecs = (specs: BoardTagSpec[]) => {
    const evalFov = (fovDeg: number): number => {
      let errSum = 0;
      let count = 0;
      for (const v of multiTagViews) {
        const K = estimateCameraIntrinsics(v.width, v.height, fovDeg);
        const pose = solveBoardPoseFromTags(v.detectedTags!, specs, K, v.pose.timestampMs);
        if (pose && Number.isFinite(pose.reprojErrorPx)) {
          errSum += pose.reprojErrorPx;
          count++;
        } else {
          errSum += 50;
          count++;
        }
      }
      return count > 0 ? errSum / count : Infinity;
    };

    // Golden-section search over realistic smartphone camera vertical FOV [40, 78] deg.
    let lo = 40;
    let hi = 78;
    const invPhi = (Math.sqrt(5) - 1) / 2;
    let c = hi - invPhi * (hi - lo);
    let d = lo + invPhi * (hi - lo);
    let fc = evalFov(c);
    let fd = evalFov(d);

    for (let iter = 0; iter < 14; iter++) {
      if (fc < fd) {
        hi = d;
        d = c;
        fd = fc;
        c = hi - invPhi * (hi - lo);
        fc = evalFov(c);
      } else {
        lo = c;
        c = d;
        fc = fd;
        d = lo + invPhi * (hi - lo);
        fd = evalFov(d);
      }
    }

    const bestFov = 0.5 * (lo + hi);
    const meanErr = evalFov(bestFov);
    return { bestFov, meanErr, specs };
  };

  // Check if these are the 4 cardinal mini coaster tags (#30..#33); if so, test both 60 mm (current)
  // and 62 mm (legacy dark printout) so either printed sheet calibrates to sub-pixel accuracy!
  const isMiniCoaster =
    tagSpecs.length === 4 &&
    tagSpecs.every((t) => t.id >= 30 && t.id <= 33) &&
    Math.abs(tagSpecs[0].xM) < 1e-4 &&
    Math.abs(tagSpecs[0].yM) > 0.04;

  let best = calibrateForSpecs(tagSpecs);
  if (isMiniCoaster) {
    const altR = Math.abs(Math.abs(tagSpecs[0].yM) - 0.06) < 0.001 ? 0.062 : 0.06;
    const b = tagSpecs[0].blackSizeM;
    const altSpecs: BoardTagSpec[] = [
      { id: 30, xM: 0, yM: -altR, zM: 0, blackSizeM: b, yawRad: 0, label: 'Coaster-S' },
      { id: 31, xM: altR, yM: 0, zM: 0, blackSizeM: b, yawRad: 0, label: 'Coaster-E' },
      { id: 32, xM: 0, yM: altR, zM: 0, blackSizeM: b, yawRad: 0, label: 'Coaster-N' },
      { id: 33, xM: -altR, yM: 0, zM: 0, blackSizeM: b, yawRad: 0, label: 'Coaster-W' },
    ];
    const alt = calibrateForSpecs(altSpecs);
    if (alt.meanErr + 0.15 < best.meanErr) {
      best = alt;
    }
  }

  const refinedViews = views.map((v) => {
    const K = estimateCameraIntrinsics(v.width, v.height, best.bestFov);
    if (v.detectedTags && v.detectedTags.length >= 1) {
      const solved = solveBoardPoseFromTags(v.detectedTags, best.specs, K, v.pose.timestampMs);
      if (solved && solved.reprojErrorPx < 5.0) {
        return { ...v, intrinsics: K, pose: solved };
      }
    }
    return { ...v, intrinsics: K };
  });

  return { views: refinedViews, calibratedFovDeg: best.bestFov, resolvedTagSpecs: best.specs };
}

/** Projects the 3D scan cylinder into an image ROI `[x0, y0, x1, y1]` plus per-row cylinder left/right edges. */
function projectScanRoi(
  view: OrbitScanView,
  volume: ScanVolume,
): { x0: number; y0: number; x1: number; y1: number; baseY: number } | null {
  const { width, height, pose, intrinsics } = view;
  const r = volume.radiusM;
  const pts: [number, number, number][] = [];
  for (const z of [volume.baseZM, volume.baseZM + volume.heightM]) {
    for (let a = 0; a < 8; a++) {
      const th = (Math.PI * 2 * a) / 8;
      pts.push([volume.centerXM + Math.cos(th) * r, volume.centerYM + Math.sin(th) * r, z]);
    }
  }

  let minU = width;
  let maxU = 0;
  let minV = height;
  let maxV = 0;
  for (const pt of pts) {
    const p = projectBoardPoint(pose, intrinsics, pt);
    if (p.zCam <= 0.03) continue;
    minU = Math.min(minU, p.u);
    maxU = Math.max(maxU, p.u);
    minV = Math.min(minV, p.v);
    maxV = Math.max(maxV, p.v);
  }

  const centerBase = projectBoardPoint(pose, intrinsics, [volume.centerXM, volume.centerYM, volume.baseZM]);
  const x0 = Math.max(1, Math.floor(minU));
  const x1 = Math.min(width - 2, Math.ceil(maxU));
  const y0 = Math.max(1, Math.floor(minV));
  const y1 = Math.min(height - 2, Math.ceil(maxV));
  if (x1 <= x0 + 6 || y1 <= y0 + 6) return null;

  return { x0, y0, x1, y1, baseY: Math.min(y1, Math.max(y0, Math.round(centerBase.v))) };
}

/**
 * Fast (< 10 ms/view) 3D-guided foreground silhouette extractor engineered for real rooms & desks:
 *  1. Excludes projected AprilTag black squares so fiducials can never bleed into the scan volume.
 *  2. Samples background color **row-by-row** strictly outside the left & right edges of the projected
 *     scan cylinder (separating white coaster paper at bottom, wood desk in middle, and wall at top).
 *  3. Runs a 2-pass color-palette GrabCut-style refinement + edge-preserving Potts smoothing +
 *     internal hole filling (keeps metallic/white armor highlights solid without fattening edges).
 *  4. Prunes disconnected floating background clutter by keeping only silhouettes anchored to the
 *     base zone (bottom half of the scan box).
 */
export function extractOrbitForegroundMask(
  view: OrbitScanView,
  volume: ScanVolume,
  tagSpecs: BoardTagSpec[] = [],
): Uint8Array {
  if (view.mask && view.mask.length === view.width * view.height) {
    return view.mask;
  }

  const { width, height, rgba, pose, intrinsics } = view;
  const mask = new Uint8Array(width * height);
  const roi = projectScanRoi(view, volume);
  if (!roi) return mask;

  const { x0, y0, x1, y1, baseY } = roi;

  // Build exclusion mask for printed AprilTag black squares + quiet zones so tags never carve as object.
  const tagExcl = new Uint8Array(width * height);
  for (const tag of tagSpecs) {
    const half = tag.blackSizeM * 0.68;
    const corners: [number, number, number][] = [
      [tag.xM - half, tag.yM - half, tag.zM],
      [tag.xM + half, tag.yM - half, tag.zM],
      [tag.xM + half, tag.yM + half, tag.zM],
      [tag.xM - half, tag.yM + half, tag.zM],
    ];
    let tMinU = width;
    let tMaxU = 0;
    let tMinV = height;
    let tMaxV = 0;
    for (const c of corners) {
      const p = projectBoardPoint(pose, intrinsics, c);
      if (p.zCam <= 0.03) continue;
      tMinU = Math.min(tMinU, Math.floor(p.u));
      tMaxU = Math.max(tMaxU, Math.ceil(p.u));
      tMinV = Math.min(tMinV, Math.floor(p.v));
      tMaxV = Math.max(tMaxV, Math.ceil(p.v));
    }
    tMinU = Math.max(0, tMinU);
    tMaxU = Math.min(width - 1, tMaxU);
    tMinV = Math.max(0, tMinV);
    tMaxV = Math.min(height - 1, tMaxV);
    for (let y = tMinV; y <= tMaxV; y++) {
      const r = y * width;
      for (let x = tMinU; x <= tMaxU; x++) tagExcl[r + x] = 1;
    }
  }

  const roiH = y1 - y0 + 1;
  const rowBgR = new Float32Array(roiH);
  const rowBgG = new Float32Array(roiH);
  const rowBgB = new Float32Array(roiH);
  const rowThresh = new Float32Array(roiH);

  // Pass 1: Row-wise left/right border background color estimation + initial foreground classification.
  for (let y = y0; y <= y1; y++) {
    const ry = y - y0;
    const row = y * width;
    let bgR = 0;
    let bgG = 0;
    let bgB = 0;
    let cnt = 0;
    const sampleXs: number[] = [];

    for (let off = 4; off <= 22; off += 3) {
      const lx = x0 - off;
      const rx = x1 + off;
      if (lx >= 1 && tagExcl[row + lx] === 0) sampleXs.push(lx);
      if (rx < width - 1 && tagExcl[row + rx] === 0) sampleXs.push(rx);
    }

    if (sampleXs.length < 3) {
      const topY = Math.max(1, y0 - 6);
      const topRow = topY * width;
      for (let x = x0; x <= x1; x += 8) {
        if (tagExcl[topRow + x] === 0) {
          const p = (topRow + x) * 4;
          bgR += rgba[p];
          bgG += rgba[p + 1];
          bgB += rgba[p + 2];
          cnt++;
        }
      }
    } else {
      for (const sx of sampleXs) {
        const p = (row + sx) * 4;
        bgR += rgba[p];
        bgG += rgba[p + 1];
        bgB += rgba[p + 2];
        cnt++;
      }
    }
    if (cnt === 0) continue;
    bgR /= cnt;
    bgG /= cnt;
    bgB /= cnt;

    let spread = 0;
    if (sampleXs.length >= 3) {
      for (const sx of sampleXs) {
        const p = (row + sx) * 4;
        spread += Math.hypot(rgba[p] - bgR, rgba[p + 1] - bgG, rgba[p + 2] - bgB);
      }
      spread /= sampleXs.length;
    }

    rowBgR[ry] = bgR;
    rowBgG[ry] = bgG;
    rowBgB[ry] = bgB;
    const bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;
    const distThresh = Math.max(30, Math.min(68, spread * 1.55 + 22));
    rowThresh[ry] = distThresh;

    for (let x = x0; x <= x1; x++) {
      if (tagExcl[row + x] === 1) continue;
      const p = (row + x) * 4;
      const cr = rgba[p];
      const cg = rgba[p + 1];
      const cb = rgba[p + 2];

      const colorDist = Math.hypot(cr - bgR, cg - bgG, cb - bgB);
      const sat = Math.max(cr, cg, cb) - Math.min(cr, cg, cb);
      const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;

      const isSoftWhitePaperShadow = bgLum > 175 && sat < 15 && lum > bgLum * 0.64;
      const isDarkMatGlare = bgLum < 95 && sat < 18 && lum > 220;

      if (!isSoftWhitePaperShadow && !isDarkMatGlare && (colorDist > distThresh || (sat > 28 && Math.abs(lum - bgLum) > 10))) {
        mask[row + x] = 1;
      }
    }
  }

  // Pass 2: Learn a compact 3-color foreground palette from high-confidence central core pixels
  // and run edge-preserving Potts refinement so shaded/painted interior parts stay clean while edges stay sharp.
  const fgSamples: [number, number, number][] = [];
  const coreX0 = Math.round(x0 + (x1 - x0) * 0.22);
  const coreX1 = Math.round(x1 - (x1 - x0) * 0.22);
  for (let y = y0; y <= y1; y += 2) {
    const r = y * width;
    for (let x = coreX0; x <= coreX1; x += 2) {
      if (mask[r + x] === 1) {
        const p = (r + x) * 4;
        fgSamples.push([rgba[p], rgba[p + 1], rgba[p + 2]]);
      }
    }
  }

  if (fgSamples.length >= 16) {
    const palette = clusterPalette3(fgSamples);
    const refined = new Uint8Array(mask);
    for (let y = Math.max(1, y0); y <= Math.min(height - 2, y1); y++) {
      const ry = y - y0;
      const r = y * width;
      const bgR = rowBgR[ry];
      const bgG = rowBgG[ry];
      const bgB = rowBgB[ry];
      const thresh = rowThresh[ry];
      for (let x = Math.max(1, x0); x <= Math.min(width - 2, x1); x++) {
        if (tagExcl[r + x] === 1) {
          refined[r + x] = 0;
          continue;
        }
        const p = (r + x) * 4;
        const cr = rgba[p];
        const cg = rgba[p + 1];
        const cb = rgba[p + 2];

        const dBg = Math.hypot(cr - bgR, cg - bgG, cb - bgB);
        let dFg = Infinity;
        for (const [pr, pg, pb] of palette) {
          const d = Math.hypot(cr - pr, cg - pg, cb - pb);
          if (d < dFg) dFg = d;
        }
        const nbFg =
          mask[r + x - 1] + mask[r + x + 1] + mask[r - width + x] + mask[r + width + x];

        // Keep pixel foreground if clearly closer to mini palette than row background OR supported by neighbors.
        if (mask[r + x] === 1) {
          if (dBg < thresh * 0.72 && dBg < dFg * 0.85 && nbFg <= 2) {
            refined[r + x] = 0;
          }
        } else if (nbFg >= 3 && dFg < 42 && dBg > thresh * 0.78) {
          refined[r + x] = 1;
        }
      }
    }
    mask.set(refined);
  }

  return cleanAndAnchorSilhouette(mask, width, height, x0, x1, y0, y1, baseY);
}

/** Fast 3-centroid k-means palette over foreground RGB samples (3 iterations, < 0.2 ms). */
function clusterPalette3(samples: [number, number, number][]): [number, number, number][] {
  const n = samples.length;
  const centers: [number, number, number][] = [
    [...samples[0]],
    [...samples[Math.floor(n / 2)]],
    [...samples[n - 1]],
  ];
  for (let it = 0; it < 3; it++) {
    const sum = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      let bestK = 0;
      let bestD = Infinity;
      for (let k = 0; k < 3; k++) {
        const c = centers[k];
        const d = (s[0] - c[0]) ** 2 + (s[1] - c[1]) ** 2 + (s[2] - c[2]) ** 2;
        if (d < bestD) {
          bestD = d;
          bestK = k;
        }
      }
      sum[bestK][0] += s[0];
      sum[bestK][1] += s[1];
      sum[bestK][2] += s[2];
      sum[bestK][3] += 1;
    }
    for (let k = 0; k < 3; k++) {
      if (sum[k][3] > 0) {
        centers[k] = [sum[k][0] / sum[k][3], sum[k][1] / sum[k][3], sum[k][2] / sum[k][3]];
      }
    }
  }
  return centers;
}

/**
 * Removes 1-px speckle/grid lines (3x3 majority filter, NO fattening dilation!) and keeps only
 * foreground components anchored to the base zone so floating background clutter is discarded.
 */
function cleanAndAnchorSilhouette(
  mask: Uint8Array,
  w: number,
  h: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  baseY: number,
): Uint8Array {
  const clean = new Uint8Array(w * h);
  for (let y = Math.max(1, y0); y <= Math.min(h - 2, y1); y++) {
    const r = y * w;
    for (let x = Math.max(1, x0); x <= Math.min(w - 2, x1); x++) {
      const s =
        mask[r - w + x - 1] + mask[r - w + x] + mask[r - w + x + 1] +
        mask[r + x - 1] + mask[r + x] + mask[r + x + 1] +
        mask[r + w + x - 1] + mask[r + w + x] + mask[r + w + x + 1];
      if (s >= 5) clean[r + x] = 1;
    }
  }

  // Connected-component pruning: keep only components touching the lower 50% (base anchor zone)
  // around the center of the scan ring.
  const visited = new Uint8Array(w * h);
  const queue = new Int32Array((x1 - x0 + 3) * (y1 - y0 + 3));
  const out = new Uint8Array(w * h);
  const anchorTopY = Math.round(y0 + (baseY - y0) * 0.45);
  const centerX = 0.5 * (x0 + x1);
  const halfSpanX = 0.42 * (x1 - x0);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const start = y * w + x;
      if (clean[start] === 0 || visited[start] === 1) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;
      let touchesBaseZone = false;

      while (head < tail) {
        const cur = queue[head++];
        const cy = (cur / w) | 0;
        const cx = cur - cy * w;
        if (cy >= anchorTopY && Math.abs(cx - centerX) <= halfSpanX) {
          touchesBaseZone = true;
        }
        if (cx > x0 && clean[cur - 1] === 1 && visited[cur - 1] === 0) {
          visited[cur - 1] = 1;
          queue[tail++] = cur - 1;
        }
        if (cx < x1 && clean[cur + 1] === 1 && visited[cur + 1] === 0) {
          visited[cur + 1] = 1;
          queue[tail++] = cur + 1;
        }
        if (cy > y0 && clean[cur - w] === 1 && visited[cur - w] === 0) {
          visited[cur - w] = 1;
          queue[tail++] = cur - w;
        }
        if (cy < y1 && clean[cur + w] === 1 && visited[cur + w] === 0) {
          visited[cur + w] = 1;
          queue[tail++] = cur + w;
        }
      }

      if (touchesBaseZone && tail >= 24) {
        for (let i = 0; i < tail; i++) {
          out[queue[i]] = 1;
        }
      }
    }
  }

  // Fill enclosed internal holes (e.g., white/silver paint highlights inside a silhouette) via
  // flood fill of background pixels from the ROI border!
  const bgReach = new Uint8Array(w * h);
  let fHead = 0;
  let fTail = 0;
  for (let x = x0; x <= x1; x++) {
    const top = y0 * w + x;
    const bot = y1 * w + x;
    if (out[top] === 0 && bgReach[top] === 0) { bgReach[top] = 1; queue[fTail++] = top; }
    if (out[bot] === 0 && bgReach[bot] === 0) { bgReach[bot] = 1; queue[fTail++] = bot; }
  }
  for (let y = y0; y <= y1; y++) {
    const left = y * w + x0;
    const right = y * w + x1;
    if (out[left] === 0 && bgReach[left] === 0) { bgReach[left] = 1; queue[fTail++] = left; }
    if (out[right] === 0 && bgReach[right] === 0) { bgReach[right] = 1; queue[fTail++] = right; }
  }
  while (fHead < fTail) {
    const cur = queue[fHead++];
    const cy = (cur / w) | 0;
    const cx = cur - cy * w;
    if (cx > x0 && out[cur - 1] === 0 && bgReach[cur - 1] === 0) { bgReach[cur - 1] = 1; queue[fTail++] = cur - 1; }
    if (cx < x1 && out[cur + 1] === 0 && bgReach[cur + 1] === 0) { bgReach[cur + 1] = 1; queue[fTail++] = cur + 1; }
    if (cy > y0 && out[cur - w] === 0 && bgReach[cur - w] === 0) { bgReach[cur - w] = 1; queue[fTail++] = cur - w; }
    if (cy < y1 && out[cur + w] === 0 && bgReach[cur + w] === 0) { bgReach[cur + w] = 1; queue[fTail++] = cur + w; }
  }
  for (let y = y0; y <= y1; y++) {
    const r = y * w;
    for (let x = x0; x <= x1; x++) {
      if (out[r + x] === 0 && bgReach[r + x] === 0) {
        out[r + x] = 1;
      }
    }
  }

  return out;
}

function invert3x3(m: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

/** Builds exact 3x3 world-plane (z = zPlane) <-> image homographies H and H^-1 for a calibrated view. */
function buildPlaneZHomography(
  view: OrbitScanView,
  zPlane: number,
): { H: number[]; Hinv: number[] } | null {
  const { R, t } = view.pose;
  const { fx, fy, cx, cy } = view.intrinsics;
  const p00 = R[0], p01 = R[1], p02 = R[2] * zPlane + t[0];
  const p10 = R[3], p11 = R[4], p12 = R[5] * zPlane + t[1];
  const p20 = R[6], p21 = R[7], p22 = R[8] * zPlane + t[2];
  const H = [
    fx * p00 + cx * p20, fx * p01 + cx * p21, fx * p02 + cx * p22,
    fy * p10 + cy * p20, fy * p11 + cy * p21, fy * p12 + cy * p22,
    p20, p21, p22,
  ];
  const Hinv = invert3x3(H);
  return Hinv ? { H, Hinv } : null;
}

function medianOfSmall(arr: Float32Array, n: number): number {
  for (let i = 1; i < n; i++) {
    const v = arr[i];
    let j = i - 1;
    while (j >= 0 && arr[j] > v) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = v;
  }
  return n % 2 === 1 ? arr[n >> 1] : 0.5 * (arr[(n >> 1) - 1] + arr[n >> 1]);
}

function colorChromaDiff(r: number, g: number, b: number, br: number, bg: number, bb: number): number {
  const dRgb = Math.hypot(r - br, g - bg, b - bb);
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  const bLum = 0.299 * br + 0.587 * bg + 0.114 * bb;
  const dChr = Math.hypot(
    (r - lum) - (br - bLum),
    (g - lum) - (bg - bLum),
    (b - lum) - (bb - bLum),
  );
  return dRgb + 1.15 * dChr;
}

/**
 * Multi-view z = baseZM plane-parallax median foreground extractor:
 *  1. Warps all N calibrated views onto the flat z = baseZM floor plane and takes the per-cell median
 *     RGB, automatically recovering the exact empty coaster + all 4 AprilTags + border + desk/carpet
 *     with the 3D miniature completely vanished!
 *  2. Replaces any foot-occluded center disk using clean paper samples from the tag-free surrounding
 *     pockets (when uniform), so the model's base/feet stand out sharply.
 *  3. Projects the clean floor map back into each view with a 5-tap (+/-2 px) minimum chroma-weighted
 *     difference, eliminating tag-edge & coaster-margin halos without EVER punching holes through
 *     models that occlude the rear AprilTags.
 *  4. Falls back seamlessly to row-wise border colors for high-horizon pixels projecting beyond the
 *     floor map (e.g., tall heads against a distant wall at low camera angles).
 */
export function extractMultiViewPlaneParallaxMasks(
  views: OrbitScanView[],
  volume: ScanVolume,
  kind: ScanTargetKind = 'mini',
  tagSpecs: BoardTagSpec[] = [],
): Uint8Array[] {
  if (views.every((v) => v.mask && v.mask.length === v.width * v.height)) {
    return views.map((v) => v.mask!);
  }
  if (views.length < 4) {
    return views.map((v) => extractOrbitForegroundMask(v, volume, tagSpecs));
  }

  const homos = views.map((v) => buildPlaneZHomography(v, volume.baseZM));
  if (homos.some((h) => h === null)) {
    return views.map((v) => extractOrbitForegroundMask(v, volume, tagSpecs));
  }

  // 1. Build clean z = baseZM median ortho-map centered on the scan volume.
  const mapSize = 220;
  const mapHalf = Math.max(volume.radiusM * 2.2, kind === 'terrain' ? 0.26 : 0.21);
  const cellStep = (mapHalf * 2) / mapSize;
  const mapR = new Float32Array(mapSize * mapSize);
  const mapG = new Float32Array(mapSize * mapSize);
  const mapB = new Float32Array(mapSize * mapSize);
  const mapValid = new Uint8Array(mapSize * mapSize);

  const rArr = new Float32Array(views.length);
  const gArr = new Float32Array(views.length);
  const bArr = new Float32Array(views.length);
  const dArr = new Float32Array(views.length);

  for (let my = 0; my < mapSize; my++) {
    const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
    for (let mx = 0; mx < mapSize; mx++) {
      const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
      let cnt = 0;
      for (let k = 0; k < views.length; k++) {
        const H = homos[k]!.H;
        const denom = H[6] * wx + H[7] * wy + H[8];
        if (denom <= 0.04) continue;
        const u = Math.round((H[0] * wx + H[1] * wy + H[2]) / denom);
        const vp = Math.round((H[3] * wx + H[4] * wy + H[5]) / denom);
        const v = views[k];
        if (u < 1 || u >= v.width - 1 || vp < 1 || vp >= v.height - 1) continue;
        const idx = (vp * v.width + u) * 4;
        rArr[cnt] = v.rgba[idx];
        gArr[cnt] = v.rgba[idx + 1];
        bArr[cnt] = v.rgba[idx + 2];
        cnt++;
      }
      if (cnt >= 3) {
        // Compute per-channel median AND cross-view MAD so non-planar backgrounds (walls, vertical
        // box sides, chair legs) automatically mark themselves invalid and use row-border fallback!
        const rTmp = rArr.slice(0, cnt);
        const gTmp = gArr.slice(0, cnt);
        const bTmp = bArr.slice(0, cnt);
        const mr = medianOfSmall(rTmp, cnt);
        const mg = medianOfSmall(gTmp, cnt);
        const mb = medianOfSmall(bTmp, cnt);
        for (let i = 0; i < cnt; i++) {
          dArr[i] = Math.hypot(rArr[i] - mr, gArr[i] - mg, bArr[i] - mb);
        }
        medianOfSmall(dArr, cnt);
        // Require at least ~75% of views to agree on this (X, Y, z0) color; off-plane walls,
        // vertical box sides, or room clutter disagree across >25% of views and use border fallback!
        const p75 = dArr[Math.min(cnt - 1, Math.floor((cnt - 1) * 0.75))];
        if (p75 < 42) {
          const mIdx = my * mapSize + mx;
          mapR[mIdx] = mr;
          mapG[mIdx] = mg;
          mapB[mIdx] = mb;
          mapValid[mIdx] = 1;
        }
      }
    }
  }

  // 2. Sample clean paper/mat color from tag-free pockets surrounding the object center,
  //    and replace foot-occluded center-stage cells when the coaster stage is uniform.
  const pR: number[] = [];
  const pG: number[] = [];
  const pB: number[] = [];
  const isNearTag = (wx: number, wy: number): boolean => {
    for (const tag of tagSpecs) {
      const pad = tag.blackSizeM * 0.82;
      if (Math.abs(wx - tag.xM) <= pad && Math.abs(wy - tag.yM) <= pad) return true;
    }
    return false;
  };

  const innerR = kind === 'terrain' ? 0.052 : 0.036;
  const outerR = kind === 'terrain' ? 0.102 : 0.068;
  for (let my = 0; my < mapSize; my++) {
    const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
    const dy = wy - volume.centerYM;
    for (let mx = 0; mx < mapSize; mx++) {
      const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
      const dx = wx - volume.centerXM;
      const mIdx = my * mapSize + mx;
      if (!mapValid[mIdx]) continue;
      const dist = Math.hypot(dx, dy);
      if (dist >= innerR && dist <= outerR && !isNearTag(wx, wy)) {
        pR.push(mapR[mIdx]);
        pG.push(mapG[mIdx]);
        pB.push(mapB[mIdx]);
      }
    }
  }

  let cleanedCenterWithPaper = false;
  const cleanR = kind === 'terrain' ? 0.05 : 0.035;

  if (pR.length >= 40) {
    pR.sort((a, b) => a - b);
    pG.sort((a, b) => a - b);
    pB.sort((a, b) => a - b);
    const medR = pR[pR.length >> 1];
    const medG = pG[pG.length >> 1];
    const medB = pB[pB.length >> 1];

    // Check uniformity (MAD) so we only fill uniform coaster/mat stages.
    let madSum = 0;
    for (let i = 0; i < pR.length; i += 2) {
      madSum += Math.hypot(pR[i] - medR, pG[i] - medG, pB[i] - medB);
    }
    const meanDev = madSum / Math.max(1, Math.ceil(pR.length / 2));

    if (meanDev < 38) {
      cleanedCenterWithPaper = true;
      for (let my = 0; my < mapSize; my++) {
        const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
        const dy = wy - volume.centerYM;
        for (let mx = 0; mx < mapSize; mx++) {
          const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
          const dx = wx - volume.centerXM;
          if (Math.hypot(dx, dy) < cleanR) {
            const mIdx = my * mapSize + mx;
            mapR[mIdx] = medR;
            mapG[mIdx] = medG;
            mapB[mIdx] = medB;
            mapValid[mIdx] = 1;
          }
        }
      }
    }
  }

  // If no uniform outer coaster ring was available, clear the inner foot-footprint disk from the
  // floor map so the object's own base never masks itself out; row-border fallback handles it cleanly.
  if (!cleanedCenterWithPaper) {
    const footR = Math.min(cleanR, volume.radiusM * 0.72);
    for (let my = 0; my < mapSize; my++) {
      const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
      const dy = wy - volume.centerYM;
      for (let mx = 0; mx < mapSize; mx++) {
        const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
        const dx = wx - volume.centerXM;
        if (Math.hypot(dx, dy) < footR) {
          mapValid[my * mapSize + mx] = 0;
        }
      }
    }
  }

  // 3. Project the clean floor map into each view and compute 5-tap parallax + chroma masks.
  const tapOffsets = [
    [0, 0],
    [-2, 0],
    [2, 0],
    [0, -2],
    [0, 2],
  ];
  const masks: Uint8Array[] = [];

  for (let k = 0; k < views.length; k++) {
    const v = views[k];
    if (v.mask && v.mask.length === v.width * v.height) {
      masks.push(v.mask);
      continue;
    }

    const { width, height, rgba } = v;
    const mask = new Uint8Array(width * height);
    const roi = projectScanRoi(v, volume);
    if (!roi) {
      masks.push(mask);
      continue;
    }

    const x0 = Math.max(2, roi.x0);
    const x1 = Math.min(width - 3, roi.x1);
    const y0 = Math.max(2, roi.y0);
    const y1 = Math.min(height - 3, roi.y1);
    const Hi = homos[k]!.Hinv;

    const px0 = Math.max(0, x0 - 2);
    const px1 = Math.min(width - 1, x1 + 2);
    const py0 = Math.max(0, y0 - 2);
    const py1 = Math.min(height - 1, y1 + 2);
    const rw = px1 - px0 + 1;
    const rh = py1 - py0 + 1;
    const bgR = new Float32Array(rw * rh);
    const bgG = new Float32Array(rw * rh);
    const bgB = new Float32Array(rw * rh);
    const bgOk = new Uint8Array(rw * rh);

    for (let y = py0; y <= py1; y++) {
      const ry = (y - py0) * rw;
      const wBaseX = Hi[1] * y + Hi[2];
      const wBaseY = Hi[4] * y + Hi[5];
      const wBaseD = Hi[7] * y + Hi[8];
      for (let x = px0; x <= px1; x++) {
        const denom = Hi[6] * x + wBaseD;
        if (Math.abs(denom) < 1e-9) continue;
        const wx = (Hi[0] * x + wBaseX) / denom;
        const wy = (Hi[3] * x + wBaseY) / denom;
        const mx = Math.round((wx - (volume.centerXM - mapHalf)) / cellStep - 0.5);
        const my = Math.round((wy - (volume.centerYM - mapHalf)) / cellStep - 0.5);
        if (mx < 0 || mx >= mapSize || my < 0 || my >= mapSize) continue;
        const mIdx = my * mapSize + mx;
        if (!mapValid[mIdx]) continue;
        const ri = ry + (x - px0);
        bgR[ri] = mapR[mIdx];
        bgG[ri] = mapG[mIdx];
        bgB[ri] = mapB[mIdx];
        bgOk[ri] = 1;
      }
    }

    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      // Lazy row-border fallback ONLY if a high-horizon / off-plane pixel has no valid floor-map entry.
      let fallbackComputed = false;
      let fbValid = false;
      let fbR = 0, fbG = 0, fbB = 0, fbThresh = 42;

      for (let x = x0; x <= x1; x++) {
        const pIdx = (row + x) * 4;
        const cr = rgba[pIdx];
        const cg = rgba[pIdx + 1];
        const cb = rgba[pIdx + 2];

        let minScore = Infinity;
        let matchedBgLum = 128;
        let validTaps = 0;

        for (let t = 0; t < tapOffsets.length; t++) {
          const ri = (y + tapOffsets[t][1] - py0) * rw + (x + tapOffsets[t][0] - px0);
          if (!bgOk[ri]) continue;
          validTaps++;
          const br = bgR[ri];
          const bg = bgG[ri];
          const bb = bgB[ri];
          const s = colorChromaDiff(cr, cg, cb, br, bg, bb);
          if (s < minScore) {
            minScore = s;
            matchedBgLum = 0.299 * br + 0.587 * bg + 0.114 * bb;
          }
        }

        if (validTaps > 0) {
          const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
          const sat = Math.max(cr, cg, cb) - Math.min(cr, cg, cb);
          const isSoftShadow =
            matchedBgLum > 165 && sat < 16 && lum > matchedBgLum * 0.62 && lum < matchedBgLum;
          if (!isSoftShadow && minScore > 36) {
            mask[row + x] = 1;
          }
        } else {
          // Off-plane wall/horizon pixels: estimate background strictly from left/right outer strips (or top row).
          if (!fallbackComputed) {
            fallbackComputed = true;
            let sR = 0, sG = 0, sB = 0, sCnt = 0;
            for (let off = 4; off <= 24; off += 4) {
              const lx = x0 - off;
              const rx = x1 + off;
              if (lx >= 1) {
                const p = (row + lx) * 4;
                sR += rgba[p]; sG += rgba[p + 1]; sB += rgba[p + 2]; sCnt++;
              }
              if (rx < width - 1) {
                const p = (row + rx) * 4;
                sR += rgba[p]; sG += rgba[p + 1]; sB += rgba[p + 2]; sCnt++;
              }
            }
            if (sCnt === 0) {
              const edgeRow = Math.max(1, y0 - 2) * width;
              for (let ex = 2; ex < width - 2; ex += Math.max(2, (width / 16) | 0)) {
                const p = (edgeRow + ex) * 4;
                sR += rgba[p]; sG += rgba[p + 1]; sB += rgba[p + 2]; sCnt++;
              }
            }
            if (sCnt > 0) {
              fbR = sR / sCnt; fbG = sG / sCnt; fbB = sB / sCnt;
              fbThresh = 42;
              fbValid = true;
            }
          }
          if (fbValid && colorChromaDiff(cr, cg, cb, fbR, fbG, fbB) > fbThresh) {
            mask[row + x] = 1;
          }
        }
      }
    }

    // 3x3 majority denoise + small-speckle removal + internal enclosed hole fill (no base-disconnect deletion!).
    const clean = new Uint8Array(width * height);
    for (let y = Math.max(1, y0); y <= Math.min(height - 2, y1); y++) {
      const r = y * width;
      for (let x = Math.max(1, x0); x <= Math.min(width - 2, x1); x++) {
        const s =
          mask[r - width + x - 1] + mask[r - width + x] + mask[r - width + x + 1] +
          mask[r + x - 1] + mask[r + x] + mask[r + x + 1] +
          mask[r + width + x - 1] + mask[r + width + x] + mask[r + width + x + 1];
        if (s >= 5) clean[r + x] = 1;
      }
    }

    const visited = new Uint8Array(width * height);
    const queue = new Int32Array((x1 - x0 + 3) * (y1 - y0 + 3));
    const out = new Uint8Array(width * height);
    const minCompPx = Math.max(24, Math.round((x1 - x0) * (y1 - y0) * 0.0005));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const start = y * width + x;
        if (clean[start] === 0 || visited[start] === 1) continue;
        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        visited[start] = 1;
        while (head < tail) {
          const cur = queue[head++];
          const cy = (cur / width) | 0;
          const cx = cur - cy * width;
          if (cx > x0 && clean[cur - 1] === 1 && visited[cur - 1] === 0) { visited[cur - 1] = 1; queue[tail++] = cur - 1; }
          if (cx < x1 && clean[cur + 1] === 1 && visited[cur + 1] === 0) { visited[cur + 1] = 1; queue[tail++] = cur + 1; }
          if (cy > y0 && clean[cur - width] === 1 && visited[cur - width] === 0) { visited[cur - width] = 1; queue[tail++] = cur - width; }
          if (cy < y1 && clean[cur + width] === 1 && visited[cur + width] === 0) { visited[cur + width] = 1; queue[tail++] = cur + width; }
        }
        if (tail >= minCompPx) {
          for (let i = 0; i < tail; i++) out[queue[i]] = 1;
        }
      }
    }

    const bgReach = new Uint8Array(width * height);
    let fHead = 0;
    let fTail = 0;
    for (let x = x0; x <= x1; x++) {
      const top = y0 * width + x;
      const bot = y1 * width + x;
      if (out[top] === 0 && bgReach[top] === 0) { bgReach[top] = 1; queue[fTail++] = top; }
      if (out[bot] === 0 && bgReach[bot] === 0) { bgReach[bot] = 1; queue[fTail++] = bot; }
    }
    for (let y = y0; y <= y1; y++) {
      const left = y * width + x0;
      const right = y * width + x1;
      if (out[left] === 0 && bgReach[left] === 0) { bgReach[left] = 1; queue[fTail++] = left; }
      if (out[right] === 0 && bgReach[right] === 0) { bgReach[right] = 1; queue[fTail++] = right; }
    }
    while (fHead < fTail) {
      const cur = queue[fHead++];
      const cy = (cur / width) | 0;
      const cx = cur - cy * width;
      if (cx > x0 && out[cur - 1] === 0 && bgReach[cur - 1] === 0) { bgReach[cur - 1] = 1; queue[fTail++] = cur - 1; }
      if (cx < x1 && out[cur + 1] === 0 && bgReach[cur + 1] === 0) { bgReach[cur + 1] = 1; queue[fTail++] = cur + 1; }
      if (cy > y0 && out[cur - width] === 0 && bgReach[cur - width] === 0) { bgReach[cur - width] = 1; queue[fTail++] = cur - width; }
      if (cy < y1 && out[cur + width] === 0 && bgReach[cur + width] === 0) { bgReach[cur + width] = 1; queue[fTail++] = cur + width; }
    }
    for (let y = y0; y <= y1; y++) {
      const r = y * width;
      for (let x = x0; x <= x1; x++) {
        if (out[r + x] === 0 && bgReach[r + x] === 0) out[r + x] = 1;
      }
    }

    masks.push(out);
  }

  return masks;
}

/** Fast coarse 3D pass that discovers the exact tight object center and extent inside a generous search volume. */
function findTightObjectVolume(
  views: OrbitScanView[],
  masks: Uint8Array[],
  searchVolume: ScanVolume,
  consensusThreshold: number,
): ScanVolume | null {
  const nx = 32;
  const ny = 32;
  const nz = 36;
  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const field = new Float32Array(px * py * pz);
  const dx = (searchVolume.radiusM * 2) / nx;
  const dy = (searchVolume.radiusM * 2) / ny;
  const dz = searchVolume.heightM / nz;
  const xStart = searchVolume.centerXM - searchVolume.radiusM;
  const yStart = searchVolume.centerYM - searchVolume.radiusM;
  const zStart = searchVolume.baseZM + 0.0015;
  const idx3 = (ix: number, iy: number, iz: number) => (iz * py + iy) * px + ix;

  for (let iz = 0; iz < nz; iz++) {
    const wz = zStart + (iz + 0.5) * dz;
    for (let iy = 0; iy < ny; iy++) {
      const wy = yStart + (iy + 0.5) * dy;
      for (let ix = 0; ix < nx; ix++) {
        const wx = xStart + (ix + 0.5) * dx;
        const relX = wx - searchVolume.centerXM;
        const relY = wy - searchVolume.centerYM;
        if (relX * relX + relY * relY > searchVolume.radiusM * searchVolume.radiusM * 1.05) continue;

        let seen = 0;
        let hits = 0;
        for (let k = 0; k < views.length; k++) {
          const v = views[k];
          const p = projectBoardPoint(v.pose, v.intrinsics, [wx, wy, wz]);
          if (p.zCam <= 0.03) continue;
          const u = Math.round(p.u);
          const vp = Math.round(p.v);
          if (u < 0 || u >= v.width || vp < 0 || vp >= v.height) continue;
          seen++;
          if (masks[k][vp * v.width + u] > 0) hits++;
        }
        if (seen >= Math.min(4, views.length)) {
          const frac = hits / seen;
          if (frac >= consensusThreshold) {
            field[idx3(ix + 1, iy + 1, iz + 1)] = frac;
          }
        }
      }
    }
  }

  keepLargestConnectedComponent3D(field, px, py, pz, consensusThreshold);

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let maxZ = -Infinity;
  let count = 0;

  for (let iz = 1; iz <= nz; iz++) {
    const wz = zStart + (iz - 0.5) * dz;
    for (let iy = 1; iy <= ny; iy++) {
      const wy = yStart + (iy - 0.5) * dy;
      for (let ix = 1; ix <= nx; ix++) {
        if (field[idx3(ix, iy, iz)] < consensusThreshold) continue;
        const wx = xStart + (ix - 0.5) * dx;
        if (wx < minX) minX = wx;
        if (wx > maxX) maxX = wx;
        if (wy < minY) minY = wy;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
        count++;
      }
    }
  }

  if (count < 6) return null;
  const padM = 0.012;
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const halfExtent = Math.max(0.5 * (maxX - minX), 0.5 * (maxY - minY));
  return {
    centerXM: cx,
    centerYM: cy,
    baseZM: searchVolume.baseZM,
    radiusM: Math.min(searchVolume.radiusM, Math.max(0.022, halfExtent + padM)),
    heightM: Math.min(searchVolume.heightM, Math.max(0.028, (maxZ - searchVolume.baseZM) + padM)),
  };
}

/**
 * Reconstructs a watertight, vertex-colored, metric 3D surface mesh from calibrated multi-view
 * orbit images around a fiducial anchor using:
 *  1. High-resolution strict visual-hull voxel carving (auto-discovers exact metric object scale!)
 *  2. Largest-component 3D denoising + subtle smoothing
 *  3. Naive Surface Nets watertight surface extraction + Taubin zero-shrink smoothing
 *  4. Normal-weighted, visibility-checked multi-view RGB vertex coloring
 */
export function reconstructMeshDataFromOrbitViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: {
    gridXY?: number;
    gridZ?: number;
    consensusThreshold?: number;
    tagSpecs?: BoardTagSpec[];
    precomputedMasks?: Uint8Array[];
  } = {},
): ReconstructedMeshData {
  if (views.length < 3) {
    throw new Error('Need at least 3 orbit viewpoints to reconstruct a 3D mesh.');
  }

  const nx = options.gridXY ?? 56;
  const ny = options.gridXY ?? 56;
  const nz = options.gridZ ?? 64;
  // High consensus (0.85+) produces crisp miniature limbs & weapons instead of bloated cylinders!
  const consensusThreshold = options.consensusThreshold ?? (views.length >= 8 ? 0.85 : 0.8);

  // 1. Obtain foreground silhouette masks for all views (prefer multi-view plane-parallax model).
  const masks =
    options.precomputedMasks && options.precomputedMasks.length === views.length
      ? options.precomputedMasks
      : extractMultiViewPlaneParallaxMasks(views, volume, 'mini', options.tagSpecs);

  // 2. Carve padded 3D occupancy scalar field (1-voxel zero border guarantees watertight surface).
  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const field = new Float32Array(px * py * pz);
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  // Lift carving 1.5 mm above z = 0 so flat coaster ink/crosshairs and floor shadows never carve as a bottom slab.
  const zStart = volume.baseZM + 0.0015;

  const idx3 = (ix: number, iy: number, iz: number) => (iz * py + iy) * px + ix;

  for (let iz = 0; iz < nz; iz++) {
    const wz = zStart + (iz + 0.5) * dz;
    for (let iy = 0; iy < ny; iy++) {
      const wy = yStart + (iy + 0.5) * dy;
      for (let ix = 0; ix < nx; ix++) {
        const wx = xStart + (ix + 0.5) * dx;
        const relX = wx - volume.centerXM;
        const relY = wy - volume.centerYM;
        if (relX * relX + relY * relY > volume.radiusM * volume.radiusM * 1.05) continue;

        let seen = 0;
        let hits = 0;
        for (let k = 0; k < views.length; k++) {
          const v = views[k];
          const p = projectBoardPoint(v.pose, v.intrinsics, [wx, wy, wz]);
          if (p.zCam <= 0.03) continue;
          const u = Math.round(p.u);
          const vp = Math.round(p.v);
          if (u < 0 || u >= v.width || vp < 0 || vp >= v.height) continue;
          seen++;
          if (masks[k][vp * v.width + u] > 0) hits++;
        }

        if (seen >= Math.min(4, views.length)) {
          const frac = hits / seen;
          if (frac >= consensusThreshold) {
            field[idx3(ix + 1, iy + 1, iz + 1)] = frac;
          }
        }
      }
    }
  }

  keepLargestConnectedComponent3D(field, px, py, pz, consensusThreshold);

  let occupiedVoxels = 0;
  for (let i = 0; i < field.length; i++) {
    if (field[i] >= consensusThreshold) occupiedVoxels++;
  }
  if (occupiedVoxels < 10) {
    throw new Error(
      'Could not isolate the model inside the fiducial ring. Keep the coaster flat, avoid overlapping the tags, and ensure good lighting.',
    );
  }

  const smooth = smoothScalarField3D(field, px, py, pz);
  const rawMesh = extractSurfaceNets(smooth, px, py, pz, 0.45, xStart - dx, yStart - dy, zStart - dz, dx, dy, dz);
  if (rawMesh.indices.length === 0) {
    throw new Error('Surface extraction produced an empty mesh.');
  }

  taubinSmoothMesh(rawMesh.positions, rawMesh.indices, 2);
  const normals = computeVertexNormals(rawMesh.positions, rawMesh.indices);
  const colors = projectVertexColorsFromViews(
    rawMesh.positions,
    normals,
    views,
    masks,
    field,
    px,
    py,
    pz,
    xStart - dx,
    yStart - dy,
    zStart - dz,
    dx,
    dy,
    dz,
    consensusThreshold,
  );

  // Auto-tight-crop into centered object-local coordinates with exact metric base at Z = 0.
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  const vCount = rawMesh.positions.length / 3;
  for (let i = 0; i < vCount; i++) {
    const x = rawMesh.positions[i * 3];
    const y = rawMesh.positions[i * 3 + 1];
    const z = rawMesh.positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  for (let i = 0; i < vCount; i++) {
    rawMesh.positions[i * 3] -= cx;
    rawMesh.positions[i * 3 + 1] -= cy;
    rawMesh.positions[i * 3 + 2] -= minZ;
  }

  return {
    positions: rawMesh.positions,
    normals,
    colors,
    indices: rawMesh.indices,
    vertexCount: vCount,
    triangleCount: rawMesh.indices.length / 3,
    sizeM: [maxX - minX, maxY - minY, maxZ - minZ],
    occupiedVoxels,
  };
}

/**
 * Pure-math extraction of elevated horizontal walkable support planes (e.g., 2nd-story ruin floors)
 * directly from indexed Z-up mesh buffers—safe inside Web Workers with zero Three.js dependency.
 */
export function extractSupportPlanesFromMeshData(
  meshData: ReconstructedMeshData,
  idPrefix: string,
  minAreaM2 = 0.0012,
): SupportPlane[] {
  const { positions, indices } = meshData;
  const bands = new Map<
    number,
    { zSum: number; area: number; minX: number; maxX: number; minY: number; maxY: number }
  >();

  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
    const bx = positions[ib], by = positions[ib + 1], bz = positions[ib + 2];
    const cx = positions[ic], cy = positions[ic + 1], cz = positions[ic + 2];

    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const twoArea = Math.hypot(nx, ny, nz);
    if (twoArea < 1e-8 || nz / twoArea < 0.9) continue;

    const zMean = (az + bz + cz) / 3;
    if (zMean < 0.015) continue;

    const bin = Math.round(zMean / 0.012);
    const area = twoArea * 0.5;
    const minX = Math.min(ax, bx, cx);
    const maxX = Math.max(ax, bx, cx);
    const minY = Math.min(ay, by, cy);
    const maxY = Math.max(ay, by, cy);

    const cur = bands.get(bin);
    if (!cur) {
      bands.set(bin, { zSum: zMean * area, area, minX, maxX, minY, maxY });
    } else {
      cur.zSum += zMean * area;
      cur.area += area;
      cur.minX = Math.min(cur.minX, minX);
      cur.maxX = Math.max(cur.maxX, maxX);
      cur.minY = Math.min(cur.minY, minY);
      cur.maxY = Math.max(cur.maxY, maxY);
    }
  }

  const planes: SupportPlane[] = [];
  let idx = 0;
  for (const b of bands.values()) {
    if (b.area < minAreaM2) continue;
    const zAvg = b.zSum / b.area;
    planes.push({
      id: `${idPrefix}-layer-${idx++}`,
      zM: zAvg,
      minXM: b.minX,
      maxXM: b.maxX,
      minYM: b.minY,
      maxYM: b.maxY,
      label: `Elevated Surface (${(zAvg / INCH_TO_M).toFixed(1)}")`,
    });
  }
  return planes.sort((a, b) => a.zM - b.zM);
}

/**
 * Encodes a Board Z-up ReconstructedMeshData into a standard glTF 2.0 binary (.glb) ArrayBuffer
 * (converted to glTF Y-up convention: x' = x, y' = z, z' = -y) with zero browser-only FileReader
 * dependencies—works identically on mobile browsers, Web Workers, and Node tests.
 */
export function encodeScanToGlbBinary(meshData: ReconstructedMeshData, name = 'scanned-asset'): ArrayBuffer {
  const vCount = meshData.vertexCount;
  const iCount = meshData.indices.length;

  const posGltf = new Float32Array(vCount * 3);
  const normGltf = new Float32Array(vCount * 3);
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < vCount; i++) {
    const x = meshData.positions[i * 3];
    const y = meshData.positions[i * 3 + 2];
    const z = -meshData.positions[i * 3 + 1];
    posGltf[i * 3] = x;
    posGltf[i * 3 + 1] = y;
    posGltf[i * 3 + 2] = z;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;

    const nx = meshData.normals[i * 3];
    const ny = meshData.normals[i * 3 + 2];
    const nz = -meshData.normals[i * 3 + 1];
    const nLen = Math.hypot(nx, ny, nz) + 1e-12;
    normGltf[i * 3] = nx / nLen;
    normGltf[i * 3 + 1] = ny / nLen;
    normGltf[i * 3 + 2] = nz / nLen;
  }

  const colGltf = new Float32Array(meshData.colors);
  const idxGltf = new Uint32Array(meshData.indices);

  const posBytes = posGltf.byteLength;
  const normBytes = normGltf.byteLength;
  const colBytes = colGltf.byteLength;
  const idxBytes = idxGltf.byteLength;
  const binRawLength = posBytes + normBytes + colBytes + idxBytes;
  const binPaddedLength = (binRawLength + 3) & ~3;

  const gltfJson = {
    asset: { version: '2.0', generator: 'AR-of-War OrbitScanner' },
    scene: 0,
    scenes: [{ name, nodes: [0] }],
    nodes: [{ name, mesh: 0 }],
    materials: [
      {
        name: 'ScannedVertexColorMat',
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          metallicFactor: 0.14,
          roughnessFactor: 0.72,
        },
      },
    ],
    meshes: [
      {
        name,
        primitives: [
          {
            attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
            indices: 3,
            material: 0,
          },
        ],
      },
    ],
    buffers: [{ byteLength: binRawLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes, byteLength: normBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes + normBytes, byteLength: colBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes + normBytes + colBytes, byteLength: idxBytes, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vCount, type: 'VEC3', min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      { bufferView: 1, componentType: 5126, count: vCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: vCount, type: 'VEC3' },
      { bufferView: 3, componentType: 5125, count: iCount, type: 'SCALAR' },
    ],
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(gltfJson));
  const jsonPaddedLength = (jsonBytes.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonPaddedLength + 8 + binPaddedLength;

  const glb = new ArrayBuffer(totalLength);
  const view = new DataView(glb);
  const u8 = new Uint8Array(glb);

  view.setUint32(0, 0x46546c67, true); // "glTF"
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);

  let offset = 12;
  view.setUint32(offset, jsonPaddedLength, true);
  view.setUint32(offset + 4, 0x4e4f534a, true); // "JSON"
  offset += 8;
  u8.set(jsonBytes, offset);
  for (let i = jsonBytes.byteLength; i < jsonPaddedLength; i++) u8[offset + i] = 0x20;
  offset += jsonPaddedLength;

  view.setUint32(offset, binPaddedLength, true);
  view.setUint32(offset + 4, 0x004e4942, true); // "BIN\0"
  offset += 8;
  u8.set(new Uint8Array(posGltf.buffer), offset);
  offset += posBytes;
  u8.set(new Uint8Array(normGltf.buffer), offset);
  offset += normBytes;
  u8.set(new Uint8Array(colGltf.buffer), offset);
  offset += colBytes;
  u8.set(new Uint8Array(idxGltf.buffer), offset);

  return glb;
}

/**
 * Exports a reconstructed Board Z-up mesh into a standard binary .glb ArrayBuffer (glTF Y-up)
 * and extracts elevated horizontal support floors (e.g., 2nd-story ruin decks).
 */
export async function exportScanToGlb(
  meshData: ReconstructedMeshData,
  name = 'scanned-asset',
): Promise<{ glbBuffer: ArrayBuffer; supportPlanes: SupportPlane[] }> {
  const supportPlanes = extractSupportPlanesFromMeshData(meshData, `scan-${name}`);
  const glbBuffer = encodeScanToGlbBinary(meshData, name);
  return { glbBuffer, supportPlanes };
}

/**
 * Fast (< 1 s total!) automatic 3D scan runner:
 *  1. Auto-calibrates phone camera focal length from fiducials (no manual FOV slider)
 *  2. Runs fast 3D-guided row-wise + palette GrabCut + hole-fill foreground cutouts (~5-10 ms/view)
 *  3. Carves 3D voxel visual hull + Surface Nets + multi-view vertex colors + binary .glb export
 */
export async function runOrbitScanReconstruction(
  rawViews: OrbitScanView[],
  volume: ScanVolume,
  kind: ScanTargetKind,
  name: string,
  options: {
    tagSpecs?: BoardTagSpec[];
    onProgress?: (msg: string) => void;
    collectDiagnostics?: boolean;
  } = {},
): Promise<OrbitScanResult> {
  const t0 = performance.now();
  const initialTagSpecs = options.tagSpecs ?? getScanCoasterTags(kind);

  options.onProgress?.('Auto-calibrating camera lens from fiducials...');
  const { views, calibratedFovDeg, resolvedTagSpecs } = autoCalibrateViewsFromTags(rawViews, initialTagSpecs);

  // Generous coarse search volume so tall figures and outstretched arms/weapons are never clipped.
  const searchVolume: ScanVolume = {
    centerXM: volume.centerXM,
    centerYM: volume.centerYM,
    baseZM: volume.baseZM,
    radiusM: Math.max(volume.radiusM, kind === 'mini' ? 0.092 : 0.125),
    heightM: Math.max(volume.heightM, kind === 'mini' ? 0.155 : 0.2),
  };

  const gridXY = kind === 'mini' ? 68 : 64;
  const gridZ = kind === 'mini' ? 76 : 56;
  const consensusThreshold = views.length >= 10 ? 0.9 : views.length >= 8 ? 0.85 : 0.78;

  options.onProgress?.(`Extracting ${views.length} plane-parallax silhouettes & carving 3D mesh...`);
  const masks = extractMultiViewPlaneParallaxMasks(views, searchVolume, kind, resolvedTagSpecs);

  let diagnostics: ScanReconstructionDiagnostics | undefined;
  if (options.collectDiagnostics) {
    const viewDiags: ScanViewDiagnostics[] = views.map((v, idx) => ({
      azimuthDeg: Math.round(v.azimuthDeg * 100) / 100,
      elevationDeg: Math.round(v.elevationDeg * 100) / 100,
      width: v.width,
      height: v.height,
      calibratedIntrinsics: { ...v.intrinsics },
      calibratedPose: {
        R: v.pose.R.slice(),
        t: [...v.pose.t] as [number, number, number],
        reprojErrorPx: v.pose.reprojErrorPx,
        visibleTagIds: v.pose.visibleTagIds.slice(),
        timestampMs: v.pose.timestampMs,
      },
      roi: projectScanRoi(v, searchVolume),
      maskRle: encodeBinaryMaskRle(masks[idx], v.width, v.height),
    }));
    diagnostics = {
      calibratedFovDeg,
      gridXY,
      gridZ,
      consensusThreshold,
      views: viewDiags,
    };
  }

  // 2-pass tight auto-fit: locate exact object bounds in a fast coarse pass, then carve at high resolution!
  const tightVolume = findTightObjectVolume(views, masks, searchVolume, consensusThreshold) ?? searchVolume;

  let meshData: ReconstructedMeshData;
  try {
    meshData = reconstructMeshDataFromOrbitViews(views, tightVolume, {
      gridXY,
      gridZ,
      consensusThreshold,
      tagSpecs: resolvedTagSpecs,
      precomputedMasks: masks,
    });
  } catch (err) {
    if (diagnostics) {
      throw new OrbitScanError(err instanceof Error ? err.message : String(err), diagnostics);
    }
    throw err;
  }

  const { glbBuffer, supportPlanes } = await exportScanToGlb(meshData, name);
  return {
    meshData,
    glbBuffer,
    supportPlanes,
    calibratedFovDeg,
    elapsedMs: Math.round(performance.now() - t0),
    diagnostics,
  };
}

function keepLargestConnectedComponent3D(
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  threshold: number,
): void {
  const total = px * py * pz;
  const labels = new Int32Array(total);
  const queue = new Int32Array(total);
  let bestLabel = 0;
  let bestSize = 0;
  let nextLabel = 1;
  const slice = px * py;

  for (let i = 0; i < total; i++) {
    if (field[i] < threshold || labels[i] !== 0) continue;
    const lbl = nextLabel++;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    labels[i] = lbl;

    while (head < tail) {
      const cur = queue[head++];
      const iz = (cur / slice) | 0;
      const rem = cur - iz * slice;
      const iy = (rem / px) | 0;
      const ix = rem - iy * px;

      const neighbors = [
        ix > 0 ? cur - 1 : -1,
        ix + 1 < px ? cur + 1 : -1,
        iy > 0 ? cur - px : -1,
        iy + 1 < py ? cur + px : -1,
        iz > 0 ? cur - slice : -1,
        iz + 1 < pz ? cur + slice : -1,
      ];
      for (const nb of neighbors) {
        if (nb >= 0 && labels[nb] === 0 && field[nb] >= threshold) {
          labels[nb] = lbl;
          queue[tail++] = nb;
        }
      }
    }

    if (tail > bestSize) {
      bestSize = tail;
      bestLabel = lbl;
    }
  }

  for (let i = 0; i < total; i++) {
    if (labels[i] !== bestLabel) field[i] = 0;
  }
}

function smoothScalarField3D(
  src: Float32Array,
  px: number,
  py: number,
  pz: number,
): Float32Array {
  const dst = new Float32Array(src.length);
  const slice = px * py;
  for (let z = 1; z < pz - 1; z++) {
    for (let y = 1; y < py - 1; y++) {
      const base = z * slice + y * px;
      for (let x = 1; x < px - 1; x++) {
        const c = base + x;
        const val =
          src[c] * 0.4 +
          (src[c - 1] + src[c + 1] + src[c - px] + src[c + px] + src[c - slice] + src[c + slice]) * 0.1;
        dst[c] = val;
      }
    }
  }
  return dst;
}

function extractSurfaceNets(
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  iso: number,
  originX: number,
  originY: number,
  originZ: number,
  dx: number,
  dy: number,
  dz: number,
): { positions: Float32Array; indices: Uint32Array } {
  const cx = px - 1;
  const cy = py - 1;
  const cz = pz - 1;
  const cellVert = new Int32Array(cx * cy * cz).fill(-1);
  const positions: number[] = [];
  const indices: number[] = [];

  const fIdx = (x: number, y: number, z: number) => (z * py + y) * px + x;
  const cIdx = (x: number, y: number, z: number) => (z * cy + y) * cx + x;

  const cubeCorners: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const cubeEdges: [number, number][] = [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];

  const vals = new Float32Array(8);
  for (let z = 0; z < cz; z++) {
    for (let y = 0; y < cy; y++) {
      for (let x = 0; x < cx; x++) {
        let mask = 0;
        for (let i = 0; i < 8; i++) {
          const [ox, oy, oz] = cubeCorners[i];
          const v = field[fIdx(x + ox, y + oy, z + oz)];
          vals[i] = v;
          if (v >= iso) mask |= 1 << i;
        }
        if (mask === 0 || mask === 255) continue;

        let sumX = 0;
        let sumY = 0;
        let sumZ = 0;
        let crossCount = 0;
        for (const [e0, e1] of cubeEdges) {
          const v0 = vals[e0];
          const v1 = vals[e1];
          if ((v0 >= iso) === (v1 >= iso)) continue;
          const t = (iso - v0) / (v1 - v0 + 1e-9);
          const p0 = cubeCorners[e0];
          const p1 = cubeCorners[e1];
          sumX += p0[0] + t * (p1[0] - p0[0]);
          sumY += p0[1] + t * (p1[1] - p0[1]);
          sumZ += p0[2] + t * (p1[2] - p0[2]);
          crossCount++;
        }

        if (crossCount > 0) {
          const vid = positions.length / 3;
          cellVert[cIdx(x, y, z)] = vid;
          positions.push(
            originX + (x + sumX / crossCount) * dx,
            originY + (y + sumY / crossCount) * dy,
            originZ + (z + sumZ / crossCount) * dz,
          );
        }
      }
    }
  }

  const emitQuad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (!flip) {
      indices.push(a, b, c, a, c, d);
    } else {
      indices.push(a, c, b, a, d, c);
    }
  };

  for (let z = 1; z < pz - 1; z++) {
    for (let y = 1; y < py - 1; y++) {
      for (let x = 1; x < px - 1; x++) {
        const v0 = field[fIdx(x, y, z)] >= iso;

        if (x + 1 < px - 1) {
          const vx = field[fIdx(x + 1, y, z)] >= iso;
          if (v0 !== vx) {
            emitQuad(
              cellVert[cIdx(x, y - 1, z - 1)],
              cellVert[cIdx(x, y, z - 1)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y - 1, z)],
              !v0,
            );
          }
        }

        if (y + 1 < py - 1) {
          const vy = field[fIdx(x, y + 1, z)] >= iso;
          if (v0 !== vy) {
            emitQuad(
              cellVert[cIdx(x - 1, y, z - 1)],
              cellVert[cIdx(x - 1, y, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y, z - 1)],
              !v0,
            );
          }
        }

        if (z + 1 < pz - 1) {
          const vz = field[fIdx(x, y, z + 1)] >= iso;
          if (v0 !== vz) {
            emitQuad(
              cellVert[cIdx(x - 1, y - 1, z)],
              cellVert[cIdx(x, y - 1, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x - 1, y, z)],
              !v0,
            );
          }
        }
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
  };
}

function taubinSmoothMesh(positions: Float32Array, indices: Uint32Array, iterations: number): void {
  const nVerts = positions.length / 3;
  const neighbors: Set<number>[] = Array.from({ length: nVerts }, () => new Set<number>());
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    neighbors[a].add(b).add(c);
    neighbors[b].add(a).add(c);
    neighbors[c].add(a).add(b);
  }

  const tmp = new Float32Array(positions.length);
  const step = (factor: number) => {
    tmp.set(positions);
    for (let v = 0; v < nVerts; v++) {
      const nb = neighbors[v];
      if (nb.size === 0) continue;
      let mx = 0;
      let my = 0;
      let mz = 0;
      for (const j of nb) {
        mx += tmp[j * 3];
        my += tmp[j * 3 + 1];
        mz += tmp[j * 3 + 2];
      }
      const inv = 1 / nb.size;
      positions[v * 3] = tmp[v * 3] + factor * (mx * inv - tmp[v * 3]);
      positions[v * 3 + 1] = tmp[v * 3 + 1] + factor * (my * inv - tmp[v * 3 + 1]);
      positions[v * 3 + 2] = tmp[v * 3 + 2] + factor * (mz * inv - tmp[v * 3 + 2]);
    }
  };

  for (let it = 0; it < iterations; it++) {
    step(0.38);
    step(-0.4);
  }
}

function computeVertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const abx = positions[ib] - positions[ia];
    const aby = positions[ib + 1] - positions[ia + 1];
    const abz = positions[ib + 2] - positions[ia + 2];
    const acx = positions[ic] - positions[ia];
    const acy = positions[ic + 1] - positions[ia + 1];
    const acz = positions[ic + 2] - positions[ia + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    normals[ia] += nx; normals[ia + 1] += ny; normals[ia + 2] += nz;
    normals[ib] += nx; normals[ib + 1] += ny; normals[ib + 2] += nz;
    normals[ic] += nx; normals[ic + 1] += ny; normals[ic + 2] += nz;
  }

  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) + 1e-12;
    normals[i] /= len;
    normals[i + 1] /= len;
    normals[i + 2] /= len;
  }
  return normals;
}

function projectVertexColorsFromViews(
  positions: Float32Array,
  normals: Float32Array,
  views: OrbitScanView[],
  masks: Uint8Array[],
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  originX: number,
  originY: number,
  originZ: number,
  dx: number,
  dy: number,
  dz: number,
  threshold: number,
): Float32Array {
  const nVerts = positions.length / 3;
  const colors = new Float32Array(nVerts * 3);
  const camCenters = views.map((v) => getCameraCenterInBoard(v.pose));
  const stepDist = Math.min(dx, dy, dz) * 1.35;

  // Build 1-px eroded interior masks so edge anti-aliasing against coaster/paper never bleeds onto the mesh.
  const erodedMasks = masks.map((m, k) => {
    const { width: w, height: h } = views[k];
    const e = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        if (m[r + x] && m[r + x - 1] && m[r + x + 1] && m[r - w + x] && m[r + w + x]) {
          e[r + x] = 1;
        }
      }
    }
    return e;
  });

  const isOccluded = (vx: number, vy: number, vz: number, dirX: number, dirY: number, dirZ: number, dist: number): boolean => {
    const maxMarch = Math.min(dist - stepDist * 2, Math.max(px * dx, py * dy, pz * dz));
    for (let s = stepDist * 1.6; s < maxMarch; s += stepDist) {
      const gx = Math.floor((vx + dirX * s - originX) / dx);
      const gy = Math.floor((vy + dirY * s - originY) / dy);
      const gz = Math.floor((vz + dirZ * s - originZ) / dz);
      if (gx < 0 || gx >= px || gy < 0 || gy >= py || gz < 0 || gz >= pz) return false;
      if (field[(gz * py + gy) * px + gx] >= threshold) return true;
    }
    return false;
  };

  for (let i = 0; i < nVerts; i++) {
    const vx = positions[i * 3];
    const vy = positions[i * 3 + 1];
    const vz = positions[i * 3 + 2];
    const nx = normals[i * 3];
    const ny = normals[i * 3 + 1];
    const nz = normals[i * 3 + 2];

    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    let wSum = 0;

    let fbR = 0;
    let fbG = 0;
    let fbB = 0;
    let fbW = 0;

    for (let k = 0; k < views.length; k++) {
      const cam = camCenters[k];
      const toX = cam[0] - vx;
      const toY = cam[1] - vy;
      const toZ = cam[2] - vz;
      const dist = Math.hypot(toX, toY, toZ) + 1e-9;
      const ux = toX / dist;
      const uy = toY / dist;
      const uz = toZ / dist;

      const cosAngle = nx * ux + ny * uy + nz * uz;
      if (cosAngle < 0.08) continue;

      const v = views[k];
      const proj = projectBoardPoint(v.pose, v.intrinsics, [vx, vy, vz]);
      if (proj.zCam <= 0.03) continue;
      const u = Math.round(proj.u);
      const vp = Math.round(proj.v);
      if (u < 1 || u >= v.width - 1 || vp < 1 || vp >= v.height - 1) continue;

      if (isOccluded(vx, vy, vz, ux, uy, uz, dist)) continue;

      const pIdx = (vp * v.width + u) * 4;
      const lr = srgbToLinear(v.rgba[pIdx] / 255);
      const lg = srgbToLinear(v.rgba[pIdx + 1] / 255);
      const lb = srgbToLinear(v.rgba[pIdx + 2] / 255);
      const baseW = cosAngle * cosAngle;

      const mIdx = vp * v.width + u;
      if (masks[k][mIdx] > 0) {
        const w = baseW * (erodedMasks[k][mIdx] > 0 ? 1.0 : 0.15);
        rSum += lr * w;
        gSum += lg * w;
        bSum += lb * w;
        wSum += w;
      } else {
        fbR += lr * baseW;
        fbG += lg * baseW;
        fbB += lb * baseW;
        fbW += baseW;
      }
    }

    if (wSum > 1e-5) {
      colors[i * 3] = rSum / wSum;
      colors[i * 3 + 1] = gSum / wSum;
      colors[i * 3 + 2] = bSum / wSum;
    } else if (fbW > 1e-5) {
      colors[i * 3] = fbR / fbW;
      colors[i * 3 + 1] = fbG / fbW;
      colors[i * 3 + 2] = fbB / fbW;
    } else {
      colors[i * 3] = 0.25;
      colors[i * 3 + 1] = 0.27;
      colors[i * 3 + 2] = 0.3;
    }
  }

  return colors;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}
