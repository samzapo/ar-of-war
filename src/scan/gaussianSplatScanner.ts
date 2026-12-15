import * as THREE from 'three';
import { BoardTagSpec } from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';
import {
  encodeGaussianSplatGlb,
  extractSupportPlanesFromSplatData,
  GaussianSplatModelData,
} from './gaussianSplatGlb';
import {
  extractSurfaceNets,
  OrbitScanView,
  ScanTargetKind,
  ScanVolume,
  smoothScalarField3D,
  taubinSmoothMesh,
} from './orbitScanner';
import {
  buildFastViewProjectors,
  carvePhotometricConcavities,
  computeVisualHullField,
  FastViewProjector,
  fuseDepthMapsToTsdf,
  GridSpec,
} from './tsdfFusion';

export interface GaussianSplatBuildOptions {
  kind?: ScanTargetKind;
  gridXY?: number;
  gridZ?: number;
  consensusThreshold?: number;
  tagSpecs?: BoardTagSpec[];
  precomputedMasks?: Uint8Array[];
  normalizedRgbas?: Uint8ClampedArray[];
  adaptiveResolution?: boolean;
  usePhotometricCarving?: boolean;
  /** Maximum splats retained in final exported model (default 32000 for minis, 36000 for terrain). */
  maxSplats?: number;
  /** Number of progressive differentiable 3DGS optimization epochs (default 36 for >=12 views, 18 otherwise). */
  optimizeEpochs?: number;
  /** Enable joint 6-DoF SE(3) photometric camera pose refinement (default true when views >= 8 && epochs >= 10). */
  refineCameraPoses?: boolean;
  /** Max spherical harmonics degree to optimize & export (0, 1, or 2; default 2 for >=16 views, 1 for >=10). */
  shDegree?: 0 | 1 | 2;
  onProgress?: (msg: string) => void;
}

const SH_EXTRA = 8; // 3 coeffs for SH1 + 5 coeffs for SH2
const KERNEL_EPS = 0.3;
const POWER_CUTOFF = -3.0;
const MAX_ALPHA = 0.96;

// Fast precomputed LUTs eliminating millions of Math.exp / Math.pow calls inside 3DGS training loops.
const EXP_LUT_SIZE = 2048;
const EXP_LUT_SCALE = (EXP_LUT_SIZE - 1) / -POWER_CUTOFF;
const EXP_LUT = new Float32Array(EXP_LUT_SIZE);
for (let i = 0; i < EXP_LUT_SIZE; i++) {
  EXP_LUT[i] = Math.exp(-i / EXP_LUT_SCALE);
}
function fastExpNeg(power: number): number {
  if (power >= 0) return 1;
  if (power <= POWER_CUTOFF) return 0;
  return EXP_LUT[(-power * EXP_LUT_SCALE + 0.5) | 0];
}

const GAMMA_LUT_SIZE = 4096;
const GAMMA_LUT_SCALE = GAMMA_LUT_SIZE - 1;
const GAMMA_LUT = new Float32Array(GAMMA_LUT_SIZE);
for (let i = 0; i < GAMMA_LUT_SIZE; i++) {
  GAMMA_LUT[i] = Math.pow(Math.max(1e-4, i / GAMMA_LUT_SCALE), 1 / 2.2);
}
function fastGamma22(c: number): number {
  if (c <= 1e-4) return GAMMA_LUT[0];
  if (c >= 1) return 1;
  return GAMMA_LUT[(c * GAMMA_LUT_SCALE + 0.5) | 0];
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

function logit(p: number): number {
  const c = clamp(p, 1e-4, 1 - 1e-4);
  return Math.log(c / (1 - c));
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linearToSrgb(c: number): number {
  const v = clamp(c, 0, 1);
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

function colorChromaDiff(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number,
): number {
  const dRgb = Math.hypot(r1 - r2, g1 - g2, b1 - b2);
  const lum1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1;
  const lum2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2;
  const dChr = Math.hypot(
    (r1 - lum1) - (r2 - lum2),
    (g1 - lum1) - (g2 - lum2),
    (b1 - lum1) - (b2 - lum2),
  );
  return dRgb + 1.15 * dChr;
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

function buildPlaneZHomography(view: OrbitScanView, zPlane: number): { H: number[]; Hinv: number[] } | null {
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

/**
 * Evaluates real spherical harmonics basis (degree 1 + degree 2) directly in glTF Y-up convention
 * matching Three.js `GaussianSplat.js` (`x = dx_b, y = dz_b, z = -dy_b`) so learned SH1/SH2
 * coefficients export directly into `KHR_gaussian_splatting` `.glb` with zero conversion error.
 */
function evalShBasisGltfYUp(dxBoard: number, dyBoard: number, dzBoard: number, out: Float32Array, off: number): void {
  const x = dxBoard;
  const y = dzBoard;
  const z = -dyBoard;
  out[off] = -0.4886025 * y;
  out[off + 1] = 0.4886025 * z;
  out[off + 2] = -0.4886025 * x;
  out[off + 3] = 1.0925484 * x * y;
  out[off + 4] = -1.0925484 * y * z;
  out[off + 5] = 0.3153915 * (2 * z * z - x * x - y * y);
  out[off + 6] = -1.0925484 * x * z;
  out[off + 7] = 0.5462742 * (x * x - y * y);
}

interface SceneBackgroundContext {
  isRealCoaster: boolean;
  seedMasks: Uint8Array[];
  viewBgSrgb: Float32Array[];
  viewDefBg: Uint8Array[];
  viewDefFg: Uint8Array[];
  /** Per-view mask: 1 if pixel has a static floor or turntable camera background model, 0 for hand-orbit room pixels. */
  viewHasBgModel: Uint8Array[];
  paperSrgb: [number, number, number] | null;
  emptyFloor: Uint8Array | null;
  mapSize: number;
  mapHalf: number;
  cellStep: number;
}

/**
 * Builds clean known-background images, 3-state trimaps (defBg / uncertain / defFg), and
 * provably-empty z=0 floor footprints via 78th-percentile floor ortho-mapping + morphological
 * central-component base isolation + distance/elevation-clustered turntable room medians.
 */
function buildSceneBackgroundContext(
  views: readonly OrbitScanView[],
  normRgbas: readonly Uint8ClampedArray[],
  precomputedMasks: readonly Uint8Array[],
  volume: ScanVolume,
  kind: ScanTargetKind,
): SceneBackgroundContext {
  const n = views.length;
  const hasExternalMasks = views.every((v) => v.mask && v.mask.length === v.width * v.height);

  // Synthetic / pre-masked inputs (e.g., unit tests or pre-segmented views): respect supplied masks cleanly.
  if (hasExternalMasks || n < 6) {
    const viewBgSrgb: Float32Array[] = [];
    const viewDefBg: Uint8Array[] = [];
    const viewDefFg: Uint8Array[] = [];
    for (let k = 0; k < n; k++) {
      const { width: w, height: h } = views[k];
      const rgba = normRgbas[k];
      const m = precomputedMasks[k];
      const bg = new Float32Array(w * h * 3);
      const defBg = new Uint8Array(w * h);
      const defFg = new Uint8Array(w * h);

      let bR = 0, bG = 0, bB = 0, bCnt = 0;
      const step = Math.max(2, Math.floor(Math.min(w, h) / 32));
      for (let y = 0; y < h; y += step) {
        for (let x = 0; x < w; x += step) {
          const idx = y * w + x;
          if (m[idx] === 0) {
            const p4 = idx * 4;
            bR += rgba[p4]; bG += rgba[p4 + 1]; bB += rgba[p4 + 2]; bCnt++;
          }
        }
      }
      const mR = bCnt > 0 ? bR / bCnt : 24;
      const mG = bCnt > 0 ? bG / bCnt : 28;
      const mB = bCnt > 0 ? bB / bCnt : 34;

      for (let i = 0; i < w * h; i++) {
        if (m[i] > 0) {
          defFg[i] = 1;
          bg[i * 3] = mR; bg[i * 3 + 1] = mG; bg[i * 3 + 2] = mB;
        } else {
          defBg[i] = 1;
          bg[i * 3] = rgba[i * 4]; bg[i * 3 + 1] = rgba[i * 4 + 1]; bg[i * 3 + 2] = rgba[i * 4 + 2];
        }
      }
      viewBgSrgb.push(bg);
      viewDefBg.push(defBg);
      viewDefFg.push(defFg);
    }
    return {
      isRealCoaster: false,
      seedMasks: precomputedMasks.map((m) => m),
      viewBgSrgb,
      viewDefBg,
      viewDefFg,
      viewHasBgModel: views.map((v) => new Uint8Array(v.width * v.height).fill(1)),
      paperSrgb: null,
      emptyFloor: null,
      mapSize: 0,
      mapHalf: 0,
      cellStep: 1,
    };
  }

  const homos = views.map((v) => buildPlaneZHomography(v, volume.baseZM));
  if (homos.some((h) => h === null)) {
    return buildSceneBackgroundContext(
      views.map((v, idx) => ({ ...v, mask: precomputedMasks[idx] })),
      normRgbas,
      precomputedMasks,
      volume,
      kind,
    );
  }

  const W = views[0].width;
  const H = views[0].height;
  const sameDims = views.every((v) => v.width === W && v.height === H);

  const mapSize = 240;
  const mapHalf = Math.max(volume.radiusM * 2.4, kind === 'terrain' ? 0.22 : 0.14);
  const cellStep = (mapHalf * 2) / mapSize;
  const mapR = new Float32Array(mapSize * mapSize);
  const mapG = new Float32Array(mapSize * mapSize);
  const mapB = new Float32Array(mapSize * mapSize);
  const mapQ88R = new Float32Array(mapSize * mapSize);
  const mapQ88G = new Float32Array(mapSize * mapSize);
  const mapQ88B = new Float32Array(mapSize * mapSize);
  const mapValid = new Uint8Array(mapSize * mapSize);

  const vals: { r: number; g: number; b: number; lum: number }[] = [];
  for (let my = 0; my < mapSize; my++) {
    const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
    for (let mx = 0; mx < mapSize; mx++) {
      const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
      vals.length = 0;
      for (let k = 0; k < n; k++) {
        const Hk = homos[k]!.H;
        const den = Hk[6] * wx + Hk[7] * wy + Hk[8];
        if (den <= 0.04) continue;
        const v = views[k];
        const u = Math.round((Hk[0] * wx + Hk[1] * wy + Hk[2]) / den);
        const vp = Math.round((Hk[3] * wx + Hk[4] * wy + Hk[5]) / den);
        if (u < 1 || u >= v.width - 1 || vp < 1 || vp >= v.height - 1) continue;
        const p = (vp * v.width + u) * 4;
        const rgba = normRgbas[k];
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        vals.push({ r, g, b, lum: 0.299 * r + 0.587 * g + 0.114 * b });
      }
      if (vals.length >= 4) {
        vals.sort((a, b) => a.lum - b.lum);
        const q75 = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.78))];
        const q88 = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.88))];
        const q50 = vals[vals.length >> 1];
        const mIdx = my * mapSize + mx;
        mapQ88R[mIdx] = q88.r; mapQ88G[mIdx] = q88.g; mapQ88B[mIdx] = q88.b;
        mapR[mIdx] = q75.r; mapG[mIdx] = q75.g; mapB[mIdx] = q75.b;
        if (Math.hypot(q75.r - q50.r, q75.g - q50.g, q75.b - q50.b) < 62) {
          mapValid[mIdx] = 1;
        }
      }
    }
  }

  // Estimate clean unshadowed white paper from outer annulus around the base stage
  const innerPaperR = kind === 'terrain' ? 0.06 : 0.036;
  const outerPaperR = kind === 'terrain' ? 0.115 : 0.052;
  const pR: number[] = [], pG: number[] = [], pB: number[] = [];
  for (let my = 0; my < mapSize; my++) {
    const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
    const dy = wy - volume.centerYM;
    for (let mx = 0; mx < mapSize; mx++) {
      const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
      const dx = wx - volume.centerXM;
      const r = Math.hypot(dx, dy);
      const mIdx = my * mapSize + mx;
      if (mapValid[mIdx] && r >= innerPaperR && r <= outerPaperR) {
        const sat = Math.max(mapR[mIdx], mapG[mIdx], mapB[mIdx]) - Math.min(mapR[mIdx], mapG[mIdx], mapB[mIdx]);
        if (sat < 36 && mapR[mIdx] > 95) {
          pR.push(mapR[mIdx]); pG.push(mapG[mIdx]); pB.push(mapB[mIdx]);
        }
      }
    }
  }
  pR.sort((a, b) => a - b); pG.sort((a, b) => a - b); pB.sort((a, b) => a - b);
  const paper: [number, number, number] | null = pR.length >= 20
    ? [pR[pR.length >> 1], pG[pG.length >> 1], pB[pB.length >> 1]]
    : null;
  const paperLum = paper ? 0.299 * paper[0] + 0.587 * paper[1] + 0.114 * paper[2] : 0;

  let emptyFloor: Uint8Array | null = null;
  if (paper) {
    const stageLimR = Math.min(mapHalf * 0.85, kind === 'terrain' ? 0.095 : 0.044);
    const nonPaper = new Uint8Array(mapSize * mapSize);
    for (let my = 0; my < mapSize; my++) {
      const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
      const dy = wy - volume.centerYM;
      for (let mx = 0; mx < mapSize; mx++) {
        const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
        const dx = wx - volume.centerXM;
        if (Math.hypot(dx, dy) >= stageLimR) continue;
        const mIdx = my * mapSize + mx;
        const qR = mapQ88R[mIdx], qG = mapQ88G[mIdx], qB = mapQ88B[mIdx];
        const dQ88 = colorChromaDiff(qR, qG, qB, paper[0], paper[1], paper[2]);
        const q88Lum = 0.299 * qR + 0.587 * qG + 0.114 * qB;
        const q88Sat = Math.max(qR, qG, qB) - Math.min(qR, qG, qB);
        const isPaperCell =
          (dQ88 < 30 && q88Lum > paperLum * 0.82) || (q88Lum >= paperLum * 0.96 && q88Sat < 32);
        if (!isPaperCell) {
          nonPaper[mIdx] = 1;
        }
      }
    }

    // Morphological opening (2-cell radius) erases thin printed coaster lines & text while preserving solid bases!
    const tmpEr = new Uint8Array(mapSize * mapSize);
    const opened = new Uint8Array(mapSize * mapSize);
    for (let my = 2; my < mapSize - 2; my++) {
      for (let mx = 2; mx < mapSize - 2; mx++) {
        let ok = 1;
        for (let oy = -2; oy <= 2 && ok; oy++) {
          for (let ox = -2; ox <= 2; ox++) {
            if (!nonPaper[(my + oy) * mapSize + (mx + ox)]) { ok = 0; break; }
          }
        }
        tmpEr[my * mapSize + mx] = ok;
      }
    }
    for (let my = 2; my < mapSize - 2; my++) {
      for (let mx = 2; mx < mapSize - 2; mx++) {
        if (!tmpEr[my * mapSize + mx]) continue;
        for (let oy = -2; oy <= 2; oy++) {
          for (let ox = -2; ox <= 2; ox++) opened[(my + oy) * mapSize + (mx + ox)] = 1;
        }
      }
    }

    // Keep ONLY the central connected component touching within 12mm (or 25mm for terrain) of volume center.
    const baseFootprint = new Uint8Array(mapSize * mapSize);
    const queue = new Int32Array(mapSize * mapSize);
    let qHead = 0, qTail = 0;
    const seedR = kind === 'terrain' ? 0.025 : 0.012;
    for (let my = 0; my < mapSize; my++) {
      const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
      const dy = wy - volume.centerYM;
      for (let mx = 0; mx < mapSize; mx++) {
        const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
        const dx = wx - volume.centerXM;
        const mi = my * mapSize + mx;
        if (Math.hypot(dx, dy) < seedR && opened[mi] && !baseFootprint[mi]) {
          baseFootprint[mi] = 1;
          queue[qTail++] = mi;
        }
      }
    }
    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cy = (cur / mapSize) | 0;
      const cx = cur - cy * mapSize;
      if (cx > 0 && opened[cur - 1] && !baseFootprint[cur - 1]) { baseFootprint[cur - 1] = 1; queue[qTail++] = cur - 1; }
      if (cx + 1 < mapSize && opened[cur + 1] && !baseFootprint[cur + 1]) { baseFootprint[cur + 1] = 1; queue[qTail++] = cur + 1; }
      if (cy > 0 && opened[cur - mapSize] && !baseFootprint[cur - mapSize]) { baseFootprint[cur - mapSize] = 1; queue[qTail++] = cur - mapSize; }
      if (cy + 1 < mapSize && opened[cur + mapSize] && !baseFootprint[cur + mapSize]) { baseFootprint[cur + mapSize] = 1; queue[qTail++] = cur + mapSize; }
    }

    if (qTail >= 25) {
      emptyFloor = new Uint8Array(mapSize * mapSize);
      for (let mi = 0; mi < mapSize * mapSize; mi++) {
        if (baseFootprint[mi]) {
          mapR[mi] = paper[0]; mapG[mi] = paper[1]; mapB[mi] = paper[2]; mapValid[mi] = 1;
        } else {
          emptyFloor[mi] = 1;
        }
      }
    }
  }

  // Distance + elevation clustered turntable static camera-space background
  const camMedByView: (Float32Array | null)[] = new Array(n).fill(null);
  const camAgreeByView: (Float32Array | null)[] = new Array(n).fill(null);
  if (sameDims) {
    const camDists = views.map((v) => {
      const c = getCameraCenterInBoard(v.pose);
      return Math.hypot(c[0] - volume.centerXM, c[1] - volume.centerYM, c[2] - volume.baseZM);
    });
    const bands: number[][] = [];
    const used = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (used[i]) continue;
      const band = [i]; used[i] = 1;
      for (let j = i + 1; j < n; j++) {
        if (used[j]) continue;
        if (
          Math.abs(views[j].elevationDeg - views[i].elevationDeg) <= 8 &&
          Math.abs(camDists[j] - camDists[i]) / Math.max(0.05, camDists[i]) <= 0.11
        ) {
          band.push(j); used[j] = 1;
        }
      }
      if (band.length >= 3) bands.push(band);
    }

    for (const band of bands) {
      // Quick static-background check on top 14% border before building full-frame median
      const refRgba = normRgbas[band[0]];
      let sadSum = 0, sadCnt = 0;
      const topLim = Math.max(12, Math.floor(H * 0.14));
      for (let bi = 1; bi < band.length; bi++) {
        const rgba = normRgbas[band[bi]];
        for (let y = 0; y < topLim; y += 4) {
          for (let x = 0; x < W; x += 6) {
            const p4 = (y * W + x) * 4;
            sadSum += Math.abs(refRgba[p4] - rgba[p4]) + Math.abs(refRgba[p4 + 1] - rgba[p4 + 1]) + Math.abs(refRgba[p4 + 2] - rgba[p4 + 2]);
            sadCnt += 3;
          }
        }
      }
      if (sadCnt === 0 || sadSum / sadCnt > 26) continue;

      const med = new Float32Array(W * H * 3);
      const agr = new Float32Array(W * H);
      const rA = new Float32Array(band.length);
      const gA = new Float32Array(band.length);
      const bA = new Float32Array(band.length);
      const mid = band.length >> 1;
      for (let y = 0; y < H; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) {
          const pi = row + x;
          const p4 = pi * 4;
          for (let bi = 0; bi < band.length; bi++) {
            const rgba = normRgbas[band[bi]];
            rA[bi] = rgba[p4]; gA[bi] = rgba[p4 + 1]; bA[bi] = rgba[p4 + 2];
          }
          rA.sort(); gA.sort(); bA.sort();
          const mr = rA[mid], mg = gA[mid], mb = bA[mid];
          let ag = 0;
          for (let bi = 0; bi < band.length; bi++) {
            const rgba = normRgbas[band[bi]];
            if (Math.hypot(rgba[p4] - mr, rgba[p4 + 1] - mg, rgba[p4 + 2] - mb) < 24) ag++;
          }
          med[pi * 3] = mr; med[pi * 3 + 1] = mg; med[pi * 3 + 2] = mb;
          agr[pi] = ag / band.length;
        }
      }
      for (const k of band) {
        camMedByView[k] = med;
        camAgreeByView[k] = agr;
      }
    }
  }

  const seedMasks: Uint8Array[] = [];
  const viewBgSrgb: Float32Array[] = [];
  const viewDefBg: Uint8Array[] = [];
  const viewDefFg: Uint8Array[] = [];
  const viewHasBgModel: Uint8Array[] = [];
  const fallbackPaper: [number, number, number] = paper ?? [180, 175, 170];
  const fallbackLum = paper ? paperLum : 176;

  for (let k = 0; k < n; k++) {
    const v = views[k];
    const w = v.width, h = v.height;
    const rgba = normRgbas[k];
    const Hi = homos[k]!.Hinv;
    const camMed = camMedByView[k];
    const camAgr = camAgreeByView[k];

    const bgSrgb = new Float32Array(w * h * 3);
    const mask = new Uint8Array(w * h);
    const defBg = new Uint8Array(w * h);
    const defFg = new Uint8Array(w * h);
    const hasBgModel = new Uint8Array(w * h);

    const rCyl = volume.radiusM + 0.008;
    const hCyl = volume.heightM + 0.01;
    let u0 = w, u1 = 0, v0 = h, v1 = 0;
    for (const z of [volume.baseZM, volume.baseZM + hCyl]) {
      for (let a = 0; a < 12; a++) {
        const th = (a * Math.PI * 2) / 12;
        const p = projectBoardPoint(v.pose, v.intrinsics, [
          volume.centerXM + rCyl * Math.cos(th),
          volume.centerYM + rCyl * Math.sin(th),
          z,
        ]);
        if (p.zCam > 0.03) {
          u0 = Math.min(u0, p.u); u1 = Math.max(u1, p.u);
          v0 = Math.min(v0, p.v); v1 = Math.max(v1, p.v);
        }
      }
    }
    const rx0 = Math.max(2, Math.floor(u0));
    const rx1 = Math.min(w - 3, Math.ceil(u1));
    const ry0 = Math.max(2, Math.floor(v0));
    const ry1 = Math.min(h - 3, Math.ceil(v1));

    for (let y = 0; y < h; y++) {
      const wBaseX = Hi[1] * y + Hi[2];
      const wBaseY = Hi[4] * y + Hi[5];
      const wBaseD = Hi[7] * y + Hi[8];
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const p4 = idx * 4;
        const cr = rgba[p4], cg = rgba[p4 + 1], cb = rgba[p4 + 2];

        const den = Hi[6] * x + wBaseD;
        let hasFloorBg = false;
        let onEmpty = false;
        let br = fallbackPaper[0], bg = fallbackPaper[1], bb = fallbackPaper[2];
        let floorDist = Infinity;
        if (den > 1e-6) {
          const wx = (Hi[0] * x + wBaseX) / den;
          const wy = (Hi[3] * x + wBaseY) / den;
          floorDist = Math.hypot(wx - volume.centerXM, wy - volume.centerYM);
          const mx = Math.round((wx - (volume.centerXM - mapHalf)) / cellStep - 0.5);
          const my = Math.round((wy - (volume.centerYM - mapHalf)) / cellStep - 0.5);
          if (mx >= 0 && mx < mapSize && my >= 0 && my < mapSize) {
            const mi = my * mapSize + mx;
            if (emptyFloor && emptyFloor[mi]) onEmpty = true;
            if (mapValid[mi]) {
              br = mapR[mi]; bg = mapG[mi]; bb = mapB[mi];
              hasFloorBg = true;
            }
          }
        }
        const offCoasterR = kind === 'terrain' ? 0.145 : 0.095;
        const useCamBg = (!hasFloorBg || floorDist > offCoasterR) && camMed && camAgr && camAgr[idx] >= 0.65;
        if (useCamBg) {
          br = camMed![idx * 3]; bg = camMed![idx * 3 + 1]; bb = camMed![idx * 3 + 2];
        }
        bgSrgb[idx * 3] = br; bgSrgb[idx * 3 + 1] = bg; bgSrgb[idx * 3 + 2] = bb;

        if (x < rx0 || x > rx1 || y < ry0 || y > ry1) {
          defBg[idx] = 1;
          continue;
        }

        const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
        const bLum = 0.299 * br + 0.587 * bg + 0.114 * bb;
        const diff = colorChromaDiff(cr, cg, cb, br, bg, bb);

        if (hasFloorBg && !useCamBg) {
          hasBgModel[idx] = 1;
          const scale = lum / Math.max(1, bLum);
          const relErr = Math.hypot(cr - br * scale, cg - bg * scale, cb - bb * scale);
          const bSat = Math.max(br, bg, bb) - Math.min(br, bg, bb);
          const isPaperLike = bLum > fallbackLum * 0.78 && bSat < 34;
          const isGentlePenumbra = onEmpty && isPaperLike && scale > 0.72 && scale < 1.15 && relErr < 8.5;
          if (diff < 26 || isGentlePenumbra) {
            defBg[idx] = 1;
          } else if (diff > 36) {
            mask[idx] = 1;
            defFg[idx] = 1;
          } else {
            mask[idx] = diff > 28 ? 1 : 0;
          }
        } else if (useCamBg) {
          hasBgModel[idx] = 1;
          if (diff < 20 && bLum > 75) {
            defBg[idx] = 1;
          } else if (diff < 15 && bLum <= 75) {
            if (Math.abs(x - 0.5 * (rx0 + rx1)) > 0.34 * (rx1 - rx0)) {
              defBg[idx] = 1;
            } else {
              mask[idx] = 1;
            }
          } else if (diff > 26) {
            mask[idx] = 1;
            defFg[idx] = 1;
          } else {
            mask[idx] = 1;
          }
        } else {
          // Hand-orbit off-coaster pixel (no static floor or camera background model):
          // Trust the precomputed plane-parallax silhouette for seeding; NEVER mark arbitrary
          // non-paper room clutter (wood desk, walls, cables, boxes) as foreground!
          const pm = precomputedMasks[k][idx] > 0;
          if (pm) {
            mask[idx] = 1;
          } else {
            defBg[idx] = 1;
          }
        }
      }
    }

    seedMasks.push(mask);
    viewBgSrgb.push(bgSrgb);
    viewDefBg.push(defBg);
    viewDefFg.push(defFg);
    viewHasBgModel.push(hasBgModel);
  }

  return {
    isRealCoaster: paper !== null,
    seedMasks,
    viewBgSrgb,
    viewDefBg,
    viewDefFg,
    viewHasBgModel,
    paperSrgb: paper,
    emptyFloor,
    mapSize,
    mapHalf,
    cellStep,
  };
}

interface TrainingCrop {
  viewIdx: number;
  w: number;
  h: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  R: Float64Array;
  t: Float64Array;
  R0: Float64Array;
  t0: Float64Array;
  cam: Float64Array;
  mPose: Float64Array;
  vPose: Float64Array;
  poseStep: number;
  targetSrgb: Float32Array;
  bgLin: Float32Array;
  defBg: Uint8Array;
  defFg: Uint8Array;
}

function makeTrainingCrop(
  viewIdx: number,
  v: OrbitScanView,
  rgba: Uint8ClampedArray,
  bgSrgb: Float32Array,
  defBgFull: Uint8Array,
  defFgFull: Uint8Array,
  bbox: { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number },
  scale: number,
  maxDim?: number,
): TrainingCrop {
  const W = v.width, H = v.height;
  let u0 = W, u1 = 0, v0 = H, v1 = 0;
  for (const x of [bbox.minX, bbox.maxX]) {
    for (const y of [bbox.minY, bbox.maxY]) {
      for (const z of [bbox.minZ, bbox.maxZ]) {
        const p = projectBoardPoint(v.pose, v.intrinsics, [x, y, z]);
        if (p.zCam > 0.03) {
          u0 = Math.min(u0, p.u); u1 = Math.max(u1, p.u);
          v0 = Math.min(v0, p.v); v1 = Math.max(v1, p.v);
        }
      }
    }
  }
  const pad = Math.max(6, Math.round(Math.min(W, H) * 0.02));
  const x0 = Math.max(0, Math.floor(u0 - pad));
  const y0 = Math.max(0, Math.floor(v0 - pad));
  const x1 = Math.min(W, Math.ceil(u1 + pad));
  const y1 = Math.min(H, Math.ceil(v1 + pad));
  const rawW = Math.max(12, x1 - x0);
  const rawH = Math.max(12, y1 - y0);
  const effScale = maxDim && Math.max(rawW, rawH) * scale > maxDim
    ? maxDim / Math.max(rawW, rawH)
    : scale;
  const cw = Math.max(12, Math.round(rawW * effScale));
  const ch = Math.max(12, Math.round(rawH * effScale));

  const targetSrgb = new Float32Array(cw * ch * 3);
  const bgLin = new Float32Array(cw * ch * 3);
  const defBg = new Uint8Array(cw * ch);
  const defFg = new Uint8Array(cw * ch);

  for (let py = 0; py < ch; py++) {
    const sy = clamp(Math.floor(y0 + (py + 0.5) / effScale), 0, H - 1);
    for (let px = 0; px < cw; px++) {
      const sx = clamp(Math.floor(x0 + (px + 0.5) / effScale), 0, W - 1);
      const si = sy * W + sx;
      const di = py * cw + px;
      const d3 = di * 3;
      const s4 = si * 4;
      targetSrgb[d3] = rgba[s4] / 255;
      targetSrgb[d3 + 1] = rgba[s4 + 1] / 255;
      targetSrgb[d3 + 2] = rgba[s4 + 2] / 255;
      bgLin[d3] = srgbToLinear(bgSrgb[si * 3] / 255);
      bgLin[d3 + 1] = srgbToLinear(bgSrgb[si * 3 + 1] / 255);
      bgLin[d3 + 2] = srgbToLinear(bgSrgb[si * 3 + 2] / 255);
      defBg[di] = defBgFull[si];
      defFg[di] = defFgFull[si];
    }
  }

  const R = Float64Array.from(v.pose.R);
  const t = Float64Array.from(v.pose.t);
  const camArr = getCameraCenterInBoard(v.pose);
  return {
    viewIdx,
    w: cw,
    h: ch,
    fx: v.intrinsics.fx * effScale,
    fy: v.intrinsics.fy * effScale,
    cx: (v.intrinsics.cx - x0) * effScale,
    cy: (v.intrinsics.cy - y0) * effScale,
    R,
    t,
    R0: new Float64Array(R),
    t0: new Float64Array(t),
    cam: Float64Array.from(camArr),
    mPose: new Float64Array(6),
    vPose: new Float64Array(6),
    poseStep: 0,
    targetSrgb,
    bgLin,
    defBg,
    defFg,
  };
}

interface GaussianState {
  count: number;
  cap: number;
  pos: Float32Array;
  logScale: Float32Array;
  quat: Float32Array;
  logitAlpha: Float32Array;
  rgbLin: Float32Array;
  sh: Float32Array; // count * SH_EXTRA * 3
  mPos: Float32Array; vPos: Float32Array;
  mScale: Float32Array; vScale: Float32Array;
  mRot: Float32Array; vRot: Float32Array;
  mAlpha: Float32Array; vAlpha: Float32Array;
  mRgb: Float32Array; vRgb: Float32Array;
  mSh: Float32Array; vSh: Float32Array;
  step: number;
}

interface GradBuffers {
  gPos: Float32Array;
  gLogScale: Float32Array;
  gRotVec: Float32Array;
  gLogitAlpha: Float32Array;
  gRgb: Float32Array;
  gSh: Float32Array;
  gScreenNorm: Float32Array;
  visHits: Int32Array;
  gCamPose: Float64Array;
}

interface VisScratch {
  cap: number;
  idx: Int32Array;
  depth: Float32Array;
  u: Float32Array;
  v: Float32Array;
  invA: Float32Array;
  invB: Float32Array;
  invC: Float32Array;
  alpha: Float32Array;
  radX: Uint16Array;
  radY: Uint16Array;
  camX: Float32Array;
  camY: Float32Array;
  camZ: Float32Array;
  v0: Float32Array;
  v1: Float32Array;
  v2: Float32Array;
  w0: Float32Array;
  w1: Float32Array;
  w2: Float32Array;
  col: Float32Array;
  inRange: Uint8Array;
  shB: Float32Array;
  order: Int32Array;
  orderTmp: Int32Array;
  sortKey: Uint16Array;
  sortCnt: Int32Array;
}

interface PixelScratch {
  cap: number;
  accR: Float32Array;
  accG: Float32Array;
  accB: Float32Array;
  trans: Float32Array;
  lastOi: Int32Array;
  pSR: Float32Array;
  pSG: Float32Array;
  pSB: Float32Array;
  tSR: Float32Array;
  tSG: Float32Array;
  tSB: Float32Array;
  dSR: Float32Array;
  dSG: Float32Array;
  dSB: Float32Array;
  bgCurR: Float32Array;
  bgCurG: Float32Array;
  bgCurB: Float32Array;
  dOutR: Float32Array;
  dOutG: Float32Array;
  dOutB: Float32Array;
  dTExtra: Float32Array;
}

function allocPixelScratch(cap: number): PixelScratch {
  return {
    cap,
    accR: new Float32Array(cap),
    accG: new Float32Array(cap),
    accB: new Float32Array(cap),
    trans: new Float32Array(cap),
    lastOi: new Int32Array(cap),
    pSR: new Float32Array(cap),
    pSG: new Float32Array(cap),
    pSB: new Float32Array(cap),
    tSR: new Float32Array(cap),
    tSG: new Float32Array(cap),
    tSB: new Float32Array(cap),
    dSR: new Float32Array(cap),
    dSG: new Float32Array(cap),
    dSB: new Float32Array(cap),
    bgCurR: new Float32Array(cap),
    bgCurG: new Float32Array(cap),
    bgCurB: new Float32Array(cap),
    dOutR: new Float32Array(cap),
    dOutG: new Float32Array(cap),
    dOutB: new Float32Array(cap),
    dTExtra: new Float32Array(cap),
  };
}

function allocVisScratch(cap: number): VisScratch {
  return {
    cap,
    idx: new Int32Array(cap),
    depth: new Float32Array(cap),
    u: new Float32Array(cap),
    v: new Float32Array(cap),
    invA: new Float32Array(cap),
    invB: new Float32Array(cap),
    invC: new Float32Array(cap),
    alpha: new Float32Array(cap),
    radX: new Uint16Array(cap),
    radY: new Uint16Array(cap),
    camX: new Float32Array(cap),
    camY: new Float32Array(cap),
    camZ: new Float32Array(cap),
    v0: new Float32Array(cap * 3),
    v1: new Float32Array(cap * 3),
    v2: new Float32Array(cap * 3),
    w0: new Float32Array(cap * 2),
    w1: new Float32Array(cap * 2),
    w2: new Float32Array(cap * 2),
    col: new Float32Array(cap * 3),
    inRange: new Uint8Array(cap * 3),
    shB: new Float32Array(cap * SH_EXTRA),
    order: new Int32Array(cap),
    orderTmp: new Int32Array(cap),
    sortKey: new Uint16Array(cap),
    sortCnt: new Int32Array(256),
  };
}

/** O(N) 2-pass 16-bit radix sort by depth (zero JS comparator callbacks). */
function radixSortVisByDepth(vis: VisScratch, visCount: number): void {
  let minD = Infinity;
  let maxD = -Infinity;
  const depth = vis.depth;
  for (let i = 0; i < visCount; i++) {
    const d = depth[i];
    if (d < minD) minD = d;
    if (d > maxD) maxD = d;
  }
  const span = maxD - minD;
  if (span <= 1e-9) {
    for (let i = 0; i < visCount; i++) vis.order[i] = i;
    return;
  }
  const scale = 65535 / span;
  const key = vis.sortKey;
  const cnt = vis.sortCnt;
  const tmp = vis.orderTmp;
  const ord = vis.order;

  // Pass 1: low 8 bits
  cnt.fill(0);
  for (let i = 0; i < visCount; i++) {
    const k = ((depth[i] - minD) * scale) | 0;
    key[i] = k;
    cnt[k & 0xff]++;
  }
  let sum = 0;
  for (let b = 0; b < 256; b++) {
    const c = cnt[b];
    cnt[b] = sum;
    sum += c;
  }
  for (let i = 0; i < visCount; i++) {
    tmp[cnt[key[i] & 0xff]++] = i;
  }

  // Pass 2: high 8 bits
  cnt.fill(0);
  for (let i = 0; i < visCount; i++) {
    cnt[key[tmp[i]] >>> 8]++;
  }
  sum = 0;
  for (let b = 0; b < 256; b++) {
    const c = cnt[b];
    cnt[b] = sum;
    sum += c;
  }
  for (let i = 0; i < visCount; i++) {
    const idx = tmp[i];
    ord[cnt[key[idx] >>> 8]++] = idx;
  }
}

function addSsimGrad3x3(
  pR: Float32Array, pG: Float32Array, pB: Float32Array,
  tR: Float32Array, tG: Float32Array, tB: Float32Array,
  w: number, h: number, lambdaSsim: number,
  dSR: Float32Array, dSG: Float32Array, dSB: Float32Array,
): void {
  const C1 = 0.0001;
  const C2 = 0.0009;
  const sc = (lambdaSsim / (3 * w * h)) / 9;

  const chPass = (p: Float32Array, t: Float32Array, dOut: Float32Array) => {
    for (let y = 1; y < h - 1; y++) {
      const r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
      for (let x = 1; x < w - 1; x++) {
        const i0 = r0 + x - 1, i1 = r0 + x, i2 = r0 + x + 1;
        const i3 = r1 + x - 1, i4 = r1 + x, i5 = r1 + x + 1;
        const i6 = r2 + x - 1, i7 = r2 + x, i8 = r2 + x + 1;
        const px0 = p[i0], ty0 = t[i0], px1 = p[i1], ty1 = t[i1], px2 = p[i2], ty2 = t[i2];
        const px3 = p[i3], ty3 = t[i3], px4 = p[i4], ty4 = t[i4], px5 = p[i5], ty5 = t[i5];
        const px6 = p[i6], ty6 = t[i6], px7 = p[i7], ty7 = t[i7], px8 = p[i8], ty8 = t[i8];
        const sx = px0 + px1 + px2 + px3 + px4 + px5 + px6 + px7 + px8;
        const sy = ty0 + ty1 + ty2 + ty3 + ty4 + ty5 + ty6 + ty7 + ty8;
        const sxx = px0 * px0 + px1 * px1 + px2 * px2 + px3 * px3 + px4 * px4 + px5 * px5 + px6 * px6 + px7 * px7 + px8 * px8;
        const syy = ty0 * ty0 + ty1 * ty1 + ty2 * ty2 + ty3 * ty3 + ty4 * ty4 + ty5 * ty5 + ty6 * ty6 + ty7 * ty7 + ty8 * ty8;
        const sxy = px0 * ty0 + px1 * ty1 + px2 * ty2 + px3 * ty3 + px4 * ty4 + px5 * ty5 + px6 * ty6 + px7 * ty7 + px8 * ty8;
        const mx = sx / 9, my = sy / 9;
        const vx = Math.max(0, sxx / 9 - mx * mx);
        const vy = Math.max(0, syy / 9 - my * my);
        const vxy = sxy / 9 - mx * my;
        const n1 = 2 * mx * my + C1, d1 = mx * mx + my * my + C1;
        const n2 = 2 * vxy + C2, d2 = vx + vy + C2;
        const dL_dmx = -((2 * my * d1 - n1 * 2 * mx) / (d1 * d1)) * (n2 / d2);
        const dL_dvx = -(n1 / d1) * (-n2 / (d2 * d2));
        const dL_dvxy = -(n1 / d1) * (2 / d2);
        dOut[i0] += sc * (dL_dmx + 2 * dL_dvx * (px0 - mx) + dL_dvxy * (ty0 - my));
        dOut[i1] += sc * (dL_dmx + 2 * dL_dvx * (px1 - mx) + dL_dvxy * (ty1 - my));
        dOut[i2] += sc * (dL_dmx + 2 * dL_dvx * (px2 - mx) + dL_dvxy * (ty2 - my));
        dOut[i3] += sc * (dL_dmx + 2 * dL_dvx * (px3 - mx) + dL_dvxy * (ty3 - my));
        dOut[i4] += sc * (dL_dmx + 2 * dL_dvx * (px4 - mx) + dL_dvxy * (ty4 - my));
        dOut[i5] += sc * (dL_dmx + 2 * dL_dvx * (px5 - mx) + dL_dvxy * (ty5 - my));
        dOut[i6] += sc * (dL_dmx + 2 * dL_dvx * (px6 - mx) + dL_dvxy * (ty6 - my));
        dOut[i7] += sc * (dL_dmx + 2 * dL_dvx * (px7 - mx) + dL_dvxy * (ty7 - my));
        dOut[i8] += sc * (dL_dmx + 2 * dL_dvx * (px8 - mx) + dL_dvxy * (ty8 - my));
      }
    }
  };
  chPass(pR, tR, dSR);
  chPass(pG, tG, dSG);
  chPass(pB, tB, dSB);
}

/**
 * Exact analytical forward + reverse-mode differentiable EWA 3D Gaussian Splatting pass.
 * Computes exact gradients w.r.t. splat centers, log-scales, SO(3) orientation, logit-opacity,
 * linear RGB, SH1/SH2 view-dependent coefficients, and 6-DoF SE(3) camera pose.
 */
function forwardBackward3DGS(
  gs: GaussianState,
  crop: TrainingCrop,
  grads: GradBuffers,
  vis: VisScratch,
  pxScratch: PixelScratch,
  randBg: [number, number, number],
  bgAlphaWeight: number,
  fgAlphaWeight: number,
  lambdaSsim: number,
  shDeg: 0 | 1 | 2,
  minLogScale: number,
  maxLogScale: number,
): void {
  const { w, h, fx, fy, cx, cy, R, t, cam } = crop;
  const r0 = R[0], r1 = R[1], r2 = R[2], t0 = t[0];
  const r3 = R[3], r4 = R[4], r5 = R[5], t1 = t[1];
  const r6 = R[6], r7 = R[7], r8 = R[8], t2 = t[2];
  const camX = cam[0], camY = cam[1], camZ = cam[2];
  const shTerms = shDeg === 2 ? 8 : shDeg === 1 ? 3 : 0;
  const n = gs.count;

  let visCount = 0;
  for (let i = 0; i < n; i++) {
    const baseAlpha = sigmoid(gs.logitAlpha[i]);
    if (baseAlpha < 0.008) continue;

    const i3 = i * 3;
    const px = gs.pos[i3], py = gs.pos[i3 + 1], pz = gs.pos[i3 + 2];
    const x = r0 * px + r1 * py + r2 * pz + t0;
    const y = r3 * px + r4 * py + r5 * pz + t1;
    const z = r6 * px + r7 * py + r8 * pz + t2;
    if (z <= 0.025) continue;

    const invZ = 1 / z;
    const u = fx * x * invZ + cx;
    const v = fy * y * invZ + cy;
    if (u < -36 || u > w + 36 || v < -36 || v > h + 36) continue;

    const i4 = i * 4;
    const qx = gs.quat[i4], qy = gs.quat[i4 + 1], qz = gs.quat[i4 + 2], qw = gs.quat[i4 + 3];
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;

    const sx = Math.exp(clamp(gs.logScale[i3], minLogScale, maxLogScale));
    const sy = Math.exp(clamp(gs.logScale[i3 + 1], minLogScale, maxLogScale));
    const sz = Math.exp(clamp(gs.logScale[i3 + 2], minLogScale - 0.4, maxLogScale - 0.3));

    const u0x = (1 - 2 * (yy + zz)) * sx, u0y = 2 * (xy + wz) * sx, u0z = 2 * (xz - wy) * sx;
    const u1x = 2 * (xy - wz) * sy, u1y = (1 - 2 * (xx + zz)) * sy, u1z = 2 * (yz + wx) * sy;
    const u2x = 2 * (xz + wy) * sz, u2y = 2 * (yz - wx) * sz, u2z = (1 - 2 * (xx + yy)) * sz;

    const v0x = r0 * u0x + r1 * u0y + r2 * u0z;
    const v0y = r3 * u0x + r4 * u0y + r5 * u0z;
    const v0z = r6 * u0x + r7 * u0y + r8 * u0z;

    const v1x = r0 * u1x + r1 * u1y + r2 * u1z;
    const v1y = r3 * u1x + r4 * u1y + r5 * u1z;
    const v1z = r6 * u1x + r7 * u1y + r8 * u1z;

    const v2x = r0 * u2x + r1 * u2y + r2 * u2z;
    const v2y = r3 * u2x + r4 * u2y + r5 * u2z;
    const v2z = r6 * u2x + r7 * u2y + r8 * u2z;

    const invZ2 = invZ * invZ;
    const j00 = fx * invZ, j02 = -fx * x * invZ2;
    const j11 = fy * invZ, j12 = -fy * y * invZ2;

    const w0x = j00 * v0x + j02 * v0z, w0y = j11 * v0y + j12 * v0z;
    const w1x = j00 * v1x + j02 * v1z, w1y = j11 * v1y + j12 * v1z;
    const w2x = j00 * v2x + j02 * v2z, w2y = j11 * v2y + j12 * v2z;

    const a = w0x * w0x + w1x * w1x + w2x * w2x + KERNEL_EPS;
    const b = w0x * w0y + w1x * w1y + w2x * w2y;
    const c = w0y * w0y + w1y * w1y + w2y * w2y + KERNEL_EPS;
    const det = a * c - b * b;
    if (det <= 1e-8) continue;

    const radX = Math.min(28, Math.max(1, Math.ceil(Math.sqrt(6.0 * a))));
    const radY = Math.min(28, Math.max(1, Math.ceil(Math.sqrt(6.0 * c))));
    if (u + radX < 0 || u - radX >= w || v + radY < 0 || v - radY >= h) continue;
    if (visCount >= vis.cap) break;

    const invDet = 1 / det;
    const k = visCount++;
    vis.idx[k] = i;
    vis.depth[k] = z;
    vis.u[k] = u;
    vis.v[k] = v;
    vis.invA[k] = c * invDet;
    vis.invB[k] = -b * invDet;
    vis.invC[k] = a * invDet;
    vis.alpha[k] = baseAlpha;
    vis.radX[k] = radX;
    vis.radY[k] = radY;

    vis.camX[k] = x; vis.camY[k] = y; vis.camZ[k] = z;
    const k3 = k * 3;
    vis.v0[k3] = v0x; vis.v0[k3 + 1] = v0y; vis.v0[k3 + 2] = v0z;
    vis.v1[k3] = v1x; vis.v1[k3 + 1] = v1y; vis.v1[k3 + 2] = v1z;
    vis.v2[k3] = v2x; vis.v2[k3 + 1] = v2y; vis.v2[k3 + 2] = v2z;
    const k2 = k * 2;
    vis.w0[k2] = w0x; vis.w0[k2 + 1] = w0y;
    vis.w1[k2] = w1x; vis.w1[k2 + 1] = w1y;
    vis.w2[k2] = w2x; vis.w2[k2 + 1] = w2y;

    let cr = gs.rgbLin[i3], cg = gs.rgbLin[i3 + 1], cb = gs.rgbLin[i3 + 2];
    if (shTerms > 0) {
      const dx = px - camX, dy = py - camY, dz = pz - camZ;
      const dl = Math.hypot(dx, dy, dz) || 1;
      const bOff = k * SH_EXTRA;
      evalShBasisGltfYUp(dx / dl, dy / dl, dz / dl, vis.shB, bOff);
      const sBase = i * SH_EXTRA * 3;
      for (let s = 0; s < shTerms; s++) {
        const wS = vis.shB[bOff + s];
        cr += wS * gs.sh[sBase + s * 3];
        cg += wS * gs.sh[sBase + s * 3 + 1];
        cb += wS * gs.sh[sBase + s * 3 + 2];
      }
    }
    vis.inRange[k3] = cr > 0 && cr < 1 ? 1 : 0;
    vis.inRange[k3 + 1] = cg > 0 && cg < 1 ? 1 : 0;
    vis.inRange[k3 + 2] = cb > 0 && cb < 1 ? 1 : 0;
    vis.col[k3] = clamp(cr, 0, 1);
    vis.col[k3 + 1] = clamp(cg, 0, 1);
    vis.col[k3 + 2] = clamp(cb, 0, 1);
  }

  if (visCount === 0) return;

  radixSortVisByDepth(vis, visCount);
  const orderSub = vis.order;

  const totalPx = w * h;
  const accR = pxScratch.accR;
  const accG = pxScratch.accG;
  const accB = pxScratch.accB;
  const trans = pxScratch.trans;
  const lastOi = pxScratch.lastOi;
  accR.fill(0, 0, totalPx);
  accG.fill(0, 0, totalPx);
  accB.fill(0, 0, totalPx);
  trans.fill(1, 0, totalPx);
  lastOi.fill(-1, 0, totalPx);

  for (let oi = 0; oi < visCount; oi++) {
    const k = orderSub[oi];
    const k3 = k * 3;
    const cr = vis.col[k3], cg = vis.col[k3 + 1], cb = vis.col[k3 + 2];
    const baseA = vis.alpha[k];
    const u = vis.u[k], v = vis.v[k];
    const invA = vis.invA[k], invB = vis.invB[k], invC = vis.invC[k];

    const px0 = Math.max(0, Math.floor(u - vis.radX[k]));
    const px1 = Math.min(w - 1, Math.ceil(u + vis.radX[k]));
    const py0 = Math.max(0, Math.floor(v - vis.radY[k]));
    const py1 = Math.min(h - 1, Math.ceil(v + vis.radY[k]));

    for (let py = py0; py <= py1; py++) {
      const dy = py + 0.5 - v;
      const invC_dy2 = invC * dy * dy;
      const twoInvB_dy = 2 * invB * dy;
      const row = py * w;
      for (let px = px0; px <= px1; px++) {
        const p = row + px;
        const T = trans[p];
        if (T < 0.002) continue;
        const dx = px + 0.5 - u;
        const power = -0.5 * (dx * (invA * dx + twoInvB_dy) + invC_dy2);
        if (power < POWER_CUTOFF) continue;
        const rawA = baseA * fastExpNeg(power);
        const alpha = rawA < MAX_ALPHA ? rawA : MAX_ALPHA;
        if (alpha < 0.004) continue;
        const wgt = T * alpha;
        accR[p] += wgt * cr; accG[p] += wgt * cg; accB[p] += wgt * cb;
        trans[p] = T * (1 - alpha);
        lastOi[p] = oi;
      }
    }
  }

  const pSRBuf = pxScratch.pSR, pSGBuf = pxScratch.pSG, pSBBuf = pxScratch.pSB;
  const tSRBuf = pxScratch.tSR, tSGBuf = pxScratch.tSG, tSBBuf = pxScratch.tSB;
  const dSRBuf = pxScratch.dSR, dSGBuf = pxScratch.dSG, dSBBuf = pxScratch.dSB;
  const bgCurR = pxScratch.bgCurR, bgCurG = pxScratch.bgCurG, bgCurB = pxScratch.bgCurB;

  const invN = 1 / totalPx;
  const wL1 = 1 - lambdaSsim;
  const epsHub = 0.004;
  const epsHub2 = epsHub * epsHub;
  const rBgS = fastGamma22(clamp(randBg[0], 1e-4, 1));
  const gBgS = fastGamma22(clamp(randBg[1], 1e-4, 1));
  const bBgS = fastGamma22(clamp(randBg[2], 1e-4, 1));
  const sL1 = (wL1 * invN) / 3;

  for (let p = 0; p < totalPx; p++) {
    const p3 = p * 3;
    const isDefBg = crop.defBg[p] === 1;
    const bR = isDefBg ? randBg[0] : crop.bgLin[p3];
    const bG = isDefBg ? randBg[1] : crop.bgLin[p3 + 1];
    const bB = isDefBg ? randBg[2] : crop.bgLin[p3 + 2];
    bgCurR[p] = bR; bgCurG[p] = bG; bgCurB[p] = bB;

    const T = trans[p];
    const cR = clamp(accR[p] + T * bR, 1e-4, 1);
    const cG = clamp(accG[p] + T * bG, 1e-4, 1);
    const cB = clamp(accB[p] + T * bB, 1e-4, 1);
    const pSR = fastGamma22(cR);
    const pSG = fastGamma22(cG);
    const pSB = fastGamma22(cB);
    pSRBuf[p] = pSR; pSGBuf[p] = pSG; pSBBuf[p] = pSB;

    const tSR = isDefBg ? rBgS : crop.targetSrgb[p3];
    const tSG = isDefBg ? gBgS : crop.targetSrgb[p3 + 1];
    const tSB = isDefBg ? bBgS : crop.targetSrgb[p3 + 2];
    tSRBuf[p] = tSR; tSGBuf[p] = tSG; tSBBuf[p] = tSB;

    const eR = pSR - tSR, eG = pSG - tSG, eB = pSB - tSB;
    dSRBuf[p] = (sL1 * eR) / Math.sqrt(eR * eR + epsHub2);
    dSGBuf[p] = (sL1 * eG) / Math.sqrt(eG * eG + epsHub2);
    dSBBuf[p] = (sL1 * eB) / Math.sqrt(eB * eB + epsHub2);
  }

  if (lambdaSsim > 0 && w >= 4 && h >= 4) {
    addSsimGrad3x3(pSRBuf, pSGBuf, pSBBuf, tSRBuf, tSGBuf, tSBBuf, w, h, lambdaSsim, dSRBuf, dSGBuf, dSBBuf);
  }

  const dOutR = pxScratch.dOutR, dOutG = pxScratch.dOutG, dOutB = pxScratch.dOutB;
  const dTExtra = pxScratch.dTExtra;
  for (let p = 0; p < totalPx; p++) {
    const T = trans[p];
    const lR = accR[p] + T * bgCurR[p];
    const lG = accG[p] + T * bgCurG[p];
    const lB = accB[p] + T * bgCurB[p];
    const cR = clamp(lR, 1e-4, 1), cG = clamp(lG, 1e-4, 1), cB = clamp(lB, 1e-4, 1);
    dOutR[p] = dSRBuf[p] * (lR > 1e-4 && lR < 1 ? Math.min(7, (pSRBuf[p] / cR) / 2.2) : 0);
    dOutG[p] = dSGBuf[p] * (lG > 1e-4 && lG < 1 ? Math.min(7, (pSGBuf[p] / cG) / 2.2) : 0);
    dOutB[p] = dSBBuf[p] * (lB > 1e-4 && lB < 1 ? Math.min(7, (pSBBuf[p] / cB) / 2.2) : 0);
    if (crop.defBg[p] === 1 && bgAlphaWeight > 0) dTExtra[p] = -bgAlphaWeight * invN;
    else if (crop.defFg[p] === 1 && fgAlphaWeight > 0) dTExtra[p] = fgAlphaWeight * invN;
    else dTExtra[p] = 0;
  }

  const gradNormScale = totalPx / Math.max(w, h);
  for (let oi = visCount - 1; oi >= 0; oi--) {
    const k = orderSub[oi];
    const i = vis.idx[k];
    const k3 = k * 3;
    const cr = vis.col[k3], cg = vis.col[k3 + 1], cb = vis.col[k3 + 2];
    const baseA = vis.alpha[k];
    const u = vis.u[k], v = vis.v[k];
    const invA = vis.invA[k], invB = vis.invB[k], invC = vis.invC[k];

    const px0 = Math.max(0, Math.floor(u - vis.radX[k]));
    const px1 = Math.min(w - 1, Math.ceil(u + vis.radX[k]));
    const py0 = Math.max(0, Math.floor(v - vis.radY[k]));
    const py1 = Math.min(h - 1, Math.ceil(v + vis.radY[k]));

    let gCr = 0, gCg = 0, gCb = 0, gBaseA = 0, gU = 0, gV = 0, gInvA = 0, gInvB = 0, gInvC = 0;
    let touched = false;

    for (let py = py0; py <= py1; py++) {
      const dy = py + 0.5 - v;
      const invC_dy2 = invC * dy * dy;
      const twoInvB_dy = 2 * invB * dy;
      const row = py * w;
      for (let px = px0; px <= px1; px++) {
        const p = row + px;
        if (oi > lastOi[p]) continue;
        const dx = px + 0.5 - u;
        const power = -0.5 * (dx * (invA * dx + twoInvB_dy) + invC_dy2);
        if (power < POWER_CUTOFF) continue;
        const gVal = fastExpNeg(power);
        const rawA = baseA * gVal;
        const alpha = rawA < MAX_ALPHA ? rawA : MAX_ALPHA;
        if (alpha < 0.004) continue;

        touched = true;
        const oneMinusA = 1 - alpha;
        const T_before = trans[p] / oneMinusA;
        trans[p] = T_before;

        const dr = dOutR[p], dg = dOutG[p], db = dOutB[p];
        const wC = T_before * alpha;
        gCr += wC * dr; gCg += wC * dg; gCb += wC * db;

        const dEx = dTExtra[p];
        const dAlpha =
          T_before * (dr * (cr - bgCurR[p]) + dg * (cg - bgCurG[p]) + db * (cb - bgCurB[p]) - dEx);
        bgCurR[p] = alpha * cr + oneMinusA * bgCurR[p];
        bgCurG[p] = alpha * cg + oneMinusA * bgCurG[p];
        bgCurB[p] = alpha * cb + oneMinusA * bgCurB[p];
        dTExtra[p] = dEx * oneMinusA;

        if (rawA < MAX_ALPHA) {
          gBaseA += dAlpha * gVal;
          const dPow = dAlpha * rawA;
          gU += dPow * (invA * dx + invB * dy);
          gV += dPow * (invB * dx + invC * dy);
          gInvA += -0.5 * dPow * dx * dx;
          gInvB += -dPow * dx * dy;
          gInvC += -0.5 * dPow * dy * dy;
        }
      }
    }

    if (!touched) continue;

    const mR = vis.inRange[k3] ? 1 : 0;
    const mG = vis.inRange[k3 + 1] ? 1 : 0;
    const mB = vis.inRange[k3 + 2] ? 1 : 0;
    const i3 = i * 3;
    grads.gRgb[i3] += gCr * mR;
    grads.gRgb[i3 + 1] += gCg * mG;
    grads.gRgb[i3 + 2] += gCb * mB;
    if (shTerms > 0) {
      const bOff = k * SH_EXTRA;
      const sBase = i * SH_EXTRA * 3;
      for (let s = 0; s < shTerms; s++) {
        const wS = vis.shB[bOff + s];
        grads.gSh[sBase + s * 3] += gCr * mR * wS;
        grads.gSh[sBase + s * 3 + 1] += gCg * mG * wS;
        grads.gSh[sBase + s * 3 + 2] += gCb * mB * wS;
      }
    }
    grads.gLogitAlpha[i] += gBaseA * baseA * (1 - baseA);
    grads.gScreenNorm[i] += Math.hypot(gU, gV) * gradNormScale;
    grads.visHits[i]++;

    const g01 = 0.5 * gInvB;
    const m00 = invA * gInvA + invB * g01, m01 = invA * g01 + invB * gInvC;
    const m10 = invB * gInvA + invC * g01, m11 = invB * g01 + invC * gInvC;
    const gA = -(m00 * invA + m01 * invB);
    const gB = -(m00 * invB + m01 * invC) - (m10 * invA + m11 * invB);
    const gC = -(m10 * invB + m11 * invC);
    const gBh = 0.5 * gB;

    const k2 = k * 2;
    const w0x = vis.w0[k2], w0y = vis.w0[k2 + 1];
    const w1x = vis.w1[k2], w1y = vis.w1[k2 + 1];
    const w2x = vis.w2[k2], w2y = vis.w2[k2 + 1];

    const gw0x = 2 * (gA * w0x + gBh * w0y), gw0y = 2 * (gBh * w0x + gC * w0y);
    const gw1x = 2 * (gA * w1x + gBh * w1y), gw1y = 2 * (gBh * w1x + gC * w1y);
    const gw2x = 2 * (gA * w2x + gBh * w2y), gw2y = 2 * (gBh * w2x + gC * w2y);

    const x = vis.camX[k], y = vis.camY[k], z = vis.camZ[k];
    const invZ = 1 / z, invZ2 = invZ * invZ, invZ3 = invZ2 * invZ;
    const j00 = fx * invZ, j02 = -fx * x * invZ2;
    const j11 = fy * invZ, j12 = -fy * y * invZ2;

    const v0x = vis.v0[k3], v0y = vis.v0[k3 + 1], v0z = vis.v0[k3 + 2];
    const v1x = vis.v1[k3], v1y = vis.v1[k3 + 1], v1z = vis.v1[k3 + 2];
    const v2x = vis.v2[k3], v2y = vis.v2[k3 + 1], v2z = vis.v2[k3 + 2];

    const gv0x = j00 * gw0x, gv0y = j11 * gw0y, gv0z = j02 * gw0x + j12 * gw0y;
    const gv1x = j00 * gw1x, gv1y = j11 * gw1y, gv1z = j02 * gw1x + j12 * gw1y;
    const gv2x = j00 * gw2x, gv2y = j11 * gw2y, gv2z = j02 * gw2x + j12 * gw2y;

    const dj02 = gw0x * v0z + gw1x * v1z + gw2x * v2z;
    const dj12 = gw0y * v0z + gw1y * v1z + gw2y * v2z;
    const dj00 = gw0x * v0x + gw1x * v1x + gw2x * v2x;
    const dj11 = gw0y * v0y + gw1y * v1y + gw2y * v2y;

    const gxC = gU * j00 + dj02 * (-fx * invZ2);
    const gyC = gV * j11 + dj12 * (-fy * invZ2);
    const gzC =
      gU * j02 + gV * j12 +
      dj00 * (-fx * invZ2) + dj11 * (-fy * invZ2) +
      dj02 * (2 * fx * x * invZ3) + dj12 * (2 * fy * y * invZ3);

    // Exact SE(3) left camera pose gradient: dL/dt_cam += gC, dL/dw_cam += p_cam x gC
    grads.gCamPose[0] += y * gzC - z * gyC;
    grads.gCamPose[1] += z * gxC - x * gzC;
    grads.gCamPose[2] += x * gyC - y * gxC;
    grads.gCamPose[3] += gxC;
    grads.gCamPose[4] += gyC;
    grads.gCamPose[5] += gzC;

    grads.gPos[i3] += r0 * gxC + r3 * gyC + r6 * gzC;
    grads.gPos[i3 + 1] += r1 * gxC + r4 * gyC + r7 * gzC;
    grads.gPos[i3 + 2] += r2 * gxC + r5 * gyC + r8 * gzC;

    const gu0x = r0 * gv0x + r3 * gv0y + r6 * gv0z, gu0y = r1 * gv0x + r4 * gv0y + r7 * gv0z, gu0z = r2 * gv0x + r5 * gv0y + r8 * gv0z;
    const gu1x = r0 * gv1x + r3 * gv1y + r6 * gv1z, gu1y = r1 * gv1x + r4 * gv1y + r7 * gv1z, gu1z = r2 * gv1x + r5 * gv1y + r8 * gv1z;
    const gu2x = r0 * gv2x + r3 * gv2y + r6 * gv2z, gu2y = r1 * gv2x + r4 * gv2y + r7 * gv2z, gu2z = r2 * gv2x + r5 * gv2y + r8 * gv2z;

    const u0x = r0 * v0x + r3 * v0y + r6 * v0z, u0y = r1 * v0x + r4 * v0y + r7 * v0z, u0z = r2 * v0x + r5 * v0y + r8 * v0z;
    const u1x = r0 * v1x + r3 * v1y + r6 * v1z, u1y = r1 * v1x + r4 * v1y + r7 * v1z, u1z = r2 * v1x + r5 * v1y + r8 * v1z;
    const u2x = r0 * v2x + r3 * v2y + r6 * v2z, u2y = r1 * v2x + r4 * v2y + r7 * v2z, u2z = r2 * v2x + r5 * v2y + r8 * v2z;

    grads.gLogScale[i3] += u0x * gu0x + u0y * gu0y + u0z * gu0z;
    grads.gLogScale[i3 + 1] += u1x * gu1x + u1y * gu1y + u1z * gu1z;
    grads.gLogScale[i3 + 2] += u2x * gu2x + u2y * gu2y + u2z * gu2z;

    grads.gRotVec[i3] += (u0y * gu0z - u0z * gu0y) + (u1y * gu1z - u1z * gu1y) + (u2y * gu2z - u2z * gu2y);
    grads.gRotVec[i3 + 1] += (u0z * gu0x - u0x * gu0z) + (u1z * gu1x - u1x * gu1z) + (u2z * gu2x - u2x * gu2z);
    grads.gRotVec[i3 + 2] += (u0x * gu0y - u0y * gu0x) + (u1x * gu1y - u1y * gu1x) + (u2x * gu2y - u2y * gu2x);
  }
}

function stepCropCameraPose(
  cropsAtScales: TrainingCrop[],
  gPose: Float64Array,
  lrRot: number,
  lrTrans: number,
): void {
  const c = cropsAtScales[0];
  c.poseStep++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 / (1 - Math.pow(b1, c.poseStep));
  const bc2 = 1 / (1 - Math.pow(b2, c.poseStep));
  const d = new Float64Array(6);
  for (let k = 0; k < 6; k++) {
    c.mPose[k] = b1 * c.mPose[k] + (1 - b1) * gPose[k];
    c.vPose[k] = b2 * c.vPose[k] + (1 - b2) * gPose[k] * gPose[k];
    const lr = k < 3 ? lrRot : lrTrans;
    d[k] = (-lr * (c.mPose[k] * bc1)) / (Math.sqrt(c.vPose[k] * bc2) + eps);
  }

  const th = Math.hypot(d[0], d[1], d[2]);
  const dR = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (th > 1e-8) {
    const cl = Math.min(0.01, th);
    const kx = d[0] / th, ky = d[1] / th, kz = d[2] / th;
    const s = Math.sin(cl), omc = 1 - Math.cos(cl);
    dR[0] = 1 - omc * (ky * ky + kz * kz); dR[1] = omc * kx * ky - s * kz; dR[2] = omc * kx * kz + s * ky;
    dR[3] = omc * kx * ky + s * kz; dR[4] = 1 - omc * (kx * kx + kz * kz); dR[5] = omc * ky * kz - s * kx;
    dR[6] = omc * kx * kz - s * ky; dR[7] = omc * ky * kz + s * kx; dR[8] = 1 - omc * (kx * kx + ky * ky);
  }
  const nR = new Float64Array(9);
  const nt = new Float64Array(3);
  for (let r = 0; r < 3; r++) {
    for (let col = 0; col < 3; col++) {
      nR[r * 3 + col] = dR[r * 3] * c.R[col] + dR[r * 3 + 1] * c.R[3 + col] + dR[r * 3 + 2] * c.R[6 + col];
    }
    nt[r] = dR[r * 3] * c.t[0] + dR[r * 3 + 1] * c.t[1] + dR[r * 3 + 2] * c.t[2] + clamp(d[3 + r], -0.0005, 0.0005);
  }

  // Keep pose strictly anchored within 4.5mm of AprilTag PnP solution
  if (Math.hypot(nt[0] - c.t0[0], nt[1] - c.t0[1], nt[2] - c.t0[2]) < 0.0045) {
    const camX = -(nR[0] * nt[0] + nR[3] * nt[1] + nR[6] * nt[2]);
    const camY = -(nR[1] * nt[0] + nR[4] * nt[1] + nR[7] * nt[2]);
    const camZ = -(nR[2] * nt[0] + nR[5] * nt[1] + nR[8] * nt[2]);
    for (const sc of cropsAtScales) {
      sc.R.set(nR);
      sc.t.set(nt);
      sc.cam[0] = camX; sc.cam[1] = camY; sc.cam[2] = camZ;
    }
  }
}

function adamStep3DGS(
  gs: GaussianState,
  grads: GradBuffers,
  lrPos: number,
  lrScale: number,
  lrRot: number,
  lrAlpha: number,
  lrRgb: number,
  lrSh: number,
  shDeg: 0 | 1 | 2,
  volume: ScanVolume,
  minLogScale: number,
  maxLogScale: number,
): void {
  gs.step++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 / (1 - Math.pow(b1, gs.step));
  const bc2 = 1 / (1 - Math.pow(b2, gs.step));
  const shTerms = shDeg === 2 ? 8 : shDeg === 1 ? 3 : 0;
  const maxR = volume.radiusM + 0.006;
  const minZ = volume.baseZM + 0.0003;
  const maxZ = volume.baseZM + volume.heightM + 0.006;
  const cx = volume.centerXM, cy = volume.centerYM;
  const n = gs.count;

  const upd = (arr: Float32Array, m: Float32Array, v: Float32Array, gv: number, idx: number, lr: number) => {
    if (gv === 0) return;
    const mi = b1 * m[idx] + (1 - b1) * gv;
    const vi = b2 * v[idx] + (1 - b2) * gv * gv;
    m[idx] = mi; v[idx] = vi;
    arr[idx] -= (lr * (mi * bc1)) / (Math.sqrt(vi * bc2) + eps);
  };

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const ls0 = gs.logScale[i3], ls1 = gs.logScale[i3 + 1], ls2 = gs.logScale[i3 + 2];
    const maxLs = Math.max(ls0, ls1, ls2);
    const minLs = Math.min(ls0, ls1, ls2);
    if (maxLs - minLs > 1.65) {
      const pen = 0.0005 * (maxLs - minLs - 1.65);
      if (ls0 === maxLs) grads.gLogScale[i3] += pen;
      if (ls1 === maxLs) grads.gLogScale[i3 + 1] += pen;
      if (ls2 === maxLs) grads.gLogScale[i3 + 2] += pen;
    }

    upd(gs.pos, gs.mPos, gs.vPos, grads.gPos[i3], i3, lrPos);
    upd(gs.pos, gs.mPos, gs.vPos, grads.gPos[i3 + 1], i3 + 1, lrPos);
    upd(gs.pos, gs.mPos, gs.vPos, grads.gPos[i3 + 2], i3 + 2, lrPos);
    const rx = gs.pos[i3] - cx, ry = gs.pos[i3 + 1] - cy;
    const r = Math.hypot(rx, ry);
    if (r > maxR) {
      const sc = maxR / r;
      gs.pos[i3] = cx + rx * sc;
      gs.pos[i3 + 1] = cy + ry * sc;
    }
    gs.pos[i3 + 2] = clamp(gs.pos[i3 + 2], minZ, maxZ);

    upd(gs.logScale, gs.mScale, gs.vScale, grads.gLogScale[i3], i3, lrScale);
    upd(gs.logScale, gs.mScale, gs.vScale, grads.gLogScale[i3 + 1], i3 + 1, lrScale);
    upd(gs.logScale, gs.mScale, gs.vScale, grads.gLogScale[i3 + 2], i3 + 2, lrScale);
    gs.logScale[i3] = clamp(gs.logScale[i3], minLogScale, maxLogScale);
    gs.logScale[i3 + 1] = clamp(gs.logScale[i3 + 1], minLogScale, maxLogScale);
    gs.logScale[i3 + 2] = clamp(gs.logScale[i3 + 2], minLogScale - 0.4, maxLogScale - 0.3);

    let wx = 0, wy = 0, wz = 0;
    for (let c = 0; c < 3; c++) {
      const gv = grads.gRotVec[i3 + c];
      if (gv !== 0) {
        const mi = b1 * gs.mRot[i3 + c] + (1 - b1) * gv;
        const vi = b2 * gs.vRot[i3 + c] + (1 - b2) * gv * gv;
        gs.mRot[i3 + c] = mi; gs.vRot[i3 + c] = vi;
        const st = (-lrRot * (mi * bc1)) / (Math.sqrt(vi * bc2) + eps);
        if (c === 0) wx = st; else if (c === 1) wy = st; else wz = st;
      }
    }
    const ang = Math.hypot(wx, wy, wz);
    if (ang > 1e-7) {
      const cl = Math.min(0.25, ang), half = 0.5 * cl, s = Math.sin(half) / ang;
      const dqx = wx * s, dqy = wy * s, dqz = wz * s, dqw = Math.cos(half);
      const i4 = i * 4;
      const qx = gs.quat[i4], qy = gs.quat[i4 + 1], qz = gs.quat[i4 + 2], qw = gs.quat[i4 + 3];
      const nx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
      const ny = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
      const nz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
      const nw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;
      const nl = Math.hypot(nx, ny, nz, nw) || 1;
      gs.quat[i4] = nx / nl; gs.quat[i4 + 1] = ny / nl; gs.quat[i4 + 2] = nz / nl; gs.quat[i4 + 3] = nw / nl;
    }

    upd(gs.logitAlpha, gs.mAlpha, gs.vAlpha, grads.gLogitAlpha[i], i, lrAlpha);
    gs.logitAlpha[i] = clamp(gs.logitAlpha[i], -6.5, 4.5);

    upd(gs.rgbLin, gs.mRgb, gs.vRgb, grads.gRgb[i3], i3, lrRgb);
    upd(gs.rgbLin, gs.mRgb, gs.vRgb, grads.gRgb[i3 + 1], i3 + 1, lrRgb);
    upd(gs.rgbLin, gs.mRgb, gs.vRgb, grads.gRgb[i3 + 2], i3 + 2, lrRgb);
    gs.rgbLin[i3] = clamp(gs.rgbLin[i3], 0.002, 0.998);
    gs.rgbLin[i3 + 1] = clamp(gs.rgbLin[i3 + 1], 0.002, 0.998);
    gs.rgbLin[i3 + 2] = clamp(gs.rgbLin[i3 + 2], 0.002, 0.998);

    if (shTerms > 0 && lrSh > 0) {
      const base = i * SH_EXTRA * 3;
      const totalC = shTerms * 3;
      for (let c = 0; c < totalC; c++) {
        const gv = grads.gSh[base + c] + 0.0005 * gs.sh[base + c];
        upd(gs.sh, gs.mSh, gs.vSh, gv, base + c, lrSh);
        gs.sh[base + c] = clamp(gs.sh[base + c], -0.35, 0.35);
      }
    }
  }
}

function densifyAndPrune3DGS(
  gs: GaussianState,
  grads: GradBuffers,
  scene: SceneBackgroundContext,
  volume: ScanVolume,
  maxSplats: number,
  minAlpha: number,
  doSplit: boolean,
  minLogScale: number,
  maxLogScale: number,
): void {
  const n = gs.count;
  const keep = new Uint8Array(n);
  const scores: { idx: number; score: number }[] = [];

  for (let i = 0; i < n; i++) {
    if (sigmoid(gs.logitAlpha[i]) < minAlpha) continue;
    const x = gs.pos[i * 3], y = gs.pos[i * 3 + 1], z = gs.pos[i * 3 + 2];
    if (scene.emptyFloor && z <= volume.baseZM + 0.0038) {
      const mx = Math.round((x - (volume.centerXM - scene.mapHalf)) / scene.cellStep - 0.5);
      const my = Math.round((y - (volume.centerYM - scene.mapHalf)) / scene.cellStep - 0.5);
      if (mx < 0 || mx >= scene.mapSize || my < 0 || my >= scene.mapSize || scene.emptyFloor[my * scene.mapSize + mx]) {
        continue;
      }
    }
    keep[i] = 1;
    if (doSplit && grads.visHits[i] >= 3) {
      scores.push({ idx: i, score: grads.gScreenNorm[i] / grads.visHits[i] });
    }
  }

  let keptCount = 0;
  for (let i = 0; i < n; i++) keptCount += keep[i];
  // Never wipe out a tiny synthetic object
  if (keptCount < 32) return;

  const splitList: number[] = [];
  if (doSplit && scores.length > 20) {
    scores.sort((a, b) => b.score - a.score);
    const thr = Math.max(scores[scores.length >> 1].score * 1.85, 1e-4);
    const budget = Math.min(Math.floor(keptCount * 0.25), Math.max(0, maxSplats - keptCount));
    for (let k = 0; k < Math.min(budget, scores.length); k++) {
      if (scores[k].score >= thr) splitList.push(scores[k].idx);
    }
  }

  let outN = 0;
  const mapOld = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    if (!keep[i]) continue;
    mapOld[i] = outN;
    if (outN !== i) {
      for (let c = 0; c < 3; c++) {
        gs.pos[outN * 3 + c] = gs.pos[i * 3 + c];
        gs.logScale[outN * 3 + c] = gs.logScale[i * 3 + c];
        gs.rgbLin[outN * 3 + c] = gs.rgbLin[i * 3 + c];
        gs.mPos[outN * 3 + c] = gs.mPos[i * 3 + c]; gs.vPos[outN * 3 + c] = gs.vPos[i * 3 + c];
        gs.mScale[outN * 3 + c] = gs.mScale[i * 3 + c]; gs.vScale[outN * 3 + c] = gs.vScale[i * 3 + c];
        gs.mRot[outN * 3 + c] = gs.mRot[i * 3 + c]; gs.vRot[outN * 3 + c] = gs.vRot[i * 3 + c];
        gs.mRgb[outN * 3 + c] = gs.mRgb[i * 3 + c]; gs.vRgb[outN * 3 + c] = gs.vRgb[i * 3 + c];
      }
      for (let c = 0; c < SH_EXTRA * 3; c++) {
        gs.sh[outN * SH_EXTRA * 3 + c] = gs.sh[i * SH_EXTRA * 3 + c];
        gs.mSh[outN * SH_EXTRA * 3 + c] = gs.mSh[i * SH_EXTRA * 3 + c];
        gs.vSh[outN * SH_EXTRA * 3 + c] = gs.vSh[i * SH_EXTRA * 3 + c];
      }
      for (let c = 0; c < 4; c++) gs.quat[outN * 4 + c] = gs.quat[i * 4 + c];
      gs.logitAlpha[outN] = gs.logitAlpha[i];
      gs.mAlpha[outN] = gs.mAlpha[i]; gs.vAlpha[outN] = gs.vAlpha[i];
    }
    outN++;
  }

  for (const oldIdx of splitList) {
    if (outN >= gs.cap) break;
    const i = mapOld[oldIdx];
    if (i < 0) continue;
    const i3 = i * 3, j3 = outN * 3, i4 = i * 4, j4 = outN * 4;
    const sx = Math.exp(gs.logScale[i3]);
    const sy = Math.exp(gs.logScale[i3 + 1]);
    const sz = Math.exp(gs.logScale[i3 + 2]);
    const maxS = Math.max(sx, sy, sz);
    const axis = sx >= sy && sx >= sz ? 0 : sy >= sz ? 1 : 2;
    const qx = gs.quat[i4], qy = gs.quat[i4 + 1], qz = gs.quat[i4 + 2], qw = gs.quat[i4 + 3];
    let ax = 0, ay = 0, az = 0;
    if (axis === 0) { ax = 1 - 2 * (qy * qy + qz * qz); ay = 2 * (qx * qy + qw * qz); az = 2 * (qx * qz - qw * qy); }
    else if (axis === 1) { ax = 2 * (qx * qy - qw * qz); ay = 1 - 2 * (qx * qx + qz * qz); az = 2 * (qy * qz + qw * qx); }
    else { ax = 2 * (qx * qz + qw * qy); ay = 2 * (qy * qz - qw * qx); az = 1 - 2 * (qx * qx + qy * qy); }
    const off = maxS * 0.45;
    gs.pos[j3] = gs.pos[i3] + ax * off;
    gs.pos[j3 + 1] = gs.pos[i3 + 1] + ay * off;
    gs.pos[j3 + 2] = gs.pos[i3 + 2] + az * off;
    gs.pos[i3] -= ax * off; gs.pos[i3 + 1] -= ay * off; gs.pos[i3 + 2] -= az * off;

    const shrink = maxS > 0.00042 ? Math.log(1 / 1.45) : Math.log(1 / 1.15);
    for (let c = 0; c < 3; c++) {
      gs.logScale[i3 + c] = clamp(gs.logScale[i3 + c] + shrink, minLogScale, maxLogScale);
      gs.logScale[j3 + c] = gs.logScale[i3 + c];
      gs.rgbLin[j3 + c] = gs.rgbLin[i3 + c];
      gs.mPos[j3 + c] = 0; gs.vPos[j3 + c] = 0;
      gs.mScale[j3 + c] = 0; gs.vScale[j3 + c] = 0;
      gs.mRot[j3 + c] = 0; gs.vRot[j3 + c] = 0;
      gs.mRgb[j3 + c] = 0; gs.vRgb[j3 + c] = 0;
    }
    for (let c = 0; c < SH_EXTRA * 3; c++) {
      gs.sh[outN * SH_EXTRA * 3 + c] = gs.sh[i * SH_EXTRA * 3 + c];
      gs.mSh[outN * SH_EXTRA * 3 + c] = 0; gs.vSh[outN * SH_EXTRA * 3 + c] = 0;
    }
    for (let c = 0; c < 4; c++) gs.quat[j4 + c] = gs.quat[i4 + c];
    gs.logitAlpha[outN] = gs.logitAlpha[i];
    gs.mAlpha[outN] = 0; gs.vAlpha[outN] = 0;
    outN++;
  }

  gs.count = outN;
  grads.gScreenNorm.fill(0, 0, outN);
  grads.visHits.fill(0, 0, outN);
}

/**
 * 3D voxel-hashed connected-component filter (O(N)) removing floating coaster text fragments,
 * shadow specks, and detached air floaters while keeping the miniature and any major parts intact.
 */
function keepMainConnectedSplats(
  gs: GaussianState,
  scene: SceneBackgroundContext,
  volume: ScanVolume,
  minAlpha: number,
  cellSizeM = 0.0032,
): number[] {
  const paper = scene.paperSrgb;
  const paperLum = paper ? 0.299 * paper[0] + 0.587 * paper[1] + 0.114 * paper[2] : 0;

  const aliveRaw: number[] = [];
  for (let i = 0; i < gs.count; i++) {
    if (sigmoid(gs.logitAlpha[i]) < minAlpha) continue;
    const x = gs.pos[i * 3], y = gs.pos[i * 3 + 1], z = gs.pos[i * 3 + 2];
    if (scene.emptyFloor && z <= volume.baseZM + 0.0038) {
      const mx = Math.round((x - (volume.centerXM - scene.mapHalf)) / scene.cellStep - 0.5);
      const my = Math.round((y - (volume.centerYM - scene.mapHalf)) / scene.cellStep - 0.5);
      if (mx < 0 || mx >= scene.mapSize || my < 0 || my >= scene.mapSize || scene.emptyFloor[my * scene.mapSize + mx]) {
        continue;
      }
    }
    // Trim bright white paper fringe clinging to the bottom z <= 1.8mm outer bevel
    if (paper && z <= volume.baseZM + 0.0018) {
      const sr = linearToSrgb(gs.rgbLin[i * 3]) * 255;
      const sg = linearToSrgb(gs.rgbLin[i * 3 + 1]) * 255;
      const sb = linearToSrgb(gs.rgbLin[i * 3 + 2]) * 255;
      const lum = 0.299 * sr + 0.587 * sg + 0.114 * sb;
      const sat = Math.max(sr, sg, sb) - Math.min(sr, sg, sb);
      if (
        sat < 30 &&
        ((lum > paperLum * 0.86 && colorChromaDiff(sr, sg, sb, paper[0], paper[1], paper[2]) < 32) ||
          lum > paperLum * 0.98)
      ) {
        continue;
      }
    }
    aliveRaw.push(i);
  }

  // Elevated 3D support filter: on real paper coasters, flat z < 1.8mm paper aprons, cast shadows,
  // and printed coaster text have zero solid 3D matter above them at z in [1.8mm, 6.5mm], whereas
  // real miniature bases / feet / terrain walls rise vertically into that slice.
  let alive = aliveRaw;
  if (scene.isRealCoaster && aliveRaw.length >= 200) {
    const fCell = 0.0008;
    const fHalf = Math.max(volume.radiusM + 0.015, 0.06);
    const fSide = Math.ceil((2 * fHalf) / fCell);
    const elevOcc = new Uint8Array(fSide * fSide);
    let elevCount = 0;
    for (let ai = 0; ai < aliveRaw.length; ai++) {
      const i = aliveRaw[ai];
      const zRel = gs.pos[i * 3 + 2] - volume.baseZM;
      if (zRel >= 0.0018 && zRel <= 0.0065 && sigmoid(gs.logitAlpha[i]) >= 0.22) {
        const gx = Math.floor((gs.pos[i * 3] - volume.centerXM + fHalf) / fCell);
        const gy = Math.floor((gs.pos[i * 3 + 1] - volume.centerYM + fHalf) / fCell);
        if (gx >= 0 && gx < fSide && gy >= 0 && gy < fSide) {
          elevOcc[gy * fSide + gx] = 1;
          elevCount++;
        }
      }
    }
    if (elevCount >= 100) {
      // Dilate by 2 cells (~1.6mm) to retain the flared bottom rim of beveled miniature bases.
      const elevDil = new Uint8Array(fSide * fSide);
      for (let gy = 2; gy < fSide - 2; gy++) {
        for (let gx = 2; gx < fSide - 2; gx++) {
          if (!elevOcc[gy * fSide + gx]) continue;
          for (let dy = -2; dy <= 2; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
              if (dx * dx + dy * dy <= 5) elevDil[(gy + dy) * fSide + (gx + dx)] = 1;
            }
          }
        }
      }
      const filtered: number[] = [];
      for (let ai = 0; ai < aliveRaw.length; ai++) {
        const i = aliveRaw[ai];
        const zRel = gs.pos[i * 3 + 2] - volume.baseZM;
        if (zRel < 0.0018) {
          const gx = Math.floor((gs.pos[i * 3] - volume.centerXM + fHalf) / fCell);
          const gy = Math.floor((gs.pos[i * 3 + 1] - volume.centerYM + fHalf) / fCell);
          if (gx < 0 || gx >= fSide || gy < 0 || gy >= fSide || !elevDil[gy * fSide + gx]) {
            continue;
          }
        }
        filtered.push(i);
      }
      if (filtered.length >= 100) alive = filtered;
    }
  }

  if (alive.length < 100) return alive;

  // Map alive splats to integer 3D grid cells
  const cellToSplats = new Map<string, number[]>();
  const keys = new Array<string>(alive.length);
  const coords = new Int32Array(alive.length * 3);
  for (let ai = 0; ai < alive.length; ai++) {
    const i = alive[ai];
    const gx = Math.floor(gs.pos[i * 3] / cellSizeM);
    const gy = Math.floor(gs.pos[i * 3 + 1] / cellSizeM);
    const gz = Math.floor(gs.pos[i * 3 + 2] / cellSizeM);
    coords[ai * 3] = gx; coords[ai * 3 + 1] = gy; coords[ai * 3 + 2] = gz;
    const key = `${gx},${gy},${gz}`;
    keys[ai] = key;
    const bucket = cellToSplats.get(key);
    if (bucket) bucket.push(ai);
    else cellToSplats.set(key, [ai]);
  }

  const visitedCell = new Set<string>();
  const comps: number[][] = [];
  const qKeys: string[] = [];
  const qCoords: number[] = [];

  for (const [startKey, startBucket] of cellToSplats.entries()) {
    if (visitedCell.has(startKey)) continue;
    visitedCell.add(startKey);
    const comp: number[] = [];
    qKeys.length = 0;
    qCoords.length = 0;
    const s0 = startBucket[0];
    qKeys.push(startKey);
    qCoords.push(coords[s0 * 3], coords[s0 * 3 + 1], coords[s0 * 3 + 2]);
    let head = 0;

    while (head < qKeys.length) {
      const ck = qKeys[head];
      const gx = qCoords[head * 3], gy = qCoords[head * 3 + 1], gz = qCoords[head * 3 + 2];
      head++;
      const bucket = cellToSplats.get(ck);
      if (bucket) {
        for (let bi = 0; bi < bucket.length; bi++) comp.push(alive[bucket[bi]]);
      }
      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0 && dz === 0) continue;
            const nk = `${gx + dx},${gy + dy},${gz + dz}`;
            if (!visitedCell.has(nk) && cellToSplats.has(nk)) {
              visitedCell.add(nk);
              qKeys.push(nk);
              qCoords.push(gx + dx, gy + dy, gz + dz);
            }
          }
        }
      }
    }
    comps.push(comp);
  }

  comps.sort((a, b) => b.length - a.length);
  const kept: number[] = [];
  const minCompKeep = Math.max(40, Math.floor(alive.length * 0.03));
  for (let ci = 0; ci < comps.length; ci++) {
    if (ci === 0 || comps[ci].length >= minCompKeep) {
      for (let j = 0; j < comps[ci].length; j++) kept.push(comps[ci][j]);
    }
  }
  return kept.length >= 32 ? kept : alive;
}

/**
 * Reconstructs a photorealistic, photometrically optimized 3D Gaussian Splat model from calibrated
 * multi-view orbit/turntable scans via exact differentiable EWA rendering, L1 + SSIM loss,
 * joint 6-DoF SE(3) camera pose refinement, SH1/SH2 view-dependent color, and adaptive split/prune.
 */
export function reconstructGaussianSplatFromOrbitViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: GaussianSplatBuildOptions = {},
): GaussianSplatModelData {
  if (views.length < 3) {
    throw new Error('Need at least 3 orbit viewpoints to reconstruct a 3D Gaussian Splat model.');
  }

  const kind = options.kind ?? 'mini';
  const masks = options.precomputedMasks;
  if (!masks || masks.length !== views.length) {
    throw new Error('Gaussian Splat reconstruction requires foreground masks for all views.');
  }
  const normRgbas =
    options.normalizedRgbas && options.normalizedRgbas.length === views.length
      ? options.normalizedRgbas
      : views.map((v) => v.rgba);

  const hasDepth = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length >= 3;
  const maxSplats = options.maxSplats ?? (kind === 'terrain' ? 30000 : 22000);
  const defaultEpochs = views.length >= 12 ? 26 : 16;
  const optimizeEpochs = Math.max(0, options.optimizeEpochs ?? defaultEpochs);
  const shDegree: 0 | 1 | 2 =
    options.shDegree ?? (views.length >= 16 && optimizeEpochs >= 20 ? 2 : views.length >= 10 && optimizeEpochs >= 14 ? 1 : 0);
  const refinePoses = options.refineCameraPoses ?? (views.length >= 8 && optimizeEpochs >= 10);

  options.onProgress?.('Building multi-view background & base-footprint model...');
  const scene = buildSceneBackgroundContext(views, normRgbas, masks, volume, kind);

  const nx = options.gridXY ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 104 : 68);
  const ny = nx;
  const nz = options.gridZ ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 116 : 76);

  const seedConsensus = scene.isRealCoaster
    ? 0.82
    : Math.min(options.consensusThreshold ?? 0.82, 0.84);

  const projectors: FastViewProjector[] = buildFastViewProjectors(views);
  const px = nx + 2, py = ny + 2, pz = nz + 2;
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  const zStart = volume.baseZM + 0.0005;
  const grid: GridSpec = { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart };

  options.onProgress?.('Seeding tight 3D geometry shell...');
  // Always honor `scene.seedMasks` (multi-view floor+turntable or explicit external masks) rather
  // than letting single-view neural `view.alphaMask` silently override and shred the hull.
  let carved = hasDepth
    ? fuseDepthMapsToTsdf(views, projectors, scene.seedMasks, volume, grid, seedConsensus, false)
    : computeVisualHullField(views, projectors, scene.seedMasks, volume, grid, seedConsensus, false);

  if (carved.occupiedVoxels < 10) {
    throw new Error(
      'Could not isolate the model inside the fiducial ring. Keep the coaster flat, avoid overlapping the tags, and ensure good lighting.',
    );
  }

  if (!hasDepth && options.usePhotometricCarving === true && views.length >= 8) {
    carved = carvePhotometricConcavities(
      carved,
      views,
      projectors,
      scene.seedMasks,
      normRgbas,
      grid,
      4,
      false,
    );
  }

  // Carve provably-empty z=0 floor voxels outside the central base footprint before surface extraction
  if (scene.emptyFloor) {
    const slice = px * py;
    for (let iz = 0; iz < nz; iz++) {
      const wz = zStart + (iz + 0.5) * dz;
      if (wz > volume.baseZM + 0.0038) break;
      for (let iy = 0; iy < ny; iy++) {
        const wy = yStart + (iy + 0.5) * dy;
        const my = Math.round((wy - (volume.centerYM - scene.mapHalf)) / scene.cellStep - 0.5);
        for (let ix = 0; ix < nx; ix++) {
          const wx = xStart + (ix + 0.5) * dx;
          const mx = Math.round((wx - (volume.centerXM - scene.mapHalf)) / scene.cellStep - 0.5);
          if (
            mx < 0 ||
            mx >= scene.mapSize ||
            my < 0 ||
            my >= scene.mapSize ||
            scene.emptyFloor[my * scene.mapSize + mx]
          ) {
            carved.field[(iz + 1) * slice + (iy + 1) * px + (ix + 1)] = 0;
          }
        }
      }
    }
  }

  // Refine hand-orbit off-coaster trimaps using the multi-view 3D carved hull projection so
  // single-view background clutter touching the silhouette gets random-BG suppression (defBg=1),
  // while interior specular highlights on chrome/white surfaces stay supervised (defBg=0).
  const hasAnyHandOrbitPixels = scene.viewHasBgModel.some((m) => {
    for (let i = 0; i < m.length; i += 17) {
      if (m[i] === 0) return true;
    }
    return false;
  });
  if (hasAnyHandOrbitPixels && optimizeEpochs > 0) {
    const slice = px * py;
    const thr = carved.effectiveThreshold;
    const hullPts: number[] = [];
    for (let iz = 0; iz < nz; iz++) {
      const wz = zStart + (iz + 0.5) * dz;
      const zOff = (iz + 1) * slice;
      for (let iy = 0; iy < ny; iy++) {
        const wy = yStart + (iy + 0.5) * dy;
        const yOff = zOff + (iy + 1) * px;
        for (let ix = 0; ix < nx; ix++) {
          const idx = yOff + ix + 1;
          if (carved.field[idx] < thr) continue;
          if (
            carved.field[idx - 1] < thr ||
            carved.field[idx + 1] < thr ||
            carved.field[idx - px] < thr ||
            carved.field[idx + px] < thr ||
            carved.field[idx - slice] < thr ||
            carved.field[idx + slice] < thr
          ) {
            hullPts.push(xStart + (ix + 0.5) * dx, wy, wz);
          }
        }
      }
    }
    for (let k = 0; k < views.length; k++) {
      const v = views[k];
      const w = v.width, h = v.height;
      const hasBg = scene.viewHasBgModel[k];
      const defBg = scene.viewDefBg[k];
      const defFg = scene.viewDefFg[k];
      const hullProj = new Uint8Array(w * h);
      const R = v.pose.R, t = v.pose.t;
      const { fx, fy, cx, cy } = v.intrinsics;
      for (let p = 0; p < hullPts.length; p += 3) {
        const wx = hullPts[p], wy = hullPts[p + 1], wz = hullPts[p + 2];
        const zc = R[6] * wx + R[7] * wy + R[8] * wz + t[2];
        if (zc <= 0.03) continue;
        const xc = R[0] * wx + R[1] * wy + R[2] * wz + t[0];
        const yc = R[3] * wx + R[4] * wy + R[5] * wz + t[1];
        const u = Math.round((fx * xc) / zc + cx);
        const vp = Math.round((fy * yc) / zc + cy);
        if (u < 0 || u >= w || vp < 0 || vp >= h) continue;
        // Dilate projected hull point by 3px so sub-voxel edges & thin details are preserved
        const y0 = Math.max(0, vp - 3), y1 = Math.min(h - 1, vp + 3);
        const x0 = Math.max(0, u - 3), x1 = Math.min(w - 1, u + 3);
        for (let yy = y0; yy <= y1; yy++) {
          const row = yy * w;
          for (let xx = x0; xx <= x1; xx++) hullProj[row + xx] = 1;
        }
      }
      // Also fill horizontal spans inside hullProj so the interior of the projected 3D shell is solid
      for (let yy = 0; yy < h; yy++) {
        const row = yy * w;
        let xMin = -1, xMax = -1;
        for (let xx = 0; xx < w; xx++) {
          if (hullProj[row + xx]) {
            if (xMin < 0) xMin = xx;
            xMax = xx;
          }
        }
        if (xMin >= 0 && xMax > xMin) {
          for (let xx = xMin; xx <= xMax; xx++) {
            if (!hasBg[row + xx]) {
              // Inside the 3D shell span on an off-coaster pixel: never falsely mark bright chrome as defBg
              if (hullProj[row + xx]) defBg[row + xx] = 0;
            }
          }
        }
      }
      for (let i = 0; i < w * h; i++) {
        if (!hasBg[i] && !hullProj[i]) {
          defBg[i] = 1;
          defFg[i] = 0;
        }
      }
    }
  }

  const smoothField = smoothScalarField3D(carved.field, px, py, pz);
  const isoLevel = Math.min(0.56, Math.max(0.36, carved.effectiveThreshold * 0.66));
  const rawMesh = extractSurfaceNets(
    smoothField,
    px,
    py,
    pz,
    isoLevel,
    xStart - dx,
    yStart - dy,
    zStart - dz,
    dx,
    dy,
    dz,
  );
  taubinSmoothMesh(rawMesh.positions, rawMesh.indices, 1);

  const vCount = rawMesh.positions.length / 3;
  if (vCount < 8) {
    throw new Error('Gaussian Splat surface extraction produced too few visible surfels.');
  }

  // Compute vertex normals for clean initial disk orientation
  const triCount = rawMesh.indices.length / 3;
  const vNormals = new Float32Array(vCount * 3);
  for (let t = 0; t < triCount; t++) {
    const i0 = rawMesh.indices[t * 3], i1 = rawMesh.indices[t * 3 + 1], i2 = rawMesh.indices[t * 3 + 2];
    const ax = rawMesh.positions[i0 * 3], ay = rawMesh.positions[i0 * 3 + 1], az = rawMesh.positions[i0 * 3 + 2];
    const bx = rawMesh.positions[i1 * 3], by = rawMesh.positions[i1 * 3 + 1], bz = rawMesh.positions[i1 * 3 + 2];
    const cx = rawMesh.positions[i2 * 3], cy = rawMesh.positions[i2 * 3 + 1], cz = rawMesh.positions[i2 * 3 + 2];
    const fnx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
    const fny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    const fnz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    for (const vi of [i0, i1, i2]) {
      vNormals[vi * 3] += fnx; vNormals[vi * 3 + 1] += fny; vNormals[vi * 3 + 2] += fnz;
    }
  }

  const cap = Math.max(maxSplats, Math.min(48000, Math.ceil(maxSplats * 1.15)));
  const gs: GaussianState = {
    count: 0,
    cap,
    pos: new Float32Array(cap * 3),
    logScale: new Float32Array(cap * 3),
    quat: new Float32Array(cap * 4),
    logitAlpha: new Float32Array(cap),
    rgbLin: new Float32Array(cap * 3),
    sh: new Float32Array(cap * SH_EXTRA * 3),
    mPos: new Float32Array(cap * 3), vPos: new Float32Array(cap * 3),
    mScale: new Float32Array(cap * 3), vScale: new Float32Array(cap * 3),
    mRot: new Float32Array(cap * 3), vRot: new Float32Array(cap * 3),
    mAlpha: new Float32Array(cap), vAlpha: new Float32Array(cap),
    mRgb: new Float32Array(cap * 3), vRgb: new Float32Array(cap * 3),
    mSh: new Float32Array(cap * SH_EXTRA * 3), vSh: new Float32Array(cap * SH_EXTRA * 3),
    step: 0,
  };

  const voxelPitch = Math.cbrt(dx * dy * dz);
  const initBudget = optimizeEpochs >= 10 ? Math.min(Math.floor(maxSplats * 0.65), 14000) : maxSplats;
  const initCount = Math.min(vCount, Math.max(8, initBudget));
  const stride = vCount > initCount ? vCount / initCount : 1;
  const minScaleM = Math.max(0.00014, voxelPitch * 0.16);
  const maxScaleM = Math.max(0.0022, voxelPitch * 2.8);
  const minLogScale = Math.log(minScaleM);
  const maxLogScale = Math.log(maxScaleM);
  const initScale = clamp(voxelPitch * 0.62 * Math.sqrt(Math.max(1, stride)), minScaleM * 1.5, maxScaleM * 0.5);

  const qTmp = new THREE.Quaternion();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const nVec = new THREE.Vector3();
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  const sampleStride = Math.max(1, Math.floor(views.length / 8));

  for (let k = 0; k < initCount; k++) {
    const vi = Math.min(vCount - 1, Math.floor(k * stride));
    const x = rawMesh.positions[vi * 3];
    const y = rawMesh.positions[vi * 3 + 1];
    const z = rawMesh.positions[vi * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;

    const i3 = k * 3, i4 = k * 4;
    gs.pos[i3] = x; gs.pos[i3 + 1] = y; gs.pos[i3 + 2] = z;
    gs.logScale[i3] = Math.log(initScale);
    gs.logScale[i3 + 1] = Math.log(initScale);
    gs.logScale[i3 + 2] = Math.log(Math.max(minScaleM * 0.7, initScale * 0.5));

    const nxv = vNormals[vi * 3], nyv = vNormals[vi * 3 + 1], nzv = vNormals[vi * 3 + 2];
    const nl = Math.hypot(nxv, nyv, nzv);
    if (nl > 1e-6) {
      nVec.set(nxv / nl, nyv / nl, nzv / nl);
      qTmp.setFromUnitVectors(zAxis, nVec);
      gs.quat[i4] = qTmp.x; gs.quat[i4 + 1] = qTmp.y; gs.quat[i4 + 2] = qTmp.z; gs.quat[i4 + 3] = qTmp.w;
    } else {
      gs.quat[i4] = 0; gs.quat[i4 + 1] = 0; gs.quat[i4 + 2] = 0; gs.quat[i4 + 3] = 1;
    }
    gs.logitAlpha[k] = logit(optimizeEpochs > 0 ? 0.58 : 0.94);

    let rS = 0, gS = 0, bS = 0, cS = 0;
    for (let j = 0; j < views.length; j += sampleStride) {
      const p = projectBoardPoint(views[j].pose, views[j].intrinsics, [x, y, z]);
      const u = Math.round(p.u), vp = Math.round(p.v);
      if (u >= 0 && u < views[j].width && vp >= 0 && vp < views[j].height && scene.seedMasks[j][vp * views[j].width + u]) {
        const q = (vp * views[j].width + u) * 4;
        const rgba = normRgbas[j];
        rS += srgbToLinear(rgba[q] / 255);
        gS += srgbToLinear(rgba[q + 1] / 255);
        bS += srgbToLinear(rgba[q + 2] / 255);
        cS++;
      }
    }
    gs.rgbLin[i3] = cS > 0 ? clamp(rS / cS, 0.01, 0.99) : 0.16;
    gs.rgbLin[i3 + 1] = cS > 0 ? clamp(gS / cS, 0.01, 0.99) : 0.16;
    gs.rgbLin[i3 + 2] = cS > 0 ? clamp(bS / cS, 0.01, 0.99) : 0.16;
  }
  gs.count = initCount;

  // Run real progressive coarse-to-fine differentiable 3DGS optimization!
  if (optimizeEpochs > 0) {
    const padM = Math.max(0.004, voxelPitch * 3.5);
    const bbox = {
      minX: minX - padM, maxX: maxX + padM,
      minY: minY - padM, maxY: maxY + padM,
      minZ: Math.max(volume.baseZM, minZ - padM * 0.5), maxZ: maxZ + padM,
    };

    const useMultiScale = optimizeEpochs >= 12 && Math.max(views[0].width, views[0].height) >= 240;
    const hiMaxDim = kind === 'terrain' ? 288 : 256;
    const cropsLo = useMultiScale
      ? views.map((v, i) => makeTrainingCrop(i, v, normRgbas[i], scene.viewBgSrgb[i], scene.viewDefBg[i], scene.viewDefFg[i], bbox, 0.48, 128))
      : null;
    const cropsMid = useMultiScale
      ? views.map((v, i) => makeTrainingCrop(i, v, normRgbas[i], scene.viewBgSrgb[i], scene.viewDefBg[i], scene.viewDefFg[i], bbox, 0.72, 192))
      : null;
    const cropsHi = views.map((v, i) =>
      makeTrainingCrop(i, v, normRgbas[i], scene.viewBgSrgb[i], scene.viewDefBg[i], scene.viewDefFg[i], bbox, 1.0, hiMaxDim),
    );
    let maxCropPx = 1;
    for (const c of cropsHi) maxCropPx = Math.max(maxCropPx, c.w * c.h);
    const pxScratch = allocPixelScratch(maxCropPx);

    const grads: GradBuffers = {
      gPos: new Float32Array(cap * 3),
      gLogScale: new Float32Array(cap * 3),
      gRotVec: new Float32Array(cap * 3),
      gLogitAlpha: new Float32Array(cap),
      gRgb: new Float32Array(cap * 3),
      gSh: new Float32Array(cap * SH_EXTRA * 3),
      gScreenNorm: new Float32Array(cap),
      visHits: new Int32Array(cap),
      gCamPose: new Float64Array(6),
    };
    const vis = allocVisScratch(cap);

    let rng = 20261214;
    const nextRand = () => {
      rng = (rng * 1664525 + 1013904223) >>> 0;
      return rng / 4294967296;
    };

    const stage1End = Math.floor(optimizeEpochs * 0.30);
    const stage2End = Math.floor(optimizeEpochs * 0.65);
    const sh1Start = Math.max(4, Math.floor(optimizeEpochs * 0.32));
    const sh2Start = Math.max(sh1Start + 6, Math.floor(optimizeEpochs * 0.64));
    const opacResetEp = optimizeEpochs >= 18 ? Math.floor(optimizeEpochs * 0.28) : -1;
    const densifyInterval = Math.max(4, Math.floor(optimizeEpochs * 0.16));

    for (let ep = 0; ep < optimizeEpochs; ep++) {
      if (ep === 0 || ep === stage1End || ep === stage2End || ep === optimizeEpochs - 1) {
        options.onProgress?.(
          `Optimizing 3D Gaussian Splats (epoch ${ep + 1}/${optimizeEpochs}, ${gs.count.toLocaleString()} splats)...`,
        );
      }
      const crops = useMultiScale
        ? ep < stage1End
          ? cropsLo!
          : ep < stage2End
            ? cropsMid!
            : cropsHi
        : cropsHi;

      const order = views.map((_, i) => i);
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(nextRand() * (i + 1));
        const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }

      const prog = ep / Math.max(1, optimizeEpochs - 1);
      const lrPos = Math.max(0.00018, voxelPitch * 0.42) * Math.pow(0.10, prog);
      const lrScale = 0.036 * Math.pow(0.20, prog);
      const lrRot = 0.024 * Math.pow(0.25, prog);
      const lrAlpha = 0.08 * Math.pow(0.45, prog);
      const lrRgb = 0.024 * Math.pow(0.28, prog);
      const curSh: 0 | 1 | 2 =
        shDegree >= 2 && ep >= sh2Start ? 2 : shDegree >= 1 && ep >= sh1Start ? 1 : 0;
      const lrSh = curSh > 0 ? 0.0045 * Math.pow(0.28, prog) : 0;
      const lambdaSsim = ep < stage1End ? 0.14 : 0.20;
      const doPose = refinePoses && ep >= 3 && ep < Math.floor(optimizeEpochs * 0.85);
      const lrCamR = 0.00045 * Math.pow(0.2, prog);
      const lrCamT = 0.00014 * Math.pow(0.2, prog);

      for (const vi of order) {
        const curN = gs.count;
        grads.gPos.fill(0, 0, curN * 3);
        grads.gLogScale.fill(0, 0, curN * 3);
        grads.gRotVec.fill(0, 0, curN * 3);
        grads.gLogitAlpha.fill(0, 0, curN);
        grads.gRgb.fill(0, 0, curN * 3);
        if (curSh > 0) grads.gSh.fill(0, 0, curN * SH_EXTRA * 3);
        grads.gCamPose.fill(0);

        const randBg: [number, number, number] = [nextRand(), nextRand(), nextRand()];
        forwardBackward3DGS(
          gs,
          crops[vi],
          grads,
          vis,
          pxScratch,
          randBg,
          0.14,
          0.04,
          lambdaSsim,
          curSh,
          minLogScale,
          maxLogScale,
        );
        if (doPose) {
          const allScales = useMultiScale ? [cropsHi[vi], cropsMid![vi], cropsLo![vi]] : [cropsHi[vi]];
          stepCropCameraPose(allScales, grads.gCamPose, lrCamR, lrCamT);
        }
        adamStep3DGS(
          gs,
          grads,
          lrPos,
          lrScale,
          lrRot,
          lrAlpha,
          lrRgb,
          lrSh,
          curSh,
          volume,
          minLogScale,
          maxLogScale,
        );
      }

      // Adaptive split/clone/prune during first 70% of training, prune-only near the end
      if (ep > 2 && ep < Math.floor(optimizeEpochs * 0.72) && ep % densifyInterval === 0) {
        densifyAndPrune3DGS(gs, grads, scene, volume, maxSplats, 0.045, true, minLogScale, maxLogScale);
      } else if (ep === Math.floor(optimizeEpochs * 0.84)) {
        densifyAndPrune3DGS(gs, grads, scene, volume, maxSplats, 0.075, false, minLogScale, maxLogScale);
      }

      // Gentle opacity reset to flush translucent interior veils & floaters
      if (ep === opacResetEp) {
        const resetLogit = logit(0.40);
        for (let i = 0; i < gs.count; i++) {
          if (gs.logitAlpha[i] > resetLogit) gs.logitAlpha[i] = resetLogit;
          gs.mAlpha[i] = 0; gs.vAlpha[i] = 0;
        }
      }
    }
  }

  // Final cleanup: prune transparent wisps, empty-floor shadow rim, white paper fringe, and floating fragments!
  const keptIndices = optimizeEpochs > 0
    ? keepMainConnectedSplats(gs, scene, volume, 0.085, Math.max(0.0032, voxelPitch * 3.5))
    : Array.from({ length: gs.count }, (_, i) => i);

  const outCount = Math.min(maxSplats, keptIndices.length);
  const centers = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const colorsLinear = new Float32Array(outCount * 3);
  const exportSh1 = shDegree >= 1 && optimizeEpochs >= 12 ? new Float32Array(outCount * 9) : undefined;
  const exportSh2 = shDegree >= 2 && optimizeEpochs >= 20 ? new Float32Array(outCount * 15) : undefined;

  let outMinX = Infinity, outMaxX = -Infinity;
  let outMinY = Infinity, outMaxY = -Infinity;
  let outMinZ = Infinity, outMaxZ = -Infinity;

  for (let o = 0; o < outCount; o++) {
    const i = keptIndices[o];
    const i3 = i * 3, o3 = o * 3;
    const i4 = i * 4, o4 = o * 4;
    const x = gs.pos[i3], y = gs.pos[i3 + 1], z = gs.pos[i3 + 2];
    centers[o3] = x; centers[o3 + 1] = y; centers[o3 + 2] = z;
    if (x < outMinX) outMinX = x; if (x > outMaxX) outMaxX = x;
    if (y < outMinY) outMinY = y; if (y > outMaxY) outMaxY = y;
    if (z < outMinZ) outMinZ = z; if (z > outMaxZ) outMaxZ = z;

    scales[o3] = Math.exp(clamp(gs.logScale[i3], minLogScale, maxLogScale));
    scales[o3 + 1] = Math.exp(clamp(gs.logScale[i3 + 1], minLogScale, maxLogScale));
    scales[o3 + 2] = Math.exp(clamp(gs.logScale[i3 + 2], minLogScale - 0.4, maxLogScale - 0.3));

    rotations[o4] = gs.quat[i4];
    rotations[o4 + 1] = gs.quat[i4 + 1];
    rotations[o4 + 2] = gs.quat[i4 + 2];
    rotations[o4 + 3] = gs.quat[i4 + 3];

    opacities[o] = sigmoid(gs.logitAlpha[i]);
    colorsLinear[o3] = clamp(gs.rgbLin[i3], 0, 1);
    colorsLinear[o3 + 1] = clamp(gs.rgbLin[i3 + 1], 0, 1);
    colorsLinear[o3 + 2] = clamp(gs.rgbLin[i3 + 2], 0, 1);

    if (exportSh1) {
      const sBase = i * SH_EXTRA * 3;
      const dBase = o * 9;
      for (let c = 0; c < 9; c++) exportSh1[dBase + c] = gs.sh[sBase + c];
    }
    if (exportSh2) {
      const sBase = i * SH_EXTRA * 3 + 9;
      const dBase = o * 15;
      for (let c = 0; c < 15; c++) exportSh2[dBase + c] = gs.sh[sBase + c];
    }
  }

  // Center XY at 0 and ground Zmin at 0 for tabletop placement.
  const cxObj = 0.5 * (outMinX + outMaxX);
  const cyObj = 0.5 * (outMinY + outMaxY);
  for (let o = 0; o < outCount; o++) {
    centers[o * 3] -= cxObj;
    centers[o * 3 + 1] -= cyObj;
    centers[o * 3 + 2] -= outMinZ;
  }

  return {
    count: outCount,
    centers,
    scales,
    rotations,
    opacities,
    colorsLinear,
    ...(exportSh1 ? { sh1: exportSh1 } : {}),
    ...(exportSh2 ? { sh2: exportSh2 } : {}),
    sizeM: [
      Math.max(0.004, outMaxX - outMinX),
      Math.max(0.004, outMaxY - outMinY),
      Math.max(0.004, outMaxZ - outMinZ),
    ],
  };
}

export async function exportGaussianSplatToGlb(
  splatData: GaussianSplatModelData,
  name = 'scanned-splat',
): Promise<{ glbBuffer: ArrayBuffer; supportPlanes: ReturnType<typeof extractSupportPlanesFromSplatData> }> {
  const glbBuffer = encodeGaussianSplatGlb(splatData, name);
  const supportPlanes = extractSupportPlanesFromSplatData(splatData, 'splat');
  return { glbBuffer, supportPlanes };
}
