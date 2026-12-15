import type { SplatPoseRefinementDebugTrace } from '../debug/debugRecorder';
import {
  RawGaussianSplatBuffers,
  SH_C1,
  SH_C2_0,
  SH_C2_1,
  SH_C2_2,
  SH_C2_3,
  SH_C2_4,
  subsampleGaussianSplatBuffers,
} from '../render/splatRasterizer';
import { BoardCameraPose, CameraIntrinsics } from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';
import { isPixelOccludedByTerrain } from './terrainBaseline';

export interface SplatCompareFrame {
  width: number;
  height: number;
  rgba?: Uint8ClampedArray;
  mask: Uint8Array;
  alphaMask?: Float32Array;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  terrainDepthM?: Float32Array;
}

export interface SplatPoseRefinementOptions {
  initialX: number;
  initialY: number;
  zM: number;
  initialYawRad: number;
  widthM: number;
  depthM: number;
  heightM: number;
  maxShiftM?: number;
  maxYawDeltaRad?: number;
  /** Also check the 180-deg opposite yaw basin even when `maxYawDeltaRad` is tight (protects against DINOv2 front/back flips). */
  checkFlip180?: boolean;
  /**
   * `'full'` runs 12-angle 360-deg coarse sweep + multi-basin LM + fine SH2+Sobel LM polish;
   * `'finetune'` skips 360-deg search and runs tight high-res mask-free RGB+Sobel LM polish (`±25 mm / ±25°`).
   */
  mode?: 'full' | 'finetune';
  /** Skip binary foreground mask penalty and align directly via 3-channel white-balanced RGB + Sobel edges. */
  maskFree?: boolean;
  /** Override Stage 2 fine ROI max dimension (default 72 for full, 112 for finetune). */
  fineRoiSize?: number;
  /** Optional extra yaw hypotheses (e.g. from XFeat 2D-3D PnP) evaluated alongside coarse basins. */
  extraYawHypothesesRad?: number[];
  maxFrames?: number;
  iterations?: number;
  maxSplats?: number;
  collectDebugTrace?: boolean;
}

export interface SplatPoseRefinementResult {
  xM: number;
  yM: number;
  yawRad: number;
  photometricScore: number;
  iouScore: number;
  combinedScore: number;
  iterations: number;
  debugTrace?: SplatPoseRefinementDebugTrace;
}

const SRGB_TO_LIN = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    lut[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

const REFINER_POWER_CUTOFF = -2.1;
const REFINER_EXP_LUT_SIZE = 1024;
const REFINER_EXP_LUT_SCALE = (REFINER_EXP_LUT_SIZE - 1) / -REFINER_POWER_CUTOFF;
const REFINER_EXP_LUT = (() => {
  const lut = new Float32Array(REFINER_EXP_LUT_SIZE);
  for (let i = 0; i < REFINER_EXP_LUT_SIZE; i++) {
    lut[i] = Math.exp(-i / REFINER_EXP_LUT_SCALE);
  }
  return lut;
})();
function fastExpRefiner(power: number): number {
  if (power >= 0) return 1;
  if (power <= REFINER_POWER_CUTOFF) return 0;
  return REFINER_EXP_LUT[(-power * REFINER_EXP_LUT_SCALE + 0.5) | 0];
}

const REFINER_GAMMA_LUT_SIZE = 2048;
const REFINER_GAMMA_LUT_SCALE = REFINER_GAMMA_LUT_SIZE - 1;
const REFINER_GAMMA_LUT = (() => {
  const lut = new Float32Array(REFINER_GAMMA_LUT_SIZE);
  for (let i = 0; i < REFINER_GAMMA_LUT_SIZE; i++) {
    lut[i] = Math.pow(Math.max(1e-4, i / REFINER_GAMMA_LUT_SCALE), 1 / 2.2);
  }
  return lut;
})();
function fastGammaRefiner(c: number): number {
  if (c <= 1e-4) return REFINER_GAMMA_LUT[0];
  if (c >= 1) return 1;
  return REFINER_GAMMA_LUT[(c * REFINER_GAMMA_LUT_SCALE + 0.5) | 0];
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalizeAngleRad(a: number): number {
  let out = a % (2 * Math.PI);
  if (out <= -Math.PI) out += 2 * Math.PI;
  if (out > Math.PI) out -= 2 * Math.PI;
  return out;
}

function angleDiffRad(a: number, b: number): number {
  return normalizeAngleRad(a - b);
}

export interface SelectedRoiSpec {
  frame: SplatCompareFrame;
  az: number;
  score: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  camBoard: [number, number, number];
}

export interface PreparedRoiFrame {
  w: number;
  h: number;
  intrinsics: CameraIntrinsics;
  R: number[];
  t: [number, number, number];
  camBoard: [number, number, number];
  /** Target perceptual sRGB [0..1] for illumination-robust photometric gradients. */
  tgtSR: Float32Array;
  tgtSG: Float32Array;
  tgtSB: Float32Array;
  /** Target linear RGB & luminance [0..1] for closed-form 3-channel white-balance + exposure matching. */
  tgtLinR: Float32Array;
  tgtLinG: Float32Array;
  tgtLinB: Float32Array;
  tgtLinLum: Float32Array;
  /** Precomputed 3x3 Sobel spatial gradients of target perceptual sRGB luminance (lighting-invariant edges). */
  tgtGradX: Float32Array;
  tgtGradY: Float32Array;
  tgtAlpha: Float32Array;
  hasRgb: boolean;
}

export function selectRoiFrameSpecs(
  frames: SplatCompareFrame[],
  opts: SplatPoseRefinementOptions,
  maxShiftM: number,
): SelectedRoiSpec[] {
  // Include maxShiftM in the 3D ROI footprint so shifted initial poses never clip the miniature.
  const r = Math.max(0.025, Math.max(opts.widthM, opts.depthM) * 0.62) + Math.min(0.032, maxShiftM);
  const corners: [number, number, number][] = [
    [opts.initialX - r, opts.initialY - r, opts.zM],
    [opts.initialX + r, opts.initialY - r, opts.zM],
    [opts.initialX - r, opts.initialY + r, opts.zM],
    [opts.initialX + r, opts.initialY + r, opts.zM],
    [opts.initialX - r, opts.initialY - r, opts.zM + opts.heightM],
    [opts.initialX + r, opts.initialY - r, opts.zM + opts.heightM],
    [opts.initialX - r, opts.initialY + r, opts.zM + opts.heightM],
    [opts.initialX + r, opts.initialY + r, opts.zM + opts.heightM],
  ];

  const eligible: SelectedRoiSpec[] = [];
  for (const f of frames) {
    const center = projectBoardPoint(f.pose, f.intrinsics, [
      opts.initialX,
      opts.initialY,
      opts.zM + opts.heightM * 0.5,
    ]);
    if (
      center.zCam <= 0.04 ||
      center.u < -f.width * 0.25 ||
      center.u > f.width * 1.25 ||
      center.v < -f.height * 0.25 ||
      center.v > f.height * 1.25
    ) {
      continue;
    }
    if (
      isPixelOccludedByTerrain(
        f.terrainDepthM,
        f.width,
        f.height,
        center.u,
        center.v,
        center.zCam,
        0.012,
      )
    ) {
      continue;
    }

    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const c of corners) {
      const p = projectBoardPoint(f.pose, f.intrinsics, c);
      if (p.zCam <= 0.04) continue;
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.v < minV) minV = p.v;
      if (p.v > maxV) maxV = p.v;
    }
    const pad = 10;
    const x0 = Math.max(0, Math.floor(minU - pad));
    const y0 = Math.max(0, Math.floor(minV - pad));
    const x1 = Math.min(f.width, Math.ceil(maxU + pad));
    const y1 = Math.min(f.height, Math.ceil(maxV + pad));
    const cw = x1 - x0;
    const ch = y1 - y0;
    if (cw < 12 || ch < 12 || cw * ch > f.width * f.height * 0.85) continue;

    const maskFreeMode = Boolean(opts.maskFree || opts.mode === 'finetune');
    const hasRgbFrame = Boolean(f.rgba && f.rgba.length >= f.width * f.height * 4);
    if (maskFreeMode) {
      if (!hasRgbFrame) continue;
    } else {
      let fg = 0;
      for (let py = y0; py < y1; py++) {
        const row = py * f.width;
        for (let px = x0; px < x1; px++) {
          if (f.mask[row + px] > 0) fg++;
        }
      }
      if (fg < 16) continue;
    }

    const camBoard = getCameraCenterInBoard(f.pose);
    const az = Math.atan2(camBoard[1] - opts.initialY, camBoard[0] - opts.initialX);
    eligible.push({ frame: f, az, score: cw * ch + (f.rgba ? 500 : 0), x0, y0, x1, y1, camBoard });
  }

  if (eligible.length === 0) return [];
  eligible.sort((a, b) => b.score - a.score);

  const maxFrames = opts.maxFrames ?? 6;
  const chosen: SelectedRoiSpec[] = [eligible[0]];
  const used = new Set([0]);
  while (chosen.length < Math.min(maxFrames, eligible.length)) {
    let bestIdx = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < eligible.length; i++) {
      if (used.has(i)) continue;
      let minAng = Math.PI;
      for (const ch of chosen) {
        const d = Math.abs(angleDiffRad(eligible[i].az, ch.az));
        if (d < minAng) minAng = d;
      }
      const s = minAng / Math.PI + 0.22 * (eligible[i].score / Math.max(1, eligible[0].score));
      if (s > bestScore) {
        bestScore = s;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    used.add(bestIdx);
    chosen.push(eligible[bestIdx]);
  }

  return chosen;
}

export function buildPreparedRoiFrames(specs: SelectedRoiSpec[], targetMaxDim: number): PreparedRoiFrame[] {
  const prepared: PreparedRoiFrame[] = [];
  for (const ch of specs) {
    const f = ch.frame;
    const roiW = ch.x1 - ch.x0;
    const roiH = ch.y1 - ch.y0;
    const scale = Math.min(1, targetMaxDim / Math.max(roiW, roiH));
    const w = Math.max(16, Math.round(roiW * scale));
    const h = Math.max(16, Math.round(roiH * scale));
    const sxF = w / roiW;
    const syF = h / roiH;

    const total = w * h;
    const tgtSR = new Float32Array(total);
    const tgtSG = new Float32Array(total);
    const tgtSB = new Float32Array(total);
    const tgtLinR = new Float32Array(total);
    const tgtLinG = new Float32Array(total);
    const tgtLinB = new Float32Array(total);
    const tgtLinLum = new Float32Array(total);
    const tgtLumSrgb = new Float32Array(total);
    const tgtGradX = new Float32Array(total);
    const tgtGradY = new Float32Array(total);
    const tgtAlpha = new Float32Array(total);
    const hasRgb = Boolean(f.rgba && f.rgba.length >= f.width * f.height * 4);
    const hasAlpha = Boolean(f.alphaMask && f.alphaMask.length >= f.width * f.height);

    for (let py = 0; py < h; py++) {
      const sy = Math.min(f.height - 1, ch.y0 + Math.floor(((py + 0.5) / h) * roiH));
      const sRow = sy * f.width;
      const dRow = py * w;
      for (let px = 0; px < w; px++) {
        const sx = Math.min(f.width - 1, ch.x0 + Math.floor(((px + 0.5) / w) * roiW));
        const sIdx = sRow + sx;
        const dIdx = dRow + px;
        if (hasAlpha) {
          const a = f.alphaMask![sIdx];
          // Trust validated foreground mask over sparse/zeroed matting alphas rather than capping to 0.5.
          tgtAlpha[dIdx] = f.mask[sIdx] > 0 ? (a >= 0.35 ? a : 1) : Math.min(0.2, a);
        } else {
          tgtAlpha[dIdx] = f.mask[sIdx] > 0 ? 1 : 0;
        }
        if (hasRgb) {
          const p4 = sIdx * 4;
          const r8 = f.rgba![p4];
          const g8 = f.rgba![p4 + 1];
          const b8 = f.rgba![p4 + 2];
          const sr = r8 / 255;
          const sg = g8 / 255;
          const sb = b8 / 255;
          tgtSR[dIdx] = sr;
          tgtSG[dIdx] = sg;
          tgtSB[dIdx] = sb;
          const lr = SRGB_TO_LIN[r8];
          const lg = SRGB_TO_LIN[g8];
          const lb = SRGB_TO_LIN[b8];
          tgtLinR[dIdx] = lr;
          tgtLinG[dIdx] = lg;
          tgtLinB[dIdx] = lb;
          tgtLinLum[dIdx] = 0.299 * lr + 0.587 * lg + 0.114 * lb;
          tgtLumSrgb[dIdx] = 0.299 * sr + 0.587 * sg + 0.114 * sb;
        }
      }
    }

    if (hasRgb && w >= 3 && h >= 3) {
      for (let py = 1; py < h - 1; py++) {
        const r0 = (py - 1) * w;
        const r1 = py * w;
        const r2 = (py + 1) * w;
        for (let px = 1; px < w - 1; px++) {
          const tl = tgtLumSrgb[r0 + px - 1], tc = tgtLumSrgb[r0 + px], tr = tgtLumSrgb[r0 + px + 1];
          const ml = tgtLumSrgb[r1 + px - 1],                           mr = tgtLumSrgb[r1 + px + 1];
          const bl = tgtLumSrgb[r2 + px - 1], bc = tgtLumSrgb[r2 + px], br = tgtLumSrgb[r2 + px + 1];
          tgtGradX[r1 + px] = (-tl + tr - 2 * ml + 2 * mr - bl + br) * 0.125;
          tgtGradY[r1 + px] = (-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.125;
        }
      }
    }

    prepared.push({
      w,
      h,
      intrinsics: {
        fx: f.intrinsics.fx * sxF,
        fy: f.intrinsics.fy * syF,
        cx: (f.intrinsics.cx - ch.x0) * sxF,
        cy: (f.intrinsics.cy - ch.y0) * syF,
        width: w,
        height: h,
      },
      R: f.pose.R,
      t: f.pose.t,
      camBoard: ch.camBoard,
      tgtSR,
      tgtSG,
      tgtSB,
      tgtLinR,
      tgtLinG,
      tgtLinB,
      tgtLinLum,
      tgtGradX,
      tgtGradY,
      tgtAlpha,
      hasRgb,
    });
  }

  return prepared;
}

interface PoseEvalScratch {
  cap: number;
  visIdx: Int32Array;
  visDepth: Float32Array;
  visXc: Float32Array;
  visYc: Float32Array;
  visU: Float32Array;
  visV: Float32Array;
  visInvA: Float32Array;
  visInvB: Float32Array;
  visInvC: Float32Array;
  visBaseA: Float32Array;
  visRadX: Uint16Array;
  visRadY: Uint16Array;
  visColR: Float32Array;
  visColG: Float32Array;
  visColB: Float32Array;
  order: Int32Array;
  orderTmp: Int32Array;
  sortKey: Uint16Array;
  sortCnt: Int32Array;
  pxCap: number;
  predR: Float32Array;
  predG: Float32Array;
  predB: Float32Array;
  trans: Float32Array;
  lastTouchOrderIdx: Int32Array;
  dL_dR: Float32Array;
  dL_dG: Float32Array;
  dL_dB: Float32Array;
  dL_dAlphaTot: Float32Array;
  transCur: Float32Array;
  afterR: Float32Array;
  afterG: Float32Array;
  afterB: Float32Array;
  /** Per-splat forward-mode 3-DoF SE(2) screen-space tangents: [du_dx, du_dy, du_dth, dv_dx, dv_dy, dv_dth]. */
  visDuv: Float32Array;
  /** Per-pixel forward-mode tangents for Gauss-Newton/LM (length = pxCap * 3). */
  dT: Float32Array;
  dPredR: Float32Array;
  dPredG: Float32Array;
  dPredB: Float32Array;
  /** Per-pixel predicted sRGB luminance & its 3-DoF tangents for analytical 3x3 Sobel edge Jacobian. */
  predLumSrgb: Float32Array;
  dPredLumSrgb: Float32Array;
}

export function allocPoseEvalScratch(cap: number, maxPixels = 16384): PoseEvalScratch {
  const pxCap = Math.max(256, maxPixels);
  return {
    cap,
    visIdx: new Int32Array(cap),
    visDepth: new Float32Array(cap),
    visXc: new Float32Array(cap),
    visYc: new Float32Array(cap),
    visU: new Float32Array(cap),
    visV: new Float32Array(cap),
    visInvA: new Float32Array(cap),
    visInvB: new Float32Array(cap),
    visInvC: new Float32Array(cap),
    visBaseA: new Float32Array(cap),
    visRadX: new Uint16Array(cap),
    visRadY: new Uint16Array(cap),
    visColR: new Float32Array(cap),
    visColG: new Float32Array(cap),
    visColB: new Float32Array(cap),
    order: new Int32Array(cap),
    orderTmp: new Int32Array(cap),
    sortKey: new Uint16Array(cap),
    sortCnt: new Int32Array(256),
    pxCap,
    predR: new Float32Array(pxCap),
    predG: new Float32Array(pxCap),
    predB: new Float32Array(pxCap),
    trans: new Float32Array(pxCap),
    lastTouchOrderIdx: new Int32Array(pxCap),
    dL_dR: new Float32Array(pxCap),
    dL_dG: new Float32Array(pxCap),
    dL_dB: new Float32Array(pxCap),
    dL_dAlphaTot: new Float32Array(pxCap),
    transCur: new Float32Array(pxCap),
    afterR: new Float32Array(pxCap),
    afterG: new Float32Array(pxCap),
    afterB: new Float32Array(pxCap),
    visDuv: new Float32Array(cap * 6),
    dT: new Float32Array(pxCap * 3),
    dPredR: new Float32Array(pxCap * 3),
    dPredG: new Float32Array(pxCap * 3),
    dPredB: new Float32Array(pxCap * 3),
    predLumSrgb: new Float32Array(pxCap),
    dPredLumSrgb: new Float32Array(pxCap * 3),
  };
}

function radixSortPoseVis(scratch: PoseEvalScratch, visCount: number): void {
  let minD = Infinity;
  let maxD = -Infinity;
  const depth = scratch.visDepth;
  for (let i = 0; i < visCount; i++) {
    const d = depth[i];
    if (d < minD) minD = d;
    if (d > maxD) maxD = d;
  }
  const span = maxD - minD;
  if (span <= 1e-9) {
    for (let i = 0; i < visCount; i++) scratch.order[i] = i;
    return;
  }
  const scale = 65535 / span;
  const key = scratch.sortKey;
  const cnt = scratch.sortCnt;
  const tmp = scratch.orderTmp;
  const ord = scratch.order;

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
  for (let i = 0; i < visCount; i++) tmp[cnt[key[i] & 0xff]++] = i;

  cnt.fill(0);
  for (let i = 0; i < visCount; i++) cnt[key[tmp[i]] >>> 8]++;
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

export interface GaussNewtonPoseEval {
  loss: number;
  iou: number;
  rgbScore: number;
  /** Symmetric 3x3 Gauss-Newton normal matrix upper triangle: [H00, H01, H02, H11, H12, H22]. */
  H: [number, number, number, number, number, number];
  /** 3x1 gradient vector J^T W r = [gX, gY, gYaw]. */
  g: [number, number, number];
}

/**
 * Closed-form damped 3x3 symmetric Levenberg-Marquardt linear solver:
 * solves `(H + lambda * diag(d)) * step = -g` for `(dx, dy, dyaw)`.
 * When `updateYaw === false`, solves the 2x2 `(dx, dy)` sub-system with `dyaw = 0`.
 */
export function solveLmStep3x3(
  H: readonly [number, number, number, number, number, number],
  g: readonly [number, number, number],
  lambda: number,
  updateYaw: boolean,
): [number, number, number] | null {
  const [h00, h01, h02, h11, h12, h22] = H;
  const d0 = Math.max(1e-4, h00);
  const d1 = Math.max(1e-4, h11);
  const a00 = h00 + lambda * d0 + 1e-6;
  const a11 = h11 + lambda * d1 + 1e-6;

  if (!updateYaw) {
    const det2 = a00 * a11 - h01 * h01;
    if (!Number.isFinite(det2) || Math.abs(det2) < 1e-14) return null;
    const dx = (-g[0] * a11 + g[1] * h01) / det2;
    const dy = (-a00 * g[1] + h01 * g[0]) / det2;
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return null;
    return [dx, dy, 0];
  }

  const d2 = Math.max(1e-4, h22);
  const a22 = h22 + lambda * d2 + 1e-6;
  // Exact 3x3 symmetric cofactor solve (Cramer's rule on SPD damped normal matrix).
  const c00 = a11 * a22 - h12 * h12;
  const c01 = -(h01 * a22 - h12 * h02);
  const c02 = h01 * h12 - a11 * h02;
  const det = a00 * c00 + h01 * c01 + h02 * c02;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;

  const c11 = a00 * a22 - h02 * h02;
  const c12 = -(a00 * h12 - h01 * h02);
  const c22 = a00 * a11 - h01 * h01;
  const invDet = -1 / det;
  const dx = (c00 * g[0] + c01 * g[1] + c02 * g[2]) * invDet;
  const dy = (c01 * g[0] + c11 * g[1] + c12 * g[2]) * invDet;
  const dw = (c02 * g[0] + c12 * g[1] + c22 * g[2]) * invDet;
  if (!Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dw)) return null;
  return [dx, dy, dw];
}

/**
 * Forward-mode analytical 3-DoF SE(2) Gauss-Newton evaluator for 3DGS pose inversion (6DGS / iComMa-GN):
 * computes exact per-pixel tangents w.r.t. `(xM, yM, yawRad)` in a single front-to-back pass, fits
 * 3-channel white-balance + exposure gains `(gR, gG, gB)`, evaluates Huber-IRLS silhouette, perceptual
 * sRGB, and lighting-invariant 3x3 Sobel edge-gradient residuals, and accumulates the exact 3x3 normal
 * system `(H = J^T W J, g = J^T W r)`.
 */
export function evaluatePoseGaussNewton(
  splats: RawGaussianSplatBuffers,
  frames: PreparedRoiFrame[],
  scratch: PoseEvalScratch,
  xM: number,
  yM: number,
  zM: number,
  yawRad: number,
  computeSystem: boolean,
  useSh = true,
  maskFree = false,
  useEdgeLoss = true,
): GaussNewtonPoseEval {
  const n = Math.min(splats.count, scratch.cap);
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const hasSh1 = Boolean(useSh && splats.sh1 && splats.sh1.length >= n * 9);
  const hasSh2 = Boolean(hasSh1 && splats.sh2 && splats.sh2.length >= n * 15);
  const bm = splats.shBasisMatrix;

  let totalLoss = 0;
  let iouSum = 0;
  let rgbSimSum = 0;
  let rgbFrames = 0;
  let h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
  let g0 = 0, g1 = 0, g2 = 0;

  const invFrames = 1 / Math.max(1, frames.length);
  const invGamma = 1 / 2.2;

  for (const rf of frames) {
    const {
      w, h, intrinsics, R, t, camBoard,
      tgtSR, tgtSG, tgtSB, tgtLinR, tgtLinG, tgtLinB, tgtLinLum,
      tgtGradX, tgtGradY, tgtAlpha, hasRgb,
    } = rf;
    const { fx, fy, cx, cy } = intrinsics;
    const totalPx = w * h;
    if (totalPx > scratch.pxCap) continue;

    const m00 = R[0] * cosY + R[1] * sinY;
    const m01 = -R[0] * sinY + R[1] * cosY;
    const m02 = R[2];
    const m10 = R[3] * cosY + R[4] * sinY;
    const m11 = -R[3] * sinY + R[4] * cosY;
    const m12 = R[5];
    const m20 = R[6] * cosY + R[7] * sinY;
    const m21 = -R[6] * sinY + R[7] * cosY;
    const m22 = R[8];

    const tx = R[0] * xM + R[1] * yM + R[2] * zM + t[0];
    const ty = R[3] * xM + R[4] * yM + R[5] * zM + t[1];
    const tz = R[6] * xM + R[7] * yM + R[8] * zM + t[2];

    const dCamX = camBoard[0] - xM;
    const dCamY = camBoard[1] - yM;
    const camLocX = cosY * dCamX + sinY * dCamY;
    const camLocY = -sinY * dCamX + cosY * dCamY;
    const camLocZ = camBoard[2] - zM;

    let visCount = 0;
    for (let i = 0; i < n; i++) {
      const aByte = splats.colorsRgba[i * 4 + 3];
      if (aByte < 12) continue;

      const i3 = i * 3;
      const lx = splats.centers[i3];
      const ly = splats.centers[i3 + 1];
      const lz = splats.centers[i3 + 2];

      const x = m00 * lx + m01 * ly + m02 * lz + tx;
      const y = m10 * lx + m11 * ly + m12 * lz + ty;
      const z = m20 * lx + m21 * ly + m22 * lz + tz;
      if (z <= 0.02) continue;

      const invZ = 1 / z;
      const u = fx * x * invZ + cx;
      const v = fy * y * invZ + cy;
      if (u < -32 || u >= w + 32 || v < -32 || v >= h + 32) continue;

      const o6 = i * 6;
      const c00 = splats.covariances[o6];
      const c01 = splats.covariances[o6 + 1];
      const c02 = splats.covariances[o6 + 2];
      const c11 = splats.covariances[o6 + 3];
      const c12 = splats.covariances[o6 + 4];
      const c22 = splats.covariances[o6 + 5];

      const t00 = m00 * c00 + m01 * c01 + m02 * c02;
      const t01 = m00 * c01 + m01 * c11 + m02 * c12;
      const t02 = m00 * c02 + m01 * c12 + m02 * c22;
      const t10 = m10 * c00 + m11 * c01 + m12 * c02;
      const t11 = m10 * c01 + m11 * c11 + m12 * c12;
      const t12 = m10 * c02 + m11 * c12 + m12 * c22;
      const t20 = m20 * c00 + m21 * c01 + m22 * c02;
      const t21 = m20 * c01 + m21 * c11 + m22 * c12;
      const t22 = m20 * c02 + m21 * c12 + m22 * c22;

      const s00 = t00 * m00 + t01 * m01 + t02 * m02;
      const s01 = t00 * m10 + t01 * m11 + t02 * m12;
      const s02 = t00 * m20 + t01 * m21 + t02 * m22;
      const s11 = t10 * m10 + t11 * m11 + t12 * m12;
      const s12 = t10 * m20 + t11 * m21 + t12 * m22;
      const s22 = t20 * m20 + t21 * m21 + t22 * m22;

      const invZ2 = invZ * invZ;
      const j00 = fx * invZ;
      const j02 = -fx * x * invZ2;
      const j11 = fy * invZ;
      const j12 = -fy * y * invZ2;

      const aBase = j00 * j00 * s00 + 2 * j00 * j02 * s02 + j02 * j02 * s22;
      const b = j00 * j11 * s01 + j00 * j12 * s02 + j02 * j11 * s12 + j02 * j12 * s22;
      const cBase = j11 * j11 * s11 + 2 * j11 * j12 * s12 + j12 * j12 * s22;

      const a = aBase + 0.35;
      const c = cBase + 0.35;
      const det = a * c - b * b;
      if (det <= 1e-8) continue;

      const alphaScale = Math.sqrt(Math.max(0, aBase * cBase - b * b) / det);
      const baseA = (aByte / 255) * Math.max(0.45, alphaScale);
      if (baseA < 0.025) continue;

      const radX = Math.min(26, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.0 * a)))));
      const radY = Math.min(26, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.0 * c)))));
      if (u + radX < 0 || u - radX >= w || v + radY < 0 || v - radY >= h) continue;

      const invDet = 1 / det;
      const c4 = i * 4;
      let sr = splats.colorsRgba[c4] / 255;
      let sg = splats.colorsRgba[c4 + 1] / 255;
      let sb = splats.colorsRgba[c4 + 2] / 255;

      if (hasSh1) {
        const rx = lx - camLocX;
        const ry = ly - camLocY;
        const rz = lz - camLocZ;
        const rl = Math.hypot(rx, ry, rz) || 1;
        const nx = rx / rl, ny = ry / rl, nz = rz / rl;
        const gxD = bm ? bm[0] * nx + bm[1] * ny + bm[2] * nz : nx;
        const gyD = bm ? bm[3] * nx + bm[4] * ny + bm[5] * nz : nz;
        const gzD = bm ? bm[6] * nx + bm[7] * ny + bm[8] * nz : -ny;
        const b0 = -SH_C1 * gyD, b1 = SH_C1 * gzD, b2 = -SH_C1 * gxD;
        const s1 = splats.sh1!;
        const o9 = i * 9;
        sr += b0 * s1[o9] + b1 * s1[o9 + 3] + b2 * s1[o9 + 6];
        sg += b0 * s1[o9 + 1] + b1 * s1[o9 + 4] + b2 * s1[o9 + 7];
        sb += b0 * s1[o9 + 2] + b1 * s1[o9 + 5] + b2 * s1[o9 + 8];
        if (hasSh2) {
          const b3 = SH_C2_0 * gxD * gyD;
          const b4 = SH_C2_1 * gyD * gzD;
          const b5 = SH_C2_2 * (2 * gzD * gzD - gxD * gxD - gyD * gyD);
          const b6 = SH_C2_3 * gxD * gzD;
          const b7 = SH_C2_4 * (gxD * gxD - gyD * gyD);
          const s2 = splats.sh2!;
          const o15 = i * 15;
          sr += b3 * s2[o15] + b4 * s2[o15 + 3] + b5 * s2[o15 + 6] + b6 * s2[o15 + 9] + b7 * s2[o15 + 12];
          sg += b3 * s2[o15 + 1] + b4 * s2[o15 + 4] + b5 * s2[o15 + 7] + b6 * s2[o15 + 10] + b7 * s2[o15 + 13];
          sb += b3 * s2[o15 + 2] + b4 * s2[o15 + 5] + b5 * s2[o15 + 8] + b6 * s2[o15 + 11] + b7 * s2[o15 + 14];
        }
        sr = clamp(sr, 0, 1);
        sg = clamp(sg, 0, 1);
        sb = clamp(sb, 0, 1);
      }

      scratch.visIdx[visCount] = i;
      scratch.visDepth[visCount] = z;
      scratch.visU[visCount] = u;
      scratch.visV[visCount] = v;
      scratch.visInvA[visCount] = c * invDet;
      scratch.visInvB[visCount] = -b * invDet;
      scratch.visInvC[visCount] = a * invDet;
      scratch.visBaseA[visCount] = baseA;
      scratch.visRadX[visCount] = radX;
      scratch.visRadY[visCount] = radY;
      scratch.visColR[visCount] = sr;
      scratch.visColG[visCount] = sg;
      scratch.visColB[visCount] = sb;

      if (computeSystem) {
        // Exact analytical 2D screen-space tangents w.r.t. (xM, yM, yawRad)
        const dXc_dth = m01 * lx - m00 * ly;
        const dYc_dth = m11 * lx - m10 * ly;
        const dZc_dth = m21 * lx - m20 * ly;
        const d6 = visCount * 6;
        scratch.visDuv[d6] = j00 * R[0] + j02 * R[6];
        scratch.visDuv[d6 + 1] = j00 * R[1] + j02 * R[7];
        scratch.visDuv[d6 + 2] = j00 * dXc_dth + j02 * dZc_dth;
        scratch.visDuv[d6 + 3] = j11 * R[3] + j12 * R[6];
        scratch.visDuv[d6 + 4] = j11 * R[4] + j12 * R[7];
        scratch.visDuv[d6 + 5] = j11 * dYc_dth + j12 * dZc_dth;
      }
      visCount++;
    }

    if (visCount === 0) {
      totalLoss += 1.2;
      continue;
    }

    radixSortPoseVis(scratch, visCount);
    const order = scratch.order;

    const predR = scratch.predR;
    const predG = scratch.predG;
    const predB = scratch.predB;
    const trans = scratch.trans;
    predR.fill(0, 0, totalPx);
    predG.fill(0, 0, totalPx);
    predB.fill(0, 0, totalPx);
    trans.fill(1, 0, totalPx);

    const dT = scratch.dT;
    const dPredR = scratch.dPredR;
    const dPredG = scratch.dPredG;
    const dPredB = scratch.dPredB;
    if (computeSystem) {
      dT.fill(0, 0, totalPx * 3);
      dPredR.fill(0, 0, totalPx * 3);
      dPredG.fill(0, 0, totalPx * 3);
      dPredB.fill(0, 0, totalPx * 3);
    }

    for (let oi = 0; oi < visCount; oi++) {
      const k = order[oi];
      const sr = scratch.visColR[k];
      const sg = scratch.visColG[k];
      const sb = scratch.visColB[k];
      const baseA = scratch.visBaseA[k];
      const u = scratch.visU[k];
      const v = scratch.visV[k];
      const invA = scratch.visInvA[k];
      const invB = scratch.visInvB[k];
      const invC = scratch.visInvC[k];

      const px0 = Math.max(0, Math.floor(u - scratch.visRadX[k]));
      const px1 = Math.min(w - 1, Math.ceil(u + scratch.visRadX[k]));
      const py0 = Math.max(0, Math.floor(v - scratch.visRadY[k]));
      const py1 = Math.min(h - 1, Math.ceil(v + scratch.visRadY[k]));

      const d6 = k * 6;
      const du0 = computeSystem ? scratch.visDuv[d6] : 0;
      const du1 = computeSystem ? scratch.visDuv[d6 + 1] : 0;
      const du2 = computeSystem ? scratch.visDuv[d6 + 2] : 0;
      const dv0 = computeSystem ? scratch.visDuv[d6 + 3] : 0;
      const dv1 = computeSystem ? scratch.visDuv[d6 + 4] : 0;
      const dv2 = computeSystem ? scratch.visDuv[d6 + 5] : 0;

      for (let py = py0; py <= py1; py++) {
        const dy = py + 0.5 - v;
        const invC_dy2 = invC * dy * dy;
        const twoInvB_dy = 2 * invB * dy;
        const rowOff = py * w;
        for (let px = px0; px <= px1; px++) {
          const pIdx = rowOff + px;
          const T = trans[pIdx];
          if (T < 0.015) continue;
          const dx = px + 0.5 - u;
          const power = -0.5 * (dx * (invA * dx + twoInvB_dy) + invC_dy2);
          if (power < REFINER_POWER_CUTOFF) continue;
          const rawA = baseA * fastExpRefiner(power);
          const alpha = rawA < 0.97 ? rawA : 0.97;
          if (alpha < 0.018) continue;

          const weight = T * alpha;
          predR[pIdx] += weight * sr;
          predG[pIdx] += weight * sg;
          predB[pIdx] += weight * sb;
          const oneMinusA = 1 - alpha;
          trans[pIdx] = T * oneMinusA;

          if (computeSystem) {
            const p3 = pIdx * 3;
            const dA_du = rawA < 0.97 ? alpha * (invA * dx + invB * dy) : 0;
            const dA_dv = rawA < 0.97 ? alpha * (invB * dx + invC * dy) : 0;

            const da0 = dA_du * du0 + dA_dv * dv0;
            const da1 = dA_du * du1 + dA_dv * dv1;
            const da2 = dA_du * du2 + dA_dv * dv2;

            const dT0 = dT[p3], dT1 = dT[p3 + 1], dT2 = dT[p3 + 2];
            const dw0 = dT0 * alpha + T * da0;
            const dw1 = dT1 * alpha + T * da1;
            const dw2 = dT2 * alpha + T * da2;

            dPredR[p3] += dw0 * sr; dPredR[p3 + 1] += dw1 * sr; dPredR[p3 + 2] += dw2 * sr;
            dPredG[p3] += dw0 * sg; dPredG[p3 + 1] += dw1 * sg; dPredG[p3 + 2] += dw2 * sg;
            dPredB[p3] += dw0 * sb; dPredB[p3 + 1] += dw1 * sb; dPredB[p3 + 2] += dw2 * sb;

            dT[p3] = dT0 * oneMinusA - T * da0;
            dT[p3 + 1] = dT1 * oneMinusA - T * da1;
            dT[p3 + 2] = dT2 * oneMinusA - T * da2;
          }
        }
      }
    }

    // Closed-form 3-channel white-balance + exposure gain (gR, gG, gB) bounded around luminance gain.
    let gR = 1.0, gG = 1.0, gB = 1.0;
    if (hasRgb) {
      let numL = 0, denL = 0, cnt = 0;
      let numR = 0, denR = 0, numG = 0, denG = 0, numB = 0, denB = 0;
      for (let p = 0; p < totalPx; p++) {
        const aPred = 1 - trans[p];
        if ((maskFree || tgtAlpha[p] >= 0.35) && aPred >= 0.35) {
          const invA = 1 / aPred;
          const uR = predR[p] * invA;
          const uG = predG[p] * invA;
          const uB = predB[p] * invA;
          const pLum = 0.299 * uR + 0.587 * uG + 0.114 * uB;
          numL += pLum * tgtLinLum[p];
          denL += pLum * pLum;
          numR += uR * tgtLinR[p];
          denR += uR * uR;
          numG += uG * tgtLinG[p];
          denG += uG * uG;
          numB += uB * tgtLinB[p];
          denB += uB * uB;
          cnt++;
        }
      }
      if (cnt >= 12 && denL > 1e-5) {
        const gLum = clamp(numL / denL, 0.52, 1.9);
        const loC = Math.max(0.48, gLum * 0.8);
        const hiC = Math.min(2.0, gLum * 1.25);
        gR = denR > 1e-5 ? clamp(numR / denR, loC, hiC) : gLum;
        gG = denG > 1e-5 ? clamp(numG / denG, loC, hiC) : gLum;
        gB = denB > 1e-5 ? clamp(numB / denB, loC, hiC) : gLum;
      }
    }

    const invNorm = invFrames / Math.max(1, totalPx);
    const predLum = scratch.predLumSrgb;
    const dPredLum = scratch.dPredLumSrgb;
    if (hasRgb && useEdgeLoss) {
      predLum.fill(0, 0, totalPx);
      if (computeSystem) dPredLum.fill(0, 0, totalPx * 3);
    }

    let inter = 0;
    let union = 0;
    let rgbErrSum = 0;
    let rgbCnt = 0;
    let frameLoss = 0;

    for (let p = 0; p < totalPx; p++) {
      const aPred = 1 - trans[p];
      const aTgt = tgtAlpha[p];

      const pOn = aPred > 0.35;
      const tOn = aTgt > 0.35;
      if (pOn && tOn) inter++;
      if (pOn || tOn) union++;

      // 1. Silhouette residual (disabled in maskFree close-up fine-tuning)
      if (!maskFree) {
        const aDiff = aPred - aTgt;
        const wMask = 1.05;
        frameLoss += wMask * aDiff * aDiff;
        if (computeSystem) {
          const p3 = p * 3;
          // daPred/dxi = -dT/dxi
          const j0 = -dT[p3], j1 = -dT[p3 + 1], j2 = -dT[p3 + 2];
          const w = 2 * wMask * invNorm;
          h00 += w * j0 * j0; h01 += w * j0 * j1; h02 += w * j0 * j2;
          h11 += w * j1 * j1; h12 += w * j1 * j2; h22 += w * j2 * j2;
          g0 += w * j0 * aDiff; g1 += w * j1 * aDiff; g2 += w * j2 * aDiff;
        }
      }

      // 2. 3-channel white-balanced perceptual sRGB residual (with Huber IRLS weights)
      if (hasRgb && aPred >= 0.25 && (maskFree || aTgt >= 0.35 || aPred >= 0.45)) {
        const rgbWeight = maskFree ? 1.35 : aTgt >= 0.35 ? 1.25 : 0.65;
        const invAPred = 1 / aPred;
        const uR = predR[p] * invAPred;
        const uG = predG[p] * invAPred;
        const uB = predB[p] * invAPred;
        const sLinR = gR * uR;
        const sLinG = gG * uG;
        const sLinB = gB * uB;
        const cR = clamp(sLinR, 1e-4, 1);
        const cG = clamp(sLinG, 1e-4, 1);
        const cB = clamp(sLinB, 1e-4, 1);
        const pSR = fastGammaRefiner(cR);
        const pSG = fastGammaRefiner(cG);
        const pSB = fastGammaRefiner(cB);

        if (useEdgeLoss) {
          predLum[p] = 0.299 * pSR + 0.587 * pSG + 0.114 * pSB;
        }

        const rR = pSR - tgtSR[p];
        const rG = pSG - tgtSG[p];
        const rB = pSB - tgtSB[p];
        const sq = Math.sqrt(rR * rR + rG * rG + rB * rB + 0.0025);
        frameLoss += rgbWeight * sq;
        if (maskFree || aTgt >= 0.35) {
          rgbErrSum += (Math.abs(rR) + Math.abs(rG) + Math.abs(rB)) / 3;
          rgbCnt++;
        }

        if (computeSystem) {
          const p3 = p * 3;
          const dA0 = -dT[p3], dA1 = -dT[p3 + 1], dA2 = -dT[p3 + 2];
          const kR = sLinR > 1e-4 && sLinR < 1 ? gR * Math.min(6.0, (pSR / cR) * invGamma) * invAPred : 0;
          const kG = sLinG > 1e-4 && sLinG < 1 ? gG * Math.min(6.0, (pSG / cG) * invGamma) * invAPred : 0;
          const kB = sLinB > 1e-4 && sLinB < 1 ? gB * Math.min(6.0, (pSB / cB) * invGamma) * invAPred : 0;

          const jR0 = kR * (dPredR[p3] - uR * dA0);
          const jR1 = kR * (dPredR[p3 + 1] - uR * dA1);
          const jR2 = kR * (dPredR[p3 + 2] - uR * dA2);

          const jG0 = kG * (dPredG[p3] - uG * dA0);
          const jG1 = kG * (dPredG[p3 + 1] - uG * dA1);
          const jG2 = kG * (dPredG[p3 + 2] - uG * dA2);

          const jB0 = kB * (dPredB[p3] - uB * dA0);
          const jB1 = kB * (dPredB[p3 + 1] - uB * dA1);
          const jB2 = kB * (dPredB[p3 + 2] - uB * dA2);

          if (useEdgeLoss) {
            dPredLum[p3] = 0.299 * jR0 + 0.587 * jG0 + 0.114 * jB0;
            dPredLum[p3 + 1] = 0.299 * jR1 + 0.587 * jG1 + 0.114 * jB1;
            dPredLum[p3 + 2] = 0.299 * jR2 + 0.587 * jG2 + 0.114 * jB2;
          }

          // Huber IRLS weight = rgbWeight / sq
          const wRgb = (rgbWeight * invNorm) / sq;
          h00 += wRgb * (jR0 * jR0 + jG0 * jG0 + jB0 * jB0);
          h01 += wRgb * (jR0 * jR1 + jG0 * jG1 + jB0 * jB1);
          h02 += wRgb * (jR0 * jR2 + jG0 * jG2 + jB0 * jB2);
          h11 += wRgb * (jR1 * jR1 + jG1 * jG1 + jB1 * jB1);
          h12 += wRgb * (jR1 * jR2 + jG1 * jG2 + jB1 * jB2);
          h22 += wRgb * (jR2 * jR2 + jG2 * jG2 + jB2 * jB2);
          g0 += wRgb * (jR0 * rR + jG0 * rG + jB0 * rB);
          g1 += wRgb * (jR1 * rR + jG1 * rG + jB1 * rB);
          g2 += wRgb * (jR2 * rR + jG2 * rG + jB2 * rB);
        }
      }
    }

    // 3. Lighting-invariant 3x3 Sobel spatial image-gradient (edge) residual + exact analytical Jacobian.
    if (hasRgb && useEdgeLoss && w >= 3 && h >= 3) {
      const edgeWeight = maskFree ? 1.15 : 0.72;
      for (let py = 1; py < h - 1; py++) {
        const r0 = (py - 1) * w;
        const r1 = py * w;
        const r2 = (py + 1) * w;
        for (let px = 1; px < w - 1; px++) {
          const p = r1 + px;
          // Evaluate Sobel edges wherever the rendered miniature occupies the center or boundary
          if (1 - trans[p] < 0.35) continue;
          const i00 = r0 + px - 1, i01 = r0 + px, i02 = r0 + px + 1;
          const i10 = r1 + px - 1,                 i12 = r1 + px + 1;
          const i20 = r2 + px - 1, i21 = r2 + px, i22 = r2 + px + 1;
          // Require neighboring pixels to also have rendered splat support so outer silhouette boundary
          // against zero-filled predLum doesn't hallucinate an artificial black edge.
          if (
            1 - trans[i00] < 0.25 || 1 - trans[i02] < 0.25 ||
            1 - trans[i10] < 0.25 || 1 - trans[i12] < 0.25 ||
            1 - trans[i20] < 0.25 || 1 - trans[i22] < 0.25
          ) {
            continue;
          }
          const gxP = (-predLum[i00] + predLum[i02] - 2 * predLum[i10] + 2 * predLum[i12] - predLum[i20] + predLum[i22]) * 0.125;
          const gyP = (-predLum[i00] - 2 * predLum[i01] - predLum[i02] + predLum[i20] + 2 * predLum[i21] + predLum[i22]) * 0.125;
          const ex = gxP - tgtGradX[p];
          const ey = gyP - tgtGradY[p];
          const sqE = Math.sqrt(ex * ex + ey * ey + 0.0016);
          frameLoss += edgeWeight * sqE;

          if (computeSystem) {
            const wE = (edgeWeight * invNorm) / sqE;
            const o00 = i00 * 3, o01 = i01 * 3, o02 = i02 * 3;
            const o10 = i10 * 3,                 o12 = i12 * 3;
            const o20 = i20 * 3, o21 = i21 * 3, o22 = i22 * 3;

            const jx0 = (-dPredLum[o00] + dPredLum[o02] - 2 * dPredLum[o10] + 2 * dPredLum[o12] - dPredLum[o20] + dPredLum[o22]) * 0.125;
            const jx1 = (-dPredLum[o00 + 1] + dPredLum[o02 + 1] - 2 * dPredLum[o10 + 1] + 2 * dPredLum[o12 + 1] - dPredLum[o20 + 1] + dPredLum[o22 + 1]) * 0.125;
            const jx2 = (-dPredLum[o00 + 2] + dPredLum[o02 + 2] - 2 * dPredLum[o10 + 2] + 2 * dPredLum[o12 + 2] - dPredLum[o20 + 2] + dPredLum[o22 + 2]) * 0.125;

            const jy0 = (-dPredLum[o00] - 2 * dPredLum[o01] - dPredLum[o02] + dPredLum[o20] + 2 * dPredLum[o21] + dPredLum[o22]) * 0.125;
            const jy1 = (-dPredLum[o00 + 1] - 2 * dPredLum[o01 + 1] - dPredLum[o02 + 1] + dPredLum[o20 + 1] + 2 * dPredLum[o21 + 1] + dPredLum[o22 + 1]) * 0.125;
            const jy2 = (-dPredLum[o00 + 2] - 2 * dPredLum[o01 + 2] - dPredLum[o02 + 2] + dPredLum[o20 + 2] + 2 * dPredLum[o21 + 2] + dPredLum[o22 + 2]) * 0.125;

            h00 += wE * (jx0 * jx0 + jy0 * jy0);
            h01 += wE * (jx0 * jx1 + jy0 * jy1);
            h02 += wE * (jx0 * jx2 + jy0 * jy2);
            h11 += wE * (jx1 * jx1 + jy1 * jy1);
            h12 += wE * (jx1 * jx2 + jy1 * jy2);
            h22 += wE * (jx2 * jx2 + jy2 * jy2);
            g0 += wE * (jx0 * ex + jy0 * ey);
            g1 += wE * (jx1 * ex + jy1 * ey);
            g2 += wE * (jx2 * ex + jy2 * ey);
          }
        }
      }
    }

    totalLoss += frameLoss / totalPx;
    iouSum += union > 0 ? inter / union : 0;
    if (rgbCnt > 0) {
      rgbSimSum += Math.max(0, 1 - (rgbErrSum / rgbCnt) * 2.5);
      rgbFrames++;
    }
  }

  return {
    loss: totalLoss * invFrames,
    iou: iouSum * invFrames,
    rgbScore: rgbFrames > 0 ? rgbSimSum / rgbFrames : iouSum * invFrames,
    H: [h00, h01, h02, h11, h12, h22],
    g: [g0, g1, g2],
  };
}

function runLevenbergMarquardtSE2(
  splats: RawGaussianSplatBuffers,
  frames: PreparedRoiFrame[],
  scratch: PoseEvalScratch,
  startX: number,
  startY: number,
  zM: number,
  startYaw: number,
  anchorX: number,
  anchorY: number,
  anchorYaw: number,
  maxShiftM: number,
  maxYawDeltaRad: number,
  allowFlip180: boolean,
  maxSteps: number,
  updateYaw: boolean,
  useSh: boolean,
  maskFree: boolean,
  useEdgeLoss: boolean,
): { xM: number; yM: number; yawRad: number; evalRes: GaussNewtonPoseEval; stepsDone: number } {
  let curX = startX;
  let curY = startY;
  let curYaw = normalizeAngleRad(startYaw);
  let curEval = evaluatePoseGaussNewton(
    splats, frames, scratch, curX, curY, zM, curYaw, true, useSh, maskFree, useEdgeLoss,
  );
  let lambda = 0.08;
  let stepsDone = 0;

  for (let iter = 0; iter < maxSteps; iter++) {
    stepsDone = iter + 1;
    let accepted = false;
    for (let trial = 0; trial < 3; trial++) {
      const step = solveLmStep3x3(curEval.H, curEval.g, lambda, updateYaw);
      if (!step) {
        lambda = Math.min(100, lambda * 5);
        continue;
      }
      // Trust-region step caps prevent a noisy step from overshooting a local basin.
      const dX = clamp(step[0], -0.012, 0.012);
      const dY = clamp(step[1], -0.012, 0.012);
      const dW = updateYaw ? clamp(step[2], -0.26, 0.26) : 0;
      if (Math.abs(dX) < 1e-5 && Math.abs(dY) < 1e-5 && Math.abs(dW) < 1e-4) {
        return { xM: curX, yM: curY, yawRad: curYaw, evalRes: curEval, stepsDone };
      }

      const candX = clamp(curX + dX, anchorX - maxShiftM, anchorX + maxShiftM);
      const candY = clamp(curY + dY, anchorY - maxShiftM, anchorY + maxShiftM);
      let candYaw = curYaw;
      if (updateYaw) {
        const nextYaw = normalizeAngleRad(curYaw + dW);
        const dOrig = Math.abs(angleDiffRad(nextYaw, anchorYaw));
        const dFlip = allowFlip180
          ? Math.abs(angleDiffRad(nextYaw, normalizeAngleRad(anchorYaw + Math.PI)))
          : Infinity;
        if (Math.min(dOrig, dFlip) <= maxYawDeltaRad) {
          candYaw = nextYaw;
        }
      }

      const needSys = iter + 1 < maxSteps;
      const candEval = evaluatePoseGaussNewton(
        splats, frames, scratch, candX, candY, zM, candYaw, needSys, useSh, maskFree, useEdgeLoss,
      );
      if (candEval.loss < curEval.loss - 1e-6) {
        curX = candX;
        curY = candY;
        curYaw = candYaw;
        curEval = candEval;
        lambda = Math.max(1e-3, lambda * 0.35);
        accepted = true;
        break;
      }
      lambda = Math.min(100, lambda * 4.0);
    }
    if (!accepted && lambda >= 50) break;
  }

  return { xM: curX, yM: curY, yawRad: curYaw, evalRes: curEval, stepsDone };
}

/**
 * Refines a miniature's planar `(xM, yM, yawRad)` pose against multi-view camera frames
 * using 3-stage coarse-to-fine 2nd-order Gauss-Newton / Levenberg-Marquardt 3DGS inversion:
 *  1. 12-angle coarse yaw sweep at unbiased initial XY (skipped in `'finetune'` mode),
 *  2. Per-hypothesis XY pre-alignment + joint SE(2) LM across top basins (+ optional XFeat priors),
 *  3. High-detail fine SE(2) LM polish with 3-channel white-balanced sRGB, SH1/SH2, & 3x3 Sobel edges.
 */
export function refineSplatPoseIComMa(
  rawSplats: RawGaussianSplatBuffers,
  frames: SplatCompareFrame[],
  options: SplatPoseRefinementOptions,
): SplatPoseRefinementResult {
  const isFinetune = options.mode === 'finetune';
  const maskFree = Boolean(options.maskFree || isFinetune);
  const maxShiftM = options.maxShiftM ?? (isFinetune ? 0.025 : 0.026);
  const maxYawDeltaRad = options.maxYawDeltaRad ?? (isFinetune ? 0.42 : Math.PI);
  const allowFlip180 = Boolean(options.checkFlip180) || (!isFinetune && maxYawDeltaRad >= Math.PI - 0.15);
  const iterations = options.iterations ?? (isFinetune ? 10 : 16);

  const specs = selectRoiFrameSpecs(frames, options, maxShiftM);
  if (specs.length === 0 || rawSplats.count === 0) {
    return {
      xM: options.initialX,
      yM: options.initialY,
      yawRad: normalizeAngleRad(options.initialYawRad),
      photometricScore: 0,
      iouScore: 0,
      combinedScore: 0,
      iterations: 0,
    };
  }

  const fineMaxSplats = Math.min(rawSplats.count, options.maxSplats ?? (isFinetune ? 4200 : 2400));
  const coarseMaxSplats = Math.min(fineMaxSplats, 850);
  const fineSplats = subsampleGaussianSplatBuffers(rawSplats, fineMaxSplats);
  const coarseSplats =
    coarseMaxSplats < fineSplats.count ? subsampleGaussianSplatBuffers(rawSplats, coarseMaxSplats) : fineSplats;

  const fineRoiSize = options.fineRoiSize ?? (isFinetune ? 112 : 72);
  const coarseFrames = buildPreparedRoiFrames(specs, isFinetune ? 56 : 40);
  const fineFrames = buildPreparedRoiFrames(specs, fineRoiSize);
  let maxRoiPx = 256;
  for (const rf of fineFrames) maxRoiPx = Math.max(maxRoiPx, rf.w * rf.h);
  const scratch = allocPoseEvalScratch(fineSplats.count, maxRoiPx);

  const initYaw = normalizeAngleRad(options.initialYawRad);

  // Stage 1a: Coarse yaw sweep (full 12x30 deg in full mode; tight +-20 deg window in finetune mode).
  const yawCandidates: number[] = [];
  if (!isFinetune && maxYawDeltaRad >= Math.PI - 0.15) {
    for (let k = 0; k < 12; k++) {
      yawCandidates.push(normalizeAngleRad(initYaw + (k * Math.PI) / 6));
    }
  } else {
    for (const frac of [-0.75, -0.35, 0, 0.35, 0.75]) {
      yawCandidates.push(normalizeAngleRad(initYaw + frac * maxYawDeltaRad));
    }
    if (options.checkFlip180) {
      const flipCenter = normalizeAngleRad(initYaw + Math.PI);
      for (const frac of [-0.35, 0, 0.35]) {
        yawCandidates.push(normalizeAngleRad(flipCenter + frac * maxYawDeltaRad));
      }
    }
  }

  const scoredYaws: Array<{ yaw: number; loss: number; iou: number; rgbScore: number }> = [];
  for (const candYaw of yawCandidates) {
    const ev = evaluatePoseGaussNewton(
      coarseSplats, coarseFrames, scratch,
      options.initialX, options.initialY, options.zM, candYaw,
      false, false, maskFree, true,
    );
    scoredYaws.push({ yaw: candYaw, loss: ev.loss, iou: ev.iou, rgbScore: ev.rgbScore });
  }
  scoredYaws.sort((a, b) => a.loss - b.loss);

  // Pick up to 4 distinct yaw basins (>= 40 deg apart) for full sweeps, guaranteeing 180 deg + XFeat priors.
  const maxHypotheses = isFinetune ? (options.checkFlip180 ? 2 : 1) : maxYawDeltaRad >= Math.PI - 0.15 ? 4 : 3;
  const minSep = isFinetune ? 0.35 : 0.7;
  const topHypotheses: number[] = [];
  for (const sy of scoredYaws) {
    if (topHypotheses.every((h) => Math.abs(angleDiffRad(sy.yaw, h)) >= minSep)) {
      topHypotheses.push(sy.yaw);
      if (topHypotheses.length >= maxHypotheses) break;
    }
  }
  if (options.extraYawHypothesesRad?.length) {
    for (const extraYawRaw of options.extraYawHypothesesRad) {
      const extraYaw = normalizeAngleRad(extraYawRaw);
      const dOrig = Math.abs(angleDiffRad(extraYaw, initYaw));
      const dFlip = allowFlip180 ? Math.abs(angleDiffRad(extraYaw, normalizeAngleRad(initYaw + Math.PI))) : Infinity;
      if (Math.min(dOrig, dFlip) <= maxYawDeltaRad && topHypotheses.every((h) => Math.abs(angleDiffRad(extraYaw, h)) >= 0.3)) {
        topHypotheses.push(extraYaw);
      }
    }
  }
  if (allowFlip180 && topHypotheses.length > 0) {
    const oppYaw = normalizeAngleRad(topHypotheses[0] + Math.PI);
    const hasOpp = topHypotheses.some((h) => Math.abs(angleDiffRad(oppYaw, h)) < 0.7);
    if (!hasOpp) {
      if (topHypotheses.length >= maxHypotheses) topHypotheses[maxHypotheses - 1] = oppYaw;
      else topHypotheses.push(oppYaw);
    }
  }

  // Stage 0 + 1b: 2nd-order Levenberg-Marquardt XY pre-alignment + joint SE(2) across top basins.
  let winner = {
    xM: options.initialX,
    yM: options.initialY,
    yawRad: topHypotheses[0] ?? initYaw,
    loss: Infinity,
  };
  const preAlignSteps = iterations <= 6 ? 2 : 3;
  const jointCoarseSteps = iterations <= 6 ? 3 : 4;
  for (const hypYaw of topHypotheses) {
    const preAlign = runLevenbergMarquardtSE2(
      coarseSplats, coarseFrames, scratch,
      options.initialX, options.initialY, options.zM, hypYaw,
      options.initialX, options.initialY, initYaw,
      maxShiftM, maxYawDeltaRad, allowFlip180,
      preAlignSteps, false, false, maskFree, false,
    );
    const res = runLevenbergMarquardtSE2(
      coarseSplats, coarseFrames, scratch,
      preAlign.xM, preAlign.yM, options.zM, hypYaw,
      options.initialX, options.initialY, initYaw,
      maxShiftM, maxYawDeltaRad, allowFlip180,
      jointCoarseSteps, true, false, maskFree, true,
    );
    if (res.evalRes.loss < winner.loss) {
      winner = { xM: res.xM, yM: res.yM, yawRad: res.yawRad, loss: res.evalRes.loss };
    }
  }

  // Stage 2: High-resolution fine SE(2) Levenberg-Marquardt polish with SH1/SH2 + 3x3 Sobel edges.
  const fineSteps = Math.max(4, Math.min(10, Math.round(iterations * 0.45)));
  const polished = runLevenbergMarquardtSE2(
    fineSplats, fineFrames, scratch,
    winner.xM, winner.yM, options.zM, winner.yawRad,
    options.initialX, options.initialY, initYaw,
    maxShiftM, maxYawDeltaRad, allowFlip180,
    fineSteps, true, true, maskFree, true,
  );

  const combinedScore = maskFree
    ? polished.evalRes.rgbScore
    : 0.58 * polished.evalRes.rgbScore + 0.42 * polished.evalRes.iou;
  const r4 = (v: number) => Math.round(v * 10000) / 10000;
  return {
    xM: polished.xM,
    yM: polished.yM,
    yawRad: polished.yawRad,
    photometricScore: polished.evalRes.rgbScore,
    iouScore: polished.evalRes.iou,
    combinedScore,
    iterations: polished.stepsDone,
    ...(options.collectDebugTrace
      ? {
          debugTrace: {
            framesUsed: specs.length,
            maxShiftM: r4(maxShiftM),
            maxYawDeltaRad: r4(maxYawDeltaRad),
            coarseCandidates: scoredYaws.map((s) => ({
              yawRad: r4(s.yaw),
              loss: r4(s.loss),
              iou: r4(s.iou),
              rgbScore: r4(s.rgbScore),
            })),
            topHypothesesRad: topHypotheses.map(r4),
            winnerPreRefine: {
              xM: r4(winner.xM),
              yM: r4(winner.yM),
              yawRad: r4(winner.yawRad),
              loss: r4(winner.loss),
            },
          },
        }
      : {}),
  };
}
