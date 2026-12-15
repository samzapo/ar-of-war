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

interface SelectedRoiSpec {
  frame: SplatCompareFrame;
  az: number;
  score: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  camBoard: [number, number, number];
}

interface PreparedRoiFrame {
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
  /** Target linear luminance [0..1] for closed-form per-frame exposure matching. */
  tgtLinLum: Float32Array;
  tgtAlpha: Float32Array;
  hasRgb: boolean;
}

function selectRoiFrameSpecs(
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

    let fg = 0;
    for (let py = y0; py < y1; py++) {
      const row = py * f.width;
      for (let px = x0; px < x1; px++) {
        if (f.mask[row + px] > 0) fg++;
      }
    }
    if (fg < 16) continue;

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

function buildPreparedRoiFrames(specs: SelectedRoiSpec[], targetMaxDim: number): PreparedRoiFrame[] {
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
    const tgtLinLum = new Float32Array(total);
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
          tgtSR[dIdx] = r8 / 255;
          tgtSG[dIdx] = g8 / 255;
          tgtSB[dIdx] = b8 / 255;
          tgtLinLum[dIdx] = 0.299 * SRGB_TO_LIN[r8] + 0.587 * SRGB_TO_LIN[g8] + 0.114 * SRGB_TO_LIN[b8];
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
      tgtLinLum,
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
}

function allocPoseEvalScratch(cap: number, maxPixels = 8192): PoseEvalScratch {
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

/**
 * Differentiable forward + backward evaluation of `(xM, yM, zM, yawRad)` against prepared ROI frames
 * using exact EWA 3DGS projection, view-dependent SH1/SH2 colors, per-frame closed-form exposure
 * alignment, and perceptual sRGB Charbonnier + silhouette loss.
 */
function evaluateAndGradPose(
  splats: RawGaussianSplatBuffers,
  frames: PreparedRoiFrame[],
  scratch: PoseEvalScratch,
  xM: number,
  yM: number,
  zM: number,
  yawRad: number,
  computeGradients: boolean,
  useSh = true,
): { loss: number; iou: number; rgbScore: number; gx: number; gy: number; gyaw: number } {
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
  let gxSum = 0;
  let gySum = 0;
  let gyawSum = 0;

  for (const rf of frames) {
    const { w, h, intrinsics, R, t, camBoard, tgtSR, tgtSG, tgtSB, tgtLinLum, tgtAlpha, hasRgb } = rf;
    const { fx, fy, cx, cy } = intrinsics;
    const totalPx = w * h;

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
        const nx = rx / rl;
        const ny = ry / rl;
        const nz = rz / rl;
        const gxD = bm ? bm[0] * nx + bm[1] * ny + bm[2] * nz : nx;
        const gyD = bm ? bm[3] * nx + bm[4] * ny + bm[5] * nz : nz;
        const gzD = bm ? bm[6] * nx + bm[7] * ny + bm[8] * nz : -ny;
        const b0 = -SH_C1 * gyD;
        const b1 = SH_C1 * gzD;
        const b2 = -SH_C1 * gxD;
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
      scratch.visXc[visCount] = x;
      scratch.visYc[visCount] = y;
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
    const lastTouchOrderIdx = scratch.lastTouchOrderIdx;
    predR.fill(0, 0, totalPx);
    predG.fill(0, 0, totalPx);
    predB.fill(0, 0, totalPx);
    trans.fill(1, 0, totalPx);
    lastTouchOrderIdx.fill(-1, 0, totalPx);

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
          trans[pIdx] = T * (1 - alpha);
          lastTouchOrderIdx[pIdx] = oi;
        }
      }
    }

    // Closed-form optimal linear exposure gain g for illumination invariance between scan & live play.
    let expGain = 1.0;
    if (hasRgb) {
      let num = 0;
      let den = 0;
      let cnt = 0;
      for (let p = 0; p < totalPx; p++) {
        const aPred = 1 - trans[p];
        if (tgtAlpha[p] >= 0.35 && aPred >= 0.3) {
          const pLum = (0.299 * predR[p] + 0.587 * predG[p] + 0.114 * predB[p]) / aPred;
          const tLum = tgtLinLum[p];
          num += pLum * tLum;
          den += pLum * pLum;
          cnt++;
        }
      }
      if (cnt >= 12 && den > 1e-5) {
        expGain = clamp(num / den, 0.52, 1.9);
      }
    }

    let inter = 0;
    let union = 0;
    let rgbErrSum = 0;
    let rgbCnt = 0;
    const dL_dR = computeGradients ? scratch.dL_dR : null;
    const dL_dG = computeGradients ? scratch.dL_dG : null;
    const dL_dB = computeGradients ? scratch.dL_dB : null;
    const dL_dAlphaTot = computeGradients ? scratch.dL_dAlphaTot : null;
    if (computeGradients) {
      scratch.dL_dR.fill(0, 0, totalPx);
      scratch.dL_dG.fill(0, 0, totalPx);
      scratch.dL_dB.fill(0, 0, totalPx);
    }
    const invNorm = 1 / Math.max(1, totalPx * frames.length);
    const invGamma = 1 / 2.2;

    let frameLoss = 0;
    for (let p = 0; p < totalPx; p++) {
      const aPred = 1 - trans[p];
      const aTgt = tgtAlpha[p];
      const aDiff = aPred - aTgt;
      frameLoss += 1.05 * aDiff * aDiff;

      const pOn = aPred > 0.35;
      const tOn = aTgt > 0.35;
      if (pOn && tOn) inter++;
      if (pOn || tOn) union++;

      if (dL_dAlphaTot) {
        dL_dAlphaTot[p] = 2 * 1.05 * aDiff * invNorm;
      }

      if (hasRgb && aPred >= 0.25 && (aTgt >= 0.35 || aPred >= 0.45)) {
        // Unpremultiply predicted RGB by accumulated opacity (matching expGain's / aPred fit) and
        // compare exposure-aligned predicted color against target in perceptual sRGB space.
        // Also evaluate rendered splat pixels outside a potentially incomplete foreground mask
        // (e.g., silver helmet against grey wall) at reduced weight so direct RGB alignment locks
        // onto the real miniature even where background subtraction missed upper contours.
        const rgbWeight = aTgt >= 0.35 ? 1.25 : 0.65;
        const invAPred = 1 / aPred;
        const uR = predR[p] * invAPred;
        const uG = predG[p] * invAPred;
        const uB = predB[p] * invAPred;
        const gR = expGain * uR;
        const gG = expGain * uG;
        const gB = expGain * uB;
        const cR = clamp(gR, 1e-4, 1);
        const cG = clamp(gG, 1e-4, 1);
        const cB = clamp(gB, 1e-4, 1);
        const pSR = fastGammaRefiner(cR);
        const pSG = fastGammaRefiner(cG);
        const pSB = fastGammaRefiner(cB);

        const dr = pSR - tgtSR[p];
        const dg = pSG - tgtSG[p];
        const db = pSB - tgtSB[p];
        const sq = Math.sqrt(dr * dr + dg * dg + db * db + 0.0025);
        frameLoss += rgbWeight * sq;
        if (aTgt >= 0.35) {
          rgbErrSum += (Math.abs(dr) + Math.abs(dg) + Math.abs(db)) / 3;
          rgbCnt++;
        }

        if (dL_dR && dL_dG && dL_dB && dL_dAlphaTot) {
          const wRgb = (rgbWeight * invNorm) / sq;
          const gradUR = gR > 1e-4 && gR < 1 ? wRgb * dr * expGain * Math.min(6.0, (pSR / cR) * invGamma) : 0;
          const gradUG = gG > 1e-4 && gG < 1 ? wRgb * dg * expGain * Math.min(6.0, (pSG / cG) * invGamma) : 0;
          const gradUB = gB > 1e-4 && gB < 1 ? wRgb * db * expGain * Math.min(6.0, (pSB / cB) * invGamma) : 0;
          dL_dR[p] = gradUR * invAPred;
          dL_dG[p] = gradUG * invAPred;
          dL_dB[p] = gradUB * invAPred;
          // Quotient-rule term for d(predC / aPred)/dalpha = (1/aPred)*dpredC/dalpha - (uC/aPred)*daPred/dalpha.
          dL_dAlphaTot[p] -= (gradUR * uR + gradUG * uG + gradUB * uB) * invAPred;
        }
      }
    }

    totalLoss += frameLoss / totalPx;
    iouSum += union > 0 ? inter / union : 0;
    if (rgbCnt > 0) {
      rgbSimSum += Math.max(0, 1 - (rgbErrSum / rgbCnt) * 2.5);
      rgbFrames++;
    }

    if (!computeGradients || !dL_dR || !dL_dG || !dL_dB || !dL_dAlphaTot) continue;

    const transFinal = trans;
    const transCur = scratch.transCur;
    const afterR = scratch.afterR;
    const afterG = scratch.afterG;
    const afterB = scratch.afterB;
    for (let p = 0; p < totalPx; p++) transCur[p] = transFinal[p];
    afterR.fill(0, 0, totalPx);
    afterG.fill(0, 0, totalPx);
    afterB.fill(0, 0, totalPx);

    for (let oi = visCount - 1; oi >= 0; oi--) {
      const k = order[oi];
      const i = scratch.visIdx[k];
      const sr = scratch.visColR[k];
      const sg = scratch.visColG[k];
      const sb = scratch.visColB[k];
      const baseA = scratch.visBaseA[k];
      const u = scratch.visU[k];
      const v = scratch.visV[k];
      const z = scratch.visDepth[k];
      const xCam = scratch.visXc[k];
      const yCam = scratch.visYc[k];
      const invA = scratch.visInvA[k];
      const invB = scratch.visInvB[k];
      const invC = scratch.visInvC[k];

      const px0 = Math.max(0, Math.floor(u - scratch.visRadX[k]));
      const px1 = Math.min(w - 1, Math.ceil(u + scratch.visRadX[k]));
      const py0 = Math.max(0, Math.floor(v - scratch.visRadY[k]));
      const py1 = Math.min(h - 1, Math.ceil(v + scratch.visRadY[k]));

      let gU = 0;
      let gV = 0;
      for (let py = py0; py <= py1; py++) {
        const dy = py + 0.5 - v;
        const invC_dy2 = invC * dy * dy;
        const twoInvB_dy = 2 * invB * dy;
        const rowOff = py * w;
        for (let px = px0; px <= px1; px++) {
          const pIdx = rowOff + px;
          if (lastTouchOrderIdx[pIdx] < oi) continue;

          const dx = px + 0.5 - u;
          const power = -0.5 * (dx * (invA * dx + twoInvB_dy) + invC_dy2);
          if (power < REFINER_POWER_CUTOFF) continue;
          const rawA = baseA * fastExpRefiner(power);
          const alpha = rawA < 0.97 ? rawA : 0.97;
          if (alpha < 0.018) continue;

          const oneMinusAlpha = 1 - alpha;
          const Tbefore = transCur[pIdx] / Math.max(0.03, oneMinusAlpha);
          transCur[pIdx] = Tbefore;

          const dAlphaColor =
            Tbefore *
            (dL_dR[pIdx] * (sr - afterR[pIdx]) +
              dL_dG[pIdx] * (sg - afterG[pIdx]) +
              dL_dB[pIdx] * (sb - afterB[pIdx]));
          const dAlphaMask = dL_dAlphaTot[pIdx] * (transFinal[pIdx] / Math.max(0.03, oneMinusAlpha));
          const dAlpha = dAlphaColor + dAlphaMask;

          gU += dAlpha * alpha * (invA * dx + invB * dy);
          gV += dAlpha * alpha * (invB * dx + invC * dy);

          afterR[pIdx] = alpha * sr + oneMinusAlpha * afterR[pIdx];
          afterG[pIdx] = alpha * sg + oneMinusAlpha * afterG[pIdx];
          afterB[pIdx] = alpha * sb + oneMinusAlpha * afterB[pIdx];
        }
      }

      if (Math.abs(gU) + Math.abs(gV) < 1e-10) continue;

      const invZ = 1 / z;
      const invZ2 = invZ * invZ;
      const gXc = gU * (fx * invZ);
      const gYc = gV * (fy * invZ);
      const gZc = -gU * fx * xCam * invZ2 - gV * fy * yCam * invZ2;

      const gx = R[0] * gXc + R[3] * gYc + R[6] * gZc;
      const gy = R[1] * gXc + R[4] * gYc + R[7] * gZc;

      gxSum += gx;
      gySum += gy;

      const lx = splats.centers[i * 3];
      const ly = splats.centers[i * 3 + 1];
      const dxdYaw = -sinY * lx - cosY * ly;
      const dydYaw = cosY * lx - sinY * ly;
      gyawSum += gx * dxdYaw + gy * dydYaw;
    }
  }

  return {
    loss: totalLoss / frames.length,
    iou: iouSum / frames.length,
    rgbScore: rgbFrames > 0 ? rgbSimSum / rgbFrames : iouSum / frames.length,
    gx: gxSum,
    gy: gySum,
    gyaw: gyawSum,
  };
}

function runAdamSE2(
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
  steps: number,
  lrXyStart: number,
  lrXyEnd: number,
  lrYawStart: number,
  lrYawEnd: number,
  updateYaw: boolean,
  useSh: boolean,
): { xM: number; yM: number; yawRad: number; evalRes: ReturnType<typeof evaluateAndGradPose> } {
  let curX = startX;
  let curY = startY;
  let curYaw = normalizeAngleRad(startYaw);
  let bestX = curX;
  let bestY = curY;
  let bestYaw = curYaw;
  let bestEval = evaluateAndGradPose(splats, frames, scratch, curX, curY, zM, curYaw, false, useSh);

  let mx = 0, vx = 0, my = 0, vy = 0, mw = 0, vw = 0;
  const beta1 = 0.85;
  const beta2 = 0.99;
  const eps = 1e-8;

  for (let step = 1; step <= steps; step++) {
    const ev = evaluateAndGradPose(splats, frames, scratch, curX, curY, zM, curYaw, true, useSh);
    if (ev.loss < bestEval.loss) {
      bestEval = ev;
      bestX = curX;
      bestY = curY;
      bestYaw = curYaw;
    }

    const prog = steps > 1 ? (step - 1) / (steps - 1) : 1;
    const cosDecay = 0.5 * (1 + Math.cos(Math.PI * prog));
    const lrXy = lrXyEnd + (lrXyStart - lrXyEnd) * cosDecay;
    const lrYaw = lrYawEnd + (lrYawStart - lrYawEnd) * cosDecay;

    const b1 = 1 - Math.pow(beta1, step);
    const b2 = 1 - Math.pow(beta2, step);

    mx = beta1 * mx + (1 - beta1) * ev.gx;
    vx = beta2 * vx + (1 - beta2) * ev.gx * ev.gx;
    my = beta1 * my + (1 - beta1) * ev.gy;
    vy = beta2 * vy + (1 - beta2) * ev.gy * ev.gy;

    const dx = (lrXy * (mx / b1)) / (Math.sqrt(vx / b2) + eps);
    const dy = (lrXy * (my / b1)) / (Math.sqrt(vy / b2) + eps);
    curX = clamp(curX - dx, anchorX - maxShiftM, anchorX + maxShiftM);
    curY = clamp(curY - dy, anchorY - maxShiftM, anchorY + maxShiftM);

    if (updateYaw) {
      mw = beta1 * mw + (1 - beta1) * ev.gyaw;
      vw = beta2 * vw + (1 - beta2) * ev.gyaw * ev.gyaw;
      const dw = (lrYaw * (mw / b1)) / (Math.sqrt(vw / b2) + eps);
      const nextYaw = normalizeAngleRad(curYaw - dw);
      const dOrig = Math.abs(angleDiffRad(nextYaw, anchorYaw));
      const dFlip = allowFlip180 ? Math.abs(angleDiffRad(nextYaw, normalizeAngleRad(anchorYaw + Math.PI))) : Infinity;
      if (Math.min(dOrig, dFlip) <= maxYawDeltaRad) {
        curYaw = nextYaw;
      }
    }
  }

  const finalEval = evaluateAndGradPose(splats, frames, scratch, curX, curY, zM, curYaw, false, useSh);
  if (finalEval.loss < bestEval.loss) {
    bestEval = finalEval;
    bestX = curX;
    bestY = curY;
    bestYaw = curYaw;
  }

  return { xM: bestX, yM: bestY, yawRad: bestYaw, evalRes: bestEval };
}

/**
 * Refines a miniature's planar `(xM, yM, yawRad)` pose against multi-view camera frames
 * using 3-stage coarse-to-fine differentiable 3DGS photometric + silhouette inversion:
 *  1. 12-angle coarse yaw sweep at initial XY (unbiased by potentially wrong initial yaw),
 *  2. Per-hypothesis XY pre-alignment followed by joint SE(2) coarse refinement across top basins,
 *  3. High-detail fine SE(2) polish with exposure-invariant perceptual sRGB + view-dependent SH1/SH2.
 */
export function refineSplatPoseIComMa(
  rawSplats: RawGaussianSplatBuffers,
  frames: SplatCompareFrame[],
  options: SplatPoseRefinementOptions,
): SplatPoseRefinementResult {
  const maxShiftM = options.maxShiftM ?? 0.026;
  const maxYawDeltaRad = options.maxYawDeltaRad ?? Math.PI;
  const allowFlip180 = Boolean(options.checkFlip180) || maxYawDeltaRad >= Math.PI - 0.15;
  const iterations = options.iterations ?? 16;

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

  const fineMaxSplats = Math.min(rawSplats.count, options.maxSplats ?? 2400);
  const coarseMaxSplats = Math.min(fineMaxSplats, 850);
  const fineSplats = subsampleGaussianSplatBuffers(rawSplats, fineMaxSplats);
  const coarseSplats =
    coarseMaxSplats < fineSplats.count ? subsampleGaussianSplatBuffers(rawSplats, coarseMaxSplats) : fineSplats;

  const coarseFrames = buildPreparedRoiFrames(specs, 40);
  const fineFrames = buildPreparedRoiFrames(specs, 72);
  let maxRoiPx = 256;
  for (const rf of fineFrames) maxRoiPx = Math.max(maxRoiPx, rf.w * rf.h);
  const scratch = allocPoseEvalScratch(fineSplats.count, maxRoiPx);

  const initYaw = normalizeAngleRad(options.initialYawRad);

  // Stage 1a: Coarse yaw sweep at unbiased initial XY so a wrong initYaw never drags XY away from truth.
  const yawCandidates: number[] = [];
  if (maxYawDeltaRad >= Math.PI - 0.15) {
    for (let k = 0; k < 12; k++) {
      yawCandidates.push(normalizeAngleRad(initYaw + (k * Math.PI) / 6));
    }
  } else {
    for (const frac of [-1, -0.5, 0, 0.5, 1]) {
      yawCandidates.push(normalizeAngleRad(initYaw + frac * maxYawDeltaRad));
    }
    if (options.checkFlip180) {
      const flipCenter = normalizeAngleRad(initYaw + Math.PI);
      for (const frac of [-0.5, 0, 0.5]) {
        yawCandidates.push(normalizeAngleRad(flipCenter + frac * maxYawDeltaRad));
      }
    }
  }

  const scoredYaws: Array<{ yaw: number; loss: number; iou: number; rgbScore: number }> = [];
  for (const candYaw of yawCandidates) {
    const ev = evaluateAndGradPose(
      coarseSplats,
      coarseFrames,
      scratch,
      options.initialX,
      options.initialY,
      options.zM,
      candYaw,
      false,
      false,
    );
    scoredYaws.push({ yaw: candYaw, loss: ev.loss, iou: ev.iou, rgbScore: ev.rgbScore });
  }
  scoredYaws.sort((a, b) => a.loss - b.loss);

  // Pick up to 4 distinct yaw basins (>= 40 deg apart) for full sweeps, guaranteeing the 180 deg opposite basin.
  const maxHypotheses = maxYawDeltaRad >= Math.PI - 0.15 ? 4 : 3;
  const topHypotheses: number[] = [];
  for (const sy of scoredYaws) {
    if (topHypotheses.every((h) => Math.abs(angleDiffRad(sy.yaw, h)) >= 0.7)) {
      topHypotheses.push(sy.yaw);
      if (topHypotheses.length >= maxHypotheses) break;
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

  // Stage 0 + 1b: XY pre-alignment at each selected coarse yaw hypothesis followed by joint SE(2) refinement.
  let winner = {
    xM: options.initialX,
    yM: options.initialY,
    yawRad: topHypotheses[0] ?? initYaw,
    loss: Infinity,
  };
  const preAlignSteps = iterations <= 6 ? 3 : 4;
  const jointCoarseSteps = iterations <= 6 ? 4 : 6;
  for (const hypYaw of topHypotheses) {
    const preAlign = runAdamSE2(
      coarseSplats,
      coarseFrames,
      scratch,
      options.initialX,
      options.initialY,
      options.zM,
      hypYaw,
      options.initialX,
      options.initialY,
      initYaw,
      maxShiftM,
      maxYawDeltaRad,
      allowFlip180,
      preAlignSteps,
      0.0048,
      0.0014,
      0,
      0,
      false,
      false,
    );
    const res = runAdamSE2(
      coarseSplats,
      coarseFrames,
      scratch,
      preAlign.xM,
      preAlign.yM,
      options.zM,
      hypYaw,
      options.initialX,
      options.initialY,
      initYaw,
      maxShiftM,
      maxYawDeltaRad,
      allowFlip180,
      jointCoarseSteps,
      0.0032,
      0.0009,
      0.095,
      0.025,
      true,
      false,
    );
    if (res.evalRes.loss < winner.loss) {
      winner = { xM: res.xM, yM: res.yM, yawRad: res.yawRad, loss: res.evalRes.loss };
    }
  }

  // Stage 2: High-resolution fine SE(2) polish using spatially-stratified splats + SH1/SH2.
  const fineSteps = Math.max(4, Math.min(18, Math.round(iterations * 0.65)));
  const polished = runAdamSE2(
    fineSplats,
    fineFrames,
    scratch,
    winner.xM,
    winner.yM,
    options.zM,
    winner.yawRad,
    options.initialX,
    options.initialY,
    initYaw,
    maxShiftM,
    maxYawDeltaRad,
    allowFlip180,
    fineSteps,
    0.0018,
    0.0003,
    0.048,
    0.008,
    true,
    true,
  );

  const combinedScore = 0.58 * polished.evalRes.rgbScore + 0.42 * polished.evalRes.iou;
  const r4 = (v: number) => Math.round(v * 10000) / 10000;
  return {
    xM: polished.xM,
    yM: polished.yM,
    yawRad: polished.yawRad,
    photometricScore: polished.evalRes.rgbScore,
    iouScore: polished.evalRes.iou,
    combinedScore,
    iterations: fineSteps,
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
