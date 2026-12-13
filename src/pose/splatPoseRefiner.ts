import {
  RawGaussianSplatBuffers,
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
  maxFrames?: number;
  iterations?: number;
  maxSplats?: number;
}

export interface SplatPoseRefinementResult {
  xM: number;
  yM: number;
  yawRad: number;
  photometricScore: number;
  iouScore: number;
  combinedScore: number;
  iterations: number;
}

const SRGB_TO_LIN = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    lut[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

function normalizeAngleRad(a: number): number {
  let out = a % (2 * Math.PI);
  if (out <= -Math.PI) out += 2 * Math.PI;
  if (out > Math.PI) out -= 2 * Math.PI;
  return out;
}

function angleDiffRad(a: number, b: number): number {
  return normalizeAngleRad(a - b);
}

interface PreparedRoiFrame {
  w: number;
  h: number;
  intrinsics: CameraIntrinsics;
  R: number[];
  t: [number, number, number];
  tgtR: Float32Array;
  tgtG: Float32Array;
  tgtB: Float32Array;
  tgtAlpha: Float32Array;
  hasRgb: boolean;
}

function prepareRoiFrames(
  frames: SplatCompareFrame[],
  opts: SplatPoseRefinementOptions,
): PreparedRoiFrame[] {
  const r = Math.max(0.025, Math.max(opts.widthM, opts.depthM) * 0.65);
  const corners: [number, number, number][] = [
    [opts.initialX - r, opts.initialY - r, opts.zM],
    [opts.initialX + r, opts.initialY + r, opts.zM],
    [opts.initialX - r, opts.initialY + r, opts.zM + opts.heightM],
    [opts.initialX + r, opts.initialY - r, opts.zM + opts.heightM],
  ];

  interface ScoredFrame {
    frame: SplatCompareFrame;
    az: number;
    score: number;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  }

  const eligible: ScoredFrame[] = [];
  for (const f of frames) {
    const center = projectBoardPoint(f.pose, f.intrinsics, [
      opts.initialX,
      opts.initialY,
      opts.zM + opts.heightM * 0.5,
    ]);
    if (center.zCam <= 0.04) continue;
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
    if (cw < 12 || ch < 12) continue;

    let fg = 0;
    for (let py = y0; py < y1; py++) {
      const row = py * f.width;
      for (let px = x0; px < x1; px++) {
        if (f.mask[row + px] > 0) fg++;
      }
    }
    if (fg < 16) continue;

    const cam = getCameraCenterInBoard(f.pose);
    const az = Math.atan2(cam[1] - opts.initialY, cam[0] - opts.initialX);
    eligible.push({ frame: f, az, score: cw * ch + (f.rgba ? 500 : 0), x0, y0, x1, y1 });
  }

  if (eligible.length === 0) return [];
  eligible.sort((a, b) => b.score - a.score);

  const maxFrames = opts.maxFrames ?? 4;
  const chosen: ScoredFrame[] = [eligible[0]];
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
      const s = minAng / Math.PI + 0.25 * (eligible[i].score / Math.max(1, eligible[0].score));
      if (s > bestScore) {
        bestScore = s;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    used.add(bestIdx);
    chosen.push(eligible[bestIdx]);
  }

  const targetMaxDim = 68;
  const prepared: PreparedRoiFrame[] = [];
  for (const ch of chosen) {
    const f = ch.frame;
    const roiW = ch.x1 - ch.x0;
    const roiH = ch.y1 - ch.y0;
    const scale = Math.min(1, targetMaxDim / Math.max(roiW, roiH));
    const w = Math.max(16, Math.round(roiW * scale));
    const h = Math.max(16, Math.round(roiH * scale));
    const sxF = w / roiW;
    const syF = h / roiH;

    const total = w * h;
    const tgtR = new Float32Array(total);
    const tgtG = new Float32Array(total);
    const tgtB = new Float32Array(total);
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
        tgtAlpha[dIdx] = hasAlpha
          ? f.mask[sIdx] > 0
            ? Math.max(0.5, f.alphaMask![sIdx])
            : Math.min(0.2, f.alphaMask![sIdx])
          : f.mask[sIdx] > 0
            ? 1
            : 0;
        if (hasRgb) {
          const p4 = sIdx * 4;
          tgtR[dIdx] = SRGB_TO_LIN[f.rgba![p4]];
          tgtG[dIdx] = SRGB_TO_LIN[f.rgba![p4 + 1]];
          tgtB[dIdx] = SRGB_TO_LIN[f.rgba![p4 + 2]];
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
      tgtR,
      tgtG,
      tgtB,
      tgtAlpha,
      hasRgb,
    });
  }

  return prepared;
}

/**
 * Differentiable forward + backward evaluation of `(xM, yM, zM, yawRad)` against prepared ROI frames
 * (iComMa-style photometric + silhouette alignment over Gaussian Splat assets).
 */
function evaluateAndGradPose(
  splats: RawGaussianSplatBuffers,
  frames: PreparedRoiFrame[],
  xM: number,
  yM: number,
  zM: number,
  yawRad: number,
  computeGradients: boolean,
): { loss: number; iou: number; rgbScore: number; gx: number; gy: number; gyaw: number } {
  const n = splats.count;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);

  const visIdx = new Int32Array(n);
  const visDepth = new Float32Array(n);
  const visXc = new Float32Array(n);
  const visYc = new Float32Array(n);
  const visU = new Float32Array(n);
  const visV = new Float32Array(n);
  const visInvA = new Float32Array(n);
  const visInvB = new Float32Array(n);
  const visInvC = new Float32Array(n);
  const visBaseA = new Float32Array(n);
  const visRadX = new Uint16Array(n);
  const visRadY = new Uint16Array(n);

  let totalLoss = 0;
  let iouSum = 0;
  let rgbSimSum = 0;
  let rgbFrames = 0;
  let gxSum = 0;
  let gySum = 0;
  let gyawSum = 0;

  for (const rf of frames) {
    const { w, h, intrinsics, R, t, tgtR, tgtG, tgtB, tgtAlpha, hasRgb } = rf;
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
      const baseA = (aByte / 255) * Math.max(0.42, alphaScale);
      if (baseA < 0.025) continue;

      const radX = Math.min(24, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 3.8 * a)))));
      const radY = Math.min(24, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 3.8 * c)))));
      if (u + radX < 0 || u - radX >= w || v + radY < 0 || v - radY >= h) continue;

      const invDet = 1 / det;
      visIdx[visCount] = i;
      visDepth[visCount] = z;
      visXc[visCount] = x;
      visYc[visCount] = y;
      visU[visCount] = u;
      visV[visCount] = v;
      visInvA[visCount] = c * invDet;
      visInvB[visCount] = -b * invDet;
      visInvC[visCount] = a * invDet;
      visBaseA[visCount] = baseA;
      visRadX[visCount] = radX;
      visRadY[visCount] = radY;
      visCount++;
    }

    if (visCount === 0) {
      totalLoss += 1;
      continue;
    }

    const order = new Int32Array(visCount);
    for (let i = 0; i < visCount; i++) order[i] = i;
    order.sort((a, b) => visDepth[a] - visDepth[b]);

    const predR = new Float32Array(totalPx);
    const predG = new Float32Array(totalPx);
    const predB = new Float32Array(totalPx);
    const trans = new Float32Array(totalPx).fill(1);
    const lastTouchOrderIdx = new Int32Array(totalPx).fill(-1);

    for (let oi = 0; oi < visCount; oi++) {
      const k = order[oi];
      const i = visIdx[k];
      const c4 = i * 4;
      const sr = splats.colorsRgba[c4] / 255;
      const sg = splats.colorsRgba[c4 + 1] / 255;
      const sb = splats.colorsRgba[c4 + 2] / 255;
      const baseA = visBaseA[k];
      const u = visU[k];
      const v = visV[k];
      const invA = visInvA[k];
      const invB = visInvB[k];
      const invC = visInvC[k];

      const px0 = Math.max(0, Math.floor(u - visRadX[k]));
      const px1 = Math.min(w - 1, Math.ceil(u + visRadX[k]));
      const py0 = Math.max(0, Math.floor(v - visRadY[k]));
      const py1 = Math.min(h - 1, Math.ceil(v + visRadY[k]));

      for (let py = py0; py <= py1; py++) {
        const dy = py + 0.5 - v;
        const rowOff = py * w;
        for (let px = px0; px <= px1; px++) {
          const pIdx = rowOff + px;
          const T = trans[pIdx];
          if (T < 0.02) continue;
          const dx = px + 0.5 - u;
          const power = -0.5 * (invA * dx * dx + 2 * invB * dx * dy + invC * dy * dy);
          if (power < -2.0) continue;
          const alpha = Math.min(0.97, baseA * Math.exp(power));
          if (alpha < 0.02) continue;

          const weight = T * alpha;
          predR[pIdx] += weight * sr;
          predG[pIdx] += weight * sg;
          predB[pIdx] += weight * sb;
          trans[pIdx] = T * (1 - alpha);
          lastTouchOrderIdx[pIdx] = oi;
        }
      }
    }

    let inter = 0;
    let union = 0;
    let rgbErrSum = 0;
    let rgbCnt = 0;
    const dL_dR = computeGradients ? new Float32Array(totalPx) : null;
    const dL_dG = computeGradients ? new Float32Array(totalPx) : null;
    const dL_dB = computeGradients ? new Float32Array(totalPx) : null;
    const dL_dAlphaTot = computeGradients ? new Float32Array(totalPx) : null;
    const invNorm = 1 / Math.max(1, totalPx * frames.length);

    let frameLoss = 0;
    for (let p = 0; p < totalPx; p++) {
      const aPred = 1 - trans[p];
      const aTgt = tgtAlpha[p];
      const aDiff = aPred - aTgt;
      frameLoss += 0.9 * aDiff * aDiff;

      const pOn = aPred > 0.35;
      const tOn = aTgt > 0.35;
      if (pOn && tOn) inter++;
      if (pOn || tOn) union++;

      if (dL_dAlphaTot) {
        dL_dAlphaTot[p] = 2 * 0.9 * aDiff * invNorm;
      }

      if (hasRgb && aTgt >= 0.35 && aPred >= 0.25) {
        const dr = predR[p] - tgtR[p];
        const dg = predG[p] - tgtG[p];
        const db = predB[p] - tgtB[p];
        const sq = Math.sqrt(dr * dr + dg * dg + db * db + 1e-4);
        frameLoss += 1.45 * sq;
        rgbErrSum += (Math.abs(dr) + Math.abs(dg) + Math.abs(db)) / 3;
        rgbCnt++;

        if (dL_dR && dL_dG && dL_dB) {
          const wRgb = (1.45 * invNorm) / sq;
          dL_dR[p] = wRgb * dr;
          dL_dG[p] = wRgb * dg;
          dL_dB[p] = wRgb * db;
        }
      }
    }

    totalLoss += frameLoss / totalPx;
    iouSum += union > 0 ? inter / union : 0;
    if (rgbCnt > 0) {
      rgbSimSum += Math.max(0, 1 - (rgbErrSum / rgbCnt) * 2.2);
      rgbFrames++;
    }

    if (!computeGradients || !dL_dR || !dL_dG || !dL_dB || !dL_dAlphaTot) continue;

    const transFinal = trans;
    const transCur = new Float32Array(transFinal);
    const afterR = new Float32Array(totalPx);
    const afterG = new Float32Array(totalPx);
    const afterB = new Float32Array(totalPx);

    for (let oi = visCount - 1; oi >= 0; oi--) {
      const k = order[oi];
      const i = visIdx[k];
      const c4 = i * 4;
      const sr = splats.colorsRgba[c4] / 255;
      const sg = splats.colorsRgba[c4 + 1] / 255;
      const sb = splats.colorsRgba[c4 + 2] / 255;
      const baseA = visBaseA[k];
      const u = visU[k];
      const v = visV[k];
      const z = visDepth[k];
      const xCam = visXc[k];
      const yCam = visYc[k];
      const invA = visInvA[k];
      const invB = visInvB[k];
      const invC = visInvC[k];

      const px0 = Math.max(0, Math.floor(u - visRadX[k]));
      const px1 = Math.min(w - 1, Math.ceil(u + visRadX[k]));
      const py0 = Math.max(0, Math.floor(v - visRadY[k]));
      const py1 = Math.min(h - 1, Math.ceil(v + visRadY[k]));

      let gU = 0;
      let gV = 0;
      for (let py = py0; py <= py1; py++) {
        const dy = py + 0.5 - v;
        const rowOff = py * w;
        for (let px = px0; px <= px1; px++) {
          const pIdx = rowOff + px;
          if (lastTouchOrderIdx[pIdx] < oi) continue;

          const dx = px + 0.5 - u;
          const power = -0.5 * (invA * dx * dx + 2 * invB * dx * dy + invC * dy * dy);
          if (power < -2.0) continue;
          const alpha = Math.min(0.97, baseA * Math.exp(power));
          if (alpha < 0.02) continue;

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

/**
 * Refines a miniature's planar `(xM, yM, yawRad)` pose against multi-view camera frames
 * using iComMa-style differentiable Gaussian Splat photometric + silhouette inversion.
 */
export function refineSplatPoseIComMa(
  rawSplats: RawGaussianSplatBuffers,
  frames: SplatCompareFrame[],
  options: SplatPoseRefinementOptions,
): SplatPoseRefinementResult {
  const maxShiftM = options.maxShiftM ?? 0.024;
  const maxYawDeltaRad = options.maxYawDeltaRad ?? Math.PI;
  const iterations = options.iterations ?? 16;

  const prepared = prepareRoiFrames(frames, options);
  if (prepared.length === 0 || rawSplats.count === 0) {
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

  const splats = subsampleGaussianSplatBuffers(rawSplats, options.maxSplats ?? 2200);

  let bestX = options.initialX;
  let bestY = options.initialY;
  let bestYaw = normalizeAngleRad(options.initialYawRad);
  let bestEval = evaluateAndGradPose(splats, prepared, bestX, bestY, options.zM, bestYaw, false);

  // 1. Coarse yaw hypothesis sweep within allowed angular window (resolves 180 deg symmetry).
  const yawCandidates: number[] = [];
  if (maxYawDeltaRad >= Math.PI - 0.15) {
    for (let k = 0; k < 8; k++) {
      yawCandidates.push(normalizeAngleRad(options.initialYawRad + (k * Math.PI) / 4));
    }
  } else {
    for (const frac of [-1, -0.5, 0, 0.5, 1]) {
      yawCandidates.push(normalizeAngleRad(options.initialYawRad + frac * maxYawDeltaRad));
    }
  }
  for (const candYaw of yawCandidates) {
    if (Math.abs(angleDiffRad(candYaw, bestYaw)) < 0.05) continue;
    const ev = evaluateAndGradPose(
      splats,
      prepared,
      options.initialX,
      options.initialY,
      options.zM,
      candYaw,
      false,
    );
    if (ev.loss < bestEval.loss) {
      bestEval = ev;
      bestYaw = candYaw;
    }
  }

  // 2. Differentiable SE(2) Adam optimization using exact 3DGS backward gradients.
  let curX = bestX;
  let curY = bestY;
  let curYaw = bestYaw;
  let mx = 0;
  let vx = 0;
  let my = 0;
  let vy = 0;
  let mw = 0;
  let vw = 0;

  const beta1 = 0.85;
  const beta2 = 0.99;
  const eps = 1e-8;
  const lrXy = 0.0022;
  const lrYaw = 0.08;

  for (let step = 1; step <= iterations; step++) {
    const ev = evaluateAndGradPose(splats, prepared, curX, curY, options.zM, curYaw, true);
    if (ev.loss < bestEval.loss) {
      bestEval = ev;
      bestX = curX;
      bestY = curY;
      bestYaw = curYaw;
    }

    const b1 = 1 - Math.pow(beta1, step);
    const b2 = 1 - Math.pow(beta2, step);

    mx = beta1 * mx + (1 - beta1) * ev.gx;
    vx = beta2 * vx + (1 - beta2) * ev.gx * ev.gx;
    my = beta1 * my + (1 - beta1) * ev.gy;
    vy = beta2 * vy + (1 - beta2) * ev.gy * ev.gy;
    mw = beta1 * mw + (1 - beta1) * ev.gyaw;
    vw = beta2 * vw + (1 - beta2) * ev.gyaw * ev.gyaw;

    const dx = ((lrXy * (mx / b1)) / (Math.sqrt(vx / b2) + eps));
    const dy = ((lrXy * (my / b1)) / (Math.sqrt(vy / b2) + eps));
    const dw = ((lrYaw * (mw / b1)) / (Math.sqrt(vw / b2) + eps));

    curX = Math.max(options.initialX - maxShiftM, Math.min(options.initialX + maxShiftM, curX - dx));
    curY = Math.max(options.initialY - maxShiftM, Math.min(options.initialY + maxShiftM, curY - dy));

    const nextYaw = normalizeAngleRad(curYaw - dw);
    const deltaInit = angleDiffRad(nextYaw, options.initialYawRad);
    if (Math.abs(deltaInit) <= maxYawDeltaRad) {
      curYaw = nextYaw;
    }
  }

  const finalEval = evaluateAndGradPose(splats, prepared, curX, curY, options.zM, curYaw, false);
  if (finalEval.loss < bestEval.loss) {
    bestEval = finalEval;
    bestX = curX;
    bestY = curY;
    bestYaw = curYaw;
  }

  const combinedScore = 0.62 * bestEval.rgbScore + 0.38 * bestEval.iou;
  return {
    xM: bestX,
    yM: bestY,
    yawRad: bestYaw,
    photometricScore: bestEval.rgbScore,
    iouScore: bestEval.iou,
    combinedScore,
    iterations,
  };
}
