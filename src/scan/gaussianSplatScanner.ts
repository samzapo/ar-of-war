import * as THREE from 'three';
import { BoardTagSpec, CameraIntrinsics } from '../types/game';
import { projectBoardPoint } from '../vision/pnpSolver';
import {
  encodeGaussianSplatGlb,
  extractSupportPlanesFromSplatData,
  GaussianSplatModelData,
} from './gaussianSplatGlb';
import type { OrbitScanView, ScanTargetKind, ScanVolume } from './orbitScanner';
import {
  buildFastViewProjectors,
  carvePhotometricConcavities,
  computeVisualHullField,
  FastViewProjector,
  fuseDepthMapsToTsdf,
  GridSpec,
  projectFastInto,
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
  /** Maximum splats retained in final exported model (default 20000). */
  maxSplats?: number;
  /** Number of masked multi-view photometric + alpha optimization epochs (default 6). */
  optimizeEpochs?: number;
  onProgress?: (msg: string) => void;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x >= 16) return 1;
  if (x <= -16) return 0;
  return 1 / (1 + Math.exp(-x));
}

function logit(p: number): number {
  const c = clamp(p, 1e-3, 1 - 1e-3);
  return Math.log(c / (1 - c));
}

/**
 * Computes a quaternion aligning local `+Z` to `normal` (pointing outward from the scanned surface),
 * making local `(X, Y)` the tangent disk plane of a 2DGS surfel.
 */
function quaternionFromNormalZ(nx: number, ny: number, nz: number): [number, number, number, number] {
  const len = Math.hypot(nx, ny, nz);
  if (len < 1e-6) return [0, 0, 0, 1];
  const ux = nx / len;
  const uy = ny / len;
  const uz = nz / len;

  const refX = Math.abs(uz) < 0.9 ? 0 : 1;
  const refY = 0;
  const refZ = Math.abs(uz) < 0.9 ? 1 : 0;

  // t1 = normalize(cross(ref, normal))
  let t1x = refY * uz - refZ * uy;
  let t1y = refZ * ux - refX * uz;
  let t1z = refX * uy - refY * ux;
  const l1 = Math.hypot(t1x, t1y, t1z) || 1;
  t1x /= l1;
  t1y /= l1;
  t1z /= l1;

  // t2 = cross(normal, t1)
  const t2x = uy * t1z - uz * t1y;
  const t2y = uz * t1x - ux * t1z;
  const t2z = ux * t1y - uy * t1x;

  const m = new THREE.Matrix4().set(
    t1x, t2x, ux, 0,
    t1y, t2y, uy, 0,
    t1z, t2z, uz, 0,
    0, 0, 0, 1,
  );
  const q = new THREE.Quaternion().setFromRotationMatrix(m).normalize();
  return [q.x, q.y, q.z, q.w];
}

function selectOptimizationViewIndices(views: OrbitScanView[], maxViews = 10): number[] {
  if (views.length <= maxViews) return views.map((_, i) => i);
  const picked: number[] = [];
  const used = new Set<number>();
  for (let k = 0; k < maxViews; k++) {
    const idx = Math.min(views.length - 1, Math.round((k * (views.length - 1)) / (maxViews - 1)));
    if (!used.has(idx)) {
      used.add(idx);
      picked.push(idx);
    }
  }
  return picked;
}

interface DownsampledOptView {
  width: number;
  height: number;
  intrinsics: CameraIntrinsics;
  R: number[];
  t: [number, number, number];
  targetLinearRgb: Float32Array;
  targetAlpha: Float32Array;
}

function buildDownsampledOptView(
  view: OrbitScanView,
  mask: Uint8Array,
  normRgba: Uint8ClampedArray,
  volume: ScanVolume,
  targetMaxDim = 84,
): DownsampledOptView | null {
  const padR = volume.radiusM * 1.18;
  const corners: [number, number, number][] = [
    [volume.centerXM - padR, volume.centerYM - padR, volume.baseZM],
    [volume.centerXM + padR, volume.centerYM - padR, volume.baseZM],
    [volume.centerXM - padR, volume.centerYM + padR, volume.baseZM],
    [volume.centerXM + padR, volume.centerYM + padR, volume.baseZM],
    [volume.centerXM - padR, volume.centerYM - padR, volume.baseZM + volume.heightM * 1.06],
    [volume.centerXM + padR, volume.centerYM - padR, volume.baseZM + volume.heightM * 1.06],
    [volume.centerXM - padR, volume.centerYM + padR, volume.baseZM + volume.heightM * 1.06],
    [volume.centerXM + padR, volume.centerYM + padR, volume.baseZM + volume.heightM * 1.06],
  ];

  let minU = view.width;
  let maxU = 0;
  let minV = view.height;
  let maxV = 0;
  let anyInFront = false;
  for (const c of corners) {
    const p = projectBoardPoint(view.pose, view.intrinsics, c);
    if (p.zCam <= 0.03) continue;
    anyInFront = true;
    if (p.u < minU) minU = p.u;
    if (p.u > maxU) maxU = p.u;
    if (p.v < minV) minV = p.v;
    if (p.v > maxV) maxV = p.v;
  }
  if (!anyInFront) return null;

  const x0 = Math.max(0, Math.floor(minU - 6));
  const y0 = Math.max(0, Math.floor(minV - 6));
  const x1 = Math.min(view.width, Math.ceil(maxU + 6));
  const y1 = Math.min(view.height, Math.ceil(maxV + 6));
  const roiW = x1 - x0;
  const roiH = y1 - y0;
  if (roiW < 12 || roiH < 12) return null;

  const scale = Math.min(1, targetMaxDim / Math.max(roiW, roiH));
  const w = Math.max(16, Math.round(roiW * scale));
  const h = Math.max(16, Math.round(roiH * scale));

  const sxFactor = w / roiW;
  const syFactor = h / roiH;

  const intrinsics: CameraIntrinsics = {
    fx: view.intrinsics.fx * sxFactor,
    fy: view.intrinsics.fy * syFactor,
    cx: (view.intrinsics.cx - x0) * sxFactor,
    cy: (view.intrinsics.cy - y0) * syFactor,
    width: w,
    height: h,
  };

  const total = w * h;
  const targetLinearRgb = new Float32Array(total * 3);
  const targetAlpha = new Float32Array(total);
  const hasSoftAlpha = Boolean(view.alphaMask && view.alphaMask.length === view.width * view.height);

  for (let py = 0; py < h; py++) {
    const sy = clamp(Math.floor(y0 + ((py + 0.5) / h) * roiH), 0, view.height - 1);
    const sRow = sy * view.width;
    const dRow = py * w;
    for (let px = 0; px < w; px++) {
      const sx = clamp(Math.floor(x0 + ((px + 0.5) / w) * roiW), 0, view.width - 1);
      const sIdx = sRow + sx;
      const dIdx = dRow + px;
      const a = hasSoftAlpha
        ? mask[sIdx] > 0
          ? Math.max(0.5, view.alphaMask![sIdx])
          : Math.min(0.25, view.alphaMask![sIdx])
        : mask[sIdx] > 0
          ? 1
          : 0;
      targetAlpha[dIdx] = a;
      const p4 = sIdx * 4;
      const d3 = dIdx * 3;
      targetLinearRgb[d3] = srgbToLinear(normRgba[p4] / 255);
      targetLinearRgb[d3 + 1] = srgbToLinear(normRgba[p4 + 1] / 255);
      targetLinearRgb[d3 + 2] = srgbToLinear(normRgba[p4 + 2] / 255);
    }
  }

  return {
    width: w,
    height: h,
    intrinsics,
    R: view.pose.R,
    t: view.pose.t,
    targetLinearRgb,
    targetAlpha,
  };
}

function sampleViewLinearColor(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  u: number,
  v: number,
): [number, number, number] {
  const px = clamp(Math.round(u), 0, w - 1);
  const py = clamp(Math.round(v), 0, h - 1);
  const p4 = (py * w + px) * 4;
  return [
    srgbToLinear(rgba[p4] / 255),
    srgbToLinear(rgba[p4 + 1] / 255),
    srgbToLinear(rgba[p4 + 2] / 255),
  ];
}

function buildCovariancesFromScaleRot(
  count: number,
  scales: Float32Array,
  rotations: Float32Array,
): Float32Array {
  const cov = new Float32Array(count * 6);
  const q = new THREE.Quaternion();
  const s = new THREE.Vector3();
  const zero = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  const m3 = new THREE.Matrix3();
  const m3T = new THREE.Matrix3();

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const i4 = i * 4;
    q.set(rotations[i4], rotations[i4 + 1], rotations[i4 + 2], rotations[i4 + 3]).normalize();
    s.set(scales[i3], scales[i3 + 1], scales[i3 + 2]);
    mat4.compose(zero, q, s);
    m3.setFromMatrix4(mat4);
    m3T.copy(m3).transpose();
    m3.multiply(m3T);
    const e = m3.elements;
    const i6 = i * 6;
    cov[i6] = e[0];
    cov[i6 + 1] = e[3];
    cov[i6 + 2] = e[6];
    cov[i6 + 3] = e[4];
    cov[i6 + 4] = e[7];
    cov[i6 + 5] = e[8];
  }
  return cov;
}

/**
 * Masked multi-view differentiable 2DGS/3DGS optimizer over calibrated ROI crops:
 * minimizes foreground RGB Huber loss + background/alpha opacity error via analytical
 * backpropagation through EWA alpha-blended splats.
 */
function optimizeSplatsMultiView(
  centers: Float32Array,
  scales: Float32Array,
  rotations: Float32Array,
  logitOpacities: Float32Array,
  colorsLinear: Float32Array,
  count: number,
  optViews: DownsampledOptView[],
  volume: ScanVolume,
  voxelPitchM: number,
  epochs: number,
): void {
  if (count === 0 || optViews.length === 0 || epochs <= 0) return;

  const covariances = buildCovariancesFromScaleRot(count, scales, rotations);

  // Gradients accumulated across views per epoch (mini-batch gradient descent with Adam).
  const gradPos = new Float32Array(count * 3);
  const gradCol = new Float32Array(count * 3);
  const gradLogit = new Float32Array(count);

  const mPos = new Float32Array(count * 3);
  const vPos = new Float32Array(count * 3);
  const mCol = new Float32Array(count * 3);
  const vCol = new Float32Array(count * 3);
  const mLog = new Float32Array(count);
  const vLog = new Float32Array(count);

  const visIdx = new Int32Array(count);
  const visDepth = new Float32Array(count);
  const visXcam = new Float32Array(count);
  const visYcam = new Float32Array(count);
  const visU = new Float32Array(count);
  const visV = new Float32Array(count);
  const visInvA = new Float32Array(count);
  const visInvB = new Float32Array(count);
  const visInvC = new Float32Array(count);
  const visBaseA = new Float32Array(count);
  const visSigOp = new Float32Array(count);
  const visRadX = new Uint16Array(count);
  const visRadY = new Uint16Array(count);

  const minBoundX = volume.centerXM - volume.radiusM * 1.05;
  const maxBoundX = volume.centerXM + volume.radiusM * 1.05;
  const minBoundY = volume.centerYM - volume.radiusM * 1.05;
  const maxBoundY = volume.centerYM + volume.radiusM * 1.05;
  const minBoundZ = volume.baseZM;
  const maxBoundZ = volume.baseZM + volume.heightM * 1.05;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const lrCol = 0.055;
  const lrLogit = 0.14;
  const lrPos = Math.min(0.0012, voxelPitchM * 0.16);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    gradPos.fill(0);
    gradCol.fill(0);
    gradLogit.fill(0);

    for (const ov of optViews) {
      const { width: w, height: h, intrinsics, R, t, targetLinearRgb, targetAlpha } = ov;
      const { fx, fy, cx, cy } = intrinsics;
      const totalPx = w * h;

      let visCount = 0;
      for (let i = 0; i < count; i++) {
        const sigOp = sigmoid(logitOpacities[i]);
        if (sigOp < 0.03) continue;

        const i3 = i * 3;
        const px = centers[i3];
        const py = centers[i3 + 1];
        const pz = centers[i3 + 2];

        const x = R[0] * px + R[1] * py + R[2] * pz + t[0];
        const y = R[3] * px + R[4] * py + R[5] * pz + t[1];
        const z = R[6] * px + R[7] * py + R[8] * pz + t[2];
        if (z <= 0.02) continue;

        const invZ = 1 / z;
        const u = fx * x * invZ + cx;
        const v = fy * y * invZ + cy;
        if (u < -40 || u >= w + 40 || v < -40 || v >= h + 40) continue;

        const o6 = i * 6;
        const c00 = covariances[o6];
        const c01 = covariances[o6 + 1];
        const c02 = covariances[o6 + 2];
        const c11 = covariances[o6 + 3];
        const c12 = covariances[o6 + 4];
        const c22 = covariances[o6 + 5];

        const t00 = R[0] * c00 + R[1] * c01 + R[2] * c02;
        const t01 = R[0] * c01 + R[1] * c11 + R[2] * c12;
        const t02 = R[0] * c02 + R[1] * c12 + R[2] * c22;
        const t10 = R[3] * c00 + R[4] * c01 + R[5] * c02;
        const t11 = R[3] * c01 + R[4] * c11 + R[5] * c12;
        const t12 = R[3] * c02 + R[4] * c12 + R[5] * c22;
        const t20 = R[6] * c00 + R[7] * c01 + R[8] * c02;
        const t21 = R[6] * c01 + R[7] * c11 + R[8] * c12;
        const t22 = R[6] * c02 + R[7] * c12 + R[8] * c22;

        const s00 = t00 * R[0] + t01 * R[1] + t02 * R[2];
        const s01 = t00 * R[3] + t01 * R[4] + t02 * R[5];
        const s02 = t00 * R[6] + t01 * R[7] + t02 * R[8];
        const s11 = t10 * R[3] + t11 * R[4] + t12 * R[5];
        const s12 = t10 * R[6] + t11 * R[7] + t12 * R[8];
        const s22 = t20 * R[6] + t21 * R[7] + t22 * R[8];

        const invZ2 = invZ * invZ;
        const j00 = fx * invZ;
        const j02 = -fx * x * invZ2;
        const j11 = fy * invZ;
        const j12 = -fy * y * invZ2;

        const aBase = j00 * j00 * s00 + 2 * j00 * j02 * s02 + j02 * j02 * s22;
        const b = j00 * j11 * s01 + j00 * j12 * s02 + j02 * j11 * s12 + j02 * j12 * s22;
        const cBase = j11 * j11 * s11 + 2 * j11 * j12 * s12 + j12 * j12 * s22;

        const a = aBase + 0.3;
        const c = cBase + 0.3;
        const det = a * c - b * b;
        if (det <= 1e-8) continue;

        const alphaScale = Math.sqrt(Math.max(0, aBase * cBase - b * b) / det);
        const baseA = sigOp * Math.max(0.4, alphaScale);
        if (baseA < 0.02) continue;

        const radX = Math.min(28, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.0 * a)))));
        const radY = Math.min(28, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.0 * c)))));
        if (u + radX < 0 || u - radX >= w || v + radY < 0 || v - radY >= h) continue;

        const invDet = 1 / det;
        visIdx[visCount] = i;
        visDepth[visCount] = z;
        visXcam[visCount] = x;
        visYcam[visCount] = y;
        visU[visCount] = u;
        visV[visCount] = v;
        visInvA[visCount] = c * invDet;
        visInvB[visCount] = -b * invDet;
        visInvC[visCount] = a * invDet;
        visBaseA[visCount] = baseA;
        visSigOp[visCount] = sigOp;
        visRadX[visCount] = radX;
        visRadY[visCount] = radY;
        visCount++;
      }

      if (visCount === 0) continue;

      const order = new Int32Array(visCount);
      for (let i = 0; i < visCount; i++) order[i] = i;
      order.sort((a, b) => visDepth[a] - visDepth[b]);

      const predR = new Float32Array(totalPx);
      const predG = new Float32Array(totalPx);
      const predB = new Float32Array(totalPx);
      const trans = new Float32Array(totalPx).fill(1);
      // Track last splat index touching each pixel so backward sweep can match exact T_final.
      const lastTouchOrderIdx = new Int32Array(totalPx).fill(-1);

      for (let oi = 0; oi < visCount; oi++) {
        const k = order[oi];
        const i = visIdx[k];
        const c3 = i * 3;
        const sr = colorsLinear[c3];
        const sg = colorsLinear[c3 + 1];
        const sb = colorsLinear[c3 + 2];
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
            if (power < -2.1) continue;

            const alpha = Math.min(0.97, baseA * Math.exp(power));
            if (alpha < 0.015) continue;

            const weight = T * alpha;
            predR[pIdx] += weight * sr;
            predG[pIdx] += weight * sg;
            predB[pIdx] += weight * sb;
            trans[pIdx] = T * (1 - alpha);
            lastTouchOrderIdx[pIdx] = oi;
          }
        }
      }

      // Compute pixel-level loss derivatives dL/dC and dL/dAlpha.
      const dL_dR = new Float32Array(totalPx);
      const dL_dG = new Float32Array(totalPx);
      const dL_dB = new Float32Array(totalPx);
      const dL_dAlphaTot = new Float32Array(totalPx);
      const invNorm = 1 / Math.max(1, totalPx * optViews.length * 0.25);

      for (let p = 0; p < totalPx; p++) {
        const aPred = 1 - trans[p];
        const aTgt = targetAlpha[p];
        const aErr = aPred - aTgt;
        const aWeight = aTgt < 0.15 ? 2.4 : 0.9;
        dL_dAlphaTot[p] = 2 * aWeight * aErr * invNorm;

        if (aTgt >= 0.25) {
          const p3 = p * 3;
          const dr = predR[p] - targetLinearRgb[p3];
          const dg = predG[p] - targetLinearRgb[p3 + 1];
          const db = predB[p] - targetLinearRgb[p3 + 2];
          // Smooth Charbonnier gradient for robustness to slight specular glare shifts.
          const rgbW = aTgt * 1.8 * invNorm;
          dL_dR[p] = rgbW * (dr / Math.sqrt(dr * dr + 1e-4));
          dL_dG[p] = rgbW * (dg / Math.sqrt(dg * dg + 1e-4));
          dL_dB[p] = rgbW * (db / Math.sqrt(db * db + 1e-4));
        }
      }

      const transFinal = trans;
      const transCur = new Float32Array(transFinal);
      const afterR = new Float32Array(totalPx);
      const afterG = new Float32Array(totalPx);
      const afterB = new Float32Array(totalPx);

      // Single backward pass over sorted splats: exact 3DGS gradient accumulation.
      for (let oi = visCount - 1; oi >= 0; oi--) {
        const k = order[oi];
        const i = visIdx[k];
        const c3 = i * 3;
        const sr = colorsLinear[c3];
        const sg = colorsLinear[c3 + 1];
        const sb = colorsLinear[c3 + 2];
        const baseA = visBaseA[k];
        const sigOp = visSigOp[k];
        const u = visU[k];
        const v = visV[k];
        const z = visDepth[k];
        const xCam = visXcam[k];
        const yCam = visYcam[k];
        const invA = visInvA[k];
        const invB = visInvB[k];
        const invC = visInvC[k];

        const px0 = Math.max(0, Math.floor(u - visRadX[k]));
        const px1 = Math.min(w - 1, Math.ceil(u + visRadX[k]));
        const py0 = Math.max(0, Math.floor(v - visRadY[k]));
        const py1 = Math.min(h - 1, Math.ceil(v + visRadY[k]));

        let gR = 0;
        let gG = 0;
        let gB = 0;
        let gLogit = 0;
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
            if (power < -2.1) continue;

            const alpha = Math.min(0.97, baseA * Math.exp(power));
            if (alpha < 0.015) continue;

            const oneMinusAlpha = 1 - alpha;
            const Tbefore = transCur[pIdx] / Math.max(0.03, oneMinusAlpha);
            transCur[pIdx] = Tbefore;

            const weight = Tbefore * alpha;
            const lrGrad = dL_dR[pIdx];
            const lgGrad = dL_dG[pIdx];
            const lbGrad = dL_dB[pIdx];

            gR += weight * lrGrad;
            gG += weight * lgGrad;
            gB += weight * lbGrad;

            const dAlphaFromColor =
              Tbefore *
              (lrGrad * (sr - afterR[pIdx]) +
                lgGrad * (sg - afterG[pIdx]) +
                lbGrad * (sb - afterB[pIdx]));
            const dAlphaFromMask = dL_dAlphaTot[pIdx] * (transFinal[pIdx] / Math.max(0.03, oneMinusAlpha));
            const dAlpha = dAlphaFromColor + dAlphaFromMask;

            gLogit += dAlpha * alpha * (1 - sigOp);
            // d(power)/d(u) = invA*dx + invB*dy, d(power)/d(v) = invB*dx + invC*dy
            gU += dAlpha * alpha * (invA * dx + invB * dy);
            gV += dAlpha * alpha * (invB * dx + invC * dy);

            afterR[pIdx] = alpha * sr + oneMinusAlpha * afterR[pIdx];
            afterG[pIdx] = alpha * sg + oneMinusAlpha * afterG[pIdx];
            afterB[pIdx] = alpha * sb + oneMinusAlpha * afterB[pIdx];
          }
        }

        gradCol[c3] += gR;
        gradCol[c3 + 1] += gG;
        gradCol[c3 + 2] += gB;
        gradLogit[i] += gLogit;

        // Chain dL/du, dL/dv -> camera XYZ -> world/object XYZ via R^T.
        const invZ = 1 / z;
        const invZ2 = invZ * invZ;
        const gXc = gU * (fx * invZ);
        const gYc = gV * (fy * invZ);
        const gZc = -gU * fx * xCam * invZ2 - gV * fy * yCam * invZ2;

        gradPos[c3] += R[0] * gXc + R[3] * gYc + R[6] * gZc;
        gradPos[c3 + 1] += R[1] * gXc + R[4] * gYc + R[7] * gZc;
        gradPos[c3 + 2] += R[2] * gXc + R[5] * gYc + R[8] * gZc;
      }
    }

    // Adam update pass.
    const b1Corr = 1 - Math.pow(beta1, epoch);
    const b2Corr = 1 - Math.pow(beta2, epoch);
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      for (let c = 0; c < 3; c++) {
        const idx = i3 + c;
        const gc = gradCol[idx];
        mCol[idx] = beta1 * mCol[idx] + (1 - beta1) * gc;
        vCol[idx] = beta2 * vCol[idx] + (1 - beta2) * gc * gc;
        const mcHat = mCol[idx] / b1Corr;
        const vcHat = vCol[idx] / b2Corr;
        colorsLinear[idx] = clamp(colorsLinear[idx] - (lrCol * mcHat) / (Math.sqrt(vcHat) + eps), 0, 1);

        const gp = gradPos[idx];
        mPos[idx] = beta1 * mPos[idx] + (1 - beta1) * gp;
        vPos[idx] = beta2 * vPos[idx] + (1 - beta2) * gp * gp;
        const mpHat = mPos[idx] / b1Corr;
        const vpHat = vPos[idx] / b2Corr;
        const stepP = clamp((lrPos * mpHat) / (Math.sqrt(vpHat) + eps), -voxelPitchM * 0.4, voxelPitchM * 0.4);
        centers[idx] -= stepP;
      }
      centers[i3] = clamp(centers[i3], minBoundX, maxBoundX);
      centers[i3 + 1] = clamp(centers[i3 + 1], minBoundY, maxBoundY);
      centers[i3 + 2] = clamp(centers[i3 + 2], minBoundZ, maxBoundZ);

      const gl = gradLogit[i];
      mLog[i] = beta1 * mLog[i] + (1 - beta1) * gl;
      vLog[i] = beta2 * vLog[i] + (1 - beta2) * gl * gl;
      const mlHat = mLog[i] / b1Corr;
      const vlHat = vLog[i] / b2Corr;
      logitOpacities[i] = clamp(logitOpacities[i] - (lrLogit * mlHat) / (Math.sqrt(vlHat) + eps), -4.5, 4.5);
    }
  }
}

/**
 * Reconstructs a crisp metric 2DGS / 3DGS model (`GaussianSplatModelData`) from calibrated
 * multi-view coaster/orbit captures using metric depth + photometric visual hull initialization
 * followed by masked differentiable EWA Gaussian optimization.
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
  const hasDepth = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length >= 3;
  const nx = options.gridXY ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 88 : 64);
  const ny = nx;
  const nz = options.gridZ ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 96 : 72);

  const defaultConsensus =
    views.length >= 11 ? 0.89 : views.length >= 9 ? 0.85 : views.length >= 7 ? 0.81 : 0.78;
  const consensusThreshold = options.consensusThreshold ?? defaultConsensus;

  const masks = options.precomputedMasks;
  if (!masks || masks.length !== views.length) {
    throw new Error('Gaussian Splat reconstruction requires foreground masks for all views.');
  }
  const normRgbas =
    options.normalizedRgbas && options.normalizedRgbas.length === views.length
      ? options.normalizedRgbas
      : views.map((v) => v.rgba);

  const projectors: FastViewProjector[] = buildFastViewProjectors(views);

  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  const zStart = volume.baseZM + 0.0012;

  const grid: GridSpec = { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart };

  const activeDepthCount = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length;
  const carved =
    activeDepthCount >= 3
      ? fuseDepthMapsToTsdf(views, projectors, masks, volume, grid, consensusThreshold)
      : (() => {
          const vh = computeVisualHullField(views, projectors, masks, volume, grid, consensusThreshold);
          if (options.usePhotometricCarving !== false && views.length >= 4 && vh.occupiedVoxels >= 28) {
            return carvePhotometricConcavities(vh, views, projectors, masks, normRgbas, grid);
          }
          return { ...vh, mode: 'visual-hull' as const, carvedConcavityVoxels: 0 };
        })();

  if (carved.occupiedVoxels < 10) {
    throw new Error(
      'Could not isolate the model inside the fiducial ring. Keep the coaster flat, avoid overlapping the tags, and ensure good lighting.',
    );
  }

  const field = carved.field;
  const thr = carved.effectiveThreshold;
  const slice = px * py;
  const voxelPitch = Math.cbrt(dx * dy * dz);

  // 1. Collect oriented surface boundary surfels directly from the multi-view field.
  interface RawSurfel {
    x: number;
    y: number;
    z: number;
    nx: number;
    ny: number;
    nz: number;
    r: number;
    g: number;
    b: number;
  }
  const surfels: RawSurfel[] = [];
  const uvOut = new Float64Array(3);

  for (let iz = 1; iz < pz - 1; iz++) {
    const wz = zStart + (iz - 1) * dz;
    for (let iy = 1; iy < py - 1; iy++) {
      const wy = yStart + (iy - 1) * dy;
      const rowOff = iz * slice + iy * px;
      for (let ix = 1; ix < px - 1; ix++) {
        const idx = rowOff + ix;
        if (field[idx] < thr) continue;

        const isBoundary =
          field[idx - 1] < thr ||
          field[idx + 1] < thr ||
          field[idx - px] < thr ||
          field[idx + px] < thr ||
          field[idx - slice] < thr ||
          field[idx + slice] < thr;
        if (!isBoundary) continue;

        const wx = xStart + (ix - 1) * dx;
        // Estimate outward normal from field finite differences (field increases inward).
        let gx = field[idx - 1] - field[idx + 1];
        let gy = field[idx - px] - field[idx + px];
        let gz = field[idx - slice] - field[idx + slice];
        const gLen = Math.hypot(gx, gy, gz);
        if (gLen > 1e-6) {
          gx /= gLen;
          gy /= gLen;
          gz /= gLen;
        } else {
          gx = 0;
          gy = 0;
          gz = 1;
        }

        // Sample color from top-2 best-aligned foreground views.
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let wSum = 0;
        for (let vi = 0; vi < views.length; vi++) {
          const p = projectors[vi];
          projectFastInto(p, wx, wy, wz, uvOut);
          const u = uvOut[0];
          const v = uvOut[1];
          const zCam = uvOut[2];
          if (zCam <= 0.03 || u < 1 || u >= p.width - 1 || v < 1 || v >= p.height - 1) continue;

          const pxI = clamp(Math.round(u), 0, p.width - 1);
          const pyI = clamp(Math.round(v), 0, p.height - 1);
          if (masks[vi][pyI * p.width + pxI] === 0) continue;

          let align = -(
            gx * (wx - p.camX) +
            gy * (wy - p.camY) +
            gz * (wz - p.camZ)
          );
          const camDist = Math.hypot(wx - p.camX, wy - p.camY, wz - p.camZ) || 1;
          align /= camDist;
          if (align <= 0.05) continue;

          const dm = views[vi].depthMap;
          if (dm && dm.length === p.width * p.height) {
            const obsZ = dm[pyI * p.width + pxI];
            if (obsZ > 0.04 && zCam > obsZ + Math.max(0.012, voxelPitch * 3.5)) continue;
          }

          const w = align * align;
          const [lr, lg, lb] = sampleViewLinearColor(normRgbas[vi], p.width, p.height, u, v);
          rSum += lr * w;
          gSum += lg * w;
          bSum += lb * w;
          wSum += w;
        }

        if (wSum <= 1e-6) {
          // Fallback sample if grazing views only
          for (let vi = 0; vi < views.length; vi++) {
            const p = projectors[vi];
            projectFastInto(p, wx, wy, wz, uvOut);
            if (uvOut[2] <= 0.03) continue;
            const pxI = Math.round(uvOut[0]);
            const pyI = Math.round(uvOut[1]);
            if (pxI < 0 || pxI >= p.width || pyI < 0 || pyI >= p.height) continue;
            if (masks[vi][pyI * p.width + pxI] === 0) continue;
            const [lr, lg, lb] = sampleViewLinearColor(normRgbas[vi], p.width, p.height, uvOut[0], uvOut[1]);
            rSum += lr;
            gSum += lg;
            bSum += lb;
            wSum += 1;
          }
        }

        if (wSum > 1e-6) {
          surfels.push({
            x: wx,
            y: wy,
            z: wz,
            nx: gx,
            ny: gy,
            nz: gz,
            r: rSum / wSum,
            g: gSum / wSum,
            b: bSum / wSum,
          });
        }
      }
    }
  }

  if (surfels.length < 8) {
    throw new Error('Gaussian Splat surface initialization produced too few visible surfels.');
  }

  const maxSplats = options.maxSplats ?? (kind === 'terrain' ? 22000 : 18000);
  const stride = surfels.length > maxSplats ? surfels.length / maxSplats : 1;
  const initCount = Math.min(surfels.length, maxSplats);
  const scaleBoost = stride > 1 ? Math.sqrt(stride) : 1;

  const centers = new Float32Array(initCount * 3);
  const scales = new Float32Array(initCount * 3);
  const rotations = new Float32Array(initCount * 4);
  const logitOpacities = new Float32Array(initCount);
  const colorsLinear = new Float32Array(initCount * 3);

  const tangentScale = Math.max(0.0008, voxelPitch * 1.18 * scaleBoost);
  const normalScale = Math.max(0.00035, voxelPitch * 0.42 * scaleBoost);
  const initLogit = logit(0.86);

  for (let i = 0; i < initCount; i++) {
    const s = surfels[Math.min(surfels.length - 1, Math.floor(i * stride))];
    const i3 = i * 3;
    const i4 = i * 4;
    centers[i3] = s.x;
    centers[i3 + 1] = s.y;
    centers[i3 + 2] = s.z;
    scales[i3] = tangentScale;
    scales[i3 + 1] = tangentScale;
    scales[i3 + 2] = normalScale;
    const [qx, qy, qz, qw] = quaternionFromNormalZ(s.nx, s.ny, s.nz);
    rotations[i4] = qx;
    rotations[i4 + 1] = qy;
    rotations[i4 + 2] = qz;
    rotations[i4 + 3] = qw;
    logitOpacities[i] = initLogit;
    colorsLinear[i3] = clamp(s.r, 0, 1);
    colorsLinear[i3 + 1] = clamp(s.g, 0, 1);
    colorsLinear[i3 + 2] = clamp(s.b, 0, 1);
  }

  // 2. Masked Multi-View Differentiable 2DGS Photometric + Alpha Optimization.
  const optViewIndices = selectOptimizationViewIndices(views, 10);
  const optViews: DownsampledOptView[] = [];
  for (const vi of optViewIndices) {
    const ov = buildDownsampledOptView(views[vi], masks[vi], normRgbas[vi], volume, 84);
    if (ov) optViews.push(ov);
  }
  const epochs = options.optimizeEpochs ?? (initCount > 14000 ? 4 : 6);
  options.onProgress?.(`Optimizing ${initCount} 2DGS surfels across ${optViews.length} masked views...`);
  optimizeSplatsMultiView(
    centers,
    scales,
    rotations,
    logitOpacities,
    colorsLinear,
    initCount,
    optViews,
    volume,
    voxelPitch,
    epochs,
  );

  // 3. Prune transparent floaters (< 0.1 opacity) and tight-crop centered at XY=0, Zmin=0.
  const keepIndices: number[] = [];
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < initCount; i++) {
    const op = sigmoid(logitOpacities[i]);
    if (op < 0.1) continue;
    const i3 = i * 3;
    const x = centers[i3];
    const y = centers[i3 + 1];
    const z = centers[i3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    keepIndices.push(i);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  if (keepIndices.length < 8) {
    // Safety fallback: keep all initial surfels if pruning was too aggressive on sparse inputs.
    keepIndices.length = 0;
    minX = minY = minZ = Infinity;
    maxX = maxY = maxZ = -Infinity;
    for (let i = 0; i < initCount; i++) {
      keepIndices.push(i);
      const i3 = i * 3;
      minX = Math.min(minX, centers[i3]);
      maxX = Math.max(maxX, centers[i3]);
      minY = Math.min(minY, centers[i3 + 1]);
      maxY = Math.max(maxY, centers[i3 + 1]);
      minZ = Math.min(minZ, centers[i3 + 2]);
      maxZ = Math.max(maxZ, centers[i3 + 2]);
    }
  }

  const finalCount = keepIndices.length;
  const cxObj = 0.5 * (minX + maxX);
  const cyObj = 0.5 * (minY + maxY);

  const outCenters = new Float32Array(finalCount * 3);
  const outScales = new Float32Array(finalCount * 3);
  const outRotations = new Float32Array(finalCount * 4);
  const outOpacities = new Float32Array(finalCount);
  const outColorsLinear = new Float32Array(finalCount * 3);

  for (let k = 0; k < finalCount; k++) {
    const src = keepIndices[k];
    const s3 = src * 3;
    const s4 = src * 4;
    const d3 = k * 3;
    const d4 = k * 4;

    outCenters[d3] = centers[s3] - cxObj;
    outCenters[d3 + 1] = centers[s3 + 1] - cyObj;
    outCenters[d3 + 2] = centers[s3 + 2] - minZ;

    outScales[d3] = scales[s3];
    outScales[d3 + 1] = scales[s3 + 1];
    outScales[d3 + 2] = scales[s3 + 2];

    outRotations[d4] = rotations[s4];
    outRotations[d4 + 1] = rotations[s4 + 1];
    outRotations[d4 + 2] = rotations[s4 + 2];
    outRotations[d4 + 3] = rotations[s4 + 3];

    outOpacities[k] = Math.max(0.12, sigmoid(logitOpacities[src]));

    outColorsLinear[d3] = colorsLinear[s3];
    outColorsLinear[d3 + 1] = colorsLinear[s3 + 1];
    outColorsLinear[d3 + 2] = colorsLinear[s3 + 2];
  }

  return {
    count: finalCount,
    centers: outCenters,
    scales: outScales,
    rotations: outRotations,
    opacities: outOpacities,
    colorsLinear: outColorsLinear,
    sizeM: [
      Math.max(0.004, maxX - minX),
      Math.max(0.004, maxY - minY),
      Math.max(0.004, maxZ - minZ),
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
