import * as THREE from 'three';
import { BoardCameraPose, CameraIntrinsics } from '../types/game';

/**
 * Compact object-local Z-up Gaussian Splat buffers extracted from one or more
 * `GaussianSplat` nodes in a parsed Three.js board object.
 */
export interface RawGaussianSplatBuffers {
  count: number;
  /** Interleaved XYZ centers in Board Z-up meters, length = count * 3. */
  centers: Float32Array;
  /** Upper-triangle 3x3 symmetric covariances [c00, c01, c02, c11, c12, c22], length = count * 6. */
  covariances: Float32Array;
  /** Interleaved linear RGBA bytes [0..255], length = count * 4. */
  colorsRgba: Uint8ClampedArray;
}

export interface RasterizeSplatOptions {
  width: number;
  height: number;
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  /** Optional object placement transform in board coordinates (default origin, yaw 0). */
  objectPose?: { xM: number; yM: number; zM: number; yawRad: number };
  /** Optional background fill [r, g, b, a] in [0..255] when no initial buffer is supplied. */
  backgroundRgba?: [number, number, number, number];
  /** Optional pre-existing RGBA buffer to composite over (e.g., base cylinder or procedural mesh). */
  initialRgba?: Uint8ClampedArray;
  /** Optional pre-existing metric depth buffer (0 or Infinity = background). */
  initialDepthM?: Float32Array;
  /** Value indicating no surface in `initialDepthM` / output background (0 or Infinity). */
  backgroundDepthM?: number;
  /** Output sRGB color bytes (default true, matching HTMLCanvas & camera RGB frames). */
  outputSrgb?: boolean;
  /** Optional pixel bounding rectangle [x0, x1), [y0, y1) to restrict rasterization. */
  roi?: { x0: number; y0: number; x1: number; y1: number };
  /** Optional maximum splat budget (subsamples highest-opacity/largest splats uniformly if exceeded). */
  maxSplats?: number;
}

export interface RasterizedSplatOutput {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  alphaMask: Float32Array;
  depthM: Float32Array;
}

const LINEAR_TO_SRGB_LUT = (() => {
  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i++) {
    const lin = i / 255;
    const srgb = lin <= 0.0031308 ? lin * 12.92 : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
    lut[i] = Math.max(0, Math.min(255, Math.round(srgb * 255)));
  }
  return lut;
})();

const SRGB_TO_LINEAR_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    lut[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

export function hasGaussianSplatChild(root: THREE.Object3D): boolean {
  let found = false;
  root.traverse((obj) => {
    if (!found && (obj as unknown as { isGaussianSplat?: boolean }).isGaussianSplat) {
      found = true;
    }
  });
  return found;
}

/**
 * Extracts world-transformed Gaussian Splat buffers from a Three.js object hierarchy
 * (typically a cached GLB wrapper already aligned to Board Z-up coordinates).
 */
export function extractGaussianSplatBuffersFromObject(root: THREE.Object3D): RawGaussianSplatBuffers | null {
  root.updateMatrixWorld(true);
  const splatNodes: Array<{
    matrixWorld: THREE.Matrix4;
    pos: THREE.BufferAttribute;
    cov: THREE.BufferAttribute;
    col: THREE.BufferAttribute;
  }> = [];
  let totalCount = 0;

  root.traverse((obj) => {
    const gObj = obj as unknown as {
      isGaussianSplat?: boolean;
      splatGeometry?: THREE.BufferGeometry;
    };
    if (!gObj.isGaussianSplat || !gObj.splatGeometry) return;
    const pos = gObj.splatGeometry.getAttribute('position') as THREE.BufferAttribute | undefined;
    const cov = gObj.splatGeometry.getAttribute('covariance') as THREE.BufferAttribute | undefined;
    const col = gObj.splatGeometry.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (!pos || !cov || !col || pos.count <= 0) return;
    splatNodes.push({ matrixWorld: obj.matrixWorld, pos, cov, col });
    totalCount += pos.count;
  });

  if (totalCount === 0) return null;

  const centers = new Float32Array(totalCount * 3);
  const covariances = new Float32Array(totalCount * 6);
  const colorsRgba = new Uint8ClampedArray(totalCount * 4);
  const tmpPt = new THREE.Vector3();

  let writeIdx = 0;
  for (const node of splatNodes) {
    const e = node.matrixWorld.elements;
    // Upper-left 3x3 linear matrix A (row-major extraction from column-major Three.js elements).
    const a00 = e[0];
    const a01 = e[4];
    const a02 = e[8];
    const a10 = e[1];
    const a11 = e[5];
    const a12 = e[9];
    const a20 = e[2];
    const a21 = e[6];
    const a22 = e[10];

    const n = node.pos.count;
    for (let i = 0; i < n; i++) {
      tmpPt.set(node.pos.getX(i), node.pos.getY(i), node.pos.getZ(i)).applyMatrix4(node.matrixWorld);
      const o3 = writeIdx * 3;
      centers[o3] = tmpPt.x;
      centers[o3 + 1] = tmpPt.y;
      centers[o3 + 2] = tmpPt.z;

      const c00 = node.cov.getComponent(i, 0);
      const c01 = node.cov.getComponent(i, 1);
      const c02 = node.cov.getComponent(i, 2);
      const c11 = node.cov.getComponent(i, 3);
      const c12 = node.cov.getComponent(i, 4);
      const c22 = node.cov.getComponent(i, 5);

      // Compute A * Sigma * A^T
      const b00 = a00 * c00 + a01 * c01 + a02 * c02;
      const b01 = a00 * c01 + a01 * c11 + a02 * c12;
      const b02 = a00 * c02 + a01 * c12 + a02 * c22;

      const b10 = a10 * c00 + a11 * c01 + a12 * c02;
      const b11 = a10 * c01 + a11 * c11 + a12 * c12;
      const b12 = a10 * c02 + a11 * c12 + a12 * c22;

      const b20 = a20 * c00 + a21 * c01 + a22 * c02;
      const b21 = a20 * c01 + a21 * c11 + a22 * c12;
      const b22 = a20 * c02 + a21 * c12 + a22 * c22;

      const o6 = writeIdx * 6;
      covariances[o6] = b00 * a00 + b01 * a01 + b02 * a02;
      covariances[o6 + 1] = b00 * a10 + b01 * a11 + b02 * a12;
      covariances[o6 + 2] = b00 * a20 + b01 * a21 + b02 * a22;
      covariances[o6 + 3] = b10 * a10 + b11 * a11 + b12 * a12;
      covariances[o6 + 4] = b10 * a20 + b11 * a21 + b12 * a22;
      covariances[o6 + 5] = b20 * a20 + b21 * a21 + b22 * a22;

      const o4 = writeIdx * 4;
      const srcCol = node.col.array;
      colorsRgba[o4] = srcCol[i * 4];
      colorsRgba[o4 + 1] = srcCol[i * 4 + 1];
      colorsRgba[o4 + 2] = srcCol[i * 4 + 2];
      colorsRgba[o4 + 3] = srcCol[i * 4 + 3];

      writeIdx++;
    }
  }

  return { count: totalCount, centers, covariances, colorsRgba };
}

/**
 * Downsamples `RawGaussianSplatBuffers` deterministically to at most `maxCount` splats
 * (scaling covariance areas proportionally so visual coverage stays continuous).
 */
export function subsampleGaussianSplatBuffers(
  src: RawGaussianSplatBuffers,
  maxCount: number,
): RawGaussianSplatBuffers {
  if (src.count <= maxCount || maxCount <= 0) return src;
  const step = src.count / maxCount;
  // Slightly widen covariance variance to keep smooth hole-free coverage when subsampling.
  const covScale = Math.min(2.4, Math.sqrt(step));

  const outCount = Math.min(src.count, maxCount);
  const centers = new Float32Array(outCount * 3);
  const covariances = new Float32Array(outCount * 6);
  const colorsRgba = new Uint8ClampedArray(outCount * 4);

  for (let i = 0; i < outCount; i++) {
    const si = Math.min(src.count - 1, Math.floor(i * step));
    const s3 = si * 3;
    const d3 = i * 3;
    centers[d3] = src.centers[s3];
    centers[d3 + 1] = src.centers[s3 + 1];
    centers[d3 + 2] = src.centers[s3 + 2];

    const s6 = si * 6;
    const d6 = i * 6;
    for (let k = 0; k < 6; k++) {
      covariances[d6 + k] = src.covariances[s6 + k] * covScale;
    }

    const s4 = si * 4;
    const d4 = i * 4;
    colorsRgba[d4] = src.colorsRgba[s4];
    colorsRgba[d4 + 1] = src.colorsRgba[s4 + 1];
    colorsRgba[d4 + 2] = src.colorsRgba[s4 + 2];
    colorsRgba[d4 + 3] = src.colorsRgba[s4 + 3];
  }

  return { count: outCount, centers, covariances, colorsRgba };
}

/**
 * Analytical EWA 3D Gaussian Splat rasterizer returning top-down RGBA, soft foreground
 * `alphaMask`, and expected metric camera-space depth (`E[z]`) composited against optional
 * existing mesh color/depth buffers.
 */
export function rasterizeGaussianSplatBuffers(
  rawBuffers: RawGaussianSplatBuffers,
  options: RasterizeSplatOptions,
): RasterizedSplatOutput {
  const { width, height, pose, intrinsics } = options;
  const totalPx = width * height;
  const bgDepth = options.backgroundDepthM ?? 0;

  const buffers =
    options.maxSplats && rawBuffers.count > options.maxSplats
      ? subsampleGaussianSplatBuffers(rawBuffers, options.maxSplats)
      : rawBuffers;

  const rgba = options.initialRgba
    ? new Uint8ClampedArray(options.initialRgba)
    : new Uint8ClampedArray(totalPx * 4);
  const depthM = options.initialDepthM
    ? new Float32Array(options.initialDepthM)
    : new Float32Array(totalPx);
  const alphaMask = new Float32Array(totalPx);

  if (!options.initialRgba && options.backgroundRgba) {
    const [br, bg, bb, ba] = options.backgroundRgba;
    for (let i = 0; i < totalPx; i++) {
      const p4 = i * 4;
      rgba[p4] = br;
      rgba[p4 + 1] = bg;
      rgba[p4 + 2] = bb;
      rgba[p4 + 3] = ba;
    }
  }
  if (!options.initialDepthM) {
    depthM.fill(bgDepth);
  } else {
    for (let i = 0; i < totalPx; i++) {
      const d = depthM[i];
      if (d > 0 && Number.isFinite(d)) alphaMask[i] = 1;
    }
  }

  const roiX0 = Math.max(0, options.roi ? Math.floor(options.roi.x0) : 0);
  const roiY0 = Math.max(0, options.roi ? Math.floor(options.roi.y0) : 0);
  const roiX1 = Math.min(width, options.roi ? Math.ceil(options.roi.x1) : width);
  const roiY1 = Math.min(height, options.roi ? Math.ceil(options.roi.y1) : height);
  if (roiX1 <= roiX0 || roiY1 <= roiY0 || buffers.count === 0) {
    return { width, height, rgba, alphaMask, depthM };
  }

  const objPose = options.objectPose;
  const cosY = objPose ? Math.cos(objPose.yawRad) : 1;
  const sinY = objPose ? Math.sin(objPose.yawRad) : 0;
  const ox = objPose ? objPose.xM : 0;
  const oy = objPose ? objPose.yM : 0;
  const oz = objPose ? objPose.zM : 0;

  const R = pose.R;
  const t = pose.t;
  // Combined rotation M = R_cam * R_objZ
  const m00 = R[0] * cosY + R[1] * sinY;
  const m01 = -R[0] * sinY + R[1] * cosY;
  const m02 = R[2];
  const m10 = R[3] * cosY + R[4] * sinY;
  const m11 = -R[3] * sinY + R[4] * cosY;
  const m12 = R[5];
  const m20 = R[6] * cosY + R[7] * sinY;
  const m21 = -R[6] * sinY + R[7] * cosY;
  const m22 = R[8];

  // Camera translation of object origin
  const tx = R[0] * ox + R[1] * oy + R[2] * oz + t[0];
  const ty = R[3] * ox + R[4] * oy + R[5] * oz + t[1];
  const tz = R[6] * ox + R[7] * oy + R[8] * oz + t[2];

  const { fx, fy, cx, cy } = intrinsics;
  const n = buffers.count;

  // Compact per-splat projection arrays (only visible splats are stored & sorted).
  const visIndices = new Int32Array(n);
  const visDepth = new Float32Array(n);
  const visU = new Float32Array(n);
  const visV = new Float32Array(n);
  const visInvA = new Float32Array(n);
  const visInvB = new Float32Array(n);
  const visInvC = new Float32Array(n);
  const visAlpha = new Float32Array(n);
  const visRadX = new Uint16Array(n);
  const visRadY = new Uint16Array(n);
  let visCount = 0;

  for (let i = 0; i < n; i++) {
    const aByte = buffers.colorsRgba[i * 4 + 3];
    if (aByte < 6) continue;

    const i3 = i * 3;
    const lx = buffers.centers[i3];
    const ly = buffers.centers[i3 + 1];
    const lz = buffers.centers[i3 + 2];

    const x = m00 * lx + m01 * ly + m02 * lz + tx;
    const y = m10 * lx + m11 * ly + m12 * lz + ty;
    const z = m20 * lx + m21 * ly + m22 * lz + tz;
    if (z <= 0.015) continue;

    const invZ = 1 / z;
    const u = fx * x * invZ + cx;
    const v = fy * y * invZ + cy;

    if (u < roiX0 - 64 || u > roiX1 + 64 || v < roiY0 - 64 || v > roiY1 + 64) continue;

    const o6 = i * 6;
    const c00 = buffers.covariances[o6];
    const c01 = buffers.covariances[o6 + 1];
    const c02 = buffers.covariances[o6 + 2];
    const c11 = buffers.covariances[o6 + 3];
    const c12 = buffers.covariances[o6 + 4];
    const c22 = buffers.covariances[o6 + 5];

    // M * Sigma * M^T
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

    const a = aBase + 0.3;
    const c = cBase + 0.3;
    const det = a * c - b * b;
    if (det <= 1e-8) continue;

    const detBase = Math.max(0, aBase * cBase - b * b);
    const alphaScale = Math.sqrt(detBase / det);
    const effAlpha = (aByte / 255) * Math.max(0.35, alphaScale);
    if (effAlpha < 0.02) continue;

    const radX = Math.min(72, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.2 * a)))));
    const radY = Math.min(72, Math.max(1, Math.ceil(Math.sqrt(Math.max(0.25, 4.2 * c)))));
    if (u + radX < roiX0 || u - radX >= roiX1 || v + radY < roiY0 || v - radY >= roiY1) {
      continue;
    }

    const invDet = 1 / det;
    visIndices[visCount] = i;
    visDepth[visCount] = z;
    visU[visCount] = u;
    visV[visCount] = v;
    visInvA[visCount] = c * invDet;
    visInvB[visCount] = -b * invDet;
    visInvC[visCount] = a * invDet;
    visAlpha[visCount] = effAlpha;
    visRadX[visCount] = radX;
    visRadY[visCount] = radY;
    visCount++;
  }

  if (visCount === 0) {
    return { width, height, rgba, alphaMask, depthM };
  }

  // Front-to-back sort by camera depth.
  const order = new Int32Array(visCount);
  for (let i = 0; i < visCount; i++) order[i] = i;
  order.sort((a, b) => visDepth[a] - visDepth[b]);

  const accR = new Float32Array(totalPx);
  const accG = new Float32Array(totalPx);
  const accB = new Float32Array(totalPx);
  const accZ = new Float32Array(totalPx);
  const splatAlphaAcc = new Float32Array(totalPx);
  const trans = new Float32Array(totalPx).fill(1);
  const hasInitDepth = Boolean(options.initialDepthM);

  for (let oi = 0; oi < visCount; oi++) {
    const k = order[oi];
    const srcIdx = visIndices[k];
    const c4 = srcIdx * 4;
    const sr = buffers.colorsRgba[c4] / 255;
    const sg = buffers.colorsRgba[c4 + 1] / 255;
    const sb = buffers.colorsRgba[c4 + 2] / 255;
    const baseA = visAlpha[k];
    const zCam = visDepth[k];
    const u = visU[k];
    const v = visV[k];
    const invA = visInvA[k];
    const invB = visInvB[k];
    const invC = visInvC[k];

    const px0 = Math.max(roiX0, Math.floor(u - visRadX[k]));
    const px1 = Math.min(roiX1 - 1, Math.ceil(u + visRadX[k]));
    const py0 = Math.max(roiY0, Math.floor(v - visRadY[k]));
    const py1 = Math.min(roiY1 - 1, Math.ceil(v + visRadY[k]));

    for (let py = py0; py <= py1; py++) {
      const dy = py + 0.5 - v;
      const rowOff = py * width;
      for (let px = px0; px <= px1; px++) {
        const pIdx = rowOff + px;
        const T = trans[pIdx];
        if (T < 0.015) continue;

        if (hasInitDepth) {
          const existingD = depthM[pIdx];
          if (existingD > 0 && Number.isFinite(existingD) && zCam > existingD + 0.002) {
            continue;
          }
        }

        const dx = px + 0.5 - u;
        const power = -0.5 * (invA * dx * dx + 2 * invB * dx * dy + invC * dy * dy);
        if (power < -2.2) continue;

        const alpha = Math.min(0.99, baseA * Math.exp(power));
        if (alpha < 0.015) continue;

        const w = T * alpha;
        accR[pIdx] += w * sr;
        accG[pIdx] += w * sg;
        accB[pIdx] += w * sb;
        accZ[pIdx] += w * zCam;
        splatAlphaAcc[pIdx] += w;
        trans[pIdx] = T * (1 - alpha);
      }
    }
  }

  const useSrgb = options.outputSrgb !== false;
  for (let py = roiY0; py < roiY1; py++) {
    const rowOff = py * width;
    for (let px = roiX0; px < roiX1; px++) {
      const i = rowOff + px;
      const sa = splatAlphaAcc[i];
      if (sa <= 0.02) continue;

      const expDepth = accZ[i] / sa;
      const initD = depthM[i];
      const hasMeshBg = hasInitDepth && initD > 0 && Number.isFinite(initD);

      const p4 = i * 4;
      const bgR = useSrgb ? SRGB_TO_LINEAR_LUT[rgba[p4]] : rgba[p4] / 255;
      const bgG = useSrgb ? SRGB_TO_LINEAR_LUT[rgba[p4 + 1]] : rgba[p4 + 1] / 255;
      const bgB = useSrgb ? SRGB_TO_LINEAR_LUT[rgba[p4 + 2]] : rgba[p4 + 2] / 255;

      const outR = accR[i] + trans[i] * bgR;
      const outG = accG[i] + trans[i] * bgG;
      const outB = accB[i] + trans[i] * bgB;

      const rByte = Math.max(0, Math.min(255, Math.round(outR * 255)));
      const gByte = Math.max(0, Math.min(255, Math.round(outG * 255)));
      const bByte = Math.max(0, Math.min(255, Math.round(outB * 255)));

      rgba[p4] = useSrgb ? LINEAR_TO_SRGB_LUT[rByte] : rByte;
      rgba[p4 + 1] = useSrgb ? LINEAR_TO_SRGB_LUT[gByte] : gByte;
      rgba[p4 + 2] = useSrgb ? LINEAR_TO_SRGB_LUT[bByte] : bByte;
      rgba[p4 + 3] = Math.max(rgba[p4 + 3], Math.round(Math.min(1, sa + (hasMeshBg ? 1 - sa : 0)) * 255));

      alphaMask[i] = Math.min(1, Math.max(alphaMask[i], sa));
      if (!hasMeshBg || expDepth < initD) {
        depthM[i] = expDepth;
      }
    }
  }

  return { width, height, rgba, alphaMask, depthM };
}
