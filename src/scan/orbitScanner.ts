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
import { precomputeDepthMapsForViews } from './depthEstimator';
import { GaussianSplatModelData } from './gaussianSplatGlb';
import { exportGaussianSplatToGlb, reconstructGaussianSplatFromOrbitViews } from './gaussianSplatScanner';
import { buildTagExclusionMask, precomputeNeuralMattesForViews } from './neuralMatting';
import {
  buildFastViewProjectors,
  carvePhotometricConcavities,
  computeVisualHullField,
  FastViewProjector,
  fuseDepthMapsToTsdf,
  GridSpec,
  projectFastInto,
} from './tsdfFusion';
import { bakeUvTextureAtlas } from './uvTextureBaker';

export type ScanTargetKind = 'mini' | 'terrain';
export type ScanCoasterVariant = ScanTargetKind | 'full-sheet';
export type ScanCameraIntrinsics = CameraIntrinsics & { k1?: number; k2?: number };

export const STANDARD_COASTER_TAG_IDS = new Set([30, 31, 32, 33]);
export const FULL_SHEET_COASTER_TAG_IDS = new Set([36, 37, 38, 39]);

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
  intrinsics: ScanCameraIntrinsics;
  pose: BoardCameraPose;
  /** Raw AprilTag detections from this exact frame (enables automatic focal-length & distortion calibration). */
  detectedTags?: DetectedAprilTag[];
  /** Optional externally provided binary foreground mask (1 = object, 0 = background). */
  mask?: Uint8Array;
  /** Optional soft foreground alpha matte in [0, 1] (from neural matting or deterministic GrabCut/edge matte). */
  alphaMask?: Float32Array;
  /** Optional metric camera-space depth map in meters (zCam per pixel). */
  depthMap?: Float32Array;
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
  /** Optional interleaved UV texture coordinates in [0, 1] (length = vertexCount * 2). */
  uvs?: Float32Array;
  /** Optional baked sRGB PNG texture atlas bytes embedded inside the .glb. */
  texturePng?: Uint8Array;
  /** Optional baked texture atlas width in pixels. */
  textureWidth?: number;
  /** Optional baked texture atlas height in pixels. */
  textureHeight?: number;
  vertexCount: number;
  triangleCount: number;
  sizeM: [number, number, number];
  occupiedVoxels: number;
}

export interface OrbitScanResult {
  meshData: ReconstructedMeshData;
  splatData?: GaussianSplatModelData;
  glbBuffer: ArrayBuffer;
  supportPlanes: SupportPlane[];
  calibratedFovDeg: number;
  elapsedMs: number;
  diagnostics?: ScanReconstructionDiagnostics;
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
  carvedConcavityVoxels?: number;
}

export interface OrbitScanOptions {
  /** Output geometry format (`'gaussian-splat'` exports KHR_gaussian_splatting GLB; `'mesh'` exports TSDF UV mesh). */
  outputFormat?: 'gaussian-splat' | 'mesh';
  tagSpecs?: BoardTagSpec[];
  onProgress?: (msg: string) => void;
  collectDiagnostics?: boolean;
  /** Optional voxel grid overrides; when adaptiveResolution is true, scales up to 96x96x108 / 88x88x76. */
  gridXY?: number;
  gridZ?: number;
  adaptiveResolution?: boolean;
  /** Run WebGPU/WASM neural foreground matting when available (default false; honors precomputed view.alphaMask). */
  useNeuralMatting?: boolean;
  /** Run WebGPU/WASM monocular depth estimation when available (default false; honors precomputed view.depthMap). */
  useDepthEstimation?: boolean;
  /** Enable multi-view photometric consistency carving when depth maps are absent (default true). */
  usePhotometricCarving?: boolean;
  /** Bake a UV-mapped PNG texture atlas into the reconstructed mesh & .glb (default true). */
  bakeUvTexture?: boolean;
  /** Target square UV texture atlas size in pixels (default 256, or 384 in adaptive/depth/16+ view mode). */
  textureSize?: number;
  /** Maximum splats in `gaussian-splat` output mode (default 20000). */
  maxSplats?: number;
  /** Number of masked multi-view differentiable 2DGS optimization epochs (default 6). */
  optimizeEpochs?: number;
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
 * Optional 1-page printable 360-degree Fiducial Scan Coaster tags, sized for 100% scale printing:
 *  - Mini coaster (portrait 175x192 mm, #30..#33): 4 cardinal tags at r = 60 mm (80 mm open center stage)
 *  - Terrain coaster (landscape 228x182 mm, #30..#33): 4 corner tags at (+/-90 mm, +/-64 mm) (~140 mm open center)
 *  - Full-sheet coaster (US Letter landscape 279.4x215.9 mm, #36..#39): 4 corner tags at (+/-111 mm, +/-79 mm)
 *    with 32 mm black squares nestled inside 0.5" printable corners (190 mm center stage, >216 mm tag clearance)
 */
export function getScanCoasterTags(kind: ScanCoasterVariant): BoardTagSpec[] {
  if (kind === 'mini') {
    const r = 0.06;
    return [
      { id: 30, xM: 0, yM: -r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-S' },
      { id: 31, xM: r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-E' },
      { id: 32, xM: 0, yM: r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-N' },
      { id: 33, xM: -r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-W' },
    ];
  }
  if (kind === 'full-sheet') {
    const rx = 0.111;
    const ry = 0.079;
    return [
      { id: 36, xM: -rx, yM: -ry, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Coaster-SW' },
      { id: 37, xM: rx, yM: -ry, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Coaster-SE' },
      { id: 38, xM: rx, yM: ry, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Coaster-NE' },
      { id: 39, xM: -rx, yM: ry, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Coaster-NW' },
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

/** Returns true when `tagSpecs` correspond to the full-sheet scan coaster (#36..#39). */
export function isFullSheetCoasterTags(tagSpecs: readonly BoardTagSpec[]): boolean {
  return tagSpecs.length === 4 && tagSpecs.every((t) => FULL_SHEET_COASTER_TAG_IDS.has(t.id));
}

/** Returns the nominal centered 3D scan cylinder for a coaster variant and target type. */
export function getNominalCoasterScanVolume(
  variant: ScanCoasterVariant,
  targetKind: ScanTargetKind,
): ScanVolume {
  if (variant === 'full-sheet') {
    return {
      centerXM: 0,
      centerYM: 0,
      baseZM: 0,
      radiusM: 0.095,
      heightM: targetKind === 'mini' ? 0.165 : 0.19,
    };
  }
  return {
    centerXM: 0,
    centerYM: 0,
    baseZM: 0,
    radiusM: variant === 'mini' ? 0.044 : 0.072,
    heightM: variant === 'mini' ? 0.092 : 0.155,
  };
}

function pnpSupportsRadialDistortion(): boolean {
  const pose: BoardCameraPose = {
    R: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    t: [0, 0, 1],
    reprojErrorPx: 0,
    visibleTagIds: [],
    timestampMs: 0,
  };
  const base = projectBoardPoint(pose, { fx: 500, fy: 500, cx: 250, cy: 250, width: 500, height: 500 }, [0.25, 0.25, 0]);
  const dist = projectBoardPoint(
    pose,
    { fx: 500, fy: 500, cx: 250, cy: 250, width: 500, height: 500, k1: 0.2 } as ScanCameraIntrinsics,
    [0.25, 0.25, 0],
  );
  return Math.abs(base.u - dist.u) > 0.1;
}

/**
 * Automatically detects whether the user printed the current 60 mm ink-saver mini coaster
 * or the legacy 62 mm dark coaster, discovers the phone camera's true vertical FOV (focal length)
 * and optional radial distortion (k1, k2) via golden-section / coordinate minimization of mean PnP
 * reprojection error, and re-solves every captured view's instantaneous 6-DoF pose.
 */
export function autoCalibrateViewsFromTags(
  views: OrbitScanView[],
  tagSpecs: BoardTagSpec[],
  fallbackFovDeg = 60,
  options: { calibrateDistortion?: boolean } = {},
): {
  views: OrbitScanView[];
  calibratedFovDeg: number;
  resolvedTagSpecs: BoardTagSpec[];
  calibratedDistortion?: { k1: number; k2: number };
} {
  const getCleanTags = (v: OrbitScanView) => {
    const dets = v.detectedTags ?? [];
    const h0 = dets.filter((t) => t.hamming === 0);
    return h0.length >= 2 ? h0 : dets;
  };
  const multiTagViews = views.filter((v) => getCleanTags(v).length >= 2);
  if (multiTagViews.length < 2) {
    return { views, calibratedFovDeg: fallbackFovDeg, resolvedTagSpecs: tagSpecs };
  }

  const rawSeedK1 = views.find((v) => Number.isFinite(v.intrinsics.k1))?.intrinsics.k1 ?? 0;
  const rawSeedK2 = views.find((v) => Number.isFinite(v.intrinsics.k2))?.intrinsics.k2 ?? 0;
  // Discard runaway single-frame k2 seeds (e.g. -0.5 overfit to planar tag ring) and re-solve cleanly from pinhole.
  const seedValid = Math.abs(rawSeedK1) <= 0.28 && Math.abs(rawSeedK2) <= 0.22;
  const seedK1 = seedValid ? rawSeedK1 : 0;
  const seedK2 = seedValid ? rawSeedK2 : 0;

  const makeK = (w: number, h: number, fovDeg: number, k1 = seedK1, k2 = seedK2): ScanCameraIntrinsics => {
    const base = estimateCameraIntrinsics(w, h, fovDeg);
    if (Math.abs(k1) > 1e-8 || Math.abs(k2) > 1e-8) {
      return { ...base, k1, k2 };
    }
    return base;
  };

  const calibrateForSpecs = (specs: BoardTagSpec[]) => {
    const evalParams = (fovDeg: number, k1 = seedK1, k2 = seedK2): number => {
      let errSum = 0;
      let count = 0;
      for (const v of multiTagViews) {
        const K = makeK(v.width, v.height, fovDeg, k1, k2);
        const pose = solveBoardPoseFromTags(getCleanTags(v), specs, K, v.pose.timestampMs, v.pose);
        if (pose && Number.isFinite(pose.reprojErrorPx)) {
          // Cap outlier contribution cleanly so 1 blurry view cannot pull focal length calibration.
          errSum += Math.min(6.0, pose.reprojErrorPx);
          count++;
        } else {
          errSum += 20;
          count++;
        }
      }
      return count > 0 ? errSum / count : Infinity;
    };

    // Golden-section search over portrait & landscape camera vertical FOV [36, 92] deg.
    let lo = 36;
    let hi = 92;
    const invPhi = (Math.sqrt(5) - 1) / 2;
    let c = hi - invPhi * (hi - lo);
    let d = lo + invPhi * (hi - lo);
    let fc = evalParams(c);
    let fd = evalParams(d);

    for (let iter = 0; iter < 14; iter++) {
      if (fc < fd) {
        hi = d;
        d = c;
        fd = fc;
        c = hi - invPhi * (hi - lo);
        fc = evalParams(c);
      } else {
        lo = c;
        c = d;
        fc = fd;
        d = lo + invPhi * (hi - lo);
        fd = evalParams(d);
      }
    }

    let bestFov = 0.5 * (lo + hi);
    let bestK1 = seedK1;
    let bestK2 = seedK2;
    let meanErr = evalParams(bestFov, bestK1, bestK2);

    // Optional joint radial distortion (k1, k2) coordinate search when >= 3 multi-tag views & PnP supports it.
    if (options.calibrateDistortion !== false && multiTagViews.length >= 3 && pnpSupportsRadialDistortion()) {
      const baseErr = meanErr;
      let curK1 = bestK1;
      let curK2 = bestK2;
      let curFov = bestFov;
      let curErr = baseErr;
      for (const step of [0.08, 0.03, 0.01]) {
        for (const dk1 of [-step, 0, step]) {
          for (const dk2 of [-step * 0.5, 0, step * 0.5]) {
            if (dk1 === 0 && dk2 === 0) continue;
            const nk1 = Math.max(-0.35, Math.min(0.35, curK1 + dk1));
            const nk2 = Math.max(-0.25, Math.min(0.25, curK2 + dk2));
            const e = evalParams(curFov, nk1, nk2);
            if (e + 1e-4 < curErr) {
              curErr = e;
              curK1 = nk1;
              curK2 = nk2;
            }
          }
        }
        for (const df of [-1.2, 0, 1.2]) {
          if (df === 0) continue;
          const nf = Math.max(36, Math.min(92, curFov + df));
          const e = evalParams(nf, curK1, curK2);
          if (e + 1e-4 < curErr) {
            curErr = e;
            curFov = nf;
          }
        }
      }
      if (curErr + 0.08 < baseErr) {
        bestFov = curFov;
        bestK1 = curK1;
        bestK2 = curK2;
        meanErr = curErr;
      }
    }

    return { bestFov, bestK1, bestK2, meanErr, specs };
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
    const k1 = best.bestK1 !== 0 ? best.bestK1 : undefined;
    const k2 = best.bestK2 !== 0 ? best.bestK2 : undefined;
    const baseK = estimateCameraIntrinsics(v.width, v.height, best.bestFov);
    const K: ScanCameraIntrinsics =
      k1 !== undefined || k2 !== undefined
        ? { ...baseK, ...(k1 !== undefined ? { k1 } : {}), ...(k2 !== undefined ? { k2 } : {}) }
        : baseK;
    const cleanTags = getCleanTags(v);
    if (cleanTags.length >= 1) {
      const solved = solveBoardPoseFromTags(cleanTags, best.specs, K, v.pose.timestampMs, v.pose);
      if (solved && solved.reprojErrorPx < 5.0) {
        return { ...v, intrinsics: K, pose: solved };
      }
    }
    return { ...v, intrinsics: K };
  });

  const calibratedDistortion =
    Math.abs(best.bestK1) > 1e-6 || Math.abs(best.bestK2) > 1e-6
      ? { k1: best.bestK1, k2: best.bestK2 }
      : undefined;

  return {
    views: refinedViews,
    calibratedFovDeg: best.bestFov,
    resolvedTagSpecs: best.specs,
    ...(calibratedDistortion ? { calibratedDistortion } : {}),
  };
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
  if (view.alphaMask && view.alphaMask.length === view.width * view.height) {
    const out = new Uint8Array(view.alphaMask.length);
    for (let i = 0; i < out.length; i++) {
      if (view.alphaMask[i] >= 0.45) out[i] = 1;
    }
    return out;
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

function computeRowCylinderBounds(
  view: OrbitScanView,
  volume: ScanVolume,
): {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  baseY: number;
  rowX0: Int32Array;
  rowX1: Int32Array;
} | null {
  const roi = projectScanRoi(view, volume);
  if (!roi) return null;

  const { width, pose, intrinsics } = view;
  const { x0, y0, x1, y1, baseY } = roi;
  const rh = y1 - y0 + 1;
  const rowX0 = new Int32Array(rh).fill(width);
  const rowX1 = new Int32Array(rh).fill(-1);

  const r = volume.radiusM;
  const ringSteps = 12;
  const zSlices = 6;
  const ringPts: { u: number; v: number }[][] = [];

  for (let zi = 0; zi <= zSlices; zi++) {
    const z = volume.baseZM + (volume.heightM * zi) / zSlices;
    const ring: { u: number; v: number }[] = [];
    for (let a = 0; a < ringSteps; a++) {
      const th = (Math.PI * 2 * a) / ringSteps;
      const p = projectBoardPoint(pose, intrinsics, [
        volume.centerXM + Math.cos(th) * r,
        volume.centerYM + Math.sin(th) * r,
        z,
      ]);
      if (p.zCam > 0.03) {
        ring.push({ u: p.u, v: p.v });
      }
    }
    if (ring.length >= 2) ringPts.push(ring);
  }

  const recordEdge = (u0: number, v0: number, u1: number, v1: number) => {
    const minV = Math.max(y0, Math.floor(Math.min(v0, v1)));
    const maxV = Math.min(y1, Math.ceil(Math.max(v0, v1)));
    const dv = v1 - v0;
    for (let y = minV; y <= maxV; y++) {
      const t = Math.abs(dv) > 1e-4 ? Math.max(0, Math.min(1, (y - v0) / dv)) : 0.5;
      const u = u0 + t * (u1 - u0);
      const ry = y - y0;
      const iu0 = Math.max(1, Math.floor(u) - 2);
      const iu1 = Math.min(width - 2, Math.ceil(u) + 2);
      if (iu0 < rowX0[ry]) rowX0[ry] = iu0;
      if (iu1 > rowX1[ry]) rowX1[ry] = iu1;
    }
  };

  for (let zi = 0; zi < ringPts.length; zi++) {
    const ring = ringPts[zi];
    for (let a = 0; a < ring.length; a++) {
      const p0 = ring[a];
      const p1 = ring[(a + 1) % ring.length];
      recordEdge(p0.u, p0.v, p1.u, p1.v);
      if (zi + 1 < ringPts.length && ringPts[zi + 1].length === ring.length) {
        const pUp = ringPts[zi + 1][a];
        recordEdge(p0.u, p0.v, pUp.u, pUp.v);
      }
    }
  }

  for (let ry = 0; ry < rh; ry++) {
    if (rowX1[ry] < rowX0[ry]) {
      rowX0[ry] = x0;
      rowX1[ry] = x1;
    }
  }

  return { x0, y0, x1, y1, baseY, rowX0, rowX1 };
}

/**
 * Estimates per-view exposure & white-balance RGB multipliers from detected AprilTag white
 * quiet zones so early auto-exposure frames match the rest of the scan sequence.
 */
function computePerViewExposureGains(
  views: OrbitScanView[],
  tagSpecs: BoardTagSpec[],
): { gains: [number, number, number][]; normRgbas: Uint8ClampedArray[] } {
  const tagMap = new Map<number, BoardTagSpec>();
  for (const t of tagSpecs) tagMap.set(t.id, t);

  const viewWhites: ([number, number, number] | null)[] = [];
  let validCount = 0;

  for (const v of views) {
    const dets = v.detectedTags;
    if (!dets || dets.length === 0 || tagMap.size === 0) {
      viewWhites.push(null);
      continue;
    }

    const rSamples: number[] = [];
    const gSamples: number[] = [];
    const bSamples: number[] = [];

    for (const det of dets) {
      const spec = tagMap.get(det.id);
      if (!spec) continue;
      const off = spec.blackSizeM * 0.5 + (spec.blackSizeM / 8) * 0.55;
      const c = Math.cos(spec.yawRad);
      const s = Math.sin(spec.yawRad);
      const offsets: [number, number][] = [
        [-off, 0], [off, 0], [0, -off], [0, off],
        [-off, -off], [off, -off], [off, off], [-off, off],
      ];
      for (const [lx, ly] of offsets) {
        const wx = spec.xM + lx * c - ly * s;
        const wy = spec.yM + lx * s + ly * c;
        const p = projectBoardPoint(v.pose, v.intrinsics, [wx, wy, spec.zM]);
        if (p.zCam <= 0.04) continue;
        const u = Math.round(p.u);
        const vp = Math.round(p.v);
        if (u < 0 || u >= v.width || vp < 0 || vp >= v.height) continue;
        const idx = (vp * v.width + u) * 4;
        rSamples.push(v.rgba[idx]);
        gSamples.push(v.rgba[idx + 1]);
        bSamples.push(v.rgba[idx + 2]);
      }
    }

    if (rSamples.length >= 6) {
      rSamples.sort((a, b) => a - b);
      gSamples.sort((a, b) => a - b);
      bSamples.sort((a, b) => a - b);
      const qIdx = Math.min(rSamples.length - 1, Math.floor(rSamples.length * 0.75));
      viewWhites.push([rSamples[qIdx], gSamples[qIdx], bSamples[qIdx]]);
      validCount++;
    } else {
      viewWhites.push(null);
    }
  }

  const gains: [number, number, number][] = [];
  const normRgbas: Uint8ClampedArray[] = [];

  if (validCount < 2) {
    for (const v of views) {
      gains.push([1, 1, 1]);
      normRgbas.push(v.rgba);
    }
    return { gains, normRgbas };
  }

  const refRs = viewWhites.filter((w): w is [number, number, number] => w !== null).map((w) => w[0]).sort((a, b) => a - b);
  const refGs = viewWhites.filter((w): w is [number, number, number] => w !== null).map((w) => w[1]).sort((a, b) => a - b);
  const refBs = viewWhites.filter((w): w is [number, number, number] => w !== null).map((w) => w[2]).sort((a, b) => a - b);
  const mid = refRs.length >> 1;
  const rawWhite: [number, number, number] = [refRs[mid], refGs[mid], refBs[mid]];
  const maxW = Math.max(rawWhite[0], rawWhite[1], rawWhite[2], 40);
  const lift = maxW < 195 ? Math.min(1.65, 210 / maxW) : 1.0;
  const refWhite: [number, number, number] = [rawWhite[0] * lift, rawWhite[1] * lift, rawWhite[2] * lift];
  const maxGain = lift > 1.0 ? 2.0 : 1.55;

  for (let k = 0; k < views.length; k++) {
    const w = viewWhites[k];
    const v = views[k];
    if (!w) {
      gains.push([1, 1, 1]);
      normRgbas.push(v.rgba);
      continue;
    }
    const gR = Math.max(0.7, Math.min(maxGain, refWhite[0] / Math.max(30, w[0])));
    const gG = Math.max(0.7, Math.min(maxGain, refWhite[1] / Math.max(30, w[1])));
    const gB = Math.max(0.7, Math.min(maxGain, refWhite[2] / Math.max(30, w[2])));
    gains.push([gR, gG, gB]);

    if (Math.max(Math.abs(gR - 1), Math.abs(gG - 1), Math.abs(gB - 1)) <= 0.04) {
      normRgbas.push(v.rgba);
    } else {
      const out = new Uint8ClampedArray(v.rgba.length);
      for (let i = 0; i < v.rgba.length; i += 4) {
        out[i] = Math.min(255, Math.round(v.rgba[i] * gR));
        out[i + 1] = Math.min(255, Math.round(v.rgba[i + 1] * gG));
        out[i + 2] = Math.min(255, Math.round(v.rgba[i + 2] * gB));
        out[i + 3] = v.rgba[i + 3];
      }
      normRgbas.push(out);
    }
  }

  return { gains, normRgbas };
}

interface TurntableBandRef {
  shift: [number, number];
  medCamRgb: Float32Array;
  agreeCam: Float32Array;
}

interface TurntableCameraModel {
  perView: (TurntableBandRef | null)[];
  refW: number;
  refH: number;
}

/**
 * Detects whether the scan was recorded with a mostly stationary/hand-held camera while spinning
 * a turntable/coaster, clustering views by elevation band so two-ring captures align cleanly
 * without mixing mismatched background perspectives.
 */
function estimateTurntableCameraBackground(
  views: OrbitScanView[],
  normRgbas: Uint8ClampedArray[],
  volume: ScanVolume,
): TurntableCameraModel | null {
  if (views.length < 4) return null;
  const refW = views[0].width;
  const refH = views[0].height;
  if (views.some((v) => v.width !== refW || v.height !== refH)) return null;

  const camDists = views.map((v) => {
    const c = getCameraCenterInBoard(v.pose);
    return Math.hypot(
      c[0] - volume.centerXM,
      c[1] - volume.centerYM,
      c[2] - (volume.baseZM + volume.heightM * 0.35),
    );
  });

  // Cluster views by both elevation angle (<= 8 deg) AND camera distance (<= 11%) so multi-ring
  // or distance-shifted turntable captures never mix zoomed backgrounds into one misaligned median.
  const bands: number[][] = [];
  const assigned = new Uint8Array(views.length);
  for (let i = 0; i < views.length; i++) {
    if (assigned[i]) continue;
    const band = [i];
    assigned[i] = 1;
    for (let j = i + 1; j < views.length; j++) {
      if (assigned[j]) continue;
      if (
        Math.abs(views[j].elevationDeg - views[i].elevationDeg) <= 8 &&
        Math.abs(camDists[j] - camDists[i]) / Math.max(0.05, camDists[i]) <= 0.11
      ) {
        band.push(j);
        assigned[j] = 1;
      }
    }
    if (band.length >= 3) bands.push(band);
  }
  if (bands.length === 0) {
    bands.push(views.map((_, i) => i));
  }

  const borderYMax = Math.max(12, Math.floor(refH * 0.18));
  const borderXLeft = Math.max(8, Math.floor(refW * 0.12));
  const borderXRight = Math.min(refW - 8, Math.floor(refW * 0.88));
  const maxShift = Math.min(68, Math.floor(Math.min(refW, refH) * 0.18));
  const perView: (TurntableBandRef | null)[] = new Array(views.length).fill(null);
  let matchedViews = 0;

  for (const band of bands) {
    if (band.length < 3) continue;
    const bandDists = band.map((k) => camDists[k]).sort((a, b) => a - b);
    const medDist = bandDists[bandDists.length >> 1];

    let refIdx = band[0];
    let bestRefScore = Infinity;
    for (const k of band) {
      const err = Number.isFinite(views[k].pose.reprojErrorPx) ? views[k].pose.reprojErrorPx : 5;
      const score = err + Math.abs(camDists[k] - medDist) * 14;
      if (score < bestRefScore) {
        bestRefScore = score;
        refIdx = k;
      }
    }

    const refRgba = normRgbas[refIdx];
    const evalShift = (rgba: Uint8ClampedArray, dx: number, dy: number, stride: number): number => {
      let sum = 0;
      let cnt = 0;
      for (let y = 0; y < refH; y += stride) {
        const inTop = y < borderYMax;
        const iy = y - dy;
        if (iy < 0 || iy >= refH) continue;
        for (let x = 0; x < refW; x += stride) {
          if (!inTop && x >= borderXLeft && x <= borderXRight) continue;
          const ix = x - dx;
          if (ix < 0 || ix >= refW) continue;
          const rIdx = (y * refW + x) * 4;
          const iIdx = (iy * refW + ix) * 4;
          sum +=
            Math.abs(refRgba[rIdx] - rgba[iIdx]) +
            Math.abs(refRgba[rIdx + 1] - rgba[iIdx + 1]) +
            Math.abs(refRgba[rIdx + 2] - rgba[iIdx + 2]);
          cnt += 3;
        }
      }
      return cnt >= 120 ? sum / cnt : Infinity;
    };

    const shifts = new Map<number, [number, number]>();
    const ttIndices: number[] = [];

    for (const k of band) {
      if (k === refIdx) {
        shifts.set(k, [0, 0]);
        ttIndices.push(k);
        continue;
      }
      const rgba = normRgbas[k];
      let bestDx = 0;
      let bestDy = 0;
      let bestSad = Infinity;

      for (let dy = -maxShift; dy <= maxShift; dy += 4) {
        for (let dx = -maxShift; dx <= maxShift; dx += 4) {
          const sad = evalShift(rgba, dx, dy, 6) + 1e-3 * (Math.abs(dx) + Math.abs(dy));
          if (sad < bestSad) {
            bestSad = sad;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }

      const baseDx = bestDx;
      const baseDy = bestDy;
      bestSad = Infinity;
      for (let dy = baseDy - 4; dy <= baseDy + 4; dy += 2) {
        for (let dx = baseDx - 4; dx <= baseDx + 4; dx += 2) {
          const sad = evalShift(rgba, dx, dy, 3) + 1e-3 * (Math.abs(dx) + Math.abs(dy));
          if (sad < bestSad) {
            bestSad = sad;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }

      shifts.set(k, [bestDx, bestDy]);
      const distOk = Math.abs(camDists[k] - medDist) <= Math.max(0.03, medDist * 0.22);
      if (bestSad < 18.5 && distOk) {
        ttIndices.push(k);
      }
    }

    if (ttIndices.length < Math.max(3, Math.ceil(band.length * 0.5))) continue;

    const nTt = ttIndices.length;
    const totalPx = refW * refH;
    const medCamRgb = new Float32Array(totalPx * 3);
    const agreeCam = new Float32Array(totalPx);

    const rArr = new Float32Array(nTt);
    const gArr = new Float32Array(nTt);
    const bArr = new Float32Array(nTt);
    const rTmp = new Float32Array(nTt);
    const gTmp = new Float32Array(nTt);
    const bTmp = new Float32Array(nTt);

    for (let y = 0; y < refH; y++) {
      for (let x = 0; x < refW; x++) {
        let cnt = 0;
        for (let t = 0; t < nTt; t++) {
          const k = ttIndices[t];
          const [sdx, sdy] = shifts.get(k)!;
          const ix = x - sdx;
          const iy = y - sdy;
          if (ix < 0 || ix >= refW || iy < 0 || iy >= refH) continue;
          const p = (iy * refW + ix) * 4;
          const rgba = normRgbas[k];
          rArr[cnt] = rgba[p];
          gArr[cnt] = rgba[p + 1];
          bArr[cnt] = rgba[p + 2];
          cnt++;
        }
        if (cnt < 3) continue;
        for (let i = 0; i < cnt; i++) {
          rTmp[i] = rArr[i];
          gTmp[i] = gArr[i];
          bTmp[i] = bArr[i];
        }
        const mr = medianOfSmall(rTmp, cnt);
        const mg = medianOfSmall(gTmp, cnt);
        const mb = medianOfSmall(bTmp, cnt);

        let agree = 0;
        for (let i = 0; i < cnt; i++) {
          if (Math.hypot(rArr[i] - mr, gArr[i] - mg, bArr[i] - mb) < 24) agree++;
        }

        const pIdx = y * refW + x;
        medCamRgb[pIdx * 3] = mr;
        medCamRgb[pIdx * 3 + 1] = mg;
        medCamRgb[pIdx * 3 + 2] = mb;
        agreeCam[pIdx] = agree / cnt;
      }
    }

    for (const k of ttIndices) {
      perView[k] = { shift: shifts.get(k)!, medCamRgb, agreeCam };
      matchedViews++;
    }
  }

  return matchedViews >= 4 ? { perView, refW, refH } : null;
}

/**
 * Flood-fills static camera-space background pixels inward from strictly outside the projected
 * cylinder bounds, stopping at any rotating silhouette boundary or strong color edge inside ROI.
 */
function floodTurntableBackgroundMask(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  bounds: { x0: number; y0: number; x1: number; y1: number; rowX0: Int32Array; rowX1: Int32Array },
  shiftDx: number,
  shiftDy: number,
  medCamRgb: Float32Array,
  agreeCam: Float32Array,
): { bgFlood: Uint8Array; hasCamRef: Uint8Array } {
  const total = width * height;
  const staticCand = new Uint8Array(total);
  const bgFlood = new Uint8Array(total);
  const hasCamRef = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qHead = 0;
  let qTail = 0;

  const { y0, y1, rowX0, rowX1 } = bounds;

  for (let y = 0; y < height; y++) {
    const ry = y + shiftDy;
    if (ry < 0 || ry >= height) continue;
    const inY = y >= y0 && y <= y1;
    const rx0 = inY ? rowX0[y - y0] : 0;
    const rx1 = inY ? rowX1[y - y0] : -1;
    const row = y * width;
    const refRow = ry * width;

    for (let x = 0; x < width; x++) {
      const rx = x + shiftDx;
      if (rx < 0 || rx >= width) continue;
      const refIdx = refRow + rx;
      const pIdx = row + x;
      hasCamRef[pIdx] = 1;
      if (agreeCam[refIdx] < 0.72) continue;

      const p4 = pIdx * 4;
      const m3 = refIdx * 3;
      const diff = Math.hypot(
        rgba[p4] - medCamRgb[m3],
        rgba[p4 + 1] - medCamRgb[m3 + 1],
        rgba[p4 + 2] - medCamRgb[m3 + 2],
      );
      if (diff >= 19) continue;

      staticCand[pIdx] = 1;
      const isOutside = !inY || x < rx0 || x > rx1;
      if (isOutside) {
        bgFlood[pIdx] = 1;
        queue[qTail++] = pIdx;
      }
    }
  }

  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cy = (cur / width) | 0;
    const cx = cur - cy * width;
    const inRoi = cy >= y0 && cy <= y1 && cx >= rowX0[cy - y0] && cx <= rowX1[cy - y0];
    const c4 = cur * 4;
    const cr = rgba[c4];
    const cg = rgba[c4 + 1];
    const cb = rgba[c4 + 2];

    const tryStep = (nb: number) => {
      if (bgFlood[nb] === 1 || staticCand[nb] === 0) return;
      if (inRoi) {
        const n4 = nb * 4;
        const stepDist = Math.hypot(rgba[n4] - cr, rgba[n4 + 1] - cg, rgba[n4 + 2] - cb);
        if (stepDist >= 18) return;
      }
      bgFlood[nb] = 1;
      queue[qTail++] = nb;
    };

    if (cx > 0) tryStep(cur - 1);
    if (cx < width - 1) tryStep(cur + 1);
    if (cy > 0) tryStep(cur - width);
    if (cy < height - 1) tryStep(cur + width);
  }

  return { bgFlood, hasCamRef };
}

/**
 * Multi-view z = baseZM plane-parallax median foreground extractor:
 *  1. Normalizes exposure & white-balance drift across views from AprilTag white quiet zones.
 *  2. Warps all N views onto the z = baseZM floor plane, taking the robust median RGB (handling
 *     moving shadows & recovering shadow-covered paper pockets inside the coaster footprint).
 *  3. Detects turntable scans (stationary/hand-held camera + spinning coaster) to flood-fill static
 *     room backgrounds cleanly up to the silhouette boundary without carving central domes.
 *  4. Falls back to per-row independent left/right outer strips for hand-orbit or zoomed views,
 *     and rejects warm-lighting cast shadows via scale-invariant normalized RGB consistency.
 */
export function extractMultiViewPlaneParallaxMasks(
  views: OrbitScanView[],
  volume: ScanVolume,
  kind: ScanTargetKind = 'mini',
  tagSpecs: BoardTagSpec[] = [],
  prepared?: { gains: [number, number, number][]; normRgbas: Uint8ClampedArray[] },
  options?: { ignoreAlphaMask?: boolean },
): Uint8Array[] {
  if (views.every((v) => v.mask && v.mask.length === v.width * v.height)) {
    return views.map((v) => v.mask!);
  }
  if (
    !options?.ignoreAlphaMask &&
    views.every((v) => (v.mask && v.mask.length === v.width * v.height) || (v.alphaMask && v.alphaMask.length === v.width * v.height))
  ) {
    return views.map((v) => extractOrbitForegroundMask(v, volume, tagSpecs));
  }
  if (views.length < 4) {
    return views.map((v) => extractOrbitForegroundMask(v, volume, tagSpecs));
  }

  const homos = views.map((v) => buildPlaneZHomography(v, volume.baseZM));
  if (homos.some((h) => h === null)) {
    return views.map((v) => extractOrbitForegroundMask(v, volume, tagSpecs));
  }

  const { normRgbas } = prepared ?? computePerViewExposureGains(views, tagSpecs);

  const isFullSheet = isFullSheetCoasterTags(tagSpecs);

  // 1. Build clean z = baseZM median ortho-map centered on the scan volume.
  const mapSize = 220;
  const mapHalf = Math.max(volume.radiusM * 2.2, isFullSheet || kind === 'terrain' ? 0.26 : 0.21);
  const cellStep = (mapHalf * 2) / mapSize;
  const mapR = new Float32Array(mapSize * mapSize);
  const mapG = new Float32Array(mapSize * mapSize);
  const mapB = new Float32Array(mapSize * mapSize);
  const mapValid = new Uint8Array(mapSize * mapSize);

  const rArr = new Float32Array(views.length);
  const gArr = new Float32Array(views.length);
  const bArr = new Float32Array(views.length);
  const rTmp = new Float32Array(views.length);
  const gTmp = new Float32Array(views.length);
  const bTmp = new Float32Array(views.length);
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
        const rgba = normRgbas[k];
        rArr[cnt] = rgba[idx];
        gArr[cnt] = rgba[idx + 1];
        bArr[cnt] = rgba[idx + 2];
        cnt++;
      }
      if (cnt >= 3) {
        for (let i = 0; i < cnt; i++) {
          rTmp[i] = rArr[i];
          gTmp[i] = gArr[i];
          bTmp[i] = bArr[i];
        }
        const mr = medianOfSmall(rTmp, cnt);
        const mg = medianOfSmall(gTmp, cnt);
        const mb = medianOfSmall(bTmp, cnt);
        for (let i = 0; i < cnt; i++) {
          dArr[i] = Math.hypot(rArr[i] - mr, gArr[i] - mg, bArr[i] - mb);
        }
        medianOfSmall(dArr, cnt);
        // Require ~65% cross-view agreement (tolerates moving shadows in up to 35% of views).
        const p65 = dArr[Math.min(cnt - 1, Math.floor((cnt - 1) * 0.65))];
        if (p65 < 56) {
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
  //    replace the foot-occluded center disk, and fill shadow-occluded paper holes.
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

  const innerR = isFullSheet ? 0.075 : kind === 'terrain' ? 0.052 : 0.036;
  const outerR = isFullSheet ? 0.125 : kind === 'terrain' ? 0.102 : 0.068;
  const sampleMaxX = isFullSheet ? 0.134 : Infinity;
  const sampleMaxY = isFullSheet ? 0.103 : Infinity;
  for (let my = 0; my < mapSize; my++) {
    const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
    const dy = wy - volume.centerYM;
    for (let mx = 0; mx < mapSize; mx++) {
      const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
      const dx = wx - volume.centerXM;
      const mIdx = my * mapSize + mx;
      if (!mapValid[mIdx]) continue;
      const dist = Math.hypot(dx, dy);
      if (
        dist >= innerR &&
        dist <= outerR &&
        Math.abs(dx) <= sampleMaxX &&
        Math.abs(dy) <= sampleMaxY &&
        !isNearTag(wx, wy)
      ) {
        pR.push(mapR[mIdx]);
        pG.push(mapG[mIdx]);
        pB.push(mapB[mIdx]);
      }
    }
  }

  let cleanedCenterWithPaper = false;
  let paperRgb: [number, number, number] | null = null;
  const cleanR = isFullSheet ? 0.082 : kind === 'terrain' ? 0.05 : 0.035;

  if (pR.length >= 40) {
    pR.sort((a, b) => a - b);
    pG.sort((a, b) => a - b);
    pB.sort((a, b) => a - b);
    const medR = pR[pR.length >> 1];
    const medG = pG[pG.length >> 1];
    const medB = pB[pB.length >> 1];

    let madSum = 0;
    for (let i = 0; i < pR.length; i += 2) {
      madSum += Math.hypot(pR[i] - medR, pG[i] - medG, pB[i] - medB);
    }
    const meanDev = madSum / Math.max(1, Math.ceil(pR.length / 2));

    if (meanDev < 46) {
      cleanedCenterWithPaper = true;
      paperRgb = [medR, medG, medB];
      const sheetHalfX = isFullSheet ? 0.1397 : kind === 'terrain' ? 0.114 : 0.088;
      const sheetHalfY = isFullSheet ? 0.108 : kind === 'terrain' ? 0.091 : 0.096;
      const rB = new Float32Array(views.length);
      const gB = new Float32Array(views.length);
      const bB = new Float32Array(views.length);

      for (let my = 0; my < mapSize; my++) {
        const wy = volume.centerYM - mapHalf + (my + 0.5) * cellStep;
        const dy = wy - volume.centerYM;
        for (let mx = 0; mx < mapSize; mx++) {
          const wx = volume.centerXM - mapHalf + (mx + 0.5) * cellStep;
          const dx = wx - volume.centerXM;
          const mIdx = my * mapSize + mx;
          if (Math.hypot(dx, dy) < cleanR) {
            mapR[mIdx] = medR;
            mapG[mIdx] = medG;
            mapB[mIdx] = medB;
            mapValid[mIdx] = 1;
          } else if (
            mapValid[mIdx] === 0 &&
            Math.abs(dx) < sheetHalfX &&
            Math.abs(dy) < sheetHalfY &&
            !isNearTag(wx, wy)
          ) {
            // Recover shadow/hand-occluded coaster paper cells if bright views match uniform paper.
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
              const rgba = normRgbas[k];
              rB[cnt] = rgba[idx];
              gB[cnt] = rgba[idx + 1];
              bB[cnt] = rgba[idx + 2];
              cnt++;
            }
            if (cnt >= 3) {
              medianOfSmall(rB, cnt);
              medianOfSmall(gB, cnt);
              medianOfSmall(bB, cnt);
              const qIdx = Math.min(cnt - 1, Math.floor(cnt * 0.75));
              if (Math.hypot(rB[qIdx] - medR, gB[qIdx] - medG, bB[qIdx] - medB) < 36) {
                mapR[mIdx] = medR;
                mapG[mIdx] = medG;
                mapB[mIdx] = medB;
                mapValid[mIdx] = 1;
              }
            }
          }
        }
      }
    }
  }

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

  // 3. Detect optional turntable camera-space static room background.
  const ttModel = estimateTurntableCameraBackground(views, normRgbas, volume);

  // 4. Project the clean floor map into each view and compute 5-tap parallax + chroma + turntable masks.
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

    const { width, height } = v;
    const rgba = normRgbas[k];
    const mask = new Uint8Array(width * height);
    const bounds = computeRowCylinderBounds(v, volume);
    if (!bounds) {
      masks.push(mask);
      continue;
    }

    const x0 = Math.max(2, bounds.x0);
    const x1 = Math.min(width - 3, bounds.x1);
    const y0 = Math.max(2, bounds.y0);
    const y1 = Math.min(height - 3, bounds.y1);
    const Hi = homos[k]!.Hinv;
    const tagExcl = buildTagExclusionMask(v, tagSpecs);
    const centerProj = projectBoardPoint(v.pose, v.intrinsics, [
      volume.centerXM,
      volume.centerYM,
      volume.baseZM + Math.min(0.03, volume.heightM * 0.25),
    ]);

    const ttBand = ttModel?.perView[k] ?? null;
    const ttResult = ttBand
      ? floodTurntableBackgroundMask(
          rgba,
          width,
          height,
          bounds,
          ttBand.shift[0],
          ttBand.shift[1],
          ttBand.medCamRgb,
          ttBand.agreeCam,
        )
      : null;
    const bgFlood = ttResult?.bgFlood ?? null;
    const hasCamRef = ttResult?.hasCamRef ?? null;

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
      const bIdx = y - bounds.y0;
      const rxStart = Math.max(x0, bounds.rowX0[bIdx]);
      const rxEnd = Math.min(x1, bounds.rowX1[bIdx]);

      let stripComputed = false;
      let hasLeft = false, lR = 0, lG = 0, lB = 0;
      let hasRight = false, rR = 0, rG = 0, rB = 0;

      for (let x = rxStart; x <= rxEnd; x++) {
        const pCenter = row + x;
        if (bgFlood && bgFlood[pCenter] === 1) continue;

        const pIdx = pCenter * 4;
        const cr = rgba[pIdx];
        const cg = rgba[pIdx + 1];
        const cb = rgba[pIdx + 2];
        const sat = Math.max(cr, cg, cb) - Math.min(cr, cg, cb);
        if (tagExcl[pCenter] === 1 && sat < 26) continue;

        let minScore = Infinity;
        let matchedBr = 128;
        let matchedBg = 128;
        let matchedBb = 128;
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
            matchedBr = br;
            matchedBg = bg;
            matchedBb = bb;
            matchedBgLum = 0.299 * br + 0.587 * bg + 0.114 * bb;
          }
        }

        if (validTaps > 0) {
          const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
          const scale = lum / Math.max(1, matchedBgLum);
          const relErr = Math.hypot(
            cr - matchedBr * scale,
            cg - matchedBg * scale,
            cb - matchedBb * scale,
          );
          // Reject pure multiplicative shadows on tinted backgrounds (e.g. warm desk lamps) and gentle
          // near-white penumbras (> 84% luminance) without eroding textured grey Citadel bases or silver metal.
          const matchedBgSat =
            Math.max(matchedBr, matchedBg, matchedBb) - Math.min(matchedBr, matchedBg, matchedBb);
          const isTintedCastShadow =
            matchedBgLum > 140 &&
            matchedBgSat >= 14 &&
            lum > matchedBgLum * 0.48 &&
            lum < matchedBgLum * 1.05 &&
            relErr < 3.6;
          const isGentleShadow =
            matchedBgLum > 140 &&
            lum > matchedBgLum * 0.84 &&
            lum < matchedBgLum * 1.05 &&
            relErr < 12;
          if (!isTintedCastShadow && !isGentleShadow && minScore > 32) {
            mask[pCenter] = 1;
          }
        } else if (bgFlood && hasCamRef && hasCamRef[pCenter] === 1) {
          // Turntable mode: off-plane pixels covered by the camera reference that could not be
          // reached by outer static background flood are foreground (unless matching white coaster paper).
          if (!paperRgb || colorChromaDiff(cr, cg, cb, paperRgb[0], paperRgb[1], paperRgb[2]) > 40) {
            mask[pCenter] = 1;
          }
        } else {
          // Non-turntable (hand-orbit / zoomed): evaluate left & right outer cylinder margins + uniform paper fallback.
          if (!stripComputed) {
            stripComputed = true;
            let sCnt = 0;
            for (let off = 4; off <= 28; off += 4) {
              const lx = rxStart - off;
              if (lx >= 1) {
                const p = (row + lx) * 4;
                lR += rgba[p]; lG += rgba[p + 1]; lB += rgba[p + 2]; sCnt++;
              }
            }
            if (sCnt > 0) {
              lR /= sCnt; lG /= sCnt; lB /= sCnt;
              hasLeft = true;
            }
            sCnt = 0;
            for (let off = 4; off <= 28; off += 4) {
              const rx = rxEnd + off;
              if (rx < width - 1) {
                const p = (row + rx) * 4;
                rR += rgba[p]; rG += rgba[p + 1]; rB += rgba[p + 2]; sCnt++;
              }
            }
            if (sCnt > 0) {
              rR /= sCnt; rG /= sCnt; rB /= sCnt;
              hasRight = true;
            }
            if (!hasLeft && !hasRight) {
              const edgeRow = Math.max(1, y0 - 2) * width;
              let eCnt = 0;
              for (let ex = 2; ex < width - 2; ex += Math.max(2, (width / 16) | 0)) {
                const p = (edgeRow + ex) * 4;
                lR += rgba[p]; lG += rgba[p + 1]; lB += rgba[p + 2]; eCnt++;
              }
              if (eCnt > 0) {
                lR /= eCnt; lG /= eCnt; lB /= eCnt;
                hasLeft = true;
              }
            }
          }

          let minDist = Infinity;
          if (hasLeft) minDist = Math.min(minDist, colorChromaDiff(cr, cg, cb, lR, lG, lB));
          if (hasRight) minDist = Math.min(minDist, colorChromaDiff(cr, cg, cb, rR, rG, rB));
          if (paperRgb) minDist = Math.min(minDist, colorChromaDiff(cr, cg, cb, paperRgb[0], paperRgb[1], paperRgb[2]));
          if (minDist < Infinity && minDist > 40) {
            mask[pCenter] = 1;
          }
        }
      }
    }

    // 3x3 majority denoise + small-speckle removal + internal enclosed hole fill.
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
    const minCompPx = Math.max(24, Math.round((x1 - x0) * (y1 - y0) * 0.001));
    const anchorRadius = Math.max(36, (x1 - x0) * 0.44);
    const comps: { pixels: Int32Array; distToCenter: number }[] = [];

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const start = y * width + x;
        if (clean[start] === 0 || visited[start] === 1) continue;
        let head = 0;
        let tail = 0;
        let minD = Infinity;
        queue[tail++] = start;
        visited[start] = 1;
        while (head < tail) {
          const cur = queue[head++];
          const cy = (cur / width) | 0;
          const cx = cur - cy * width;
          const d = Math.hypot(cx - centerProj.u, cy - centerProj.v);
          if (d < minD) minD = d;
          if (cx > x0 && clean[cur - 1] === 1 && visited[cur - 1] === 0) { visited[cur - 1] = 1; queue[tail++] = cur - 1; }
          if (cx < x1 && clean[cur + 1] === 1 && visited[cur + 1] === 0) { visited[cur + 1] = 1; queue[tail++] = cur + 1; }
          if (cy > y0 && clean[cur - width] === 1 && visited[cur - width] === 0) { visited[cur - width] = 1; queue[tail++] = cur - width; }
          if (cy < y1 && clean[cur + width] === 1 && visited[cur + width] === 0) { visited[cur + width] = 1; queue[tail++] = cur + width; }
        }
        if (tail >= minCompPx) {
          comps.push({ pixels: queue.slice(0, tail), distToCenter: minD });
        }
      }
    }

    const hasAnchored = comps.some((c) => c.distToCenter < anchorRadius);
    for (const c of comps) {
      if (!hasAnchored || c.distToCenter < anchorRadius * 1.3) {
        for (let i = 0; i < c.pixels.length; i++) out[c.pixels[i]] = 1;
      }
    }

    // Fill only small enclosed pinholes (<= 48 px) so genuine open gaps (between legs, under claws,
    // inside ruin windows) remain open and never trap background paper pixels inside the silhouette!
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
      for (let x = x0; x <= x1; x++) {
        const start = y * width + x;
        if (out[start] !== 0 || bgReach[start] !== 0) continue;
        let head = 0;
        let tail = 0;
        bgReach[start] = 1;
        queue[tail++] = start;
        while (head < tail) {
          const cur = queue[head++];
          const cy = (cur / width) | 0;
          const cx = cur - cy * width;
          if (cx > x0 && out[cur - 1] === 0 && bgReach[cur - 1] === 0) { bgReach[cur - 1] = 1; queue[tail++] = cur - 1; }
          if (cx < x1 && out[cur + 1] === 0 && bgReach[cur + 1] === 0) { bgReach[cur + 1] = 1; queue[tail++] = cur + 1; }
          if (cy > y0 && out[cur - width] === 0 && bgReach[cur - width] === 0) { bgReach[cur - width] = 1; queue[tail++] = cur - width; }
          if (cy < y1 && out[cur + width] === 0 && bgReach[cur + width] === 0) { bgReach[cur + width] = 1; queue[tail++] = cur + width; }
        }
        if (tail <= 160) {
          for (let i = 0; i < tail; i++) out[queue[i]] = 1;
        }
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
  const effThr = Math.min(consensusThreshold, 0.74);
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
          if (frac >= effThr) {
            field[idx3(ix + 1, iy + 1, iz + 1)] = frac;
          }
        }
      }
    }
  }

  keepLargestConnectedComponent3D(field, px, py, pz, effThr);

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let maxZ = -Infinity;
  let count = 0;

  for (let iz = 1; iz <= nz; iz++) {
    const wz = zStart + (iz - 0.5) * dz;
    for (let iy = 1; iy <= ny; iy++) {
      const wy = yStart + (iy - 0.5) * dy;
      for (let ix = 1; ix <= nx; ix++) {
        if (field[idx3(ix, iy, iz)] < effThr) continue;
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
  const padM = searchVolume.radiusM >= 0.09 ? 0.01 : 0.008;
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

function selectInlierViewIndices(views: OrbitScanView[]): number[] {
  const all = views.map((_, i) => i);
  if (views.length < 9) return all;
  const errs = views
    .map((v) => (Number.isFinite(v.pose.reprojErrorPx) ? v.pose.reprojErrorPx : 5))
    .sort((a, b) => a - b);
  const medErr = errs[errs.length >> 1];
  const cutoff = Math.max(1.25, medErr * 2.6);
  const kept = all.filter((i) => (views[i].pose.reprojErrorPx ?? 0) <= cutoff);
  return kept.length >= 8 ? kept : all;
}

/**
 * Reconstructs a watertight, UV-textured & vertex-colored, metric 3D surface mesh from calibrated
 * multi-view orbit images around a fiducial anchor using:
 *  1. Weighted Volumetric TSDF Fusion (when per-view depth maps are present) OR Soft-Alpha Visual Hull +
 *     Multi-View Photometric Consistency Space Carving (carves concavities when depth maps are absent)
 *  2. Largest-component 3D denoising + subtle scalar smoothing
 *  3. Naive Surface Nets watertight surface extraction + gentle 1-pass curvature-preserving Taubin smoothing
 *  4. Visibility-checked, normal-weighted multi-view vertex coloring + UV PNG texture atlas baking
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
    normalizedRgbas?: Uint8ClampedArray[];
    adaptiveResolution?: boolean;
    usePhotometricCarving?: boolean;
    bakeUvTexture?: boolean;
    textureSize?: number;
  } = {},
): ReconstructedMeshData {
  if (views.length < 3) {
    throw new Error('Need at least 3 orbit viewpoints to reconstruct a 3D mesh.');
  }

  const hasDepth = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length >= 3;
  const nx = options.gridXY ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 88 : 56);
  const ny = options.gridXY ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 88 : 56);
  const nz = options.gridZ ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 96 : 64);
  // Strict visual-hull consensus prevents uncarved wings and shadow halos from inflating metric bounds.
  const defaultConsensus =
    views.length >= 11 ? 0.89 : views.length >= 9 ? 0.85 : views.length >= 7 ? 0.81 : 0.78;
  const consensusThreshold = options.consensusThreshold ?? defaultConsensus;

  const prepared =
    options.normalizedRgbas && options.normalizedRgbas.length === views.length
      ? { gains: views.map(() => [1, 1, 1] as [number, number, number]), normRgbas: options.normalizedRgbas }
      : computePerViewExposureGains(views, options.tagSpecs ?? []);

  // 1. Obtain foreground silhouette masks for all views (prefer multi-view plane-parallax model).
  const masks =
    options.precomputedMasks && options.precomputedMasks.length === views.length
      ? options.precomputedMasks
      : extractMultiViewPlaneParallaxMasks(views, volume, 'mini', options.tagSpecs, prepared);

  const inlierIdxs = selectInlierViewIndices(views);
  const activeViews = inlierIdxs.map((i) => views[i]);
  const activeMasks = inlierIdxs.map((i) => masks[i]);
  const activeRgbas = inlierIdxs.map((i) => prepared.normRgbas[i]);
  const projectors = buildFastViewProjectors(activeViews);

  // 2. Carve padded 3D occupancy scalar field (1-voxel zero border guarantees watertight surface).
  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  // Lift carving 1.5 mm above z = 0 so flat coaster ink/crosshairs and floor shadows never carve as a bottom slab.
  const zStart = volume.baseZM + 0.0015;

  const grid: GridSpec = { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart };

  const activeDepthCount = activeViews.filter(
    (v) => v.depthMap && v.depthMap.length === v.width * v.height,
  ).length;

  let carved =
    activeDepthCount >= 3
      ? fuseDepthMapsToTsdf(activeViews, projectors, activeMasks, volume, grid, consensusThreshold)
      : (() => {
          const vh = computeVisualHullField(activeViews, projectors, activeMasks, volume, grid, consensusThreshold);
          if (options.usePhotometricCarving !== false && activeViews.length >= 4 && vh.occupiedVoxels >= 28) {
            return carvePhotometricConcavities(vh, activeViews, projectors, activeMasks, activeRgbas, grid);
          }
          return { ...vh, mode: 'visual-hull' as const, carvedConcavityVoxels: 0 };
        })();

  if (carved.occupiedVoxels < 10) {
    throw new Error(
      'Could not isolate the model inside the fiducial ring. Keep the coaster flat, avoid overlapping the tags, and ensure good lighting.',
    );
  }

  const field = carved.field;
  const effectiveThreshold = carved.effectiveThreshold;
  const occupiedVoxels = carved.occupiedVoxels;

  const smooth = smoothScalarField3D(field, px, py, pz);
  // Iso-level 0.52 aligns the Surface Nets mesh cleanly on the true silhouette boundary rather than +1 voxel outside.
  const rawMesh = extractSurfaceNets(smooth, px, py, pz, 0.52, xStart - dx, yStart - dy, zStart - dz, dx, dy, dz);
  if (rawMesh.indices.length === 0) {
    throw new Error('Surface extraction produced an empty mesh.');
  }

  // Gentle 1-pass curvature-preserving Taubin smoothing keeps miniature sharp details crisp.
  taubinSmoothMesh(rawMesh.positions, rawMesh.indices, 1);
  let finalPositions = rawMesh.positions;
  let finalIndices = rawMesh.indices;
  let finalNormals = computeVertexNormals(finalPositions, finalIndices);
  let finalColors = projectVertexColorsFromViews(
    finalPositions,
    finalNormals,
    finalIndices,
    activeViews,
    projectors,
    activeMasks,
    activeRgbas,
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
    effectiveThreshold,
  );

  let uvs: Float32Array | undefined;
  let texturePng: Uint8Array | undefined;
  let textureWidth: number | undefined;
  let textureHeight: number | undefined;

  if (options.bakeUvTexture !== false) {
    const texSize =
      options.textureSize ??
      (activeDepthCount >= 3 || activeViews.length >= 16 || options.adaptiveResolution ? 384 : 256);
    const baked = bakeUvTextureAtlas(
      finalPositions,
      finalNormals,
      finalColors,
      finalIndices,
      activeViews,
      projectors,
      activeMasks,
      activeRgbas,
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
      effectiveThreshold,
      texSize,
      texSize,
    );
    finalPositions = baked.positions;
    finalNormals = baked.normals;
    finalColors = baked.colors;
    finalIndices = baked.indices;
    uvs = baked.uvs;
    texturePng = baked.texturePng;
    textureWidth = baked.textureWidth;
    textureHeight = baked.textureHeight;
  }

  // Auto-tight-crop into centered object-local coordinates with exact metric base at Z = 0.
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  const vCount = finalPositions.length / 3;
  for (let i = 0; i < vCount; i++) {
    const x = finalPositions[i * 3];
    const y = finalPositions[i * 3 + 1];
    const z = finalPositions[i * 3 + 2];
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
    finalPositions[i * 3] -= cx;
    finalPositions[i * 3 + 1] -= cy;
    finalPositions[i * 3 + 2] -= minZ;
  }

  return {
    positions: finalPositions,
    normals: finalNormals,
    colors: finalColors,
    indices: finalIndices,
    ...(uvs ? { uvs } : {}),
    ...(texturePng ? { texturePng, textureWidth, textureHeight } : {}),
    vertexCount: vCount,
    triangleCount: finalIndices.length / 3,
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
 * Embeds `TEXCOORD_0` + `baseColorTexture` PNG image buffer when present alongside `COLOR_0`.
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
  const hasTexturedAtlas =
    Boolean(meshData.uvs && meshData.uvs.length === vCount * 2) &&
    Boolean(meshData.texturePng && meshData.texturePng.byteLength > 0);
  const uvGltf = hasTexturedAtlas ? new Float32Array(meshData.uvs!) : null;
  const pngBytes = hasTexturedAtlas ? meshData.texturePng! : null;

  const posBytes = posGltf.byteLength;
  const normBytes = normGltf.byteLength;
  const colBytes = colGltf.byteLength;
  const uvBytes = uvGltf ? uvGltf.byteLength : 0;
  const idxBytes = idxGltf.byteLength;
  const pngBytesLen = pngBytes ? pngBytes.byteLength : 0;
  const binRawLength = posBytes + normBytes + colBytes + uvBytes + idxBytes + pngBytesLen;
  const binPaddedLength = (binRawLength + 3) & ~3;

  const bufferViews: Array<Record<string, unknown>> = [
    { buffer: 0, byteOffset: 0, byteLength: posBytes, target: 34962 },
    { buffer: 0, byteOffset: posBytes, byteLength: normBytes, target: 34962 },
    { buffer: 0, byteOffset: posBytes + normBytes, byteLength: colBytes, target: 34962 },
  ];
  const accessors: Array<Record<string, unknown>> = [
    { bufferView: 0, componentType: 5126, count: vCount, type: 'VEC3', min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
    { bufferView: 1, componentType: 5126, count: vCount, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: vCount, type: 'VEC3' },
  ];

  let nextOffset = posBytes + normBytes + colBytes;
  const attributes: Record<string, number> = { POSITION: 0, NORMAL: 1, COLOR_0: 2 };

  if (uvGltf) {
    const uvBvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: nextOffset, byteLength: uvBytes, target: 34962 });
    const uvAccIdx = accessors.length;
    accessors.push({ bufferView: uvBvIdx, componentType: 5126, count: vCount, type: 'VEC2' });
    attributes.TEXCOORD_0 = uvAccIdx;
    nextOffset += uvBytes;
  }

  const idxBvIdx = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: nextOffset, byteLength: idxBytes, target: 34963 });
  const idxAccIdx = accessors.length;
  accessors.push({ bufferView: idxBvIdx, componentType: 5125, count: iCount, type: 'SCALAR' });
  nextOffset += idxBytes;

  let pngBvIdx = -1;
  if (pngBytes) {
    pngBvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: nextOffset, byteLength: pngBytesLen });
    nextOffset += pngBytesLen;
  }

  const gltfJson: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'AR-of-War OrbitScanner' },
    scene: 0,
    scenes: [{ name, nodes: [0] }],
    nodes: [{ name, mesh: 0 }],
    materials: [
      {
        name: hasTexturedAtlas ? 'ScannedTexturedMat' : 'ScannedVertexColorMat',
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          ...(hasTexturedAtlas ? { baseColorTexture: { index: 0 } } : {}),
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
            attributes,
            indices: idxAccIdx,
            material: 0,
          },
        ],
      },
    ],
    buffers: [{ byteLength: binRawLength }],
    bufferViews,
    accessors,
  };

  if (hasTexturedAtlas && pngBvIdx >= 0) {
    gltfJson.samplers = [{ magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 }];
    gltfJson.images = [{ bufferView: pngBvIdx, mimeType: 'image/png', name: `${name}-albedo` }];
    gltfJson.textures = [{ sampler: 0, source: 0, name: `${name}-texture` }];
  }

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
  if (uvGltf) {
    u8.set(new Uint8Array(uvGltf.buffer), offset);
    offset += uvBytes;
  }
  u8.set(new Uint8Array(idxGltf.buffer), offset);
  offset += idxBytes;
  if (pngBytes) {
    u8.set(pngBytes, offset);
  }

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
 * Automatic 3D scan reconstruction runner:
 *  1. Auto-calibrates phone camera focal length & optional radial distortion (k1, k2) from fiducials
 *  2. Optionally runs WebGPU/WASM neural foreground matting & monocular depth estimation (or uses
 *     precomputed view.alphaMask / view.depthMap, or fast plane-parallax + GrabCut cutouts)
 *  3. Runs Weighted Volumetric TSDF Fusion (when depth maps are available) or Photometric Space
 *     Carving + Visual Hull, Surface Nets, gentle Taubin smoothing, UV texture atlas baking, and GLB export
 */
export async function runOrbitScanReconstruction(
  rawViews: OrbitScanView[],
  volume: ScanVolume,
  kind: ScanTargetKind,
  name: string,
  options: OrbitScanOptions = {},
): Promise<OrbitScanResult> {
  const t0 = performance.now();
  const initialTagSpecs = options.tagSpecs ?? getScanCoasterTags(kind);

  options.onProgress?.('Auto-calibrating camera lens from fiducials...');
  const { views: calibratedViews, calibratedFovDeg, resolvedTagSpecs } = autoCalibrateViewsFromTags(
    rawViews,
    initialTagSpecs,
  );

  const isFullSheet = isFullSheetCoasterTags(resolvedTagSpecs);

  // Generous coarse search volume keeping tight left/right room-background margins inside portrait frames.
  const searchVolume: ScanVolume = {
    centerXM: volume.centerXM,
    centerYM: volume.centerYM,
    baseZM: volume.baseZM,
    radiusM: Math.max(volume.radiusM, isFullSheet ? 0.095 : kind === 'mini' ? 0.068 : 0.125),
    heightM: Math.max(volume.heightM, isFullSheet ? 0.19 : kind === 'mini' ? 0.14 : 0.2),
  };

  const isGaussianSplat = options.outputFormat === 'gaussian-splat';
  let views = calibratedViews;
  // Differentiable 3DGS builds its own multi-view floor/turntable background model & photometric
  // carving; skip single-view portrait neural matting (which shreds tabletop minis on fiducial
  // coasters) and slow per-view monocular depth estimation for gaussian-splat output.
  if (options.useNeuralMatting && !isGaussianSplat) {
    const matted = await precomputeNeuralMattesForViews(views, searchVolume, {
      tagSpecs: resolvedTagSpecs,
      useNeural: true,
      onProgress: options.onProgress,
    });
    views = matted.views;
  }
  if (options.useDepthEstimation && !isGaussianSplat) {
    const depthRes = await precomputeDepthMapsForViews(views, searchVolume, {
      tagSpecs: resolvedTagSpecs,
      onProgress: options.onProgress,
    });
    views = depthRes.views;
  }

  const hasDepthMaps = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length >= 3;
  const useHighRes = Boolean(options.adaptiveResolution || hasDepthMaps || views.length >= 16);
  const gridXY = options.gridXY ?? (useHighRes ? (kind === 'mini' ? 96 : 88) : kind === 'mini' ? 68 : 64);
  const gridZ = options.gridZ ?? (useHighRes ? (kind === 'mini' ? 108 : 76) : kind === 'mini' ? 76 : 56);

  const inlierIdxs = selectInlierViewIndices(views);
  const inlierViews = inlierIdxs.map((i) => views[i]);
  const consensusThreshold =
    inlierViews.length >= 11 ? 0.89 : inlierViews.length >= 9 ? 0.85 : inlierViews.length >= 7 ? 0.8 : 0.76;

  options.onProgress?.(`Extracting ${views.length} plane-parallax silhouettes & carving 3D mesh...`);
  const prepared = computePerViewExposureGains(views, resolvedTagSpecs);
  const masks = extractMultiViewPlaneParallaxMasks(views, searchVolume, kind, resolvedTagSpecs, prepared, {
    ignoreAlphaMask: isGaussianSplat,
  });
  const inlierMasks = inlierIdxs.map((i) => masks[i]);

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
  const tightVolume = findTightObjectVolume(inlierViews, inlierMasks, searchVolume, consensusThreshold) ?? searchVolume;

  if (options.outputFormat === 'gaussian-splat') {
    try {
      const activeViews = inlierViews.length >= 3 ? inlierViews : views;
      const activeMasks = inlierViews.length >= 3 ? inlierMasks : masks;
      const activeRgbas = inlierViews.length >= 3 ? inlierIdxs.map((i) => prepared.normRgbas[i]) : prepared.normRgbas;
      const splatData = reconstructGaussianSplatFromOrbitViews(activeViews, tightVolume, {
        kind,
        gridXY,
        gridZ,
        consensusThreshold,
        tagSpecs: resolvedTagSpecs,
        precomputedMasks: activeMasks,
        normalizedRgbas: activeRgbas,
        adaptiveResolution: options.adaptiveResolution,
        usePhotometricCarving: options.usePhotometricCarving,
        maxSplats: options.maxSplats,
        optimizeEpochs: options.optimizeEpochs,
        onProgress: options.onProgress,
      });
      const { glbBuffer, supportPlanes } = await exportGaussianSplatToGlb(splatData, name);
      const summaryMeshData: ReconstructedMeshData = {
        positions: splatData.centers,
        normals: new Float32Array(0),
        colors: splatData.colorsLinear,
        indices: new Uint32Array(0),
        vertexCount: splatData.count,
        triangleCount: 0,
        sizeM: splatData.sizeM,
        occupiedVoxels: splatData.count,
      };
      return {
        meshData: summaryMeshData,
        splatData,
        glbBuffer,
        supportPlanes,
        calibratedFovDeg,
        elapsedMs: Math.round(performance.now() - t0),
        diagnostics,
        reconstructionMode: 'gaussian-splat',
      };
    } catch (err) {
      if (diagnostics) {
        throw new OrbitScanError(err instanceof Error ? err.message : String(err), diagnostics);
      }
      throw err;
    }
  }

  let meshData: ReconstructedMeshData;
  try {
    meshData = reconstructMeshDataFromOrbitViews(views, tightVolume, {
      gridXY,
      gridZ,
      consensusThreshold,
      tagSpecs: resolvedTagSpecs,
      precomputedMasks: masks,
      normalizedRgbas: prepared.normRgbas,
      adaptiveResolution: options.adaptiveResolution,
      usePhotometricCarving: options.usePhotometricCarving,
      bakeUvTexture: options.bakeUvTexture,
      textureSize: options.textureSize,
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
    reconstructionMode: hasDepthMaps ? 'tsdf' : options.usePhotometricCarving !== false ? 'photometric-vh' : 'visual-hull',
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

export function smoothScalarField3D(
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

export function extractSurfaceNets(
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

export function taubinSmoothMesh(positions: Float32Array, indices: Uint32Array, iterations: number): void {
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
      const dx = mx * inv - tmp[v * 3];
      const dy = my * inv - tmp[v * 3 + 1];
      const dz = mz * inv - tmp[v * 3 + 2];
      // Curvature-preserving damping: soften high-frequency stair-stepping while preserving sharp edges.
      const disp = Math.hypot(dx, dy, dz);
      const damp = disp > 0.0012 ? 0.55 : 1.0;
      positions[v * 3] = tmp[v * 3] + factor * damp * dx;
      positions[v * 3 + 1] = tmp[v * 3 + 1] + factor * damp * dy;
      positions[v * 3 + 2] = tmp[v * 3 + 2] + factor * damp * dz;
    }
  };

  for (let it = 0; it < iterations; it++) {
    step(0.24);
    step(-0.25);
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
  indices: Uint32Array,
  views: OrbitScanView[],
  projectors: FastViewProjector[],
  masks: Uint8Array[],
  normRgbas: Uint8ClampedArray[],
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
  const hasColor = new Uint8Array(nVerts);
  const stepDist = Math.min(dx, dy, dz) * 1.35;
  const maxBoxDiag = Math.max(px * dx, py * dy, pz * dz);
  const tmpProj = new Float64Array(3);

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
    const maxMarch = Math.min(dist - stepDist * 2, maxBoxDiag);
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

    let nearR = 0;
    let nearG = 0;
    let nearB = 0;
    let nearW = 0;

    for (let k = 0; k < views.length; k++) {
      const p = projectors[k];
      const toX = p.camX - vx;
      const toY = p.camY - vy;
      const toZ = p.camZ - vz;
      const dist = Math.hypot(toX, toY, toZ) + 1e-9;
      const ux = toX / dist;
      const uy = toY / dist;
      const uz = toZ / dist;

      const cosAngle = nx * ux + ny * uy + nz * uz;
      if (cosAngle < 0.08) continue;

      if (!projectFastInto(p, vx, vy, vz, tmpProj)) continue;
      const u = Math.round(tmpProj[0]);
      const vp = Math.round(tmpProj[1]);
      if (u < 1 || u >= p.width - 1 || vp < 1 || vp >= p.height - 1) continue;

      if (isOccluded(vx, vy, vz, ux, uy, uz, dist)) continue;

      const baseW = cosAngle * cosAngle * p.poseQuality;
      const rgba = normRgbas[k];
      const mIdx = vp * p.width + u;

      if (masks[k][mIdx] > 0) {
        const pIdx = mIdx * 4;
        const lr = srgbToLinear(rgba[pIdx] / 255);
        const lg = srgbToLinear(rgba[pIdx + 1] / 255);
        const lb = srgbToLinear(rgba[pIdx + 2] / 255);
        const w = baseW * (erodedMasks[k][mIdx] > 0 ? 1.0 : 0.15);
        rSum += lr * w;
        gSum += lg * w;
        bSum += lb * w;
        wSum += w;
      } else {
        // Check 1-px neighborhood for a foreground pixel (never sample background coaster/table!).
        let foundNb = -1;
        for (const [ox, oy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const nIdx = (vp + oy) * p.width + (u + ox);
          if (erodedMasks[k][nIdx] > 0) {
            foundNb = nIdx;
            break;
          }
          if (foundNb < 0 && masks[k][nIdx] > 0) foundNb = nIdx;
        }
        if (foundNb >= 0) {
          const pIdx = foundNb * 4;
          const w = baseW * 0.25;
          nearR += srgbToLinear(rgba[pIdx] / 255) * w;
          nearG += srgbToLinear(rgba[pIdx + 1] / 255) * w;
          nearB += srgbToLinear(rgba[pIdx + 2] / 255) * w;
          nearW += w;
        }
      }
    }

    if (wSum > 1e-5) {
      colors[i * 3] = rSum / wSum;
      colors[i * 3 + 1] = gSum / wSum;
      colors[i * 3 + 2] = bSum / wSum;
      hasColor[i] = 1;
    } else if (nearW > 1e-5) {
      colors[i * 3] = nearR / nearW;
      colors[i * 3 + 1] = nearG / nearW;
      colors[i * 3 + 2] = nearB / nearW;
      hasColor[i] = 1;
    }
  }

  // Diffuse colors into unseen underside/crevice vertices from neighboring mesh vertices.
  const neighbors: number[][] = Array.from({ length: nVerts }, () => []);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    neighbors[a].push(b, c);
    neighbors[b].push(a, c);
    neighbors[c].push(a, b);
  }

  for (let pass = 0; pass < 6; pass++) {
    let updated = 0;
    const newlyColored: number[] = [];
    for (let i = 0; i < nVerts; i++) {
      if (hasColor[i]) continue;
      const nbs = neighbors[i];
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      for (let j = 0; j < nbs.length; j++) {
        const nb = nbs[j];
        if (!hasColor[nb]) continue;
        sr += colors[nb * 3];
        sg += colors[nb * 3 + 1];
        sb += colors[nb * 3 + 2];
        cnt++;
      }
      if (cnt > 0) {
        colors[i * 3] = (sr / cnt) * 0.88;
        colors[i * 3 + 1] = (sg / cnt) * 0.88;
        colors[i * 3 + 2] = (sb / cnt) * 0.88;
        newlyColored.push(i);
        updated++;
      }
    }
    for (const i of newlyColored) hasColor[i] = 1;
    if (updated === 0) break;
  }

  for (let i = 0; i < nVerts; i++) {
    if (!hasColor[i]) {
      colors[i * 3] = 0.14;
      colors[i * 3 + 1] = 0.14;
      colors[i * 3 + 2] = 0.16;
    }
  }

  return colors;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

export {
  computeDeterministicAlphaMatte,
  computeScanRoiBox,
  getSharedNeuralMatting,
  NeuralForegroundMatting,
  precomputeNeuralMattesForViews,
} from './neuralMatting';
export type { NeuralMattingBackend, NeuralMattingOptions, ScanRoiBox } from './neuralMatting';
export {
  alignRelativeDepthToMetricPlane,
  getSharedDepthEstimator,
  MonocularDepthEstimator,
  precomputeDepthMapsForViews,
} from './depthEstimator';
export type { DepthAlignmentResult, DepthBackend, DepthEstimatorOptions } from './depthEstimator';
export {
  buildFastViewProjectors,
  carvePhotometricConcavities,
  computeVisualHullField,
  fuseDepthMapsToTsdf,
} from './tsdfFusion';
export type { FastViewProjector, GridSpec, VolumetricCarveResult } from './tsdfFusion';
export {
  bakeUvTextureAtlas,
  encodeRgbaToPngAsync,
  encodeRgbaToPngSync,
  unwrapMeshToUvAtlas,
} from './uvTextureBaker';
export type { BakedUvTextureResult, UnwrappedAtlasMesh } from './uvTextureBaker';
