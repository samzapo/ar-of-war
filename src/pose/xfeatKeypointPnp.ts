import {
  rasterizeGaussianSplatBuffers,
  RawGaussianSplatBuffers,
  subsampleGaussianSplatBuffers,
} from '../render/splatRasterizer';
import { BoardCameraPose, CameraIntrinsics } from '../types/game';
import { extractRbriefDescriptor, rbriefSimilarity } from '../vision/learnedFeatures';
import {
  estimateCameraIntrinsics,
  projectBoardPoint,
  unprojectPixelToPlaneZ,
} from '../vision/pnpSolver';

const XFEAT_ONNX_URL = 'https://huggingface.co/Inbolt/xfeat/resolve/main/xfeat_cpu.onnx';
const XFEAT_W = 640;
const XFEAT_H = 480;
const ATLAS_TILE = 160; // 4 cols x 3 rows = 12 canonical 30-deg views fit exactly in 640 x 480!
const ATLAS_COLS = 4;
const ATLAS_ROWS = 3;

export interface LocalKeypoint {
  u: number;
  v: number;
  score: number;
  /** Either 64-dim L2-normalized float XFeat descriptor or undefined when rBRIEF fallback is used. */
  xfeatDesc?: Float32Array;
  /** 256-bit (8 x uint32) rotation-invariant rBRIEF fallback descriptor. */
  rbriefWords?: Uint32Array;
}

export interface ModelKeypoint3D extends LocalKeypoint {
  /** Exact 3D object-local Board Z-up coordinate (meters) unprojected from 3DGS depth buffer. */
  lx: number;
  ly: number;
  lz: number;
  canonicalViewAzRad: number;
}

export interface KeypointCorrespondence2D3D {
  u: number;
  v: number;
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  lx: number;
  ly: number;
  lz: number;
  similarity: number;
}

export interface PlanarSe2PnpResult {
  xM: number;
  yM: number;
  yawRad: number;
  inliers: number;
  totalMatches: number;
  confidence: number;
  backend: 'xfeat-webgpu' | 'xfeat-wasm' | 'rbrief-fallback';
}

export interface KeypointModelBank {
  backend: 'xfeat-webgpu' | 'xfeat-wasm' | 'rbrief-fallback';
  keypoints: ModelKeypoint3D[];
}

function normalizeAngleRad(a: number): number {
  let out = a % (2 * Math.PI);
  if (out <= -Math.PI) out += 2 * Math.PI;
  if (out > Math.PI) out -= 2 * Math.PI;
  return out;
}

function makeLookAtPose(eye: [number, number, number], target: [number, number, number]): BoardCameraPose {
  const norm = (v: [number, number, number]): [number, number, number] => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross = (a: [number, number, number], b: [number, number, number]): [number, number, number] => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const f = norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  const r = norm(cross(f, [0, 0, 1]));
  const d = cross(f, r);
  const R = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]];
  const t: [number, number, number] = [
    -(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]),
    -(R[3] * eye[0] + R[4] * eye[1] + R[5] * eye[2]),
    -(R[6] * eye[0] + R[7] * eye[1] + R[8] * eye[2]),
  ];
  return { R, t, reprojErrorPx: 0, visibleTagIds: [], timestampMs: 0 };
}

/**
 * Deterministic pure-TS corner + rotation-invariant rBRIEF keypoint extractor used offline or
 * when WebGPU/ONNX XFeat is unavailable.
 */
export function extractFallbackRbriefKeypoints(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxPoints = 96,
  roi?: { x0: number; y0: number; x1: number; y1: number },
  alphaMask?: Float32Array,
): LocalKeypoint[] {
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }

  const x0 = Math.max(16, roi ? Math.floor(roi.x0) : 16);
  const y0 = Math.max(16, roi ? Math.floor(roi.y0) : 16);
  const x1 = Math.min(width - 17, roi ? Math.ceil(roi.x1) : width - 17);
  const y1 = Math.min(height - 17, roi ? Math.ceil(roi.y1) : height - 17);
  if (x1 <= x0 || y1 <= y0) return [];

  // Fast Harris/Shi-Tomasi corner score on 2px stride with 4px non-max suppression.
  const cands: Array<{ x: number; y: number; score: number }> = [];
  for (let y = y0; y <= y1; y += 2) {
    const r1 = y * width;
    for (let x = x0; x <= x1; x += 2) {
      if (alphaMask && alphaMask[r1 + x] < 0.45) continue;
      let ixx = 0, iyy = 0, ixy = 0;
      for (const oy of [-1, 0, 1]) {
        const rr = (y + oy) * width;
        for (const ox of [-1, 0, 1]) {
          const gx = gray[rr + x + ox + 1] - gray[rr + x + ox - 1];
          const gy = gray[(y + oy + 1) * width + x + ox] - gray[(y + oy - 1) * width + x + ox];
          ixx += gx * gx;
          iyy += gy * gy;
          ixy += gx * gy;
        }
      }
      const tr = ixx + iyy;
      const det = ixx * iyy - ixy * ixy;
      const resp = det - 0.04 * tr * tr;
      if (resp > 12000) {
        cands.push({ x, y, score: resp });
      }
    }
  }
  cands.sort((a, b) => b.score - a.score);

  const out: LocalKeypoint[] = [];
  const minSepSq = 16; // 4 px NMS
  for (const c of cands) {
    if (out.length >= maxPoints) break;
    let tooClose = false;
    for (const kept of out) {
      const dx = kept.u - c.x;
      const dy = kept.v - c.y;
      if (dx * dx + dy * dy < minSepSq) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;
    const desc = extractRbriefDescriptor(gray, width, height, c.x, c.y);
    if (!desc) continue;
    out.push({ u: c.x + 0.5, v: c.y + 0.5, score: c.score, rbriefWords: desc.words });
  }
  return out;
}

/**
 * Decodes XFeat ONNX outputs (`descriptor_map [1,64,60,80]`, `keypoint_logits [1,65,60,80]`,
 * `reliability [1,1,60,80]`) into top-K sub-pixel keypoints with L2-normalized 64-dim descriptors.
 */
export function decodeXFeatOutputTensors(
  descriptorMap: Float32Array,
  keypointLogits: Float32Array,
  reliability: Float32Array,
  maxPoints = 320,
  minScore = 0.015,
): LocalKeypoint[] {
  const gH = 60;
  const gW = 80;
  const cells = gH * gW;
  const raw: Array<{ u: number; v: number; score: number; cellIdx: number }> = [];

  for (let cy = 0; cy < gH; cy++) {
    for (let cx = 0; cx < gW; cx++) {
      const cellIdx = cy * gW + cx;
      const rel = reliability[cellIdx];
      if (rel < 0.08) continue;

      let maxL = -Infinity;
      let bestC = 0;
      let bestSubL = -Infinity;
      for (let c = 0; c < 65; c++) {
        const val = keypointLogits[c * cells + cellIdx];
        if (val > maxL) maxL = val;
        if (c < 64 && val > bestSubL) {
          bestSubL = val;
          bestC = c;
        }
      }
      let expSum = 0;
      for (let c = 0; c < 65; c++) {
        expSum += Math.exp(keypointLogits[c * cells + cellIdx] - maxL);
      }
      const prob = Math.exp(bestSubL - maxL) / Math.max(1e-8, expSum);
      const score = prob * rel;
      if (score < minScore) continue;

      const u = cx * 8 + (bestC & 7) + 0.5;
      const v = cy * 8 + (bestC >> 3) + 0.5;
      raw.push({ u, v, score, cellIdx });
    }
  }

  raw.sort((a, b) => b.score - a.score);
  const take = Math.min(maxPoints, raw.length);
  const out: LocalKeypoint[] = [];
  for (let i = 0; i < take; i++) {
    const r = raw[i];
    const desc = new Float32Array(64);
    let normSq = 0;
    for (let d = 0; d < 64; d++) {
      const v = descriptorMap[d * cells + r.cellIdx];
      desc[d] = v;
      normSq += v * v;
    }
    const invN = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
    for (let d = 0; d < 64; d++) desc[d] *= invN;
    out.push({ u: r.u, v: r.v, score: r.score, xfeatDesc: desc });
  }
  return out;
}

/**
 * Minimal 2-point planar SE(2) RANSAC PnP solver:
 * Because each matched 3DGS model keypoint has an exact local height `lz` and known camera pose
 * `(R, t)`, unprojecting its observed pixel `(u, v)` onto horizontal plane `Z = supportZM + lz`
 * directly recovers its board XY `(bx, by)`. Two rigid-distance-consistent correspondences solve
 * `(xM, yM, yawRad)` in closed form, followed by exact 2D Procrustes refinement over all inliers.
 */
export function solvePlanarSe2RansacFrom2d3d(
  corrs: readonly KeypointCorrespondence2D3D[],
  supportZM: number,
  options: {
    inlierThreshPx?: number;
    maxIterations?: number;
    searchCenterM?: { xM: number; yM: number; maxRadiusM: number };
    backend?: PlanarSe2PnpResult['backend'];
  } = {},
): PlanarSe2PnpResult | null {
  if (corrs.length < 3) return null;
  const inlierThreshPx = options.inlierThreshPx ?? 7.5;
  const maxIter = Math.min(options.maxIterations ?? 160, corrs.length * (corrs.length - 1));

  // Pre-unproject each correspondence to its exact horizontal height plane Z = supportZM + lz.
  const lifted: Array<{ c: KeypointCorrespondence2D3D; bx: number; by: number }> = [];
  for (const c of corrs) {
    const hit = unprojectPixelToPlaneZ(c.pose, c.intrinsics, c.u, c.v, supportZM + c.lz);
    if (!hit) continue;
    if (options.searchCenterM) {
      const d = Math.hypot(hit[0] - options.searchCenterM.xM, hit[1] - options.searchCenterM.yM);
      if (d > options.searchCenterM.maxRadiusM + 0.08) continue;
    }
    lifted.push({ c, bx: hit[0], by: hit[1] });
  }
  if (lifted.length < 3) return null;

  let bestInliers: number[] = [];
  let bestScore = -1;
  let bestPose: { xM: number; yM: number; yawRad: number } | null = null;

  let rng = 133742;
  const nextIdx = (lim: number) => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng % lim;
  };

  for (let it = 0; it < maxIter; it++) {
    const ia = nextIdx(lifted.length);
    let ib = nextIdx(lifted.length);
    if (ib === ia) ib = (ia + 1) % lifted.length;
    const A = lifted[ia];
    const B = lifted[ib];

    const dlx = B.c.lx - A.c.lx;
    const dly = B.c.ly - A.c.ly;
    const distLocal = Math.hypot(dlx, dly);
    if (distLocal < 0.006) continue;

    const dbx = B.bx - A.bx;
    const dby = B.by - A.by;
    const distBoard = Math.hypot(dbx, dby);
    if (Math.abs(distBoard - distLocal) > Math.max(0.014, distLocal * 0.35)) continue;

    const yaw = normalizeAngleRad(Math.atan2(dby, dbx) - Math.atan2(dly, dlx));
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const xM = A.bx - (cosY * A.c.lx - sinY * A.c.ly);
    const yM = A.by - (sinY * A.c.lx + cosY * A.c.ly);

    if (options.searchCenterM) {
      if (Math.hypot(xM - options.searchCenterM.xM, yM - options.searchCenterM.yM) > options.searchCenterM.maxRadiusM) {
        continue;
      }
    }

    const inliers: number[] = [];
    let wScore = 0;
    for (let k = 0; k < lifted.length; k++) {
      const L = lifted[k];
      const wx = xM + cosY * L.c.lx - sinY * L.c.ly;
      const wy = yM + sinY * L.c.lx + cosY * L.c.ly;
      const wz = supportZM + L.c.lz;
      const proj = projectBoardPoint(L.c.pose, L.c.intrinsics, [wx, wy, wz]);
      if (proj.zCam <= 0.04) continue;
      const errPx = Math.hypot(proj.u - L.c.u, proj.v - L.c.v);
      if (errPx <= inlierThreshPx) {
        inliers.push(k);
        wScore += L.c.similarity * (1 - 0.4 * (errPx / inlierThreshPx));
      }
    }

    if (inliers.length > bestInliers.length || (inliers.length === bestInliers.length && wScore > bestScore)) {
      bestInliers = inliers;
      bestScore = wScore;
      bestPose = { xM, yM, yawRad: yaw };
    }
  }

  if (!bestPose || bestInliers.length < 3) return null;

  // Exact closed-form 2D Procrustes refinement over all inliers
  let mLx = 0, mLy = 0, mBx = 0, mBy = 0, wSum = 0;
  for (const idx of bestInliers) {
    const L = lifted[idx];
    const w = Math.max(0.1, L.c.similarity);
    mLx += w * L.c.lx; mLy += w * L.c.ly;
    mBx += w * L.bx; mBy += w * L.by;
    wSum += w;
  }
  mLx /= wSum; mLy /= wSum; mBx /= wSum; mBy /= wSum;

  let sCos = 0, sSin = 0;
  for (const idx of bestInliers) {
    const L = lifted[idx];
    const w = Math.max(0.1, L.c.similarity);
    const lx = L.c.lx - mLx, ly = L.c.ly - mLy;
    const bx = L.bx - mBx, by = L.by - mBy;
    sCos += w * (lx * bx + ly * by);
    sSin += w * (lx * by - ly * bx);
  }
  const refYaw = Math.hypot(sCos, sSin) > 1e-8 ? Math.atan2(sSin, sCos) : bestPose.yawRad;
  const cR = Math.cos(refYaw);
  const sR = Math.sin(refYaw);
  const refX = mBx - (cR * mLx - sR * mLy);
  const refY = mBy - (sR * mLx + cR * mLy);

  const confidence = Math.min(0.98, 0.35 + 0.08 * bestInliers.length + 0.25 * (bestInliers.length / lifted.length));
  return {
    xM: refX,
    yM: refY,
    yawRad: normalizeAngleRad(refYaw),
    inliers: bestInliers.length,
    totalMatches: lifted.length,
    confidence,
    backend: options.backend ?? 'rbrief-fallback',
  };
}

/**
 * Matches real-frame keypoints against a 3DGS model keypoint bank via mutual-nearest-neighbor +
 * Lowe ratio test (supporting both 64-dim XFeat float descriptors and 256-bit rBRIEF fallback).
 */
export function matchKeypointsTo3dBank(
  obsKeypoints: readonly LocalKeypoint[],
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  modelBank: readonly ModelKeypoint3D[],
  minSim = 0.72,
): KeypointCorrespondence2D3D[] {
  if (obsKeypoints.length === 0 || modelBank.length === 0) return [];
  const useXfeat = Boolean(obsKeypoints[0].xfeatDesc && modelBank[0].xfeatDesc);
  const corrs: KeypointCorrespondence2D3D[] = [];

  for (const obs of obsKeypoints) {
    let bestSim = -1;
    let bestM: ModelKeypoint3D | null = null;
    for (const m of modelBank) {
      let sim = 0;
      if (useXfeat && obs.xfeatDesc && m.xfeatDesc) {
        let dot = 0;
        for (let d = 0; d < 64; d++) dot += obs.xfeatDesc[d] * m.xfeatDesc[d];
        sim = dot;
      } else if (obs.rbriefWords && m.rbriefWords) {
        sim = rbriefSimilarity(obs.rbriefWords, m.rbriefWords);
      } else {
        continue;
      }
      if (sim > bestSim) {
        bestSim = sim;
        bestM = m;
      }
    }
    if (!bestM || bestSim < minSim) continue;
    // Compare Lowe ratio strictly against spatially DISTINCT 3D points (> 12 mm away) so
    // adjacent canonical views of the SAME physical 3D feature never cancel each other out!
    let secondDistinctSim = -1;
    for (const m of modelBank) {
      if (Math.hypot(m.lx - bestM.lx, m.ly - bestM.ly, m.lz - bestM.lz) < 0.012) continue;
      let sim = 0;
      if (useXfeat && obs.xfeatDesc && m.xfeatDesc) {
        let dot = 0;
        for (let d = 0; d < 64; d++) dot += obs.xfeatDesc[d] * m.xfeatDesc[d];
        sim = dot;
      } else if (obs.rbriefWords && m.rbriefWords) {
        sim = rbriefSimilarity(obs.rbriefWords, m.rbriefWords);
      }
      if (sim > secondDistinctSim) secondDistinctSim = sim;
    }
    const ratioOk = secondDistinctSim <= 0 || bestSim >= secondDistinctSim + (useXfeat ? 0.025 : 0.02);
    if (ratioOk) {
      corrs.push({
        u: obs.u,
        v: obs.v,
        pose,
        intrinsics,
        lx: bestM.lx,
        ly: bestM.ly,
        lz: bestM.lz,
        similarity: bestSim,
      });
    }
  }
  return corrs;
}

/**
 * Lazy-loaded XFeat ONNX (2.6 MB, `Inbolt/xfeat/xfeat_cpu.onnx`) keypoint engine with
 * single-pass 4x3 canonical 3DGS atlas extraction and deterministic rBRIEF offline fallback.
 */
export class XFeatKeypointPnpEngine {
  private session: {
    inputNames: readonly string[];
    outputNames: readonly string[];
    run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: Float32Array; dims: readonly number[] }>>;
  } | null = null;
  private ortMod: { Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown } | null = null;
  private backend: 'xfeat-webgpu' | 'xfeat-wasm' | 'rbrief-fallback' = 'rbrief-fallback';
  private loadingPromise: Promise<boolean> | null = null;
  private bankCache = new Map<string, KeypointModelBank>();

  get activeBackend(): 'xfeat-webgpu' | 'xfeat-wasm' | 'rbrief-fallback' {
    return this.backend;
  }

  get isNeuralReady(): boolean {
    return this.session !== null;
  }

  async ensureLoaded(onProgress?: (msg: string) => void): Promise<'xfeat-webgpu' | 'xfeat-wasm' | 'rbrief-fallback'> {
    if (this.session) return this.backend;
    if (this.loadingPromise) {
      await this.loadingPromise;
      return this.backend;
    }

    this.loadingPromise = (async () => {
      try {
        if (typeof navigator !== 'undefined' && navigator.onLine === false) return false;
        if (typeof fetch === 'undefined') return false;
        onProgress?.('Loading XFeat local keypoint ONNX (2.6 MB)...');
        const ort = await import('onnxruntime-web');
        const resp = await fetch(XFEAT_ONNX_URL);
        if (!resp.ok) return false;
        const buf = new Uint8Array(await resp.arrayBuffer());
        const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
        if (hasWebGpu) {
          try {
            const sess = await ort.InferenceSession.create(buf, { executionProviders: ['webgpu', 'wasm'] });
            this.session = sess as unknown as typeof this.session;
            this.ortMod = ort as unknown as typeof this.ortMod;
            this.backend = 'xfeat-webgpu';
            return true;
          } catch {
            // fall through to WASM
          }
        }
        const sess = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
        this.session = sess as unknown as typeof this.session;
        this.ortMod = ort as unknown as typeof this.ortMod;
        this.backend = 'xfeat-wasm';
        return true;
      } catch {
        this.backend = 'rbrief-fallback';
        return false;
      }
    })();

    await this.loadingPromise;
    return this.backend;
  }

  private async runXFeatOnRgba640x480(rgba640x480: Uint8ClampedArray, maxPoints: number): Promise<LocalKeypoint[]> {
    const sess = this.session;
    const ort = this.ortMod;
    if (!sess || !ort) {
      return extractFallbackRbriefKeypoints(rgba640x480, XFEAT_W, XFEAT_H, maxPoints);
    }
    const plane = XFEAT_W * XFEAT_H;
    const nchw = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      const p4 = i * 4;
      nchw[i] = rgba640x480[p4] / 255;
      nchw[plane + i] = rgba640x480[p4 + 1] / 255;
      nchw[2 * plane + i] = rgba640x480[p4 + 2] / 255;
    }
    const tensor = new ort.Tensor('float32', nchw, [1, 3, XFEAT_H, XFEAT_W]);
    const out = await sess.run({ [sess.inputNames[0]]: tensor });
    const desc = out[sess.outputNames[0]]?.data;
    const logits = out[sess.outputNames[1]]?.data;
    const rel = out[sess.outputNames[2]]?.data;
    if (!desc || !logits || !rel) return [];
    return decodeXFeatOutputTensors(desc, logits, rel, maxPoints);
  }

  /**
   * Builds (and caches by `cacheKey`) a 360-deg canonical 3DGS 3D keypoint bank in a SINGLE
   * 640x480 atlas forward pass (12 x 160x160 canonical views, unprojected via exact EWA depthM).
   */
  async buildOrGetModelKeypointBank(
    cacheKey: string,
    rawSplats: RawGaussianSplatBuffers,
    sizeM: { widthM: number; depthM: number; heightM: number },
    useNeural = true,
  ): Promise<KeypointModelBank> {
    const cached = this.bankCache.get(cacheKey);
    if (cached) return cached;

    if (useNeural) {
      await this.ensureLoaded();
    }

    const splats = subsampleGaussianSplatBuffers(rawSplats, Math.min(rawSplats.count, 3200));
    const maxDim = Math.max(0.03, sizeM.widthM, sizeM.depthM, sizeM.heightM);
    const radius = maxDim * 2.3;
    const tgtZ = sizeM.heightM * 0.48;
    const tileK = estimateCameraIntrinsics(ATLAS_TILE, ATLAS_TILE, 40);

    const atlasRgba = new Uint8ClampedArray(XFEAT_W * XFEAT_H * 4);
    const tileDepths: Float32Array[] = [];
    const tileAlphas: Float32Array[] = [];
    const tilePoses: BoardCameraPose[] = [];
    const tileAzs: number[] = [];

    for (let vi = 0; vi < ATLAS_COLS * ATLAS_ROWS; vi++) {
      const az = (vi * Math.PI * 2) / 12;
      const elevRad = (34 * Math.PI) / 180;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elevRad) * radius,
        Math.sin(az) * Math.cos(elevRad) * radius,
        tgtZ + Math.sin(elevRad) * radius,
      ];
      const pose = makeLookAtPose(eye, [0, 0, tgtZ]);
      const rend = rasterizeGaussianSplatBuffers(splats, {
        width: ATLAS_TILE,
        height: ATLAS_TILE,
        pose,
        intrinsics: tileK,
        objectPose: { xM: 0, yM: 0, zM: 0, yawRad: 0 },
        backgroundRgba: [18, 20, 24, 255],
        outputSrgb: true,
      });
      tileDepths.push(rend.depthM);
      tileAlphas.push(rend.alphaMask);
      tilePoses.push(pose);
      tileAzs.push(az);

      const col = vi % ATLAS_COLS;
      const row = (vi / ATLAS_COLS) | 0;
      const ox = col * ATLAS_TILE;
      const oy = row * ATLAS_TILE;
      for (let y = 0; y < ATLAS_TILE; y++) {
        const srcOff = y * ATLAS_TILE * 4;
        const dstOff = ((oy + y) * XFEAT_W + ox) * 4;
        atlasRgba.set(rend.rgba.subarray(srcOff, srcOff + ATLAS_TILE * 4), dstOff);
      }
    }

    const rawKps: LocalKeypoint[] = [];
    if (this.session) {
      rawKps.push(...(await this.runXFeatOnRgba640x480(atlasRgba, 420)));
    } else {
      for (let vi = 0; vi < 12; vi++) {
        const col = vi % ATLAS_COLS;
        const row = (vi / ATLAS_COLS) | 0;
        const tileRgba = new Uint8ClampedArray(ATLAS_TILE * ATLAS_TILE * 4);
        for (let y = 0; y < ATLAS_TILE; y++) {
          const s = ((row * ATLAS_TILE + y) * XFEAT_W + col * ATLAS_TILE) * 4;
          tileRgba.set(atlasRgba.subarray(s, s + ATLAS_TILE * 4), y * ATLAS_TILE * 4);
        }
        const kps = extractFallbackRbriefKeypoints(tileRgba, ATLAS_TILE, ATLAS_TILE, 24, undefined, tileAlphas[vi]);
        for (const kp of kps) {
          rawKps.push({ ...kp, u: kp.u + col * ATLAS_TILE, v: kp.v + row * ATLAS_TILE });
        }
      }
    }

    // Unproject each atlas keypoint through its tile's exact metric depth buffer to object-local 3D!
    const modelKps: ModelKeypoint3D[] = [];
    for (const kp of rawKps) {
      const col = Math.min(ATLAS_COLS - 1, Math.max(0, Math.floor(kp.u / ATLAS_TILE)));
      const row = Math.min(ATLAS_ROWS - 1, Math.max(0, Math.floor(kp.v / ATLAS_TILE)));
      const vi = row * ATLAS_COLS + col;
      const tu = kp.u - col * ATLAS_TILE;
      const tv = kp.v - row * ATLAS_TILE;
      const px = Math.min(ATLAS_TILE - 1, Math.max(0, Math.floor(tu)));
      const py = Math.min(ATLAS_TILE - 1, Math.max(0, Math.floor(tv)));
      const idx = py * ATLAS_TILE + px;
      const dM = tileDepths[vi][idx];
      if (tileAlphas[vi][idx] < 0.45 || !Number.isFinite(dM) || dM <= 0.03) continue;

      // p_cam = dM * [(tu - cx)/fx, (tv - cy)/fy, 1]; p_local = R^T * (p_cam - t)
      const xCam = ((tu - tileK.cx) / tileK.fx) * dM;
      const yCam = ((tv - tileK.cy) / tileK.fy) * dM;
      const zCam = dM;
      const { R, t } = tilePoses[vi];
      const dx = xCam - t[0], dy = yCam - t[1], dz = zCam - t[2];
      const lx = R[0] * dx + R[3] * dy + R[6] * dz;
      const ly = R[1] * dx + R[4] * dy + R[7] * dz;
      const lz = R[2] * dx + R[5] * dy + R[8] * dz;
      if (lz < -0.005 || lz > sizeM.heightM + 0.015) continue;
      modelKps.push({ ...kp, u: tu, v: tv, lx, ly, lz, canonicalViewAzRad: tileAzs[vi] });
    }

    const bank: KeypointModelBank = { backend: this.backend, keypoints: modelKps };
    this.bankCache.set(cacheKey, bank);
    return bank;
  }

  /**
   * Extracts keypoints from a real camera frame (resampling cleanly to 640x480 for XFeat ONNX
   * and mapping coordinates back to original frame pixel space, or running rBRIEF fallback inside ROI).
   */
  async extractFrameKeypoints(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    roi?: { x0: number; y0: number; x1: number; y1: number },
    maxPoints = 180,
  ): Promise<LocalKeypoint[]> {
    if (!this.session) {
      return extractFallbackRbriefKeypoints(rgba, width, height, maxPoints, roi);
    }
    const rx0 = roi ? Math.max(0, Math.floor(roi.x0)) : 0;
    const ry0 = roi ? Math.max(0, Math.floor(roi.y0)) : 0;
    const rx1 = roi ? Math.min(width, Math.ceil(roi.x1)) : width;
    const ry1 = roi ? Math.min(height, Math.ceil(roi.y1)) : height;
    const rw = Math.max(16, rx1 - rx0);
    const rh = Math.max(16, ry1 - ry0);

    const buf640 = new Uint8ClampedArray(XFEAT_W * XFEAT_H * 4);
    for (let y = 0; y < XFEAT_H; y++) {
      const sy = Math.min(height - 1, ry0 + Math.floor(((y + 0.5) / XFEAT_H) * rh));
      const sRow = sy * width;
      const dRow = y * XFEAT_W;
      for (let x = 0; x < XFEAT_W; x++) {
        const sx = Math.min(width - 1, rx0 + Math.floor(((x + 0.5) / XFEAT_W) * rw));
        const sp = (sRow + sx) * 4;
        const dp = (dRow + x) * 4;
        buf640[dp] = rgba[sp];
        buf640[dp + 1] = rgba[sp + 1];
        buf640[dp + 2] = rgba[sp + 2];
        buf640[dp + 3] = 255;
      }
    }
    const kps = await this.runXFeatOnRgba640x480(buf640, maxPoints);
    const sxBack = rw / XFEAT_W;
    const syBack = rh / XFEAT_H;
    return kps.map((kp) => ({
      ...kp,
      u: rx0 + kp.u * sxBack,
      v: ry0 + kp.v * syBack,
    }));
  }

  /**
   * End-to-end rendered-vs-real 2D-3D planar SE(2) keypoint PnP pose estimator for a 3DGS miniature.
   */
  async estimatePoseForSplatModel(
    cacheKey: string,
    rawSplats: RawGaussianSplatBuffers,
    sizeM: { widthM: number; depthM: number; heightM: number },
    frames: ReadonlyArray<{
      rgba?: Uint8ClampedArray;
      width: number;
      height: number;
      pose: BoardCameraPose;
      intrinsics: CameraIntrinsics;
    }>,
    supportZM: number,
    options: {
      searchCenterM?: { xM: number; yM: number; maxRadiusM: number };
      useNeural?: boolean;
      maxFrames?: number;
    } = {},
  ): Promise<PlanarSe2PnpResult | null> {
    const bank = await this.buildOrGetModelKeypointBank(cacheKey, rawSplats, sizeM, options.useNeural !== false);
    if (bank.keypoints.length < 4) return null;

    const allCorrs: KeypointCorrespondence2D3D[] = [];
    const maxF = Math.min(options.maxFrames ?? 3, frames.length);
    const stride = Math.max(1, Math.floor(frames.length / maxF));

    for (let i = 0; i < frames.length && allCorrs.length < 240; i += stride) {
      const f = frames[i];
      if (!f.rgba) continue;
      let roi: { x0: number; y0: number; x1: number; y1: number } | undefined;
      if (options.searchCenterM) {
        const sc = options.searchCenterM;
        const r = Math.max(sizeM.widthM, sizeM.depthM) * 0.75 + Math.min(0.08, sc.maxRadiusM);
        let u0 = f.width, u1 = 0, v0 = f.height, v1 = 0;
        for (const z of [supportZM, supportZM + sizeM.heightM]) {
          for (const dx of [-r, r]) {
            for (const dy of [-r, r]) {
              const p = projectBoardPoint(f.pose, f.intrinsics, [sc.xM + dx, sc.yM + dy, z]);
              if (p.zCam > 0.04) {
                u0 = Math.min(u0, p.u); u1 = Math.max(u1, p.u);
                v0 = Math.min(v0, p.v); v1 = Math.max(v1, p.v);
              }
            }
          }
        }
        const x0 = Math.max(0, Math.floor(u0 - 12));
        const y0 = Math.max(0, Math.floor(v0 - 12));
        const x1 = Math.min(f.width, Math.ceil(u1 + 12));
        const y1 = Math.min(f.height, Math.ceil(v1 + 12));
        if (x1 - x0 < 20 || y1 - y0 < 20) continue;
        roi = { x0, y0, x1, y1 };
      }

      const obsKps = await this.extractFrameKeypoints(f.rgba, f.width, f.height, roi, 140);
      const minSim = bank.backend === 'rbrief-fallback' ? 0.74 : 0.62;
      const matches = matchKeypointsTo3dBank(obsKps, f.pose, f.intrinsics, bank.keypoints, minSim);
      allCorrs.push(...matches);
    }

    return solvePlanarSe2RansacFrom2d3d(allCorrs, supportZM, {
      searchCenterM: options.searchCenterM,
      backend: bank.backend,
    });
  }
}

let sharedXFeatEngine: XFeatKeypointPnpEngine | null = null;
export function getSharedXFeatKeypointEngine(): XFeatKeypointPnpEngine {
  if (!sharedXFeatEngine) sharedXFeatEngine = new XFeatKeypointPnpEngine();
  return sharedXFeatEngine;
}
