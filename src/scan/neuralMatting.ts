import { BoardTagSpec } from '../types/game';
import { getTagBoardCorners } from '../board/boardConfig';
import { projectBoardPoint } from '../vision/pnpSolver';
import type { OrbitScanView, ScanVolume } from './orbitScanner';

export type NeuralMattingBackend = 'webgpu' | 'wasm' | 'fallback' | 'unloaded';

export interface ScanRoiBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  baseY: number;
}

export interface NeuralMattingOptions {
  modelId?: string;
  roiPaddingFrac?: number;
  onProgress?: (status: string) => void;
}

type BackgroundRemovalPipelineFn = (
  input: unknown,
  options?: Record<string, unknown>,
) => Promise<
  | { data: Uint8Array | Uint8ClampedArray | Float32Array; width: number; height: number; channels: number }
  | Array<{ mask?: { data: Uint8Array | Uint8ClampedArray | Float32Array; width: number; height: number; channels: number }; label?: string; score?: number }>
>;

const DEFAULT_MATTING_MODEL_IDS = ['briaai/RMBG-1.4', 'Xenova/modnet'] as const;

/**
 * Projects a 3D scan cylinder into an image ROI `[x0, y0, x1, y1]` with optional relative padding.
 * Returns null if the cylinder does not project meaningfully inside the view.
 */
export function computeScanRoiBox(
  view: Pick<OrbitScanView, 'width' | 'height' | 'pose' | 'intrinsics'>,
  volume: ScanVolume,
  paddingFrac = 0.08,
): ScanRoiBox | null {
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
  let anyInFront = false;
  for (const pt of pts) {
    const p = projectBoardPoint(pose, intrinsics, pt);
    if (p.zCam <= 0.03) continue;
    anyInFront = true;
    if (p.u < minU) minU = p.u;
    if (p.u > maxU) maxU = p.u;
    if (p.v < minV) minV = p.v;
    if (p.v > maxV) maxV = p.v;
  }
  if (!anyInFront) return null;

  const padW = Math.max(2, (maxU - minU) * paddingFrac);
  const padH = Math.max(2, (maxV - minV) * paddingFrac);
  const centerBase = projectBoardPoint(pose, intrinsics, [volume.centerXM, volume.centerYM, volume.baseZM]);

  const x0 = Math.max(0, Math.floor(minU - padW));
  const x1 = Math.min(width - 1, Math.ceil(maxU + padW));
  const y0 = Math.max(0, Math.floor(minV - padH));
  const y1 = Math.min(height - 1, Math.ceil(maxV + padH));
  if (x1 <= x0 + 6 || y1 <= y0 + 6) return null;

  return {
    x0,
    y0,
    x1,
    y1,
    baseY: Math.min(y1, Math.max(y0, Math.round(centerBase.v))),
  };
}

/**
 * Marks pixels belonging to projected AprilTag black squares + inner white border so fiducials
 * never leak into foreground mattes.
 */
export function buildTagExclusionMask(
  view: Pick<OrbitScanView, 'width' | 'height' | 'pose' | 'intrinsics'>,
  tagSpecs: readonly BoardTagSpec[],
): Uint8Array {
  const { width, height, pose, intrinsics } = view;
  const excl = new Uint8Array(width * height);
  if (tagSpecs.length === 0) return excl;

  for (const tag of tagSpecs) {
    const corners = getTagBoardCorners(tag);
    let minU = width;
    let maxU = 0;
    let minV = height;
    let maxV = 0;
    let valid = true;
    const projPts: [number, number][] = [];
    for (const c of corners) {
      const p = projectBoardPoint(pose, intrinsics, c);
      if (p.zCam <= 0.03) {
        valid = false;
        break;
      }
      projPts.push([p.u, p.v]);
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.v < minV) minV = p.v;
      if (p.v > maxV) maxV = p.v;
    }
    if (!valid) continue;

    const x0 = Math.max(0, Math.floor(minU) - 2);
    const x1 = Math.min(width - 1, Math.ceil(maxU) + 2);
    const y0 = Math.max(0, Math.floor(minV) - 2);
    const y1 = Math.min(height - 1, Math.ceil(maxV) + 2);
    if (x1 < x0 || y1 < y0) continue;

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (pointInConvexQuad(x + 0.5, y + 0.5, projPts)) {
          excl[y * width + x] = 1;
        }
      }
    }
  }
  return excl;
}

function pointInConvexQuad(px: number, py: number, quad: readonly [number, number][]): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = quad[i];
    const [bx, by] = quad[(i + 1) & 3];
    const cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    if (Math.abs(cross) < 1e-6) continue;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return sign !== 0;
}

/**
 * Fast deterministic pure-TS multi-cue GrabCut/GMM + edge-preserving guided alpha matting fallback.
 * Runs cleanly offline in Node/Vitest and inside headless Web Workers with zero DOM or ONNX dependencies.
 */
export function computeDeterministicAlphaMatte(
  view: OrbitScanView,
  volume: ScanVolume,
  tagSpecs: readonly BoardTagSpec[] = [],
  binaryMask?: Uint8Array,
): Float32Array {
  const { width, height, rgba } = view;
  const total = width * height;
  const alpha = new Float32Array(total);
  const roi = computeScanRoiBox(view, volume, 0.04);
  if (!roi) return alpha;

  const seedMask = binaryMask && binaryMask.length === total ? binaryMask : view.mask;
  const tagExcl = buildTagExclusionMask(view, tagSpecs);

  // If no external binary mask was supplied, compute a quick row-wise outer-strip + multi-cue seed mask.
  const fgSeed = new Uint8Array(total);
  if (seedMask && seedMask.length === total) {
    for (let i = 0; i < total; i++) {
      fgSeed[i] = seedMask[i] > 0 && tagExcl[i] === 0 ? 1 : 0;
    }
  } else {
    const stripW = Math.max(4, Math.round((roi.x1 - roi.x0) * 0.14));
    for (let y = roi.y0; y <= roi.y1; y++) {
      // Sample left and right outer strips on the same row to estimate local background color.
      let bgR = 0;
      let bgG = 0;
      let bgB = 0;
      let bgCnt = 0;
      const lx0 = Math.max(0, roi.x0 - stripW);
      const lx1 = Math.max(0, roi.x0 - 1);
      for (let x = lx0; x <= lx1; x++) {
        const p = (y * width + x) * 4;
        bgR += rgba[p];
        bgG += rgba[p + 1];
        bgB += rgba[p + 2];
        bgCnt++;
      }
      const rx0 = Math.min(width - 1, roi.x1 + 1);
      const rx1 = Math.min(width - 1, roi.x1 + stripW);
      for (let x = rx0; x <= rx1; x++) {
        const p = (y * width + x) * 4;
        bgR += rgba[p];
        bgG += rgba[p + 1];
        bgB += rgba[p + 2];
        bgCnt++;
      }
      if (bgCnt === 0) continue;
      bgR /= bgCnt;
      bgG /= bgCnt;
      bgB /= bgCnt;

      for (let x = roi.x0; x <= roi.x1; x++) {
        const idx = y * width + x;
        if (tagExcl[idx]) continue;
        const p = idx * 4;
        const dr = rgba[p] - bgR;
        const dg = rgba[p + 1] - bgG;
        const db = rgba[p + 2] - bgB;
        const dist = Math.hypot(dr, dg, db);
        if (dist > 26) fgSeed[idx] = 1;
      }
    }
  }

  // Build definite FG (eroded) and definite BG (outer band) color models (multi-cluster k=3 means + variance).
  const fgPixels: number[] = [];
  const bgPixels: number[] = [];
  const trimap = new Uint8Array(total); // 0 = def BG, 1 = unknown band, 2 = def FG

  for (let y = roi.y0; y <= roi.y1; y++) {
    for (let x = roi.x0; x <= roi.x1; x++) {
      const idx = y * width + x;
      if (tagExcl[idx]) {
        trimap[idx] = 0;
        continue;
      }
      const isFg = fgSeed[idx] > 0;
      let sameCount = 0;
      let totalNb = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          totalNb++;
          if ((fgSeed[ny * width + nx] > 0) === isFg) sameCount++;
        }
      }
      if (sameCount === totalNb) {
        trimap[idx] = isFg ? 2 : 0;
        if (((x + y) & 1) === 0) {
          if (isFg && fgPixels.length < 1800) fgPixels.push(idx);
          else if (!isFg && bgPixels.length < 1800) bgPixels.push(idx);
        }
      } else {
        trimap[idx] = 1;
      }
    }
  }

  // Sample outer border pixels if ROI had few interior BG samples.
  if (bgPixels.length < 32) {
    for (let y = roi.y0; y <= roi.y1; y += 2) {
      for (const x of [Math.max(0, roi.x0 - 3), Math.min(width - 1, roi.x1 + 3)]) {
        const idx = y * width + x;
        if (!fgSeed[idx] && bgPixels.length < 600) bgPixels.push(idx);
      }
    }
  }

  const fgGmm = fitCompactRgbClusters(rgba, fgPixels, 3);
  const bgGmm = fitCompactRgbClusters(rgba, bgPixels, 3);

  // Initialize alpha from trimap + GMM likelihood inside unknown transition band.
  for (let y = roi.y0; y <= roi.y1; y++) {
    for (let x = roi.x0; x <= roi.x1; x++) {
      const idx = y * width + x;
      if (tagExcl[idx]) {
        alpha[idx] = 0;
        continue;
      }
      const t = trimap[idx];
      if (t === 2) {
        alpha[idx] = 1.0;
      } else if (t === 0) {
        alpha[idx] = 0.0;
      } else {
        const p = idx * 4;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const dFg = minClusterMahalanobisSq(r, g, b, fgGmm);
        const dBg = minClusterMahalanobisSq(r, g, b, bgGmm);
        const prior = fgSeed[idx] ? 0.65 : 0.35;
        const rawProb = Math.exp(-0.5 * dFg) * prior;
        const bgProb = Math.exp(-0.5 * dBg) * (1 - prior);
        const denom = rawProb + bgProb;
        alpha[idx] = denom > 1e-12 ? rawProb / denom : fgSeed[idx] ? 0.75 : 0.25;
      }
    }
  }

  // 2 passes of edge-preserving bilateral alpha refinement over the narrow unknown band.
  const tmp = new Float32Array(alpha);
  const invTwoSigmaC = 1 / (2 * 24 * 24);
  for (let pass = 0; pass < 2; pass++) {
    const src = pass === 0 ? alpha : tmp;
    const dst = pass === 0 ? tmp : alpha;
    for (let y = Math.max(1, roi.y0); y <= Math.min(height - 2, roi.y1); y++) {
      for (let x = Math.max(1, roi.x0); x <= Math.min(width - 2, roi.x1); x++) {
        const idx = y * width + x;
        if (trimap[idx] !== 1) {
          dst[idx] = src[idx];
          continue;
        }
        const p = idx * 4;
        const cr = rgba[p];
        const cg = rgba[p + 1];
        const cb = rgba[p + 2];
        let sumW = 1.0;
        let sumA = src[idx];
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nIdx = (y + dy) * width + (x + dx);
            const np = nIdx * 4;
            const d2 = (rgba[np] - cr) ** 2 + (rgba[np + 1] - cg) ** 2 + (rgba[np + 2] - cb) ** 2;
            const w = Math.exp(-d2 * invTwoSigmaC) * (dx === 0 || dy === 0 ? 1.0 : 0.7);
            sumA += src[nIdx] * w;
            sumW += w;
          }
        }
        dst[idx] = Math.max(0, Math.min(1, sumA / sumW));
      }
    }
  }

  return alpha;
}

interface RgbCluster {
  r: number;
  g: number;
  b: number;
  invVar: number;
}

function fitCompactRgbClusters(rgba: Uint8ClampedArray, indices: number[], k: number): RgbCluster[] {
  if (indices.length === 0) {
    return [{ r: 128, g: 128, b: 128, invVar: 1 / (45 * 45) }];
  }
  const actualK = Math.min(k, indices.length);
  const centers: [number, number, number][] = [];
  for (let c = 0; c < actualK; c++) {
    const idx = indices[Math.floor((c * indices.length) / actualK)] * 4;
    centers.push([rgba[idx], rgba[idx + 1], rgba[idx + 2]]);
  }

  const sumsR = new Float64Array(actualK);
  const sumsG = new Float64Array(actualK);
  const sumsB = new Float64Array(actualK);
  const counts = new Int32Array(actualK);
  const assign = new Int32Array(indices.length);

  for (let it = 0; it < 3; it++) {
    sumsR.fill(0);
    sumsG.fill(0);
    sumsB.fill(0);
    counts.fill(0);
    for (let i = 0; i < indices.length; i++) {
      const p = indices[i] * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < actualK; c++) {
        const d = (r - centers[c][0]) ** 2 + (g - centers[c][1]) ** 2 + (b - centers[c][2]) ** 2;
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      assign[i] = bestC;
      sumsR[bestC] += r;
      sumsG[bestC] += g;
      sumsB[bestC] += b;
      counts[bestC]++;
    }
    for (let c = 0; c < actualK; c++) {
      if (counts[c] > 0) {
        centers[c][0] = sumsR[c] / counts[c];
        centers[c][1] = sumsG[c] / counts[c];
        centers[c][2] = sumsB[c] / counts[c];
      }
    }
  }

  const varSums = new Float64Array(actualK);
  for (let i = 0; i < indices.length; i++) {
    const c = assign[i];
    const p = indices[i] * 4;
    varSums[c] +=
      (rgba[p] - centers[c][0]) ** 2 +
      (rgba[p + 1] - centers[c][1]) ** 2 +
      (rgba[p + 2] - centers[c][2]) ** 2;
  }

  const clusters: RgbCluster[] = [];
  for (let c = 0; c < actualK; c++) {
    if (counts[c] === 0) continue;
    const meanVar = Math.max(20 * 20, Math.min(65 * 65, varSums[c] / (3 * counts[c]) + 18 * 18));
    clusters.push({
      r: centers[c][0],
      g: centers[c][1],
      b: centers[c][2],
      invVar: 1 / meanVar,
    });
  }
  return clusters.length > 0 ? clusters : [{ r: 128, g: 128, b: 128, invVar: 1 / (45 * 45) }];
}

function minClusterMahalanobisSq(r: number, g: number, b: number, clusters: readonly RgbCluster[]): number {
  let best = Infinity;
  for (let i = 0; i < clusters.length; i++) {
    const cl = clusters[i];
    const d2 = ((r - cl.r) ** 2 + (g - cl.g) ** 2 + (b - cl.b) ** 2) * cl.invVar;
    if (d2 < best) best = d2;
  }
  return best;
}

/**
 * Lazy-loaded WebGPU/WASM neural foreground matting pipeline using `@huggingface/transformers`
 * (`briaai/RMBG-1.4` with `Xenova/modnet` fallback), with strict `shader-f16` adapter guard and
 * deterministic pure-TS GrabCut + edge-preserving alpha matting fallback.
 */
export class NeuralForegroundMatting {
  private segmenter: BackgroundRemovalPipelineFn | null = null;
  private loadingPromise: Promise<NeuralMattingBackend> | null = null;
  private backend: NeuralMattingBackend = 'unloaded';
  private loadedModelId: string | null = null;

  get activeBackend(): NeuralMattingBackend {
    return this.backend;
  }

  get isReady(): boolean {
    return this.segmenter !== null;
  }

  async ensureLoaded(options: NeuralMattingOptions = {}): Promise<NeuralMattingBackend> {
    if (this.segmenter && (this.backend === 'webgpu' || this.backend === 'wasm')) {
      return this.backend;
    }
    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = (async (): Promise<NeuralMattingBackend> => {
      const onProgress = options.onProgress;
      const modelCandidates = options.modelId
        ? [options.modelId, ...DEFAULT_MATTING_MODEL_IDS.filter((m) => m !== options.modelId)]
        : [...DEFAULT_MATTING_MODEL_IDS];

      try {
        onProgress?.('Loading neural foreground matting runtime...');
        const transformers = await import('@huggingface/transformers');
        const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

        const tryLoad = async (modelId: string, device: 'webgpu' | 'wasm', dtype: string) => {
          onProgress?.(`Loading ${modelId} (${dtype}, ${device.toUpperCase()})...`);
          const task = modelId.includes('segformer') ? 'image-segmentation' : 'background-removal';
          const pipe = await (transformers.pipeline as unknown as (
            t: string,
            m: string,
            opts: Record<string, unknown>,
          ) => Promise<BackgroundRemovalPipelineFn>)(task, modelId, {
            device,
            dtype,
            progress_callback: (ev: { status?: string; progress?: number }) => {
              if (ev.status === 'progress' && typeof ev.progress === 'number') {
                onProgress?.(`Downloading matting model (${Math.round(ev.progress)}%)...`);
              }
            },
          });
          this.segmenter = pipe;
          this.backend = device;
          this.loadedModelId = modelId;
        };

        if (hasWebGpu) {
          let hasAdapter = false;
          let supportsF16 = false;
          try {
            const gpuApi = (
              navigator as unknown as {
                gpu?: { requestAdapter: () => Promise<{ features?: { has: (f: string) => boolean } } | null> };
              }
            ).gpu;
            const adapter = gpuApi ? await gpuApi.requestAdapter() : null;
            hasAdapter = adapter !== null;
            supportsF16 = Boolean(adapter?.features?.has('shader-f16'));
          } catch {
            hasAdapter = false;
            supportsF16 = false;
          }

          if (hasAdapter) {
            // Guard against shader-f16 compilation failures on WebGPU adapters without fp16 support.
            const gpuDtypes = supportsF16 ? ['q4f16', 'fp16', 'q8', 'fp32'] : ['q8', 'fp32'];
            for (const modelId of modelCandidates) {
              for (const dtype of gpuDtypes) {
                try {
                  await tryLoad(modelId, 'webgpu', dtype);
                  onProgress?.(`Matting ready (${modelId}, WebGPU ${dtype}).`);
                  return 'webgpu';
                } catch {
                  // Try next dtype or fallback model.
                }
              }
            }
          }
        }

        for (const modelId of modelCandidates) {
          for (const dtype of ['q8', 'fp32']) {
            try {
              await tryLoad(modelId, 'wasm', dtype);
              onProgress?.(`Matting ready (${modelId}, WASM ${dtype}).`);
              return 'wasm';
            } catch {
              // Try next fallback.
            }
          }
        }
      } catch {
        // Offline / headless worker / Node fallback.
      }

      this.segmenter = null;
      this.backend = 'fallback';
      return 'fallback';
    })();

    const result = await this.loadingPromise;
    if (result === 'fallback') {
      this.loadingPromise = null;
    }
    return result;
  }

  /**
   * Produces a full-frame soft foreground alpha matte `Float32Array` in `[0, 1]`.
   * Crops to the projected 3D scan ROI before running neural matting, or uses the deterministic
   * pure-TS GrabCut/GMM + edge-preserving alpha matte fallback when offline/Vitest/worker.
   */
  async matteView(
    view: OrbitScanView,
    volume: ScanVolume,
    tagSpecs: readonly BoardTagSpec[] = [],
    options: NeuralMattingOptions = {},
  ): Promise<Float32Array> {
    const backend = await this.ensureLoaded(options);
    if (!this.segmenter || backend === 'fallback') {
      return computeDeterministicAlphaMatte(view, volume, tagSpecs);
    }

    const roi = computeScanRoiBox(view, volume, options.roiPaddingFrac ?? 0.1);
    if (!roi) return new Float32Array(view.width * view.height);

    const roiW = roi.x1 - roi.x0 + 1;
    const roiH = roi.y1 - roi.y0 + 1;
    const cropRgb = new Uint8ClampedArray(roiW * roiH * 3);
    for (let ry = 0; ry < roiH; ry++) {
      const sy = roi.y0 + ry;
      for (let rx = 0; rx < roiW; rx++) {
        const sx = roi.x0 + rx;
        const srcIdx = (sy * view.width + sx) * 4;
        const dstIdx = (ry * roiW + rx) * 3;
        cropRgb[dstIdx] = view.rgba[srcIdx];
        cropRgb[dstIdx + 1] = view.rgba[srcIdx + 1];
        cropRgb[dstIdx + 2] = view.rgba[srcIdx + 2];
      }
    }

    try {
      const { RawImage } = await import('@huggingface/transformers');
      const rawInput = new RawImage(cropRgb, roiW, roiH, 3);
      const output = await this.segmenter(rawInput);

      let outData: Uint8Array | Uint8ClampedArray | Float32Array | null = null;
      let outW = 0;
      let outH = 0;
      let outCh = 1;

      if (Array.isArray(output)) {
        // Handle image-segmentation style output (pick non-background highest-score segment inside ROI center).
        const fgSeg = output.find((s) => s.mask && !/wall|floor|table|desk|background/i.test(s.label ?? '')) ?? output[0];
        if (fgSeg?.mask) {
          outData = fgSeg.mask.data;
          outW = fgSeg.mask.width;
          outH = fgSeg.mask.height;
          outCh = fgSeg.mask.channels;
        }
      } else if (output && output.data) {
        outData = output.data;
        outW = output.width;
        outH = output.height;
        outCh = output.channels;
      }

      if (!outData || outW <= 0 || outH <= 0) {
        return computeDeterministicAlphaMatte(view, volume, tagSpecs);
      }

      const fullAlpha = new Float32Array(view.width * view.height);
      const tagExcl = buildTagExclusionMask(view, tagSpecs);
      const channelIdx = outCh >= 4 ? 3 : 0;
      const isFloat = outData instanceof Float32Array;
      const inv255 = isFloat ? 1 : 1 / 255;

      let fgPixels = 0;
      for (let ry = 0; ry < roiH; ry++) {
        const sy = roi.y0 + ry;
        const ty = (ry * (outH - 1)) / Math.max(1, roiH - 1);
        const y0 = Math.floor(ty);
        const y1 = Math.min(outH - 1, y0 + 1);
        const fy = ty - y0;
        for (let rx = 0; rx < roiW; rx++) {
          const sx = roi.x0 + rx;
          const fullIdx = sy * view.width + sx;
          if (tagExcl[fullIdx]) continue;

          const tx = (rx * (outW - 1)) / Math.max(1, roiW - 1);
          const x0 = Math.floor(tx);
          const x1 = Math.min(outW - 1, x0 + 1);
          const fx = tx - x0;

          const v00 = outData[(y0 * outW + x0) * outCh + channelIdx] * inv255;
          const v10 = outData[(y0 * outW + x1) * outCh + channelIdx] * inv255;
          const v01 = outData[(y1 * outW + x0) * outCh + channelIdx] * inv255;
          const v11 = outData[(y1 * outW + x1) * outCh + channelIdx] * inv255;
          const a =
            (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
            (v01 * (1 - fx) + v11 * fx) * fy;
          const clamped = Math.max(0, Math.min(1, a));
          fullAlpha[fullIdx] = clamped;
          if (clamped >= 0.35) fgPixels++;
        }
      }
      // Neural portrait mattes can predict near-zero foreground on dark/metallic miniatures;
      // fall back to deterministic chroma/contrast matting if < 0.5% of the ROI was foreground.
      const minExpectedFg = Math.max(24, Math.floor(roiW * roiH * 0.005));
      if (fgPixels < minExpectedFg) {
        return computeDeterministicAlphaMatte(view, volume, tagSpecs);
      }
      return fullAlpha;
    } catch {
      return computeDeterministicAlphaMatte(view, volume, tagSpecs);
    }
  }

  get modelId(): string | null {
    return this.loadedModelId;
  }
}

let sharedMattingInstance: NeuralForegroundMatting | null = null;

export function getSharedNeuralMatting(): NeuralForegroundMatting {
  if (!sharedMattingInstance) {
    sharedMattingInstance = new NeuralForegroundMatting();
  }
  return sharedMattingInstance;
}

/**
 * Convenience helper for `main.ts` or Desktop Compute Peer to precompute `alphaMask` on all
 * captured `OrbitScanView`s before enqueuing them to `BackgroundScanQueue`.
 */
export async function precomputeNeuralMattesForViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: NeuralMattingOptions & {
    tagSpecs?: readonly BoardTagSpec[];
    useNeural?: boolean;
    forceRecompute?: boolean;
    signal?: AbortSignal;
  } = {},
): Promise<{ views: OrbitScanView[]; backend: NeuralMattingBackend }> {
  if (options.signal?.aborted) {
    return { views, backend: 'unloaded' };
  }
  const tagSpecs = options.tagSpecs ?? [];
  const useNeural = options.useNeural !== false;
  const matter = getSharedNeuralMatting();
  const backend: NeuralMattingBackend = useNeural ? await matter.ensureLoaded(options) : 'fallback';
  if (options.signal?.aborted) {
    return { views, backend };
  }

  const out: OrbitScanView[] = [];
  for (let i = 0; i < views.length; i++) {
    if (options.signal?.aborted) {
      return { views, backend };
    }
    const v = views[i];
    if (v.alphaMask && v.alphaMask.length === v.width * v.height && !options.forceRecompute) {
      out.push(v);
      continue;
    }
    if (useNeural && backend === 'fallback') {
      // Preserve clean multi-view plane-parallax masking when neural runtime is unavailable
      // instead of writing a coarse single-view deterministic matte onto v.alphaMask.
      out.push(v);
      continue;
    }
    options.onProgress?.(`Matting view ${i + 1}/${views.length}...`);
    const alphaMask =
      useNeural && (backend === 'webgpu' || backend === 'wasm')
        ? await matter.matteView(v, volume, tagSpecs, options)
        : computeDeterministicAlphaMatte(v, volume, tagSpecs);
    if (options.signal?.aborted) {
      return { views, backend };
    }
    out.push({ ...v, alphaMask });
  }
  return { views: out, backend };
}
