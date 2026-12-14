import { getTagBoardCorners } from '../board/boardConfig';
import { BoardTagSpec } from '../types/game';
import { projectBoardPoint, unprojectPixelToPlaneZ } from '../vision/pnpSolver';
import type { OrbitScanView, ScanVolume } from './orbitScanner';

export type DepthBackend = 'webgpu' | 'wasm' | 'unavailable' | 'unloaded';

export interface DepthEstimatorOptions {
  modelId?: string;
  onProgress?: (status: string) => void;
}

export interface DepthAlignmentResult {
  metricDepth: Float32Array;
  mode: 'inverse' | 'direct';
  scale: number;
  shift: number;
  medianErrorM: number;
  sampleCount: number;
}

type DepthEstimationPipelineFn = (
  input: unknown,
  options?: Record<string, unknown>,
) => Promise<{
  predicted_depth?: { data: Float32Array | number[]; dims: number[] };
  depth?: { data: Uint8Array | Uint8ClampedArray; width: number; height: number; channels: number };
}>;

const DEFAULT_DEPTH_MODEL_ID = 'onnx-community/depth-anything-v2-small-ONNX';

function bilinearSampleFloat(
  buf: Float32Array | number[],
  w: number,
  h: number,
  u: number,
  v: number,
): number {
  const x = Math.max(0, Math.min(w - 1, u));
  const y = Math.max(0, Math.min(h - 1, v));
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;
  const v00 = buf[y0 * w + x0];
  const v10 = buf[y0 * w + x1];
  const v01 = buf[y1 * w + x0];
  const v11 = buf[y1 * w + x1];
  return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
}

function fitRobustLinear1D(
  xs: readonly number[],
  ys: readonly number[],
): { a: number; b: number } | null {
  const n = xs.length;
  if (n < 3) return null;

  const w = new Float64Array(n).fill(1);
  let a = 0;
  let b = 0;

  for (let iter = 0; iter < 4; iter++) {
    let sw = 0;
    let sx = 0;
    let sy = 0;
    for (let i = 0; i < n; i++) {
      sw += w[i];
      sx += w[i] * xs[i];
      sy += w[i] * ys[i];
    }
    if (sw <= 1e-12) return null;
    const mx = sx / sw;
    const my = sy / sw;

    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx;
      num += w[i] * dx * (ys[i] - my);
      den += w[i] * dx * dx;
    }
    if (den <= 1e-12) return null;
    a = num / den;
    b = my - a * mx;

    const res: number[] = [];
    for (let i = 0; i < n; i++) {
      res.push(Math.abs(a * xs[i] + b - ys[i]));
    }
    const sorted = res.slice().sort((p, q) => p - q);
    const mad = Math.max(1e-4, sorted[sorted.length >> 1] * 1.4826);
    const cutoff = 1.6 * mad;
    for (let i = 0; i < n; i++) {
      const r = res[i];
      w[i] = r <= cutoff ? 1.0 : cutoff / (r + 1e-9);
    }
  }

  return Number.isFinite(a) && Number.isFinite(b) ? { a, b } : null;
}

/**
 * Aligns an affine-invariant monocular depth / disparity map (`rawDepth`) to metric camera Z
 * (`zCam` in meters) using known AprilTag corners and outer `z = volume.baseZM` coaster/board floor points.
 * Automatically selects between inverse-depth (`1/z = a * raw + b`, e.g. Depth Anything V2) and
 * direct-depth (`z = a * raw + b`) based on lower robust median metric residual.
 */
export function alignRelativeDepthToMetricPlane(
  rawDepth: Float32Array,
  rawWidth: number,
  rawHeight: number,
  view: Pick<OrbitScanView, 'width' | 'height' | 'pose' | 'intrinsics' | 'detectedTags' | 'mask' | 'alphaMask'>,
  volume: ScanVolume,
  tagSpecs: readonly BoardTagSpec[] = [],
): DepthAlignmentResult {
  const { width, height, pose, intrinsics } = view;
  const total = width * height;
  const metricDepth = new Float32Array(total);

  const rawSamples: number[] = [];
  const zCamSamples: number[] = [];

  const sampleRawAt = (u: number, v: number): number => {
    const ru = (u / Math.max(1, width - 1)) * Math.max(1, rawWidth - 1);
    const rv = (v / Math.max(1, height - 1)) * Math.max(1, rawHeight - 1);
    return bilinearSampleFloat(rawDepth, rawWidth, rawHeight, ru, rv);
  };

  // 1. Collect exact 3D AprilTag corner depths (highest metric precision).
  const tagMap = new Map<number, BoardTagSpec>();
  for (const t of tagSpecs) tagMap.set(t.id, t);

  if (view.detectedTags && view.detectedTags.length > 0 && tagMap.size > 0) {
    for (const det of view.detectedTags) {
      const spec = tagMap.get(det.id);
      if (!spec) continue;
      const worldCorners = getTagBoardCorners(spec);
      for (let c = 0; c < 4; c++) {
        const pt = worldCorners[c];
        const proj = projectBoardPoint(pose, intrinsics, pt);
        if (proj.zCam <= 0.04) continue;
        const cu = det.corners[c].x;
        const cv = det.corners[c].y;
        if (cu < 1 || cu >= width - 1 || cv < 1 || cv >= height - 1) continue;
        const rv = sampleRawAt(cu, cv);
        if (Number.isFinite(rv)) {
          rawSamples.push(rv);
          zCamSamples.push(proj.zCam);
        }
      }
    }
  } else if (tagSpecs.length > 0) {
    for (const spec of tagSpecs) {
      const worldCorners = getTagBoardCorners(spec);
      for (let c = 0; c < 4; c++) {
        const proj = projectBoardPoint(pose, intrinsics, worldCorners[c]);
        if (proj.zCam <= 0.04) continue;
        if (proj.u < 1 || proj.u >= width - 1 || proj.v < 1 || proj.v >= height - 1) continue;
        const rv = sampleRawAt(proj.u, proj.v);
        if (Number.isFinite(rv)) {
          rawSamples.push(rv);
          zCamSamples.push(proj.zCam);
        }
      }
    }
  }

  // 2. Sample known z = baseZM plane points outside the scan cylinder (and excluded from foreground).
  const stepX = Math.max(6, Math.floor(width / 18));
  const stepY = Math.max(6, Math.floor(height / 18));
  const minR = volume.radiusM * 1.12;
  const maxR = Math.max(volume.radiusM * 2.6, 0.24);

  for (let y = Math.floor(height * 0.25); y < height - 2; y += stepY) {
    for (let x = 2; x < width - 2; x += stepX) {
      const idx = y * width + x;
      if (view.alphaMask && view.alphaMask[idx] > 0.2) continue;
      if (view.mask && view.mask[idx] > 0) continue;

      const pt = unprojectPixelToPlaneZ(pose, intrinsics, x + 0.5, y + 0.5, volume.baseZM);
      if (!pt) continue;
      const dist = Math.hypot(pt[0] - volume.centerXM, pt[1] - volume.centerYM);
      if (dist < minR || dist > maxR) continue;

      const proj = projectBoardPoint(pose, intrinsics, pt);
      if (proj.zCam <= 0.04 || proj.zCam > 2.5) continue;
      const rv = sampleRawAt(x + 0.5, y + 0.5);
      if (Number.isFinite(rv)) {
        rawSamples.push(rv);
        zCamSamples.push(proj.zCam);
      }
    }
  }

  const invTargets = zCamSamples.map((z) => 1 / z);
  const invFit = fitRobustLinear1D(rawSamples, invTargets);
  const dirFit = fitRobustLinear1D(rawSamples, zCamSamples);

  const evalMedianErr = (mode: 'inverse' | 'direct', fit: { a: number; b: number } | null): number => {
    if (!fit) return Infinity;
    const errs: number[] = [];
    for (let i = 0; i < rawSamples.length; i++) {
      const val = fit.a * rawSamples[i] + fit.b;
      const predZ = mode === 'inverse' ? (val > 0.05 ? 1 / val : 10) : val;
      if (!Number.isFinite(predZ) || predZ <= 0.02 || predZ > 4.0) {
        errs.push(2.0);
      } else {
        errs.push(Math.abs(predZ - zCamSamples[i]));
      }
    }
    errs.sort((p, q) => p - q);
    return errs.length > 0 ? errs[errs.length >> 1] : Infinity;
  };

  // Prefer inverse-depth if Depth Anything disparity (positive slope a > 0) matches well.
  const invErr = invFit && invFit.a > 0 ? evalMedianErr('inverse', invFit) : Infinity;
  const dirErr = dirFit && dirFit.a > 0 ? evalMedianErr('direct', dirFit) : Infinity;

  let mode: 'inverse' | 'direct' = 'inverse';
  let scale = 1;
  let shift = 0;
  let medianErrorM = Infinity;

  if (invErr <= dirErr && invFit && Number.isFinite(invErr)) {
    mode = 'inverse';
    scale = invFit.a;
    shift = invFit.b;
    medianErrorM = invErr;
  } else if (dirFit && Number.isFinite(dirErr)) {
    mode = 'direct';
    scale = dirFit.a;
    shift = dirFit.b;
    medianErrorM = dirErr;
  } else {
    // Fallback using mean plane depth if raw depth map was nearly constant.
    const sortedZ = zCamSamples.slice().sort((p, q) => p - q);
    const meanZ = sortedZ.length > 0 ? sortedZ[sortedZ.length >> 1] : 0.3;
    mode = 'direct';
    scale = 0;
    shift = meanZ;
    medianErrorM = 0.05;
  }

  for (let y = 0; y < height; y++) {
    const ry = (y * (rawHeight - 1)) / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const rx = (x * (rawWidth - 1)) / Math.max(1, width - 1);
      const rv = bilinearSampleFloat(rawDepth, rawWidth, rawHeight, rx, ry);
      let z = 0;
      if (mode === 'inverse') {
        const disp = scale * rv + shift;
        z = disp > 0.15 ? 1 / disp : 0;
      } else {
        z = scale * rv + shift;
      }
      metricDepth[y * width + x] = z > 0.04 && z < 3.0 ? z : 0;
    }
  }

  return {
    metricDepth,
    mode,
    scale,
    shift,
    medianErrorM,
    sampleCount: rawSamples.length,
  };
}

/**
 * Lazy-loaded WebGPU/WASM monocular depth estimator (`onnx-community/depth-anything-v2-small-ONNX`
 * via `@huggingface/transformers`) with `shader-f16` guard and metric plane+tag alignment.
 */
export class MonocularDepthEstimator {
  private estimator: DepthEstimationPipelineFn | null = null;
  private loadingPromise: Promise<DepthBackend> | null = null;
  private backend: DepthBackend = 'unloaded';

  get activeBackend(): DepthBackend {
    return this.backend;
  }

  get isReady(): boolean {
    return this.estimator !== null;
  }

  async ensureLoaded(options: DepthEstimatorOptions = {}): Promise<DepthBackend> {
    if (this.estimator && (this.backend === 'webgpu' || this.backend === 'wasm')) {
      return this.backend;
    }
    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = (async (): Promise<DepthBackend> => {
      const onProgress = options.onProgress;
      const modelId = options.modelId ?? DEFAULT_DEPTH_MODEL_ID;
      try {
        onProgress?.('Loading monocular depth estimation runtime...');
        const transformers = await import('@huggingface/transformers');
        const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

        const tryLoad = async (device: 'webgpu' | 'wasm', dtype: string) => {
          onProgress?.(`Loading ${modelId} (${dtype}, ${device.toUpperCase()})...`);
          const pipe = await (transformers.pipeline as unknown as (
            task: string,
            model: string,
            opts: Record<string, unknown>,
          ) => Promise<DepthEstimationPipelineFn>)('depth-estimation', modelId, {
            device,
            dtype,
            progress_callback: (ev: { status?: string; progress?: number }) => {
              if (ev.status === 'progress' && typeof ev.progress === 'number') {
                onProgress?.(`Downloading Depth Anything V2 (${Math.round(ev.progress)}%)...`);
              }
            },
          });
          this.estimator = pipe;
          this.backend = device;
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
            const gpuDtypes = supportsF16 ? ['q4f16', 'fp16', 'q8', 'fp32'] : ['q8', 'fp32'];
            for (const dtype of gpuDtypes) {
              try {
                await tryLoad('webgpu', dtype);
                onProgress?.(`Depth estimator ready on WebGPU (${dtype}).`);
                return 'webgpu';
              } catch {
                // Try next dtype.
              }
            }
          }
        }

        for (const dtype of ['q8', 'fp32']) {
          try {
            await tryLoad('wasm', dtype);
            onProgress?.(`Depth estimator ready on WASM (${dtype}).`);
            return 'wasm';
          } catch {
            // Try next fallback.
          }
        }
      } catch {
        // Offline / headless worker / Node.
      }

      this.estimator = null;
      this.backend = 'unavailable';
      return 'unavailable';
    })();

    const res = await this.loadingPromise;
    if (res === 'unavailable') {
      this.loadingPromise = null;
    }
    return res;
  }

  async estimateViewDepth(
    view: OrbitScanView,
    volume: ScanVolume,
    tagSpecs: readonly BoardTagSpec[] = [],
    options: DepthEstimatorOptions = {},
  ): Promise<DepthAlignmentResult | null> {
    const backend = await this.ensureLoaded(options);
    if (!this.estimator || backend === 'unavailable') {
      return null;
    }

    try {
      const { RawImage } = await import('@huggingface/transformers');
      const rgb = new Uint8ClampedArray(view.width * view.height * 3);
      for (let i = 0, p = 0; i < view.width * view.height; i++, p += 4) {
        rgb[i * 3] = view.rgba[p];
        rgb[i * 3 + 1] = view.rgba[p + 1];
        rgb[i * 3 + 2] = view.rgba[p + 2];
      }

      const rawInput = new RawImage(rgb, view.width, view.height, 3);
      const out = await this.estimator(rawInput);

      let rawBuf: Float32Array | null = null;
      let rawW = 0;
      let rawH = 0;

      if (out.predicted_depth && out.predicted_depth.data) {
        const dims = out.predicted_depth.dims;
        rawH = dims.length >= 2 ? dims[dims.length - 2] : view.height;
        rawW = dims.length >= 2 ? dims[dims.length - 1] : view.width;
        const src = out.predicted_depth.data;
        rawBuf = src instanceof Float32Array ? src : new Float32Array(src);
      } else if (out.depth && out.depth.data) {
        rawW = out.depth.width;
        rawH = out.depth.height;
        const src = out.depth.data;
        const ch = out.depth.channels || 1;
        rawBuf = new Float32Array(rawW * rawH);
        for (let i = 0; i < rawW * rawH; i++) {
          rawBuf[i] = src[i * ch] / 255;
        }
      }

      if (!rawBuf || rawW <= 0 || rawH <= 0) {
        return null;
      }

      return alignRelativeDepthToMetricPlane(rawBuf, rawW, rawH, view, volume, tagSpecs);
    } catch {
      return null;
    }
  }
}

let sharedDepthInstance: MonocularDepthEstimator | null = null;

export function getSharedDepthEstimator(): MonocularDepthEstimator {
  if (!sharedDepthInstance) {
    sharedDepthInstance = new MonocularDepthEstimator();
  }
  return sharedDepthInstance;
}

/**
 * Convenience helper for `main.ts` or Desktop Compute Peer to precompute metric `depthMap`s
 * on `OrbitScanView`s before enqueuing them to `BackgroundScanQueue`.
 */
export async function precomputeDepthMapsForViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: DepthEstimatorOptions & {
    tagSpecs?: readonly BoardTagSpec[];
    forceRecompute?: boolean;
    signal?: AbortSignal;
  } = {},
): Promise<{ views: OrbitScanView[]; backend: DepthBackend }> {
  if (options.signal?.aborted) {
    return { views, backend: 'unloaded' };
  }
  const tagSpecs = options.tagSpecs ?? [];
  const estimator = getSharedDepthEstimator();
  const backend = await estimator.ensureLoaded(options);
  if (backend === 'unavailable' || options.signal?.aborted) {
    return { views, backend };
  }

  const out: OrbitScanView[] = [];
  for (let i = 0; i < views.length; i++) {
    if (options.signal?.aborted) {
      return { views, backend };
    }
    const v = views[i];
    if (v.depthMap && v.depthMap.length === v.width * v.height && !options.forceRecompute) {
      out.push(v);
      continue;
    }
    options.onProgress?.(`Estimating depth map ${i + 1}/${views.length}...`);
    const aligned = await estimator.estimateViewDepth(v, volume, tagSpecs, options);
    if (options.signal?.aborted) {
      return { views, backend };
    }
    out.push(aligned ? { ...v, depthMap: aligned.metricDepth } : v);
  }
  return { views: out, backend };
}
