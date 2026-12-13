/**
 * Pure-TS rotation-aware rBRIEF / ORB-style binary keypoint descriptors with optional
 * lazy-loaded WebGPU/ONNX learned keypoint descriptor matching via `@huggingface/transformers`.
 *
 * Pure-TS rBRIEF runs synchronously and deterministically in Node/Vitest and offline browsers.
 */

export const RBRIEF_BITS = 256;
export const RBRIEF_WORDS = 8;

export interface RbriefDescriptor {
  /** 256-bit rotation-steered binary descriptor (8 x uint32). */
  words: Uint32Array;
  /** Dominant intensity-centroid orientation in radians [-pi, pi]. */
  orientationRad: number;
}

export interface LearnedFeaturePatchInput {
  x: number;
  y: number;
  patchRgba?: Uint8ClampedArray;
  patchSize?: number;
}

export type LearnedFeatureBackend = 'webgpu-onnx' | 'wasm-onnx' | 'rbrief';

// Precompute 256 deterministic rotated-BRIEF sampling pairs inside radius 7.5 px.
const RBRIEF_PAIRS: Int8Array = (() => {
  const arr = new Int8Array(RBRIEF_BITS * 4);
  let seed = 0x9e3779b9;
  const nextRand = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const nextCoord = (): number => {
    // Approximate Gaussian centered at 0 with sigma ~ 3.2 clamped to [-7, 7].
    const u = (nextRand() + nextRand() + nextRand() - 1.5) * 4.8;
    return Math.max(-7, Math.min(7, Math.round(u)));
  };

  for (let i = 0; i < RBRIEF_BITS; i++) {
    let x1 = nextCoord();
    let y1 = nextCoord();
    let x2 = nextCoord();
    let y2 = nextCoord();
    if (x1 === x2 && y1 === y2) {
      x2 = Math.max(-7, Math.min(7, x1 + (i % 2 === 0 ? 2 : -2)));
      y2 = Math.max(-7, Math.min(7, y1 + (i % 3 === 0 ? 2 : -2)));
    }
    const base = i * 4;
    arr[base] = x1;
    arr[base + 1] = y1;
    arr[base + 2] = x2;
    arr[base + 3] = y2;
  }
  return arr;
})();

function sampleGrayClamped(
  data: Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const cx = Math.max(0, Math.min(width - 1.001, x));
  const cy = Math.max(0, Math.min(height - 1.001, y));
  const x0 = cx | 0;
  const y0 = cy | 0;
  const fx = cx - x0;
  const fy = cy - y0;
  const r0 = y0 * width;
  const r1 = r0 + width;
  return (
    (1 - fy) * ((1 - fx) * data[r0 + x0] + fx * data[r0 + x0 + 1]) +
    fy * ((1 - fx) * data[r1 + x0] + fx * data[r1 + x0 + 1])
  );
}

/** 5-tap smoothed intensity sample around (x, y) for noise-resilient binary comparisons. */
function sampleSmoothedGray(
  data: Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const c = sampleGrayClamped(data, width, height, x, y);
  const l = sampleGrayClamped(data, width, height, x - 0.75, y);
  const r = sampleGrayClamped(data, width, height, x + 0.75, y);
  const u = sampleGrayClamped(data, width, height, x, y - 0.75);
  const d = sampleGrayClamped(data, width, height, x, y + 0.75);
  return 0.4 * c + 0.15 * (l + r + u + d);
}

/**
 * Computes Rosin's intensity-centroid corner orientation in [-pi, pi] over a circular patch.
 */
export function computeIntensityCentroidOrientation(
  data: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  radius = 8,
): number {
  let m10 = 0;
  let m01 = 0;
  const r2 = radius * radius;
  const ix = Math.round(cx);
  const iy = Math.round(cy);

  for (let dy = -radius; dy <= radius; dy++) {
    const yy = iy + dy;
    if (yy < 0 || yy >= height) continue;
    const rowOff = yy * width;
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy > r2) continue;
      const xx = ix + dx;
      if (xx < 0 || xx >= width) continue;
      const lum = data[rowOff + xx];
      m10 += dx * lum;
      m01 += dy * lum;
    }
  }
  if (Math.abs(m10) < 1e-3 && Math.abs(m01) < 1e-3) return 0;
  return Math.atan2(m01, m10);
}

/**
 * Extracts a rotation-aware 256-bit rBRIEF descriptor at `(cx, cy)`.
 * Returns `null` if the keypoint is too close to the image border or lacks local texture contrast.
 */
export function extractRbriefDescriptor(
  data: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  orientationRad?: number,
): RbriefDescriptor | null {
  if (cx < 4 || cx >= width - 4 || cy < 4 || cy >= height - 4) return null;

  // Quick local contrast check across the rBRIEF sampling region so flat/uniform patches are rejected.
  let minLum = 255;
  let maxLum = 0;
  const ix = Math.round(cx);
  const iy = Math.round(cy);
  for (let dy = -5; dy <= 5; dy += 2) {
    const yy = Math.max(0, Math.min(height - 1, iy + dy));
    const row = yy * width;
    for (let dx = -5; dx <= 5; dx += 2) {
      const xx = Math.max(0, Math.min(width - 1, ix + dx));
      const v = data[row + xx];
      if (v < minLum) minLum = v;
      if (v > maxLum) maxLum = v;
    }
  }
  if (maxLum - minLum < 12) return null;

  const theta =
    orientationRad ?? computeIntensityCentroidOrientation(data, width, height, cx, cy, 8);
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const words = new Uint32Array(RBRIEF_WORDS);
  for (let i = 0; i < RBRIEF_BITS; i++) {
    const base = i * 4;
    const x1 = RBRIEF_PAIRS[base];
    const y1 = RBRIEF_PAIRS[base + 1];
    const x2 = RBRIEF_PAIRS[base + 2];
    const y2 = RBRIEF_PAIRS[base + 3];

    const rx1 = cx + x1 * cosT - y1 * sinT;
    const ry1 = cy + x1 * sinT + y1 * cosT;
    const rx2 = cx + x2 * cosT - y2 * sinT;
    const ry2 = cy + x2 * sinT + y2 * cosT;

    const v1 = sampleSmoothedGray(data, width, height, rx1, ry1);
    const v2 = sampleSmoothedGray(data, width, height, rx2, ry2);
    if (v1 < v2) {
      words[i >>> 5] |= 1 << (i & 31);
    }
  }

  return { words, orientationRad: theta };
}

function popcount32(n: number): number {
  let x = n >>> 0;
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Exact Hamming distance in `[0, 256]` between two 256-bit rBRIEF descriptors. */
export function hammingDistance256(a: Uint32Array, b: Uint32Array): number {
  const len = Math.min(a.length, b.length, RBRIEF_WORDS);
  let dist = 0;
  for (let i = 0; i < len; i++) {
    dist += popcount32((a[i] ^ b[i]) >>> 0);
  }
  return dist;
}

/** Normalized descriptor similarity in `[0, 1]` (`1.0` = identical). */
export function rbriefSimilarity(a: Uint32Array, b: Uint32Array): number {
  return 1 - hammingDistance256(a, b) / RBRIEF_BITS;
}

/** Cosine similarity for L2-normalized learned descriptors. */
export function learnedDescriptorCosine(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-8 ? dot / denom : 0;
}

type FeatureExtractorPipeline = (
  input: unknown,
  options?: { pooling?: string; normalize?: boolean },
) => Promise<{ data: Float32Array | number[] }>;

const DEFAULT_LEARNED_KEYPOINT_MODEL = 'Xenova/dinov2-small';

/**
 * Optional lazy-loaded WebGPU/ONNX learned keypoint descriptor extractor with automatic
 * pure-TS rBRIEF fallback. Safe to instantiate in Node/Vitest, Web Workers, or offline browsers.
 */
export class LearnedFeatureMatcher {
  private extractor: FeatureExtractorPipeline | null = null;
  private loadingPromise: Promise<LearnedFeatureBackend> | null = null;
  private backend: LearnedFeatureBackend = 'rbrief';
  private readonly modelId: string;

  constructor(modelId = DEFAULT_LEARNED_KEYPOINT_MODEL) {
    this.modelId = modelId;
  }

  get activeBackend(): LearnedFeatureBackend {
    return this.backend;
  }

  get isLearnedReady(): boolean {
    return this.extractor !== null;
  }

  /**
   * Attempts to initialize WebGPU/WASM ONNX feature extraction when running in a browser
   * with `allowNetworkLoad = true`. Always falls back cleanly to `'rbrief'` without throwing.
   */
  async ensureLoaded(options: { allowNetworkLoad?: boolean } = {}): Promise<LearnedFeatureBackend> {
    if (this.extractor) return this.backend;
    if (!options.allowNetworkLoad || typeof window === 'undefined' || typeof document === 'undefined') {
      this.backend = 'rbrief';
      return this.backend;
    }
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      try {
        const transformers = await import('@huggingface/transformers');
        const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

        const tryLoad = async (device: 'webgpu' | 'wasm', dtype: string) => {
          const pipe = await (transformers.pipeline as unknown as (
            task: string,
            model: string,
            opts: Record<string, unknown>,
          ) => Promise<FeatureExtractorPipeline>)('image-feature-extraction', this.modelId, {
            device,
            dtype,
          });
          this.extractor = pipe;
          this.backend = device === 'webgpu' ? 'webgpu-onnx' : 'wasm-onnx';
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
            const dtypes = supportsF16 ? ['q4f16', 'fp16', 'q8', 'fp32'] : ['q8', 'fp32'];
            for (const dtype of dtypes) {
              try {
                await tryLoad('webgpu', dtype);
                return this.backend;
              } catch {
                // Try next supported dtype
              }
            }
          }
        }

        await tryLoad('wasm', 'q8');
        return this.backend;
      } catch {
        this.extractor = null;
        this.backend = 'rbrief';
        return 'rbrief';
      }
    })();

    return this.loadingPromise;
  }

  /**
   * Extracts a learned L2-normalized keypoint patch embedding when ONNX/WebGPU is loaded,
   * or returns `null` (so callers use pure-TS rBRIEF without blocking).
   */
  async extractLearnedDescriptor(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    cx: number,
    cy: number,
    patchRadius = 16,
  ): Promise<Float32Array | null> {
    if (!this.extractor || typeof document === 'undefined') return null;

    const side = patchRadius * 2 + 1;
    const x0 = Math.max(0, Math.min(width - side, Math.round(cx - patchRadius)));
    const y0 = Math.max(0, Math.min(height - side, Math.round(cy - patchRadius)));
    if (side <= 0 || x0 + side > width || y0 + side > height) return null;

    try {
      const { RawImage } = await import('@huggingface/transformers');
      const patch = new Uint8ClampedArray(side * side * 4);
      for (let py = 0; py < side; py++) {
        const srcRow = ((y0 + py) * width + x0) * 4;
        const dstRow = py * side * 4;
        patch.set(rgba.subarray(srcRow, srcRow + side * 4), dstRow);
      }
      const rawImg = new RawImage(patch, side, side, 4);
      const out = await this.extractor(rawImg, { pooling: 'mean', normalize: true });
      const data = out.data instanceof Float32Array ? out.data : new Float32Array(out.data);
      // L2 normalize defensively.
      let normSq = 0;
      for (let i = 0; i < data.length; i++) normSq += data[i] * data[i];
      if (normSq <= 1e-12) return null;
      const inv = 1 / Math.sqrt(normSq);
      const vec = new Float32Array(data.length);
      for (let i = 0; i < data.length; i++) vec[i] = data[i] * inv;
      return vec;
    } catch {
      return null;
    }
  }

  /**
   * Computes a fused match score in `[0, 1]` between a map point and a candidate observation,
   * combining rotation-aware rBRIEF similarity with optional learned embedding cosine similarity.
   */
  scoreMatch(
    mapRbrief: Uint32Array,
    obsRbrief: Uint32Array,
    mapLearned?: Float32Array | null,
    obsLearned?: Float32Array | null,
  ): number {
    const briefScore = rbriefSimilarity(mapRbrief, obsRbrief);
    if (mapLearned && obsLearned && mapLearned.length > 0 && obsLearned.length === mapLearned.length) {
      const cos = Math.max(0, learnedDescriptorCosine(mapLearned, obsLearned));
      return 0.65 * briefScore + 0.35 * cos;
    }
    return briefScore;
  }
}
