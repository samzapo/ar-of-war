import { getEffectiveFootprintM, TemplateViewEmbedding, UnitAssetMeta } from '../types/game';

type FeatureExtractorFn = (
  input: unknown,
  options?: { pooling?: string; normalize?: boolean; pool?: boolean },
) => Promise<{ data: Float32Array | number[]; dims?: number[] }>;

export interface PatchEmbeddingResult {
  /** Global L2-normalized 384-d descriptor (backward-compatible with `embedCanvas`). */
  embedding: number[];
  /** Spatial grid dimension (e.g. 16 for 16x16 patches from DINOv2-ViT-S/14 on 224x224). */
  gridSize: number;
  /** Descriptor dimension per patch token (384 for DINOv2-ViT-S). */
  dim: number;
  /** Row-major L2-normalized spatial patch descriptors, length = `gridSize * gridSize * dim`. */
  patchTokens: Float32Array;
}

const DINOV2_MODEL_ID = 'Xenova/dinov2-small';

/**
 * Lazy-loaded DINOv2-ViT-S/14 visual matcher using WebGPU (with automatic WASM fallback).
 * Runs identically in a mobile browser tab or on a Desktop Compute Peer tab.
 */
export class DinoV2Matcher {
  private extractor: FeatureExtractorFn | null = null;
  private loadingPromise: Promise<void> | null = null;
  private backend: 'webgpu' | 'wasm' | 'unloaded' = 'unloaded';

  get activeBackend(): 'webgpu' | 'wasm' | 'unloaded' {
    return this.backend;
  }

  get isReady(): boolean {
    return this.extractor !== null;
  }

  async ensureLoaded(onProgress?: (status: string) => void): Promise<'webgpu' | 'wasm'> {
    if (this.extractor && this.backend !== 'unloaded') {
      return this.backend;
    }
    if (this.loadingPromise) {
      await this.loadingPromise;
      return this.backend === 'webgpu' ? 'webgpu' : 'wasm';
    }

    this.loadingPromise = (async () => {
      onProgress?.('Loading @huggingface/transformers runtime...');
      const transformers = await import('@huggingface/transformers');
      const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

      const tryLoad = async (device: 'webgpu' | 'wasm', dtype: string) => {
        onProgress?.(`Downloading ${DINOV2_MODEL_ID} (${dtype}, ${device.toUpperCase()})...`);
        const pipe = await (transformers.pipeline as unknown as (
          task: string,
          model: string,
          opts: Record<string, unknown>,
        ) => Promise<FeatureExtractorFn>)('image-feature-extraction', DINOV2_MODEL_ID, {
          device,
          dtype,
          progress_callback: (ev: { status?: string; progress?: number; file?: string }) => {
            if (ev.status === 'progress' && typeof ev.progress === 'number') {
              onProgress?.(`Downloading DINOv2 (${Math.round(ev.progress)}%)...`);
            }
          },
        });
        this.extractor = pipe;
        this.backend = device;
      };

      if (hasWebGpu) {
        let supportsF16 = false;
        let hasAdapter = false;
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
          // Never attempt q4f16/fp16 when the GPU lacks WebGPU `shader-f16`: ORT shader compilation fails
          // and can poison subsequent session creation.
          const gpuDtypes = supportsF16 ? ['q4f16', 'fp16', 'q8', 'fp32'] : ['q8', 'fp32'];
          for (const dtype of gpuDtypes) {
            try {
              await tryLoad('webgpu', dtype);
              onProgress?.(`DINOv2-ViT-S ready on WebGPU (${dtype}).`);
              return;
            } catch (err) {
              onProgress?.(`WebGPU ${dtype} fallback (${err instanceof Error ? err.message : String(err)})`);
            }
          }
        }
      }

      await tryLoad('wasm', 'q8');
      onProgress?.('DINOv2-ViT-S ready on WASM (q8).');
    })();

    try {
      await this.loadingPromise;
      return this.backend === 'webgpu' ? 'webgpu' : 'wasm';
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  async embedCanvas(canvas: HTMLCanvasElement): Promise<number[]> {
    if (!this.extractor) {
      await this.ensureLoaded();
    }
    const { RawImage } = await import('@huggingface/transformers');
    const rawImage = RawImage.fromCanvas(canvas);
    const out = await this.extractor!(rawImage, { pooling: 'mean', normalize: true });
    return poolDINOv2Embedding(out.data);
  }

  /**
   * Extracts both the pooled global 384-d DINOv2 vector and the normalized spatial patch grid
   * `[gridSize * gridSize, 384]` without `pooling: 'mean'` (for FoundPose patch correspondence).
   */
  async embedCanvasWithPatches(canvas: HTMLCanvasElement): Promise<PatchEmbeddingResult> {
    if (!this.extractor) {
      await this.ensureLoaded();
    }
    const { RawImage } = await import('@huggingface/transformers');
    const rawImage = RawImage.fromCanvas(canvas);
    const out = await this.extractor!(rawImage, { pool: false });
    const patches = extractSpatialPatchTokens(out.data, 384);
    return {
      embedding: poolDINOv2Embedding(out.data, 384),
      ...patches,
    };
  }

  /**
   * Matches multi-view crop embeddings against candidate assets' precomputed template banks,
   * jointly estimating the closest asset and board-frame yaw angle.
   */
  matchMultiViewCrops(
    cropObservations: { cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[],
    candidates: UnitAssetMeta[],
    measuredBaseDiamM: number,
    measuredHeightM: number,
  ): { asset: UnitAssetMeta; yawRad: number; confidence: number } | null {
    if (candidates.length === 0) return null;

    let bestAsset = candidates[0];
    let bestYaw = 0;
    let bestScore = -Infinity;

    for (const asset of candidates) {
      const footprint = getEffectiveFootprintM(asset);
      const nominalDiam = footprint.nominalDiamM;
      const sizePenalty =
        Math.abs(measuredBaseDiamM - nominalDiam) * 8.0 +
        Math.abs(measuredHeightM - asset.heightM) * 4.5;

      const templates = asset.templates;
      if (!templates || templates.length === 0 || cropObservations.length === 0) {
        const geomScore = Math.max(0.05, 0.7 - sizePenalty);
        if (geomScore > bestScore) {
          bestScore = geomScore;
          bestAsset = asset;
          bestYaw = 0;
        }
        continue;
      }

      // Evaluate 16 yaw hypotheses in board coordinates (22.5 deg steps).
      for (let k = 0; k < 16; k++) {
        const yawHyp = (2 * Math.PI * k) / 16;
        let simSum = 0;
        for (const obs of cropObservations) {
          // Camera viewing azimuth relative to the unit's local +X facing axis.
          const relAz = wrapAngle2Pi(obs.cameraAzimuthRad - yawHyp);
          const tmpl = findNearestTemplate(templates, obs.cameraElevationDeg, relAz);
          if (tmpl) {
            const tmplVec =
              tmpl.embedding.length > 384 && tmpl.embedding.length % 384 === 0
                ? poolDINOv2Embedding(tmpl.embedding)
                : tmpl.embedding;
            simSum += dotProduct(obs.embedding, tmplVec);
          }
        }
        const meanSim = simSum / cropObservations.length;
        const totalScore = meanSim - sizePenalty * 0.25;
        if (totalScore > bestScore) {
          bestScore = totalScore;
          bestAsset = asset;
          bestYaw = yawHyp;
        }
      }
    }

    return {
      asset: bestAsset,
      yawRad: bestYaw,
      confidence: Math.max(0.1, Math.min(0.99, (bestScore + 1) * 0.5)),
    };
  }
}

function findNearestTemplate(
  templates: TemplateViewEmbedding[],
  elevationDeg: number,
  relAzimuthRad: number,
): TemplateViewEmbedding | null {
  let best: TemplateViewEmbedding | null = null;
  let bestDist = Infinity;
  for (const t of templates) {
    const dYaw = Math.abs(Math.atan2(Math.sin(t.yawRad - relAzimuthRad), Math.cos(t.yawRad - relAzimuthRad)));
    const dElev = Math.abs(t.elevationDeg - elevationDeg) * (Math.PI / 180);
    const d = dYaw + dElev * 0.5;
    if (d < bestDist) {
      bestDist = d;
      best = t;
    }
  }
  return best;
}

export function extractSpatialPatchTokens(
  data: Float32Array | number[],
  dim = 384,
): { gridSize: number; dim: number; patchTokens: Float32Array } {
  const len = data.length;
  if (len < dim || len % dim !== 0) {
    return { gridSize: 0, dim, patchTokens: new Float32Array(0) };
  }
  const totalTokens = len / dim;
  let startToken = 0;
  let gridSize = 0;

  if (totalTokens > 1 && Number.isInteger(Math.sqrt(totalTokens - 1))) {
    // Standard ViT hidden state: token 0 is [CLS], remaining tokens are gridSize x gridSize patches.
    startToken = 1;
    gridSize = Math.round(Math.sqrt(totalTokens - 1));
  } else if (Number.isInteger(Math.sqrt(totalTokens))) {
    startToken = 0;
    gridSize = Math.round(Math.sqrt(totalTokens));
  } else {
    gridSize = Math.floor(Math.sqrt(totalTokens));
    startToken = totalTokens - gridSize * gridSize;
  }

  const count = gridSize * gridSize;
  const patchTokens = new Float32Array(count * dim);
  for (let t = 0; t < count; t++) {
    const srcOff = (startToken + t) * dim;
    const dstOff = t * dim;
    let normSq = 0;
    for (let d = 0; d < dim; d++) {
      const val = data[srcOff + d];
      normSq += val * val;
    }
    const inv = 1 / (Math.sqrt(normSq) + 1e-12);
    for (let d = 0; d < dim; d++) {
      patchTokens[dstOff + d] = data[srcOff + d] * inv;
    }
  }
  return { gridSize, dim, patchTokens };
}

/**
 * Pools a flattened ViT hidden-state tensor `[tokens, dim]` (e.g., `257 * 384 = 98,688` floats when
 * Transformers.js returns unpooled patch tokens) into a compact L2-normalized `dim`-d descriptor.
 */
export function poolDINOv2Embedding(data: Float32Array | number[], dim = 384): number[] {
  const len = data.length;
  if (len === 0) return [];
  if (len <= dim || len % dim !== 0) {
    return normalizeVector(Array.from(data));
  }
  const tokens = len / dim;
  const pooled = new Array<number>(dim).fill(0);
  for (let t = 0; t < tokens; t++) {
    const off = t * dim;
    for (let d = 0; d < dim; d++) {
      pooled[d] += data[off + d];
    }
  }
  const invTokens = 1 / tokens;
  for (let d = 0; d < dim; d++) {
    pooled[d] *= invTokens;
  }
  return normalizeVector(pooled);
}

export function normalizeVector(v: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < v.length; i++) normSq += v[i] * v[i];
  const inv = 1 / (Math.sqrt(normSq) + 1e-12);
  return v.map((x) => x * inv);
}

export function dotProduct(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += a[i] * b[i];
  return sum;
}

function wrapAngle2Pi(a: number): number {
  const tau = Math.PI * 2;
  return ((a % tau) + tau) % tau;
}
