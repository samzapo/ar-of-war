import { BoardCameraPose, CameraIntrinsics } from '../types/game';
import { projectBoardPoint } from '../vision/pnpSolver';
import { refineInstanceMatteFallback } from './instanceMatting';

const SLIMSAM_MODEL_ID = 'Xenova/slimsam-77-uniform';

export interface PromptedBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PromptedSegmentResult {
  mask: Uint8Array;
  alphaMask: Float32Array;
  iouScore: number;
  fgPixels: number;
  backend: 'slimsam-webgpu' | 'slimsam-wasm' | 'prompted-grabcut-fallback';
}

/**
 * Projects a 3D miniature center + bounding box into camera pixel coordinates to generate
 * clean positive prompt points (center + upper torso) and negative corner background prompts.
 */
export function computePromptFrom3dTarget(
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  width: number,
  height: number,
  target: { xM: number; yM: number; zM: number; radiusM: number; heightM: number },
): {
  roi: PromptedBox;
  positivePoints: Array<[number, number]>;
  negativePoints: Array<[number, number]>;
} | null {
  const centerMid = projectBoardPoint(pose, intrinsics, [target.xM, target.yM, target.zM + target.heightM * 0.45]);
  const centerHi = projectBoardPoint(pose, intrinsics, [target.xM, target.yM, target.zM + target.heightM * 0.72]);
  if (
    centerMid.zCam <= 0.04 ||
    centerMid.u < 0 ||
    centerMid.u >= width ||
    centerMid.v < 0 ||
    centerMid.v >= height
  ) {
    return null;
  }

  const r = Math.max(0.022, target.radiusM * 1.35);
  let minU = width, maxU = 0, minV = height, maxV = 0;
  for (const z of [target.zM, target.zM + target.heightM]) {
    for (const dx of [-r, r]) {
      for (const dy of [-r, r]) {
        const p = projectBoardPoint(pose, intrinsics, [target.xM + dx, target.yM + dy, z]);
        if (p.zCam <= 0.04) continue;
        minU = Math.min(minU, p.u);
        maxU = Math.max(maxU, p.u);
        minV = Math.min(minV, p.v);
        maxV = Math.max(maxV, p.v);
      }
    }
  }
  const padX = Math.max(14, Math.round((maxU - minU) * 0.25));
  const padY = Math.max(14, Math.round((maxV - minV) * 0.25));
  const x0 = Math.max(0, Math.floor(minU - padX));
  const y0 = Math.max(0, Math.floor(minV - padY));
  const x1 = Math.min(width - 1, Math.ceil(maxU + padX));
  const y1 = Math.min(height - 1, Math.ceil(maxV + padY));
  if (x1 - x0 < 16 || y1 - y0 < 16 || (x1 - x0) * (y1 - y0) > width * height * 0.85) {
    return null;
  }

  const positivePoints: Array<[number, number]> = [[centerMid.u, centerMid.v]];
  if (centerHi.zCam > 0.04 && centerHi.u > x0 + 2 && centerHi.u < x1 - 2 && centerHi.v > y0 + 2 && centerHi.v < y1 - 2) {
    positivePoints.push([centerHi.u, centerHi.v]);
  }
  const negativePoints: Array<[number, number]> = [
    [x0 + 3, y0 + 3],
    [x1 - 3, y0 + 3],
    [x0 + 3, y1 - 3],
    [x1 - 3, y1 - 3],
  ];
  return { roi: { x0, y0, x1, y1 }, positivePoints, negativePoints };
}

/**
 * Deterministic point-prompted local color-GMM GrabCut fallback when SlimSAM ONNX is offline
 * or running in headless Node/Vitest. Seeds an elliptical foreground core around the positive
 * prompt points and refines against the ROI boundary ring using `refineInstanceMatteFallback`.
 */
export function segmentPromptedRoiFallback(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  roi: PromptedBox,
  positivePoints: ReadonlyArray<[number, number]>,
  existingMask?: Uint8Array,
): PromptedSegmentResult {
  const n = width * height;
  const seed = new Uint8Array(n);
  const rw = Math.max(1, roi.x1 - roi.x0 + 1);
  const rh = Math.max(1, roi.y1 - roi.y0 + 1);
  const rx = Math.max(4, rw * 0.24);
  const ry = Math.max(4, rh * 0.28);

  for (let y = roi.y0; y <= roi.y1; y++) {
    const row = y * width;
    for (let x = roi.x0; x <= roi.x1; x++) {
      const idx = row + x;
      if (existingMask && existingMask[idx] > 0) {
        seed[idx] = 1;
        continue;
      }
      for (const [pu, pv] of positivePoints) {
        const nx = (x - pu) / rx;
        const ny = (y - pv) / ry;
        if (nx * nx + ny * ny <= 1.0) {
          seed[idx] = 1;
          break;
        }
      }
    }
  }

  const refined = refineInstanceMatteFallback(rgba, seed, width, height, roi);
  let fgPixels = 0;
  for (let y = roi.y0; y <= roi.y1; y++) {
    const row = y * width;
    for (let x = roi.x0; x <= roi.x1; x++) {
      if (refined.mask[row + x] > 0) fgPixels++;
    }
  }
  return {
    mask: refined.mask,
    alphaMask: refined.alphaMask,
    iouScore: fgPixels >= 24 ? 0.65 : 0,
    fgPixels,
    backend: 'prompted-grabcut-fallback',
  };
}

/**
 * Lazy-loaded prompted local object segmenter powered by `Xenova/slimsam-77-uniform`
 * (13.8 MB quantized / 20.7 MB fp16, native to `@huggingface/transformers` v4) on WebGPU/WASM
 * with automatic fallback to point-prompted local GrabCut when offline or headless.
 */
export class PromptedLocalSegmenter {
  private model: unknown = null;
  private processor: unknown = null;
  private rawImageCtor: (new (data: Uint8ClampedArray, w: number, h: number, channels: 4) => unknown) | null = null;
  private backend: 'slimsam-webgpu' | 'slimsam-wasm' | 'prompted-grabcut-fallback' = 'prompted-grabcut-fallback';
  private loadingPromise: Promise<boolean> | null = null;

  get activeBackend(): 'slimsam-webgpu' | 'slimsam-wasm' | 'prompted-grabcut-fallback' {
    return this.backend;
  }

  get isNeuralReady(): boolean {
    return this.model !== null && this.processor !== null;
  }

  async ensureLoaded(
    onProgress?: (msg: string) => void,
  ): Promise<'slimsam-webgpu' | 'slimsam-wasm' | 'prompted-grabcut-fallback'> {
    if (this.isNeuralReady) return this.backend;
    if (this.loadingPromise) {
      await this.loadingPromise;
      return this.backend;
    }

    this.loadingPromise = (async () => {
      try {
        if (typeof navigator !== 'undefined' && navigator.onLine === false) return false;
        const transformers = await import('@huggingface/transformers');
        const SamModelCtor = (transformers as unknown as {
          SamModel?: { from_pretrained: (id: string, opts?: Record<string, unknown>) => Promise<unknown> };
        }).SamModel;
        const AutoProcessorCtor = (transformers as unknown as {
          AutoProcessor?: { from_pretrained: (id: string) => Promise<unknown> };
        }).AutoProcessor;
        const RawImageCtor = (transformers as unknown as {
          RawImage?: new (data: Uint8ClampedArray, w: number, h: number, channels: 4) => unknown;
        }).RawImage;
        if (!SamModelCtor || !AutoProcessorCtor || !RawImageCtor) return false;

        const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
        let device: 'webgpu' | 'wasm' = 'wasm';
        let dtype = 'q8';
        if (hasWebGpu) {
          try {
            const gpu = (navigator as unknown as {
              gpu?: { requestAdapter: () => Promise<{ features?: { has: (f: string) => boolean } } | null> };
            }).gpu;
            const adapter = gpu ? await gpu.requestAdapter() : null;
            if (adapter) {
              device = 'webgpu';
              dtype = adapter.features?.has('shader-f16') ? 'fp16' : 'q8';
            }
          } catch {
            device = 'wasm';
          }
        }

        onProgress?.(`Loading SlimSAM prompted segmenter (${dtype}, ${device.toUpperCase()})...`);
        const [model, processor] = await Promise.all([
          SamModelCtor.from_pretrained(SLIMSAM_MODEL_ID, { device, dtype }),
          AutoProcessorCtor.from_pretrained(SLIMSAM_MODEL_ID),
        ]);
        this.model = model;
        this.processor = processor;
        this.rawImageCtor = RawImageCtor;
        this.backend = device === 'webgpu' ? 'slimsam-webgpu' : 'slimsam-wasm';
        return true;
      } catch {
        this.backend = 'prompted-grabcut-fallback';
        return false;
      }
    })();

    await this.loadingPromise;
    return this.backend;
  }

  /**
   * Segments a single miniature inside `roi` using positive 3D-projected center point(s) and
   * negative ROI corner points via SlimSAM (or deterministic GrabCut fallback offline).
   */
  async segmentPromptedRoi(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    roi: PromptedBox,
    positivePoints: ReadonlyArray<[number, number]>,
    negativePoints: ReadonlyArray<[number, number]> = [],
    options: { existingMask?: Uint8Array; useNeural?: boolean } = {},
  ): Promise<PromptedSegmentResult> {
    if (options.useNeural !== false && !this.isNeuralReady) {
      await this.ensureLoaded();
    }

    if (!this.isNeuralReady || !this.rawImageCtor) {
      return segmentPromptedRoiFallback(rgba, width, height, roi, positivePoints, options.existingMask);
    }

    try {
      const rw = roi.x1 - roi.x0 + 1;
      const rh = roi.y1 - roi.y0 + 1;
      const cropRgba = new Uint8ClampedArray(rw * rh * 4);
      for (let y = 0; y < rh; y++) {
        const srcOff = ((roi.y0 + y) * width + roi.x0) * 4;
        cropRgba.set(rgba.subarray(srcOff, srcOff + rw * 4), y * rw * 4);
      }

      const rawImg = new this.rawImageCtor(cropRgba, rw, rh, 4);
      const pts: number[][] = [];
      const labels: number[] = [];
      for (const [u, v] of positivePoints) {
        pts.push([Math.max(0, Math.min(rw - 1, u - roi.x0)), Math.max(0, Math.min(rh - 1, v - roi.y0))]);
        labels.push(1);
      }
      for (const [u, v] of negativePoints) {
        pts.push([Math.max(0, Math.min(rw - 1, u - roi.x0)), Math.max(0, Math.min(rh - 1, v - roi.y0))]);
        labels.push(0);
      }

      const procFn = this.processor as ((
        img: unknown,
        opts: { input_points: number[][][]; input_labels: number[][] },
      ) => Promise<{
        original_sizes: unknown;
        reshaped_input_sizes: unknown;
      }>) & {
        post_process_masks: (
          predMasks: unknown,
          origSizes: unknown,
          reshapedSizes: unknown,
        ) => Promise<Array<{ data: Uint8Array | Float32Array; dims: number[] }>>;
      };
      const inputs = await procFn(rawImg, {
        input_points: [pts],
        input_labels: [labels],
      });
      const modelFn = this.model as (inp: unknown) => Promise<{
        pred_masks: unknown;
        iou_scores?: { data: Float32Array };
      }>;
      const outputs = await modelFn(inputs);
      const postMasks = await procFn.post_process_masks(
        outputs.pred_masks,
        inputs.original_sizes,
        inputs.reshaped_input_sizes,
      );
      const maskTensor = postMasks[0];
      if (!maskTensor) {
        return segmentPromptedRoiFallback(rgba, width, height, roi, positivePoints, options.existingMask);
      }

      // Select mask candidate with highest predicted IoU score (typically 3 candidates: [1, 3, H, W]).
      const dims = maskTensor.dims;
      const numCands = dims.length >= 3 ? dims[dims.length - 3] : 1;
      const mH = dims[dims.length - 2] ?? rh;
      const mW = dims[dims.length - 1] ?? rw;
      let bestCand = 0;
      let bestIou = 0.7;
      if (outputs.iou_scores?.data && outputs.iou_scores.data.length >= numCands) {
        bestIou = -1;
        for (let c = 0; c < numCands; c++) {
          if (outputs.iou_scores.data[c] > bestIou) {
            bestIou = outputs.iou_scores.data[c];
            bestCand = c;
          }
        }
      }

      const fullMask = options.existingMask ? new Uint8Array(options.existingMask) : new Uint8Array(width * height);
      const fullAlpha = new Float32Array(width * height);
      for (let i = 0; i < fullMask.length; i++) fullAlpha[i] = fullMask[i];

      const plane = mW * mH;
      const candOff = bestCand * plane;
      let fgPixels = 0;
      for (let y = 0; y < rh; y++) {
        const my = Math.min(mH - 1, Math.floor(((y + 0.5) / rh) * mH));
        const dRow = (roi.y0 + y) * width + roi.x0;
        for (let x = 0; x < rw; x++) {
          const mx = Math.min(mW - 1, Math.floor(((x + 0.5) / rw) * mW));
          const rawVal = maskTensor.data[candOff + my * mW + mx];
          const isFg = rawVal > 0.5 || rawVal === 1;
          fullMask[dRow + x] = isFg ? 1 : 0;
          fullAlpha[dRow + x] = isFg ? 1 : 0;
          if (isFg) fgPixels++;
        }
      }

      // Guard against degenerate empty or whole-ROI mask
      if (fgPixels < 16 || fgPixels > rw * rh * 0.92) {
        return segmentPromptedRoiFallback(rgba, width, height, roi, positivePoints, options.existingMask);
      }
      return {
        mask: fullMask,
        alphaMask: fullAlpha,
        iouScore: bestIou,
        fgPixels,
        backend: this.backend,
      };
    } catch {
      return segmentPromptedRoiFallback(rgba, width, height, roi, positivePoints, options.existingMask);
    }
  }
}

let sharedSegmenter: PromptedLocalSegmenter | null = null;
export function getSharedPromptedSegmenter(): PromptedLocalSegmenter {
  if (!sharedSegmenter) sharedSegmenter = new PromptedLocalSegmenter();
  return sharedSegmenter;
}
