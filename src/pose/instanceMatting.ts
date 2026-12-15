import { BoardCameraPose, CameraIntrinsics } from '../types/game';
import { unprojectPixelToPlaneZ } from '../vision/pnpSolver';

export interface MattingRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface RefinedMatteResult {
  alphaMask: Float32Array;
  mask: Uint8Array;
  backend: 'webgpu' | 'wasm' | 'grabcut-fallback';
}

// Precomputed bilateral color-weight LUT covering diffSq in [0, 20000] (sigma = 28 -> 2*sigma^2 = 1568).
const BILAT_LUT_MAX = 20000;
const BILAT_LUT_SHIFT = 4; // 16 units per bin -> 1251 entries
const BILAT_LUT = new Float32Array((BILAT_LUT_MAX >> BILAT_LUT_SHIFT) + 2);
{
  const invColorSigmaSq = 1 / (2 * 28 * 28);
  for (let i = 0; i < BILAT_LUT.length; i++) {
    BILAT_LUT[i] = Math.exp(-(i << BILAT_LUT_SHIFT) * invColorSigmaSq);
  }
}

/**
 * Deterministic pure-TS GrabCut-style color GMM + edge-preserving bilateral matte refiner.
 * Refines a coarse binary foreground mask against an RGBA image within an optional ROI.
 */
export function refineInstanceMatteFallback(
  rgba: Uint8ClampedArray,
  roughMask: Uint8Array,
  width: number,
  height: number,
  roi?: MattingRect,
): RefinedMatteResult {
  const n = width * height;
  const alphaMask = new Float32Array(n);
  const outMask = new Uint8Array(n);

  let x0 = Math.max(0, roi ? Math.floor(roi.x0) : 0);
  let y0 = Math.max(0, roi ? Math.floor(roi.y0) : 0);
  let x1 = Math.min(width - 1, roi ? Math.ceil(roi.x1) : width - 1);
  let y1 = Math.min(height - 1, roi ? Math.ceil(roi.y1) : height - 1);

  // When no explicit ROI is supplied, restrict GMM + bilateral work to the padded foreground bbox
  // so distant room/table background pixels don't burn millions of bilateral ops.
  if (!roi) {
    let minX = width, maxX = -1, minY = height, maxY = -1;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        if (roughMask[row + x] > 0) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX || maxY < minY) {
      return { alphaMask, mask: outMask, backend: 'grabcut-fallback' };
    }
    const pad = Math.max(12, Math.round(Math.min(width, height) * 0.04));
    x0 = Math.max(0, minX - pad);
    y0 = Math.max(0, minY - pad);
    x1 = Math.min(width - 1, maxX + pad);
    y1 = Math.min(height - 1, maxY + pad);
  }
  if (x1 <= x0 || y1 <= y0) {
    return { alphaMask, mask: outMask, backend: 'grabcut-fallback' };
  }

  // Gather initial foreground and background color statistics (mean + diagonal variance).
  let fgR = 0, fgG = 0, fgB = 0, fgCnt = 0;
  let bgR = 0, bgG = 0, bgB = 0, bgCnt = 0;

  for (let y = y0; y <= y1; y++) {
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const idx = row + x;
      const p = idx * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      if (roughMask[idx] > 0) {
        fgR += r; fgG += g; fgB += b; fgCnt++;
      } else {
        bgR += r; bgG += g; bgB += b; bgCnt++;
      }
    }
  }

  if (fgCnt < 8 || bgCnt < 8) {
    for (let i = 0; i < n; i++) {
      const v = roughMask[i] > 0 ? 1 : 0;
      alphaMask[i] = v;
      outMask[i] = v;
    }
    return { alphaMask, mask: outMask, backend: 'grabcut-fallback' };
  }

  fgR /= fgCnt; fgG /= fgCnt; fgB /= fgCnt;
  bgR /= bgCnt; bgG /= bgCnt; bgB /= bgCnt;

  let fgVar = 0;
  let bgVar = 0;
  for (let y = y0; y <= y1; y++) {
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const idx = row + x;
      const p = idx * 4;
      const dr = rgba[p];
      const dg = rgba[p + 1];
      const db = rgba[p + 2];
      if (roughMask[idx] > 0) {
        const er = dr - fgR, eg = dg - fgG, eb = db - fgB;
        fgVar += er * er + eg * eg + eb * eb;
      } else {
        const er = dr - bgR, eg = dg - bgG, eb = db - bgB;
        bgVar += er * er + eg * eg + eb * eb;
      }
    }
  }
  const invFgVar = 1 / Math.max(400, fgVar / fgCnt);
  const invBgVar = 1 / Math.max(400, bgVar / bgCnt);

  // Initialize posterior soft alpha from rough mask + color likelihood.
  const rw = x1 - x0 + 1;
  const rh = y1 - y0 + 1;
  let cur = new Float32Array(rw * rh);
  let next = new Float32Array(rw * rh);

  for (let y = y0; y <= y1; y++) {
    const row = y * width;
    const rRow = (y - y0) * rw;
    for (let x = x0; x <= x1; x++) {
      const idx = row + x;
      const p = idx * 4;
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      const fr = r - fgR, fg = g - fgG, fb = b - fgB;
      const br = r - bgR, bg = g - bgG, bb = b - bgB;
      const dFg = (fr * fr + fg * fg + fb * fb) * invFgVar;
      const dBg = (br * br + bg * bg + bb * bb) * invBgVar;
      const logitArg = (dFg - dBg) * 0.5;
      const colorProb = logitArg > 10 ? 0 : logitArg < -10 ? 1 : 1 / (1 + Math.exp(logitArg));
      const prior = roughMask[idx] > 0 ? 0.85 : 0.15;
      cur[rRow + (x - x0)] = 0.65 * prior + 0.35 * colorProb;
    }
  }

  // Two iterations of edge-preserving bilateral smoothing inside ROI using fast LUT.
  for (let iter = 0; iter < 2; iter++) {
    for (let ly = 0; ly < rh; ly++) {
      const y = y0 + ly;
      const rRow = ly * rw;
      const yRow = y * width;
      for (let lx = 0; lx < rw; lx++) {
        const cVal = cur[rRow + lx];
        // Fast skip for uniform interior background/foreground where 4-neighbors match closely
        if (ly > 0 && ly < rh - 1 && lx > 0 && lx < rw - 1) {
          if (
            Math.abs(cur[rRow + lx - 1] - cVal) < 0.015 &&
            Math.abs(cur[rRow + lx + 1] - cVal) < 0.015 &&
            Math.abs(cur[rRow - rw + lx] - cVal) < 0.015 &&
            Math.abs(cur[rRow + rw + lx] - cVal) < 0.015
          ) {
            next[rRow + lx] = cVal;
            continue;
          }
        }
        const x = x0 + lx;
        const cp = (yRow + x) * 4;
        const cr = rgba[cp];
        const cg = rgba[cp + 1];
        const cb = rgba[cp + 2];

        let wSum = 1.2;
        let aSum = cVal * 1.2;

        const dy0 = ly > 0 ? -1 : 0;
        const dy1 = ly + 1 < rh ? 1 : 0;
        const dx0 = lx > 0 ? -1 : 0;
        const dx1 = lx + 1 < rw ? 1 : 0;
        for (let dy = dy0; dy <= dy1; dy++) {
          const nly = ly + dy;
          const nRow = (y0 + nly) * width;
          const nrRow = nly * rw;
          for (let dx = dx0; dx <= dx1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nlx = lx + dx;
            const np = (nRow + x0 + nlx) * 4;
            const dr = rgba[np] - cr;
            const dg = rgba[np + 1] - cg;
            const db = rgba[np + 2] - cb;
            const diffSq = dr * dr + dg * dg + db * db;
            const w = diffSq >= BILAT_LUT_MAX ? 0 : BILAT_LUT[diffSq >> BILAT_LUT_SHIFT];
            wSum += w;
            aSum += w * cur[nrRow + nlx];
          }
        }
        next[rRow + lx] = aSum / wSum;
      }
    }
    const tmp = cur;
    cur = next;
    next = tmp;
  }

  // Copy untouched pixels outside ROI from roughMask, and refined alphas inside ROI.
  for (let i = 0; i < n; i++) {
    const v = roughMask[i] > 0 ? 1 : 0;
    alphaMask[i] = v;
    outMask[i] = v;
  }

  for (let ly = 0; ly < rh; ly++) {
    const y = y0 + ly;
    const row = y * width;
    const rRow = ly * rw;
    for (let lx = 0; lx < rw; lx++) {
      const idx = row + (x0 + lx);
      const a = Math.max(0, Math.min(1, cur[rRow + lx]));
      alphaMask[idx] = a;
      outMask[idx] = a >= 0.5 ? 1 : 0;
    }
  }

  return { alphaMask, mask: outMask, backend: 'grabcut-fallback' };
}

type BackgroundRemovalFn = (
  input: unknown,
) => Promise<{ data: Uint8Array | Uint8ClampedArray | Float32Array; width: number; height: number; channels?: number }[]>;

const RMBG_MODEL_ID = 'briaai/RMBG-1.4';

/**
 * Optional lazy-loaded WebGPU/WASM neural instance matting engine with `shader-f16` guard
 * and deterministic pure-TS GrabCut fallback when offline or in headless Node/Vitest.
 */
export class InstanceMattingEngine {
  private pipe: BackgroundRemovalFn | null = null;
  private loadingPromise: Promise<void> | null = null;
  private backend: 'webgpu' | 'wasm' | 'unloaded' = 'unloaded';

  get isReady(): boolean {
    return this.pipe !== null;
  }

  get activeBackend(): 'webgpu' | 'wasm' | 'unloaded' {
    return this.backend;
  }

  async ensureLoaded(onProgress?: (status: string) => void): Promise<'webgpu' | 'wasm'> {
    if (this.pipe && this.backend !== 'unloaded') return this.backend;
    if (this.loadingPromise) {
      await this.loadingPromise;
      return this.backend === 'webgpu' ? 'webgpu' : 'wasm';
    }

    this.loadingPromise = (async () => {
      const transformers = await import('@huggingface/transformers');
      const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

      const tryLoad = async (device: 'webgpu' | 'wasm', dtype: string) => {
        onProgress?.(`Loading ${RMBG_MODEL_ID} (${dtype}, ${device.toUpperCase()})...`);
        const p = await (transformers.pipeline as unknown as (
          task: string,
          model: string,
          opts: Record<string, unknown>,
        ) => Promise<BackgroundRemovalFn>)('background-removal', RMBG_MODEL_ID, {
          device,
          dtype,
        });
        this.pipe = p;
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
          const dtypes = supportsF16 ? ['fp16', 'q8', 'fp32'] : ['q8', 'fp32'];
          for (const dtype of dtypes) {
            try {
              await tryLoad('webgpu', dtype);
              return;
            } catch {
              // continue fallback
            }
          }
        }
      }

      await tryLoad('wasm', 'q8');
    })();

    try {
      await this.loadingPromise;
      return this.backend === 'webgpu' ? 'webgpu' : 'wasm';
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  /**
   * Computes a soft foreground matte in `[0, 1]` using RMBG when loaded/available,
   * or falls back cleanly to `refineInstanceMatteFallback`.
   */
  async matteInstance(
    rgba: Uint8ClampedArray,
    roughMask: Uint8Array,
    width: number,
    height: number,
    roi?: MattingRect,
  ): Promise<RefinedMatteResult> {
    if (!this.pipe || typeof document === 'undefined') {
      return refineInstanceMatteFallback(rgba, roughMask, width, height, roi);
    }

    try {
      const { RawImage } = await import('@huggingface/transformers');
      const x0 = Math.max(0, roi ? Math.floor(roi.x0) : 0);
      const y0 = Math.max(0, roi ? Math.floor(roi.y0) : 0);
      const x1 = Math.min(width, roi ? Math.ceil(roi.x1) + 1 : width);
      const y1 = Math.min(height, roi ? Math.ceil(roi.y1) + 1 : height);
      const cw = x1 - x0;
      const ch = y1 - y0;
      if (cw < 16 || ch < 16) {
        return refineInstanceMatteFallback(rgba, roughMask, width, height, roi);
      }

      const cropRgba = new Uint8ClampedArray(cw * ch * 4);
      for (let ly = 0; ly < ch; ly++) {
        const srcRow = (y0 + ly) * width;
        const dstRow = ly * cw;
        for (let lx = 0; lx < cw; lx++) {
          const sp = (srcRow + (x0 + lx)) * 4;
          const dp = (dstRow + lx) * 4;
          cropRgba[dp] = rgba[sp];
          cropRgba[dp + 1] = rgba[sp + 1];
          cropRgba[dp + 2] = rgba[sp + 2];
          cropRgba[dp + 3] = 255;
        }
      }

      const raw = new RawImage(cropRgba, cw, ch, 4);
      const outputs = await this.pipe(raw);
      const first = outputs?.[0];
      if (!first || !first.data) {
        return refineInstanceMatteFallback(rgba, roughMask, width, height, roi);
      }

      const alphaMask = new Float32Array(width * height);
      const outMask = new Uint8Array(width * height);
      for (let i = 0; i < width * height; i++) {
        alphaMask[i] = roughMask[i] > 0 ? 1 : 0;
        outMask[i] = roughMask[i] > 0 ? 1 : 0;
      }

      const chOut = first.channels ?? Math.max(1, Math.round(first.data.length / (cw * ch)));
      const aOffset = chOut >= 4 ? 3 : 0;
      for (let ly = 0; ly < ch; ly++) {
        const dstRow = (y0 + ly) * width;
        const srcRow = ly * cw;
        for (let lx = 0; lx < cw; lx++) {
          const rawVal = first.data[(srcRow + lx) * chOut + aOffset];
          const a = rawVal > 1.001 ? rawVal / 255 : Math.max(0, Math.min(1, rawVal));
          const idx = dstRow + (x0 + lx);
          alphaMask[idx] = a;
          outMask[idx] = a >= 0.45 ? 1 : 0;
        }
      }

      return {
        alphaMask,
        mask: outMask,
        backend: this.backend === 'webgpu' ? 'webgpu' : 'wasm',
      };
    } catch {
      return refineInstanceMatteFallback(rgba, roughMask, width, height, roi);
    }
  }
}

/**
 * Scale-and-shift aligns an arbitrary relative/monocular depth map (linear depth or inverse disparity)
 * against known `z = 0` mat background pixels (and optional known `terrainDepthM` pixels) to produce
 * metric camera-space Z depths (`zCam` in meters).
 */
export function alignMonocularDepthToBoardPlane(
  rawDepth: Float32Array,
  width: number,
  height: number,
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  foregroundMask?: Uint8Array | null,
  terrainDepthM?: Float32Array | null,
): Float32Array | null {
  const n = width * height;
  if (rawDepth.length < n) return null;

  const samples: { raw: number; metricZ: number }[] = [];
  const stepY = Math.max(6, Math.floor(height / 24));
  const stepX = Math.max(6, Math.floor(width / 24));

  for (let y = stepY >> 1; y < height; y += stepY) {
    for (let x = stepX >> 1; x < width; x += stepX) {
      const idx = y * width + x;
      if (foregroundMask && foregroundMask[idx] > 0) continue;
      const d = rawDepth[idx];
      if (!Number.isFinite(d) || Math.abs(d) < 1e-6) continue;

      const td = terrainDepthM && terrainDepthM.length >= n ? terrainDepthM[idx] : Infinity;
      if (Number.isFinite(td) && td > 0.04 && td < 10) {
        samples.push({ raw: d, metricZ: td });
        continue;
      }

      const pt = unprojectPixelToPlaneZ(pose, intrinsics, x + 0.5, y + 0.5, 0);
      if (!pt) continue;
      const zCam = pose.R[6] * pt[0] + pose.R[7] * pt[1] + pose.R[8] * pt[2] + pose.t[2];
      if (zCam > 0.08 && zCam < 4.5) {
        samples.push({ raw: d, metricZ: zCam });
      }
    }
  }

  if (samples.length < 10) return null;

  const fitLinear = (useInverse: boolean) => {
    const xs = samples.map((s) => (useInverse ? 1 / Math.max(1e-4, s.raw) : s.raw));
    const ys = samples.map((s) => s.metricZ);
    const weights = new Float64Array(xs.length).fill(1);
    let scale = 1;
    let shift = 0;

    // 4-step Huber IRLS linear fit
    for (let iter = 0; iter < 4; iter++) {
      let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let i = 0; i < xs.length; i++) {
        const w = weights[i];
        sw += w;
        sx += w * xs[i];
        sy += w * ys[i];
        sxx += w * xs[i] * xs[i];
        sxy += w * xs[i] * ys[i];
      }
      const denom = sw * sxx - sx * sx;
      if (Math.abs(denom) < 1e-12) return null;
      scale = (sw * sxy - sx * sy) / denom;
      shift = (sy - scale * sx) / sw;
      if (scale <= 0) return null;

      for (let i = 0; i < xs.length; i++) {
        const err = Math.abs(scale * xs[i] + shift - ys[i]);
        weights[i] = err <= 0.03 ? 1 : 0.03 / err;
      }
    }

    let errSum = 0;
    for (let i = 0; i < xs.length; i++) {
      errSum += Math.abs(scale * xs[i] + shift - ys[i]);
    }
    return { scale, shift, mae: errSum / xs.length, useInverse };
  };

  const direct = fitLinear(false);
  const inverse = fitLinear(true);
  const chosen =
    direct && inverse
      ? direct.mae <= inverse.mae
        ? direct
        : inverse
      : direct ?? inverse;
  if (!chosen) return null;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = rawDepth[i];
    if (!Number.isFinite(d)) {
      out[i] = NaN;
      continue;
    }
    const xVal = chosen.useInverse ? 1 / Math.max(1e-4, d) : d;
    const z = chosen.scale * xVal + chosen.shift;
    out[i] = z > 0.04 && z < 8.0 ? z : NaN;
  }
  return out;
}
