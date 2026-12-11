/**
 * Lazy-loaded general-object foreground cutout engine using `@huggingface/transformers`
 * (`onnx-community/ormbg-ONNX`, Apache-2.0, INT8 quantized ~44 MB, cached in browser).
 *
 * Cuts out arbitrary painted miniatures and terrain ruins from cluttered real-world desks/rooms
 * on WebGPU (or WASM fallback), returning a crisp binary foreground mask mapped back to full frame coordinates.
 */

type BgRemovalPipe = (input: unknown) => Promise<{
  width: number;
  height: number;
  channels: number;
  data: Uint8ClampedArray | Uint8Array;
}>;

const ORMBG_MODEL_ID = 'onnx-community/ormbg-ONNX';

export class ForegroundCutoutEngine {
  private pipe: BgRemovalPipe | null = null;
  private loadingPromise: Promise<void> | null = null;
  private failed = false;

  get isAvailable(): boolean {
    return !this.failed && typeof document !== 'undefined';
  }

  async ensureLoaded(onProgress?: (msg: string) => void): Promise<boolean> {
    if (this.pipe) return true;
    if (this.failed || typeof document === 'undefined') return false;

    if (!this.loadingPromise) {
      this.loadingPromise = (async () => {
        try {
          const transformers = await import('@huggingface/transformers');
          const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
          const device = hasWebGpu ? 'webgpu' : 'wasm';
          onProgress?.(`Loading AI object cutout (${device.toUpperCase()}, cached after 1st scan)...`);
          this.pipe = await (transformers.pipeline as unknown as (
            task: string,
            model: string,
            opts: Record<string, unknown>,
          ) => Promise<BgRemovalPipe>)('background-removal', ORMBG_MODEL_ID, {
            device,
            dtype: 'q8',
          });
          onProgress?.(`AI object cutout ready on ${device.toUpperCase()}.`);
        } catch (err) {
          this.failed = true;
          onProgress?.(
            `AI cutout unavailable (${err instanceof Error ? err.message : String(err)}); using geometric background subtraction.`,
          );
        }
      })();
    }

    await this.loadingPromise;
    return this.pipe !== null;
  }

  /**
   * Runs foreground cutout strictly inside the tight projected 2D ROI `[x0..x1, y0..y1]` of the
   * miniature/terrain so the object fills the network input and distant room clutter is excluded.
   */
  async segmentRoi(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): Promise<Uint8Array | null> {
    if (!this.pipe) return null;
    const rw = x1 - x0 + 1;
    const rh = y1 - y0 + 1;
    if (rw < 20 || rh < 20) return null;

    const { RawImage } = await import('@huggingface/transformers');

    // Extract ROI into a square-padded RGBA buffer so aspect ratio distortion is minimal.
    const crop = new Uint8ClampedArray(rw * rh * 4);
    for (let y = 0; y < rh; y++) {
      const srcRow = ((y0 + y) * width + x0) * 4;
      const dstRow = y * rw * 4;
      crop.set(rgba.subarray(srcRow, srcRow + rw * 4), dstRow);
    }

    const raw = new RawImage(crop, rw, rh, 4);
    const out = await this.pipe(raw);
    const mask = new Uint8Array(width * height);

    const ow = out.width;
    const oh = out.height;
    const ch = out.channels;
    const alphaOffset = ch >= 4 ? 3 : 0;

    for (let y = 0; y < rh; y++) {
      const sy = Math.min(oh - 1, Math.floor((y * oh) / rh));
      const dstRow = (y0 + y) * width + x0;
      for (let x = 0; x < rw; x++) {
        const sx = Math.min(ow - 1, Math.floor((x * ow) / rw));
        const alpha = out.data[(sy * ow + sx) * ch + alphaOffset];
        if (alpha >= 128) {
          mask[dstRow + x] = 1;
        }
      }
    }

    return mask;
  }
}
