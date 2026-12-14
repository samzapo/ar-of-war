import { BoardCameraPose, BoardPreset, BoardPresetId } from '../types/game';
import {
  VisionCoasterTagSets,
  VisionCoasterVariant,
  VisionFrameOutput,
  VisionFrameProcessor,
} from './visionPipeline';
import type {
  VisionWorkerFrameRequest,
  VisionWorkerMessage,
  VisionWorkerResponse,
} from './visionWorker';

export interface VisionDispatchParams {
  width: number;
  height: number;
  nowMs: number;
  boardPresetId: BoardPresetId;
  verticalFovDeg: number;
  lensK1: number;
  lensK2: number;
  filterPriorPose: BoardCameraPose | null;
  scanning: boolean;
  scanKind: 'mini' | 'terrain';
  usingCoaster: boolean;
  coasterVariant: VisionCoasterVariant;
  coasterTagSets?: VisionCoasterTagSets;
  returnRgba: boolean;
}

export interface VisionClientResult {
  output: VisionFrameOutput;
  rgba?: Uint8ClampedArray;
}

/**
 * Non-blocking, generation-guarded client for the dedicated Vision Web Worker.
 * - Transfers `ImageBitmap` straight from `<video>` so neither `drawImage` nor `getImageData`
 *   nor AprilTag/KLT SLAM ever stalls the main WebGPU rendering thread.
 * - Drops new ticks cleanly while a frame is in flight (zero backlog latency).
 * - Discards stale responses whose `generation` predates a `reset()` or `setBoardPreset()`.
 * - Falls back seamlessly to RGBA buffer transfer or in-process `VisionFrameProcessor` when
 *   `OffscreenCanvas`/`ImageBitmap`/`Worker` are unavailable (e.g., older browsers or Node tests).
 */
export class VisionWorkerClient {
  private worker: Worker | null = null;
  private workerFailed = false;
  private useBitmapPath: boolean;
  private fallbackProcessor: VisionFrameProcessor | null = null;
  private activePresetId: BoardPresetId | null = null;
  private inFlight = false;
  private generation = 0;
  private nextFrameSeq = 1;
  private pendingResolve: ((res: VisionClientResult | null) => void) | null = null;

  constructor(options: { disableWorker?: boolean } = {}) {
    if (options.disableWorker) {
      this.workerFailed = true;
    }
    this.useBitmapPath =
      typeof createImageBitmap === 'function' && typeof OffscreenCanvas !== 'undefined';
  }

  get isBusy(): boolean {
    return this.inFlight;
  }

  get isUsingWorker(): boolean {
    return this.worker !== null && !this.workerFailed;
  }

  setBoardPreset(preset: BoardPreset): void {
    this.activePresetId = preset.id;
    this.generation++;
    this.resolvePendingNull();
    if (this.worker) {
      const msg: VisionWorkerMessage = { type: 'set-preset', presetId: preset.id };
      this.worker.postMessage(msg);
    }
    this.fallbackProcessor?.setBoardPreset(preset);
  }

  reset(): void {
    this.generation++;
    this.resolvePendingNull();
    if (this.worker) {
      const msg: VisionWorkerMessage = { type: 'reset' };
      this.worker.postMessage(msg);
    }
    this.fallbackProcessor?.reset();
  }

  private ensureWorker(): Worker | null {
    if (this.workerFailed) return null;
    if (this.worker) return this.worker;
    if (typeof Worker === 'undefined') {
      this.workerFailed = true;
      return null;
    }
    try {
      this.worker = new Worker(new URL('./visionWorker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev: MessageEvent<VisionWorkerResponse>) => {
        this.handleWorkerResponse(ev.data);
      };
      this.worker.onerror = () => {
        this.worker?.terminate();
        this.worker = null;
        this.workerFailed = true;
        this.resolvePendingNull();
      };
      if (this.activePresetId) {
        this.worker.postMessage({ type: 'set-preset', presetId: this.activePresetId } satisfies VisionWorkerMessage);
      }
      return this.worker;
    } catch {
      this.workerFailed = true;
      return null;
    }
  }

  private ensureFallbackProcessor(): VisionFrameProcessor {
    if (!this.fallbackProcessor) {
      this.fallbackProcessor = new VisionFrameProcessor();
      if (this.activePresetId) {
        this.fallbackProcessor.setBoardPresetById(this.activePresetId);
      }
    }
    return this.fallbackProcessor;
  }

  private resolvePendingNull(): void {
    this.inFlight = false;
    const res = this.pendingResolve;
    this.pendingResolve = null;
    if (res) res(null);
  }

  private handleWorkerResponse(resp: VisionWorkerResponse): void {
    const res = this.pendingResolve;
    this.pendingResolve = null;
    this.inFlight = false;

    if (!res || resp.generation !== this.generation) {
      return;
    }
    if (resp.type === 'result') {
      res({ output: resp.output, rgba: resp.rgba });
    } else {
      // If OffscreenCanvas failed inside worker, fall back to transferred RGBA on future frames.
      if (resp.message.includes('OffscreenCanvas')) {
        this.useBitmapPath = false;
      }
      res(null);
    }
  }

  /**
   * Captures the current `<video>` frame and dispatches it off the main thread.
   * Returns `null` immediately if a frame is already in flight or if `reset()` invalidated it.
   */
  async processVideoFrame(
    videoEl: HTMLVideoElement,
    fallbackCanvas: HTMLCanvasElement,
    fallbackCtx: CanvasRenderingContext2D | null,
    params: VisionDispatchParams,
  ): Promise<VisionClientResult | null> {
    if (this.inFlight) return null;
    const worker = this.ensureWorker();
    const gen = this.generation;
    const frameSeq = this.nextFrameSeq++;

    if (worker && this.useBitmapPath) {
      this.inFlight = true;
      try {
        const bitmap = await createImageBitmap(videoEl);
        if (gen !== this.generation || !this.worker) {
          bitmap.close();
          this.inFlight = false;
          return null;
        }
        return await this.sendToWorker(worker, gen, frameSeq, params, { bitmap }, [bitmap]);
      } catch {
        this.inFlight = false;
        this.useBitmapPath = false;
      }
    }

    // Fallback: draw onto main-thread canvas and transfer RGBA buffer zero-copy to worker (or run in-process).
    if (!fallbackCtx) return null;
    if (fallbackCanvas.width !== params.width || fallbackCanvas.height !== params.height) {
      fallbackCanvas.width = params.width;
      fallbackCanvas.height = params.height;
    }
    fallbackCtx.drawImage(videoEl, 0, 0, params.width, params.height);
    const rgba = fallbackCtx.getImageData(0, 0, params.width, params.height).data;
    return this.processRgbaFrame(rgba, params);
  }

  /** Processes a raw RGBA frame via the Vision Worker (transferring `rgba.buffer`) or fallback processor. */
  async processRgbaFrame(
    rgba: Uint8ClampedArray,
    params: VisionDispatchParams,
  ): Promise<VisionClientResult | null> {
    if (this.inFlight) return null;
    const worker = this.ensureWorker();
    const gen = this.generation;
    const frameSeq = this.nextFrameSeq++;

    if (worker) {
      this.inFlight = true;
      // Only transfer when rgba owns its entire backing ArrayBuffer (safe for sliced views too).
      const owned =
        rgba.byteOffset === 0 && rgba.byteLength === rgba.buffer.byteLength
          ? rgba
          : new Uint8ClampedArray(rgba);
      return this.sendToWorker(worker, gen, frameSeq, params, { rgba: owned }, [owned.buffer]);
    }

    // Synchronous in-process fallback (Node tests or worker-restricted environments).
    this.inFlight = true;
    try {
      const output = this.ensureFallbackProcessor().processFrame({
        frameSeq,
        rgba,
        width: params.width,
        height: params.height,
        nowMs: params.nowMs,
        boardPresetId: params.boardPresetId,
        verticalFovDeg: params.verticalFovDeg,
        lensK1: params.lensK1,
        lensK2: params.lensK2,
        filterPriorPose: params.filterPriorPose,
        scanning: params.scanning,
        scanKind: params.scanKind,
        usingCoaster: params.usingCoaster,
        coasterVariant: params.coasterVariant,
        coasterTagSets: params.coasterTagSets,
      });
      if (gen !== this.generation) return null;
      return { output, rgba: params.returnRgba ? rgba : undefined };
    } finally {
      this.inFlight = false;
    }
  }

  private sendToWorker(
    worker: Worker,
    generation: number,
    frameSeq: number,
    params: VisionDispatchParams,
    media: { bitmap?: ImageBitmap; rgba?: Uint8ClampedArray },
    transfers: Transferable[],
  ): Promise<VisionClientResult | null> {
    return new Promise((resolve) => {
      this.pendingResolve = resolve;
      const req: VisionWorkerFrameRequest = {
        type: 'frame',
        frameSeq,
        generation,
        bitmap: media.bitmap,
        rgba: media.rgba,
        width: params.width,
        height: params.height,
        nowMs: params.nowMs,
        boardPresetId: params.boardPresetId,
        verticalFovDeg: params.verticalFovDeg,
        lensK1: params.lensK1,
        lensK2: params.lensK2,
        filterPriorPose: params.filterPriorPose,
        scanning: params.scanning,
        scanKind: params.scanKind,
        usingCoaster: params.usingCoaster,
        coasterVariant: params.coasterVariant,
        coasterTagSets: params.coasterTagSets,
        returnRgba: params.returnRgba,
      };
      worker.postMessage(req, transfers);
    });
  }

  dispose(): void {
    this.generation++;
    this.resolvePendingNull();
    this.worker?.terminate();
    this.worker = null;
  }
}
