import { BoardCameraPose, BoardPresetId } from '../types/game';
import {
  VisionCoasterTagSets,
  VisionCoasterVariant,
  VisionFrameOutput,
  VisionFrameProcessor,
} from './visionPipeline';

export interface VisionWorkerFrameRequest {
  type: 'frame';
  frameSeq: number;
  generation: number;
  /** Either an ImageBitmap (drawn & read on OffscreenCanvas inside worker) or transferred RGBA bytes. */
  bitmap?: ImageBitmap;
  rgba?: Uint8ClampedArray;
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
  /** When true, transfers the exact processed RGBA buffer back zero-copy for scan/sweep/snapshot capture. */
  returnRgba: boolean;
}

export type VisionWorkerMessage =
  | { type: 'set-preset'; presetId: BoardPresetId }
  | { type: 'reset' }
  | VisionWorkerFrameRequest;

export interface VisionWorkerFrameResponse {
  type: 'result';
  generation: number;
  output: VisionFrameOutput;
  rgba?: Uint8ClampedArray;
}

export interface VisionWorkerErrorResponse {
  type: 'error';
  generation: number;
  frameSeq: number;
  message: string;
}

export type VisionWorkerResponse = VisionWorkerFrameResponse | VisionWorkerErrorResponse;

const processor = new VisionFrameProcessor();
let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;

function extractRgbaFromBitmap(bitmap: ImageBitmap, width: number, height: number): Uint8ClampedArray {
  if (!offscreenCanvas || offscreenCanvas.width !== width || offscreenCanvas.height !== height) {
    offscreenCanvas = new OffscreenCanvas(width, height);
    offscreenCtx = offscreenCanvas.getContext('2d', { willReadFrequently: true });
  }
  if (!offscreenCtx) {
    throw new Error('OffscreenCanvas 2D context unavailable in vision worker');
  }
  offscreenCtx.drawImage(bitmap, 0, 0, width, height);
  return offscreenCtx.getImageData(0, 0, width, height).data;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<VisionWorkerMessage>) => void) | null;
  postMessage: (msg: VisionWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<VisionWorkerMessage>) => {
  const msg = ev.data;
  if (msg.type === 'set-preset') {
    processor.setBoardPresetById(msg.presetId);
    return;
  }
  if (msg.type === 'reset') {
    processor.reset();
    return;
  }

  let bitmapToClose: ImageBitmap | undefined = msg.bitmap;
  try {
    let rgba: Uint8ClampedArray;
    if (msg.bitmap) {
      rgba = extractRgbaFromBitmap(msg.bitmap, msg.width, msg.height);
      msg.bitmap.close();
      bitmapToClose = undefined;
    } else if (msg.rgba) {
      rgba = msg.rgba;
    } else {
      throw new Error('Vision worker received neither ImageBitmap nor RGBA buffer');
    }

    const output = processor.processFrame({
      frameSeq: msg.frameSeq,
      rgba,
      width: msg.width,
      height: msg.height,
      nowMs: msg.nowMs,
      boardPresetId: msg.boardPresetId,
      verticalFovDeg: msg.verticalFovDeg,
      lensK1: msg.lensK1,
      lensK2: msg.lensK2,
      filterPriorPose: msg.filterPriorPose,
      scanning: msg.scanning,
      scanKind: msg.scanKind,
      usingCoaster: msg.usingCoaster,
      coasterVariant: msg.coasterVariant,
      coasterTagSets: msg.coasterTagSets,
    });

    if (msg.returnRgba) {
      workerScope.postMessage(
        { type: 'result', generation: msg.generation, output, rgba },
        [rgba.buffer],
      );
    } else {
      workerScope.postMessage({ type: 'result', generation: msg.generation, output });
    }
  } catch (err) {
    bitmapToClose?.close();
    workerScope.postMessage({
      type: 'error',
      generation: msg.generation,
      frameSeq: msg.frameSeq,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
