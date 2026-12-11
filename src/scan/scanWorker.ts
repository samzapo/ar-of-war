import { BoardTagSpec, SupportPlane } from '../types/game';
import {
  OrbitScanView,
  runOrbitScanReconstruction,
  ScanTargetKind,
  ScanVolume,
} from './orbitScanner';

export interface ScanWorkerRequest {
  jobId: string;
  kind: ScanTargetKind;
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: ScanVolume;
  tagSpecs: BoardTagSpec[];
  views: OrbitScanView[];
}

export interface ScanWorkerSuccess {
  type: 'done';
  jobId: string;
  kind: ScanTargetKind;
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: ScanVolume;
  glbBuffer: ArrayBuffer;
  supportPlanes: SupportPlane[];
  sizeM: [number, number, number];
  triangleCount: number;
  calibratedFovDeg: number;
  elapsedMs: number;
}

export interface ScanWorkerError {
  type: 'error';
  jobId: string;
  name: string;
  message: string;
}

export type ScanWorkerResponse = ScanWorkerSuccess | ScanWorkerError;

// Dedicated module Web Worker: runs 3D carving, Surface Nets, coloring, and GLB encoding off the UI thread.
const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<ScanWorkerRequest>) => void) | null;
  postMessage: (msg: ScanWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = async (ev: MessageEvent<ScanWorkerRequest>) => {
  const req = ev.data;
  try {
    const result = await runOrbitScanReconstruction(req.views, req.volume, req.kind, req.name, {
      tagSpecs: req.tagSpecs,
    });
    const msg: ScanWorkerSuccess = {
      type: 'done',
      jobId: req.jobId,
      kind: req.kind,
      name: req.name,
      baseId: req.baseId,
      baseRotationDeg: req.baseRotationDeg,
      usingCoaster: req.usingCoaster,
      volume: req.volume,
      glbBuffer: result.glbBuffer,
      supportPlanes: result.supportPlanes,
      sizeM: result.meshData.sizeM,
      triangleCount: result.meshData.triangleCount,
      calibratedFovDeg: result.calibratedFovDeg,
      elapsedMs: result.elapsedMs,
    };
    workerScope.postMessage(msg, [result.glbBuffer]);
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      jobId: req.jobId,
      name: req.name,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
