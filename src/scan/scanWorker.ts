import type { ScanReconstructionDiagnostics } from '../debug/debugRecorder';
import { BoardTagSpec, SupportPlane } from '../types/game';
import {
  OrbitScanError,
  OrbitScanOptions,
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
  collectDiagnostics?: boolean;
  options?: Pick<
    OrbitScanOptions,
    | 'outputFormat'
    | 'gridXY'
    | 'gridZ'
    | 'adaptiveResolution'
    | 'usePhotometricCarving'
    | 'bakeUvTexture'
    | 'textureSize'
    | 'maxSplats'
    | 'optimizeEpochs'
  >;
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
  vertexCount: number;
  triangleCount: number;
  occupiedVoxels: number;
  calibratedFovDeg: number;
  elapsedMs: number;
  diagnostics?: ScanReconstructionDiagnostics;
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
}

export interface ScanWorkerError {
  type: 'error';
  jobId: string;
  name: string;
  message: string;
  diagnostics?: ScanReconstructionDiagnostics;
}

export type ScanWorkerResponse = ScanWorkerSuccess | ScanWorkerError;

// Dedicated module Web Worker: runs 3D TSDF/photometric carving, Surface Nets, UV atlas baking, and GLB encoding off the UI thread.
const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<ScanWorkerRequest>) => void) | null;
  postMessage: (msg: ScanWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = async (ev: MessageEvent<ScanWorkerRequest>) => {
  const req = ev.data;
  try {
    const result = await runOrbitScanReconstruction(req.views, req.volume, req.kind, req.name, {
      ...req.options,
      tagSpecs: req.tagSpecs,
      collectDiagnostics: req.collectDiagnostics,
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
      vertexCount: result.meshData.vertexCount,
      triangleCount: result.meshData.triangleCount,
      occupiedVoxels: result.meshData.occupiedVoxels,
      calibratedFovDeg: result.calibratedFovDeg,
      elapsedMs: result.elapsedMs,
      diagnostics: result.diagnostics,
      reconstructionMode: result.reconstructionMode,
    };
    workerScope.postMessage(msg, [result.glbBuffer]);
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      jobId: req.jobId,
      name: req.name,
      message: err instanceof Error ? err.message : String(err),
      diagnostics: err instanceof OrbitScanError ? err.diagnostics : undefined,
    });
  }
};
