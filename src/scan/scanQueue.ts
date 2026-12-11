import type { ScanReconstructionDiagnostics } from '../debug/debugRecorder';
import { BoardTagSpec } from '../types/game';
import {
  OrbitScanError,
  OrbitScanView,
  runOrbitScanReconstruction,
  ScanTargetKind,
  ScanVolume,
} from './orbitScanner';
import type { ScanWorkerRequest, ScanWorkerResponse, ScanWorkerSuccess } from './scanWorker';

export interface QueuedScanJob {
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
}

export interface ScanQueueCallbacks {
  onQueueChanged: (pendingCount: number, activeName: string | null) => void;
  onJobDone: (result: ScanWorkerSuccess) => void | Promise<void>;
  onJobError: (jobId: string, name: string, message: string, diagnostics?: ScanReconstructionDiagnostics) => void;
}

/**
 * FIFO background 3D scan reconstruction queue backed by a dedicated Web Worker (with graceful
 * main-thread fallback if Worker instantiation fails). Allows scanning miniature after miniature
 * immediately without blocking the camera or UI!
 */
export class BackgroundScanQueue {
  private readonly queue: QueuedScanJob[] = [];
  private worker: Worker | null = null;
  private activeJob: QueuedScanJob | null = null;
  private readonly callbacks: ScanQueueCallbacks;

  constructor(callbacks: ScanQueueCallbacks) {
    this.callbacks = callbacks;
  }

  get pendingCount(): number {
    return this.queue.length + (this.activeJob ? 1 : 0);
  }

  enqueue(job: QueuedScanJob): void {
    this.queue.push(job);
    this.notify();
    if (!this.activeJob) {
      void this.pumpNext();
    }
  }

  private ensureWorker(): Worker | null {
    if (this.worker) return this.worker;
    if (typeof Worker === 'undefined') return null;
    try {
      this.worker = new Worker(new URL('./scanWorker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev: MessageEvent<ScanWorkerResponse>) => {
        void this.handleWorkerResponse(ev.data);
      };
      this.worker.onerror = (ev) => {
        const failed = this.activeJob;
        this.activeJob = null;
        this.worker?.terminate();
        this.worker = null;
        if (failed) {
          this.callbacks.onJobError(failed.jobId, failed.name, ev.message || 'Background worker error');
        }
        this.notify();
        void this.pumpNext();
      };
      return this.worker;
    } catch {
      return null;
    }
  }

  private async pumpNext(): Promise<void> {
    if (this.activeJob || this.queue.length === 0) return;
    const job = this.queue.shift()!;
    this.activeJob = job;
    this.notify();

    const worker = this.ensureWorker();
    if (worker) {
      const req: ScanWorkerRequest = job;
      // Transfer cloned frame buffers zero-copy to the background worker.
      const transfers: Transferable[] = job.views.map((v) => v.rgba.buffer);
      worker.postMessage(req, transfers);
      return;
    }

    // Fallback when Web Workers are unavailable (e.g., restricted environments or Node tests).
    try {
      const res = await runOrbitScanReconstruction(job.views, job.volume, job.kind, job.name, {
        tagSpecs: job.tagSpecs,
        collectDiagnostics: job.collectDiagnostics,
      });
      await this.handleWorkerResponse({
        type: 'done',
        jobId: job.jobId,
        kind: job.kind,
        name: job.name,
        baseId: job.baseId,
        baseRotationDeg: job.baseRotationDeg,
        usingCoaster: job.usingCoaster,
        volume: job.volume,
        glbBuffer: res.glbBuffer,
        supportPlanes: res.supportPlanes,
        sizeM: res.meshData.sizeM,
        vertexCount: res.meshData.vertexCount,
        triangleCount: res.meshData.triangleCount,
        occupiedVoxels: res.meshData.occupiedVoxels,
        calibratedFovDeg: res.calibratedFovDeg,
        elapsedMs: res.elapsedMs,
        diagnostics: res.diagnostics,
      });
    } catch (err) {
      await this.handleWorkerResponse({
        type: 'error',
        jobId: job.jobId,
        name: job.name,
        message: err instanceof Error ? err.message : String(err),
        diagnostics: err instanceof OrbitScanError ? err.diagnostics : undefined,
      });
    }
  }

  private async handleWorkerResponse(resp: ScanWorkerResponse): Promise<void> {
    this.activeJob = null;
    if (resp.type === 'done') {
      await this.callbacks.onJobDone(resp);
    } else {
      this.callbacks.onJobError(resp.jobId, resp.name, resp.message, resp.diagnostics);
    }
    this.notify();
    void this.pumpNext();
  }

  private notify(): void {
    this.callbacks.onQueueChanged(this.pendingCount, this.activeJob?.name ?? null);
  }

  dispose(): void {
    this.queue.length = 0;
    this.activeJob = null;
    this.worker?.terminate();
    this.worker = null;
  }
}
