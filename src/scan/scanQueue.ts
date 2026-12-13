import type { ScanReconstructionDiagnostics } from '../debug/debugRecorder';
import { BoardTagSpec, PendingScanInfo } from '../types/game';
import {
  OrbitScanError,
  OrbitScanOptions,
  OrbitScanView,
  runOrbitScanReconstruction,
  ScanTargetKind,
  ScanVolume,
} from './orbitScanner';
import type { ScanWorkerRequest, ScanWorkerResponse, ScanWorkerSuccess } from './scanWorker';
import InlineScanWorker from './scanWorker?worker&inline';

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

export interface ScanQueueJobSummary extends PendingScanInfo {
  usingMainThreadFallback: boolean;
}

export interface ScanQueueCallbacks {
  onQueueChanged: (pendingCount: number, activeName: string | null) => void;
  onJobDone: (result: ScanWorkerSuccess) => void | Promise<void>;
  onJobError: (jobId: string, name: string, message: string, diagnostics?: ScanReconstructionDiagnostics) => void;
  onFallback?: (jobId: string, name: string, reason: string) => void;
}

export interface BackgroundScanQueueOptions {
  createWorker?: () => Worker | null;
}

interface InternalQueuedEntry {
  job: QueuedScanJob;
  queuedAtMs: number;
  startedAtMs?: number;
  usingMainThreadFallback: boolean;
}

/**
 * FIFO background 3D scan reconstruction queue backed by a dedicated Web Worker (with automatic
 * non-destructive main-thread fallback if Worker instantiation or loading fails). Allows scanning
 * miniature after miniature immediately without blocking the camera or UI!
 */
export class BackgroundScanQueue {
  private readonly queue: InternalQueuedEntry[] = [];
  private worker: Worker | null = null;
  private workerDisabled = false;
  private activeEntry: InternalQueuedEntry | null = null;
  private readonly callbacks: ScanQueueCallbacks;
  private readonly createWorkerFn: () => Worker | null;

  constructor(callbacks: ScanQueueCallbacks, options: BackgroundScanQueueOptions = {}) {
    this.callbacks = callbacks;
    this.createWorkerFn =
      options.createWorker ??
      (() => {
        if (typeof Worker === 'undefined') return null;
        return new InlineScanWorker();
      });
  }

  get pendingCount(): number {
    return this.queue.length + (this.activeEntry ? 1 : 0);
  }

  getJobs(): ScanQueueJobSummary[] {
    const out: ScanQueueJobSummary[] = [];
    const toSummary = (entry: InternalQueuedEntry, state: 'building' | 'queued'): ScanQueueJobSummary => ({
      jobId: entry.job.jobId,
      name: entry.job.name,
      kind: entry.job.kind,
      state,
      viewCount: entry.job.views.length,
      baseId: entry.job.baseId,
      baseRotationDeg: entry.job.baseRotationDeg,
      queuedAtMs: entry.queuedAtMs,
      startedAtMs: entry.startedAtMs,
      usingMainThreadFallback: entry.usingMainThreadFallback,
    });
    if (this.activeEntry) {
      out.push(toSummary(this.activeEntry, 'building'));
    }
    for (const entry of this.queue) {
      out.push(toSummary(entry, 'queued'));
    }
    return out;
  }

  /** Pre-warms the Web Worker before scanning starts so stale-chunk or sandbox issues are detected early. */
  warmup(): void {
    if (!this.workerDisabled) {
      void this.ensureWorker();
    }
  }

  enqueue(job: QueuedScanJob): void {
    this.queue.push({
      job,
      queuedAtMs: Date.now(),
      usingMainThreadFallback: this.workerDisabled,
    });
    this.notify();
    if (!this.activeEntry) {
      void this.pumpNext();
    }
  }

  private ensureWorker(): Worker | null {
    if (this.workerDisabled) return null;
    if (this.worker) return this.worker;
    try {
      const w = this.createWorkerFn();
      if (!w) {
        this.workerDisabled = true;
        return null;
      }
      w.onmessage = (ev: MessageEvent<ScanWorkerResponse>) => {
        void this.handleWorkerResponse(ev.data);
      };
      w.onerror = (ev) => {
        const reason = ev?.message?.trim() || 'worker failed to load (possible stale deployment cache)';
        this.workerDisabled = true;
        try {
          w.terminate();
        } catch {
          // Ignore terminate failures on already-closed workers.
        }
        if (this.worker === w) {
          this.worker = null;
        }
        const entry = this.activeEntry;
        if (entry) {
          entry.usingMainThreadFallback = true;
          this.callbacks.onFallback?.(entry.job.jobId, entry.job.name, reason);
          this.notify();
          void this.runJobOnMainThread(entry.job);
        }
      };
      this.worker = w;
      return w;
    } catch {
      this.workerDisabled = true;
      return null;
    }
  }

  private async pumpNext(): Promise<void> {
    if (this.activeEntry || this.queue.length === 0) return;
    const entry = this.queue.shift()!;
    entry.startedAtMs = Date.now();
    this.activeEntry = entry;
    this.notify();

    const worker = this.ensureWorker();
    if (worker) {
      try {
        // Clone pixel/matte/depth buffers before transferring so original frames remain intact if the worker errors out.
        const transfers: Transferable[] = [];
        const clonedViews: OrbitScanView[] = entry.job.views.map((v) => {
          const rgbaCopy = new Uint8ClampedArray(v.rgba);
          transfers.push(rgbaCopy.buffer);
          const maskCopy = v.mask ? new Uint8Array(v.mask) : undefined;
          if (maskCopy) transfers.push(maskCopy.buffer);
          const alphaCopy = v.alphaMask ? new Float32Array(v.alphaMask) : undefined;
          if (alphaCopy) transfers.push(alphaCopy.buffer);
          const depthCopy = v.depthMap ? new Float32Array(v.depthMap) : undefined;
          if (depthCopy) transfers.push(depthCopy.buffer);
          return {
            ...v,
            rgba: rgbaCopy,
            ...(maskCopy ? { mask: maskCopy } : {}),
            ...(alphaCopy ? { alphaMask: alphaCopy } : {}),
            ...(depthCopy ? { depthMap: depthCopy } : {}),
          };
        });
        const req: ScanWorkerRequest = { ...entry.job, views: clonedViews };
        worker.postMessage(req, transfers);
        return;
      } catch (err) {
        this.workerDisabled = true;
        try {
          worker.terminate();
        } catch {
          // Ignore terminate errors.
        }
        if (this.worker === worker) this.worker = null;
        entry.usingMainThreadFallback = true;
        const reason = err instanceof Error ? err.message : 'worker postMessage failed';
        this.callbacks.onFallback?.(entry.job.jobId, entry.job.name, reason);
        this.notify();
      }
    } else {
      entry.usingMainThreadFallback = true;
    }

    await this.runJobOnMainThread(entry.job);
  }

  private async runJobOnMainThread(job: QueuedScanJob): Promise<void> {
    // Yield once so any pending UI update ("In Progress...") paints before heavy main-thread work.
    await new Promise((resolve) => setTimeout(resolve, 16));
    try {
      const res = await runOrbitScanReconstruction(job.views, job.volume, job.kind, job.name, {
        ...job.options,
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
        reconstructionMode: res.reconstructionMode,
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
    this.activeEntry = null;
    if (resp.type === 'done') {
      await this.callbacks.onJobDone(resp);
    } else {
      this.callbacks.onJobError(resp.jobId, resp.name, resp.message, resp.diagnostics);
    }
    this.notify();
    void this.pumpNext();
  }

  private notify(): void {
    this.callbacks.onQueueChanged(this.pendingCount, this.activeEntry?.job.name ?? null);
  }

  dispose(): void {
    this.queue.length = 0;
    this.activeEntry = null;
    this.worker?.terminate();
    this.worker = null;
  }
}
