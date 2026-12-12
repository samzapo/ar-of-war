import { BoardCameraPose, BoardTagSpec, CameraIntrinsics, SupportPlane } from '../types/game';
import { DetectedAprilTag } from '../vision/apriltagDetector';
import type { OrbitScanView, ScanTargetKind, ScanVolume } from '../scan/orbitScanner';

export interface MaskRleData {
  width: number;
  height: number;
  fgPixels: number;
  fgFraction: number;
  bbox: [number, number, number, number] | null;
  /** Alternating run lengths starting with count of 0-pixels, then 1-pixels, etc. */
  rle: number[];
}

export interface ScanViewDiagnostics {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  calibratedIntrinsics: CameraIntrinsics;
  calibratedPose: BoardCameraPose;
  roi: { x0: number; y0: number; x1: number; y1: number; baseY: number } | null;
  maskRle: MaskRleData;
}

export interface ScanReconstructionDiagnostics {
  calibratedFovDeg: number;
  gridXY: number;
  gridZ: number;
  consensusThreshold: number;
  views: ScanViewDiagnostics[];
}

export interface RecordedRawScanView {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  detectedTags?: DetectedAprilTag[];
  /** Compressed JPEG data URL of the exact captured camera frame for visual inspection and replay. */
  jpegDataUrl?: string;
}

export interface RecordedScanSession {
  jobId: string;
  recordedAtIso: string;
  kind: ScanTargetKind;
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: ScanVolume;
  tagSpecs: BoardTagSpec[];
  rawViews: RecordedRawScanView[];
  status: 'queued' | 'done' | 'error';
  result?: {
    calibratedFovDeg: number;
    elapsedMs: number;
    sizeM: [number, number, number];
    vertexCount: number;
    triangleCount: number;
    occupiedVoxels: number;
    supportPlanes: SupportPlane[];
    glbByteLength: number;
    glbBase64: string;
  };
  diagnostics?: ScanReconstructionDiagnostics;
  error?: string;
}

export interface DebugEventEntry {
  tMs: number;
  iso: string;
  kind: string;
  message: string;
  data?: Record<string, unknown>;
}

export interface DebugRuntimeMeta {
  appBuild?: string;
  userAgent: string;
  viewportW: number;
  viewportH: number;
  devicePixelRatio: number;
  viewMode: string;
  boardPresetId: string;
  verticalFovDeg: number;
  webGpuSupported: boolean;
  cameraVideoW: number;
  cameraVideoH: number;
  assetCount: number;
  terrainCount: number;
  unitCount: number;
}

export interface DebugExportBundle {
  schemaVersion: 'ar-of-war-debug-v1';
  exportedAtIso: string;
  sessionStartedAtIso: string;
  debugEnabled: boolean;
  meta: DebugRuntimeMeta;
  events: DebugEventEntry[];
  scans: RecordedScanSession[];
}

/** Losslessly run-length encodes a binary 0/1 mask (alternating 0-runs and 1-runs, starting with 0). */
export function encodeBinaryMaskRle(mask: Uint8Array, width: number, height: number): MaskRleData {
  const total = width * height;
  const rle: number[] = [];
  let curVal = 0;
  let run = 0;
  let fgPixels = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let i = 0; i < total; i++) {
    const bit = mask[i] > 0 ? 1 : 0;
    if (bit === 1) {
      fgPixels++;
      const y = (i / width) | 0;
      const x = i - y * width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    if (bit === curVal) {
      run++;
    } else {
      rle.push(run);
      curVal = bit;
      run = 1;
    }
  }
  rle.push(run);

  return {
    width,
    height,
    fgPixels,
    fgFraction: total > 0 ? Math.round((fgPixels / total) * 10000) / 10000 : 0,
    bbox: fgPixels > 0 ? [minX, minY, maxX, maxY] : null,
    rle,
  };
}

/** Decodes an RLE binary mask produced by `encodeBinaryMaskRle` back to an exact Uint8Array. */
export function decodeBinaryMaskRle(data: MaskRleData): Uint8Array {
  const out = new Uint8Array(data.width * data.height);
  let pos = 0;
  let val = 0;
  for (let i = 0; i < data.rle.length; i++) {
    const len = data.rle[i];
    if (val === 1) {
      out.fill(1, pos, Math.min(out.length, pos + len));
    }
    pos += len;
    val = 1 - val;
  }
  return out;
}

/** Chunk-safe ArrayBuffer -> Base64 encoder that works identically in browsers and Node. */
export function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  if (typeof btoa === 'function') {
    const chunks: string[] = [];
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
      let bin = '';
      for (let j = 0; j < slice.length; j++) bin += String.fromCharCode(slice[j]);
      chunks.push(bin);
    }
    return btoa(chunks.join(''));
  }
  return Buffer.from(bytes).toString('base64');
}

/** Encodes raw RGBA frame bytes to a compact JPEG data URL using an offscreen 2D canvas (browser only). */
export function encodeRgbaToJpegDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  quality = 0.8,
): string | undefined {
  if (typeof document === 'undefined' || width <= 0 || height <= 0) return undefined;
  try {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;
    const img = ctx.createImageData(width, height);
    img.data.set(rgba);
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL('image/jpeg', quality);
  } catch {
    return undefined;
  }
}

/**
 * Opt-in forensic debug recorder for diagnosing real-world phone scans and AR tracking:
 * captures structured timeline events, throttled live pose snapshots, exact raw scan JPEGs,
 * detected AprilTag corners, calibrated poses, lossless RLE foreground masks, and resulting .glb meshes.
 */
export class DebugSessionRecorder {
  private _enabled = false;
  private startedAtMs = Date.now();
  private startedAtIso = new Date().toISOString();
  private readonly events: DebugEventEntry[] = [];
  private readonly scans: RecordedScanSession[] = [];
  private lastTelemetryMs = 0;
  private readonly maxEvents: number;
  private readonly maxScans: number;

  constructor(options: { maxEvents?: number; maxScans?: number } = {}) {
    this.maxEvents = options.maxEvents ?? 500;
    this.maxScans = options.maxScans ?? 3;
  }

  get enabled(): boolean {
    return this._enabled;
  }

  get eventCount(): number {
    return this.events.length;
  }

  get scanCount(): number {
    return this.scans.length;
  }

  get hasData(): boolean {
    return this.events.length > 0 || this.scans.length > 0;
  }

  setEnabled(on: boolean): void {
    if (this._enabled === on) return;
    this._enabled = on;
    if (on) {
      if (!this.hasData) {
        this.startedAtMs = Date.now();
        this.startedAtIso = new Date().toISOString();
      }
      this.recordEvent('debug', 'Debug mode enabled — recording scans, frames, masks, and pose telemetry.');
    }
  }

  clear(): void {
    this.events.length = 0;
    this.scans.length = 0;
    this.lastTelemetryMs = 0;
    this.startedAtMs = Date.now();
    this.startedAtIso = new Date().toISOString();
  }

  recordEvent(kind: string, message: string, data?: Record<string, unknown>): void {
    if (!this._enabled) return;
    this.events.push({
      tMs: Date.now() - this.startedAtMs,
      iso: new Date().toISOString(),
      kind,
      message,
      data,
    });
    if (this.events.length > this.maxEvents) {
      this.events.splice(0, this.events.length - this.maxEvents);
    }
  }

  /** Throttled live pose/scanner frame snapshot (default max 2 Hz) so logs stay small and crisp. */
  recordFrameTelemetry(data: Record<string, unknown>, minIntervalMs = 500): void {
    if (!this._enabled) return;
    const now = Date.now();
    if (now - this.lastTelemetryMs < minIntervalMs) return;
    this.lastTelemetryMs = now;
    this.recordEvent('frame', 'Live tracking / scan frame sample', data);
  }

  /**
   * Captures all raw scan inputs (including JPEG-compressed frame pixels BEFORE their ArrayBuffers
   * are transferred to the background Web Worker!).
   */
  recordScanQueued(params: {
    jobId: string;
    kind: ScanTargetKind;
    name: string;
    baseId: string;
    baseRotationDeg: number;
    usingCoaster: boolean;
    volume: ScanVolume;
    tagSpecs: BoardTagSpec[];
    views: OrbitScanView[];
  }): void {
    if (!this._enabled) return;

    const rawViews: RecordedRawScanView[] = params.views.map((v) => ({
      azimuthDeg: Math.round(v.azimuthDeg * 100) / 100,
      elevationDeg: Math.round(v.elevationDeg * 100) / 100,
      width: v.width,
      height: v.height,
      intrinsics: { ...v.intrinsics },
      pose: {
        R: v.pose.R.slice(),
        t: [...v.pose.t] as [number, number, number],
        reprojErrorPx: v.pose.reprojErrorPx,
        visibleTagIds: v.pose.visibleTagIds.slice(),
        timestampMs: v.pose.timestampMs,
      },
      detectedTags: v.detectedTags?.map((d) => ({
        ...d,
        corners: [
          { ...d.corners[0] },
          { ...d.corners[1] },
          { ...d.corners[2] },
          { ...d.corners[3] },
        ],
        center: { ...d.center },
      })),
      jpegDataUrl: encodeRgbaToJpegDataUrl(v.rgba, v.width, v.height, 0.8),
    }));

    const session: RecordedScanSession = {
      jobId: params.jobId,
      recordedAtIso: new Date().toISOString(),
      kind: params.kind,
      name: params.name,
      baseId: params.baseId,
      baseRotationDeg: params.baseRotationDeg,
      usingCoaster: params.usingCoaster,
      volume: { ...params.volume },
      tagSpecs: params.tagSpecs.map((t) => ({ ...t })),
      rawViews,
      status: 'queued',
    };

    this.scans.push(session);
    if (this.scans.length > this.maxScans) {
      this.scans.splice(0, this.scans.length - this.maxScans);
    }

    this.recordEvent('scan_queued', `Captured ${rawViews.length} raw views for "${params.name}"`, {
      jobId: params.jobId,
      kind: params.kind,
      usingCoaster: params.usingCoaster,
      viewCount: rawViews.length,
    });
  }

  recordScanResult(
    jobId: string,
    result: {
      calibratedFovDeg: number;
      elapsedMs: number;
      sizeM: [number, number, number];
      vertexCount: number;
      triangleCount: number;
      occupiedVoxels: number;
      supportPlanes: SupportPlane[];
      glbBuffer: ArrayBuffer;
      diagnostics?: ScanReconstructionDiagnostics;
    },
  ): void {
    const rec = this.scans.find((s) => s.jobId === jobId);
    if (rec) {
      rec.status = 'done';
      rec.result = {
        calibratedFovDeg: result.calibratedFovDeg,
        elapsedMs: result.elapsedMs,
        sizeM: [...result.sizeM] as [number, number, number],
        vertexCount: result.vertexCount,
        triangleCount: result.triangleCount,
        occupiedVoxels: result.occupiedVoxels,
        supportPlanes: result.supportPlanes,
        glbByteLength: result.glbBuffer.byteLength,
        glbBase64: arrayBufferToBase64(result.glbBuffer),
      };
      rec.diagnostics = result.diagnostics;
    }
    this.recordEvent('scan_done', `Scan ${jobId} built (${result.triangleCount} tris, ${result.occupiedVoxels} voxels)`, {
      jobId,
      calibratedFovDeg: result.calibratedFovDeg,
      elapsedMs: result.elapsedMs,
      sizeMm: result.sizeM.map((m) => Math.round(m * 1000)),
      vertexCount: result.vertexCount,
      triangleCount: result.triangleCount,
      occupiedVoxels: result.occupiedVoxels,
      glbBytes: result.glbBuffer.byteLength,
    });
  }

  recordScanError(jobId: string, message: string, diagnostics?: ScanReconstructionDiagnostics): void {
    const rec = this.scans.find((s) => s.jobId === jobId);
    if (rec) {
      rec.status = 'error';
      rec.error = message;
      if (diagnostics) rec.diagnostics = diagnostics;
    }
    this.recordEvent('scan_error', `Scan ${jobId} failed: ${message}`, { jobId });
  }

  buildBundle(meta: DebugRuntimeMeta): DebugExportBundle {
    return {
      schemaVersion: 'ar-of-war-debug-v1',
      exportedAtIso: new Date().toISOString(),
      sessionStartedAtIso: this.startedAtIso,
      debugEnabled: this._enabled,
      meta,
      events: this.events.slice(),
      scans: this.scans.slice(),
    };
  }

  exportJson(meta: DebugRuntimeMeta): {
    filename: string;
    json: string;
    byteLength: number;
    scanCount: number;
    viewCount: number;
    eventCount: number;
  } {
    const bundle = this.buildBundle(meta);
    const json = JSON.stringify(bundle);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const viewCount = bundle.scans.reduce((acc, s) => acc + s.rawViews.length, 0);
    return {
      filename: `ar-of-war-debug-${stamp}.json`,
      json,
      byteLength: new TextEncoder().encode(json).byteLength,
      scanCount: bundle.scans.length,
      viewCount,
      eventCount: bundle.events.length,
    };
  }
}
