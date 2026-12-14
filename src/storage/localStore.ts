import { RetainedScanArchive, SiteState } from '../types/game';

const DB_NAME = 'ar-of-war-db-v1';
const DB_VERSION = 2;
const STORE_KV = 'kv';
const STORE_BLOBS = 'glb_blobs';
const STORE_SCAN_ARCHIVES = 'scan_archives';

export type StoredGlbKind = 'gaussian-splat' | 'mesh' | 'unknown';

export interface RetainedScanArchiveSummary {
  archiveId: string;
  kind: 'mini' | 'terrain';
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  viewCount: number;
  resolutionLabel: string;
  capturedAtMs: number;
  lastBuiltAtMs?: number;
  lastBuiltSplatCount?: number;
  byteSize: number;
  calibratedFovDeg?: number;
  reconstructionMode?: RetainedScanArchive['reconstructionMode'];
}

export interface StoredGlbBlobSummary {
  hash: string;
  byteLength: number;
  kind: StoredGlbKind;
}

export interface StoredKvSiteEntry {
  key: string;
  roomCode: string;
  byteLength: number;
  state: SiteState;
}

export interface StoredLocalPrefEntry {
  key: string;
  byteLength: number;
  preview: string;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_KV)) {
        db.createObjectStore(STORE_KV);
      }
      if (!db.objectStoreNames.contains(STORE_BLOBS)) {
        db.createObjectStore(STORE_BLOBS);
      }
      if (!db.objectStoreNames.contains(STORE_SCAN_ARCHIVES)) {
        db.createObjectStore(STORE_SCAN_ARCHIVES);
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        db.close();
      };
      resolve(db);
    };
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export function formatStorageBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function estimateJsonBytes(value: unknown): number {
  try {
    return new TextEncoder().encode(JSON.stringify(value)).byteLength;
  } catch {
    return 0;
  }
}

/**
 * Inspects a binary `.glb` header JSON chunk in < 0.2 ms to classify whether the blob
 * uses `KHR_gaussian_splatting` or standard triangle mesh primitives.
 */
export function inspectGlbKind(data: ArrayBuffer | ArrayBufferView): StoredGlbKind {
  const buf = normalizeGlbArrayBuffer(data);
  if (buf.byteLength < 20) return 'unknown';
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== 0x46546c67) return 'unknown';
  const jsonLen = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== 0x4e4f534a || 20 + jsonLen > buf.byteLength) return 'unknown';
  try {
    const raw = new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen));
    const json = JSON.parse(raw) as {
      extensionsUsed?: string[];
      extensionsRequired?: string[];
      meshes?: Array<{ primitives?: Array<{ extensions?: Record<string, unknown> }> }>;
    };
    if (
      json.extensionsUsed?.includes('KHR_gaussian_splatting') ||
      json.extensionsRequired?.includes('KHR_gaussian_splatting') ||
      json.meshes?.some((m) => m.primitives?.some((p) => Boolean(p.extensions?.KHR_gaussian_splatting)))
    ) {
      return 'gaussian-splat';
    }
    return 'mesh';
  } catch {
    return 'unknown';
  }
}

export async function saveLocalSiteState(roomKey: string, state: SiteState): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_KV, 'readwrite');
    tx.objectStore(STORE_KV).put(state, `site:${roomKey}`);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function loadLocalSiteState(roomKey: string): Promise<SiteState | null> {
  if (typeof indexedDB === 'undefined') return null;
  const db = await openDb();
  const value = await new Promise<SiteState | null>((resolve, reject) => {
    const tx = db.transaction(STORE_KV, 'readonly');
    const req = tx.objectStore(STORE_KV).get(`site:${roomKey}`);
    req.onsuccess = () => resolve((req.result as SiteState | undefined) ?? null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return value;
}

export async function listSiteStateEntries(): Promise<StoredKvSiteEntry[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openDb();
  const out = await new Promise<StoredKvSiteEntry[]>((resolve, reject) => {
    const entries: StoredKvSiteEntry[] = [];
    const tx = db.transaction(STORE_KV, 'readonly');
    const req = tx.objectStore(STORE_KV).openCursor();
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve(entries);
        return;
      }
      const key = String(cursor.key);
      if (key.startsWith('site:') && cursor.value && typeof cursor.value === 'object') {
        entries.push({
          key,
          roomCode: key.slice(5),
          byteLength: estimateJsonBytes(cursor.value),
          state: cursor.value as SiteState,
        });
      }
      cursor.continue();
    };
    req.onerror = () => reject(req.error);
  });
  db.close();
  return out;
}

export async function deleteKvEntry(key: string): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_KV, 'readwrite');
    tx.objectStore(STORE_KV).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export function normalizeGlbArrayBuffer(data: ArrayBuffer | ArrayBufferView): ArrayBuffer {
  if (data instanceof ArrayBuffer) return data;
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

export async function saveGlbBlob(hash: string, buffer: ArrayBuffer | ArrayBufferView): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const cleanBuf = normalizeGlbArrayBuffer(buffer);
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_BLOBS, 'readwrite');
    tx.objectStore(STORE_BLOBS).put(cleanBuf, hash);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function loadGlbBlob(hash: string): Promise<ArrayBuffer | null> {
  if (typeof indexedDB === 'undefined') return null;
  const db = await openDb();
  const value = await new Promise<ArrayBuffer | ArrayBufferView | null>((resolve, reject) => {
    const tx = db.transaction(STORE_BLOBS, 'readonly');
    const req = tx.objectStore(STORE_BLOBS).get(hash);
    req.onsuccess = () => resolve((req.result as ArrayBuffer | ArrayBufferView | undefined) ?? null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return value ? normalizeGlbArrayBuffer(value) : null;
}

export async function deleteGlbBlob(hash: string): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_BLOBS, 'readwrite');
    tx.objectStore(STORE_BLOBS).delete(hash);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function listGlbHashes(): Promise<string[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openDb();
  const keys = await new Promise<string[]>((resolve, reject) => {
    const tx = db.transaction(STORE_BLOBS, 'readonly');
    const req = tx.objectStore(STORE_BLOBS).getAllKeys();
    req.onsuccess = () => resolve((req.result as IDBValidKey[]).map(String));
    req.onerror = () => reject(req.error);
  });
  db.close();
  return keys;
}

export async function listGlbBlobSummaries(): Promise<StoredGlbBlobSummary[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openDb();
  const out = await new Promise<StoredGlbBlobSummary[]>((resolve, reject) => {
    const entries: StoredGlbBlobSummary[] = [];
    const tx = db.transaction(STORE_BLOBS, 'readonly');
    const req = tx.objectStore(STORE_BLOBS).openCursor();
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve(entries);
        return;
      }
      const hash = String(cursor.key);
      const val = cursor.value as ArrayBuffer | ArrayBufferView | undefined;
      if (val) {
        const buf = normalizeGlbArrayBuffer(val);
        entries.push({
          hash,
          byteLength: buf.byteLength,
          kind: inspectGlbKind(buf),
        });
      }
      cursor.continue();
    };
    req.onerror = () => reject(req.error);
  });
  db.close();
  return out;
}

export function summarizeScanArchive(archive: RetainedScanArchive): RetainedScanArchiveSummary {
  const v0 = archive.views[0];
  return {
    archiveId: archive.archiveId,
    kind: archive.kind,
    name: archive.name,
    baseId: archive.baseId,
    baseRotationDeg: archive.baseRotationDeg,
    usingCoaster: archive.usingCoaster,
    viewCount: archive.views.length,
    resolutionLabel: v0 ? `${v0.width}x${v0.height}` : 'unknown',
    capturedAtMs: archive.capturedAtMs,
    lastBuiltAtMs: archive.lastBuiltAtMs,
    lastBuiltSplatCount: archive.lastBuiltSplatCount,
    byteSize: archive.byteSize,
    calibratedFovDeg: archive.calibratedFovDeg,
    reconstructionMode: archive.reconstructionMode,
  };
}

export async function saveScanArchive(archive: RetainedScanArchive): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SCAN_ARCHIVES, 'readwrite');
    tx.objectStore(STORE_SCAN_ARCHIVES).put(archive, archive.archiveId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function loadScanArchive(archiveId: string): Promise<RetainedScanArchive | null> {
  if (typeof indexedDB === 'undefined') return null;
  const db = await openDb();
  const value = await new Promise<RetainedScanArchive | null>((resolve, reject) => {
    const tx = db.transaction(STORE_SCAN_ARCHIVES, 'readonly');
    const req = tx.objectStore(STORE_SCAN_ARCHIVES).get(archiveId);
    req.onsuccess = () => resolve((req.result as RetainedScanArchive | undefined) ?? null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return value;
}

export async function deleteScanArchive(archiveId: string): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SCAN_ARCHIVES, 'readwrite');
    tx.objectStore(STORE_SCAN_ARCHIVES).delete(archiveId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function clearAllScanArchives(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SCAN_ARCHIVES, 'readwrite');
    tx.objectStore(STORE_SCAN_ARCHIVES).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function listScanArchiveSummaries(): Promise<RetainedScanArchiveSummary[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openDb();
  const out = await new Promise<RetainedScanArchiveSummary[]>((resolve, reject) => {
    const entries: RetainedScanArchiveSummary[] = [];
    const tx = db.transaction(STORE_SCAN_ARCHIVES, 'readonly');
    const req = tx.objectStore(STORE_SCAN_ARCHIVES).openCursor();
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve(entries);
        return;
      }
      const val = cursor.value as RetainedScanArchive | undefined;
      if (val && Array.isArray(val.views)) {
        entries.push(summarizeScanArchive(val));
      }
      cursor.continue();
    };
    req.onerror = () => reject(req.error);
  });
  db.close();
  return out.sort((a, b) => b.capturedAtMs - a.capturedAtMs);
}

export function listLocalPrefEntries(): StoredLocalPrefEntry[] {
  const out: StoredLocalPrefEntry[] = [];
  try {
    if (typeof localStorage === 'undefined') return out;
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key || !key.startsWith('ar-of-war')) continue;
      const val = localStorage.getItem(key) ?? '';
      out.push({
        key,
        byteLength: new TextEncoder().encode(val).byteLength,
        preview: val.length > 64 ? `${val.slice(0, 61)}...` : val,
      });
    }
  } catch {
    // Ignore storage access errors in restricted modes.
  }
  return out;
}

export function deleteLocalPrefKey(key: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(key);
    }
  } catch {
    // Ignore storage access errors.
  }
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('')
      .slice(0, 20);
  }
  // Fallback FNV-1a hash when running in non-secure test context.
  const bytes = new Uint8Array(buffer);
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export function loadSavedTurnJson(): string {
  try {
    return localStorage.getItem('ar-of-war:turn-config') ?? '';
  } catch {
    return '';
  }
}

export function saveTurnJson(raw: string): void {
  try {
    localStorage.setItem('ar-of-war:turn-config', raw);
  } catch {
    // Ignore storage quota / private mode failures.
  }
}
