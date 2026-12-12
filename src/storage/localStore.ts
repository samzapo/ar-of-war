import { SiteState } from '../types/game';

const DB_NAME = 'ar-of-war-db-v1';
const DB_VERSION = 1;
const STORE_KV = 'kv';
const STORE_BLOBS = 'glb_blobs';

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
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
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
