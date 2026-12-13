import type { OrbitScanView } from './orbitScanner';
import { FastViewProjector, projectFastInto } from './tsdfFusion';

export interface UnwrappedAtlasMesh {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
}

export interface BakedUvTextureResult extends UnwrappedAtlasMesh {
  textureRgba: Uint8Array;
  texturePng: Uint8Array;
  textureWidth: number;
  textureHeight: number;
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  const MOD = 65521;
  for (let i = 0; i < bytes.length; i++) {
    a = (a + bytes[i]) % MOD;
    b = (b + a) % MOD;
  }
  return ((b << 16) | a) >>> 0;
}

function reverseBits(val: number, len: number): number {
  let res = 0;
  for (let i = 0; i < len; i++) {
    res = (res << 1) | ((val >>> i) & 1);
  }
  return res;
}

// Precomputed RFC 1951 Fixed Huffman literal/length codes (0..285) and distance codes (0..29).
const FIXED_LIT_CODES = new Uint16Array(288);
const FIXED_LIT_LENS = new Uint8Array(288);
(() => {
  for (let i = 0; i <= 143; i++) {
    FIXED_LIT_CODES[i] = reverseBits(0x30 + i, 8);
    FIXED_LIT_LENS[i] = 8;
  }
  for (let i = 144; i <= 255; i++) {
    FIXED_LIT_CODES[i] = reverseBits(0x190 + (i - 144), 9);
    FIXED_LIT_LENS[i] = 9;
  }
  for (let i = 256; i <= 279; i++) {
    FIXED_LIT_CODES[i] = reverseBits(i - 256, 7);
    FIXED_LIT_LENS[i] = 7;
  }
  for (let i = 280; i <= 287; i++) {
    FIXED_LIT_CODES[i] = reverseBits(0xc0 + (i - 280), 8);
    FIXED_LIT_LENS[i] = 8;
  }
})();

const LEN_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

/**
 * Pure-TS RFC 1950 zlib + RFC 1951 fixed-Huffman LZ77 DEFLATE compressor.
 * Works synchronously in browsers, Web Workers, and Node with zero DOM dependencies.
 */
function deflateZlibSync(input: Uint8Array): Uint8Array {
  const out: number[] = [0x78, 0x01]; // zlib CMF=8/32K, FLEVEL=0, FCHECK=1
  let bitBuf = 0;
  let bitCnt = 0;

  const writeBits = (val: number, len: number) => {
    bitBuf |= val << bitCnt;
    bitCnt += len;
    while (bitCnt >= 8) {
      out.push(bitBuf & 0xff);
      bitBuf >>>= 8;
      bitCnt -= 8;
    }
  };

  // Single final block, BTYPE=01 (fixed Huffman).
  writeBits(1, 1); // BFINAL = 1
  writeBits(1, 2); // BTYPE = 01

  const n = input.length;
  const HASH_SIZE = 1 << 14;
  const HASH_MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);

  const hash3 = (pos: number): number =>
    (((input[pos] << 10) ^ (input[pos + 1] << 5) ^ input[pos + 2]) * 2654435761) & HASH_MASK;

  let i = 0;
  while (i < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (i + 3 <= n) {
      const h = hash3(i);
      let cand = head[h];
      prev[i] = cand;
      head[h] = i;

      let steps = 0;
      while (cand >= 0 && i - cand <= 32768 && steps < 16) {
        steps++;
        if (input[cand] === input[i] && input[cand + 1] === input[i + 1] && input[cand + 2] === input[i + 2]) {
          const maxLen = Math.min(258, n - i);
          let len = 3;
          while (len < maxLen && input[cand + len] === input[i + len]) len++;
          if (len > bestLen) {
            bestLen = len;
            bestDist = i - cand;
            if (bestLen >= 64) break;
          }
        }
        cand = prev[cand];
      }
    }

    if (bestLen >= 3) {
      // Encode length symbol (257..285).
      let lIdx = 0;
      while (lIdx < LEN_BASE.length - 1 && bestLen >= LEN_BASE[lIdx + 1]) lIdx++;
      const lSym = 257 + lIdx;
      writeBits(FIXED_LIT_CODES[lSym], FIXED_LIT_LENS[lSym]);
      if (LEN_EXTRA[lIdx] > 0) {
        writeBits(bestLen - LEN_BASE[lIdx], LEN_EXTRA[lIdx]);
      }

      // Encode distance symbol (0..29, reversed 5-bit code).
      let dIdx = 0;
      while (dIdx < DIST_BASE.length - 1 && bestDist >= DIST_BASE[dIdx + 1]) dIdx++;
      writeBits(reverseBits(dIdx, 5), 5);
      if (DIST_EXTRA[dIdx] > 0) {
        writeBits(bestDist - DIST_BASE[dIdx], DIST_EXTRA[dIdx]);
      }

      // Update hash chain for skipped bytes to improve match density.
      const end = Math.min(i + bestLen, n - 2);
      for (let j = i + 1; j < end; j++) {
        const h = hash3(j);
        prev[j] = head[h];
        head[h] = j;
      }
      i += bestLen;
    } else {
      const lit = input[i];
      writeBits(FIXED_LIT_CODES[lit], FIXED_LIT_LENS[lit]);
      i++;
    }
  }

  // End-of-block symbol (256).
  writeBits(FIXED_LIT_CODES[256], FIXED_LIT_LENS[256]);
  if (bitCnt > 0) {
    out.push(bitBuf & 0xff);
  }

  const adler = adler32(input);
  out.push((adler >>> 24) & 0xff, (adler >>> 16) & 0xff, (adler >>> 8) & 0xff, adler & 0xff);
  return new Uint8Array(out);
}

function buildPngChunk(type: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + data.length);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, data.length, false);
  chunk[4] = type.charCodeAt(0);
  chunk[5] = type.charCodeAt(1);
  chunk[6] = type.charCodeAt(2);
  chunk[7] = type.charCodeAt(3);
  chunk.set(data, 8);
  const c = crc32(chunk, 4, 8 + data.length);
  dv.setUint32(8 + data.length, c, false);
  return chunk;
}

function assemblePngFromZlibStream(width: number, height: number, colorType: 2 | 6, zlibStream: Uint8Array): Uint8Array {
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const ihdrDv = new DataView(ihdr.buffer);
  ihdrDv.setUint32(0, width, false);
  ihdrDv.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = colorType;
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const cIhdr = buildPngChunk('IHDR', ihdr);
  const cIdat = buildPngChunk('IDAT', zlibStream);
  const cIend = buildPngChunk('IEND', new Uint8Array(0));

  const png = new Uint8Array(sig.length + cIhdr.length + cIdat.length + cIend.length);
  let off = 0;
  png.set(sig, off); off += sig.length;
  png.set(cIhdr, off); off += cIhdr.length;
  png.set(cIdat, off); off += cIdat.length;
  png.set(cIend, off);
  return png;
}

function buildFilteredPngScanlines(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, rgbOnly: boolean): Uint8Array {
  const bpp = rgbOnly ? 3 : 4;
  const stride = width * bpp;
  const raw = new Uint8Array(height * (1 + stride));

  for (let y = 0; y < height; y++) {
    const outRow = y * (1 + stride);
    raw[outRow] = 1; // Sub filter for superior DEFLATE compression on smooth color atlases.
    const srcRow = y * width * 4;
    for (let x = 0; x < width; x++) {
      const sp = srcRow + x * 4;
      const dp = outRow + 1 + x * bpp;
      const prevSp = x > 0 ? sp - 4 : -1;
      for (let c = 0; c < bpp; c++) {
        const cur = rgba[sp + c];
        const left = prevSp >= 0 ? rgba[prevSp + c] : 0;
        raw[dp + c] = (cur - left) & 0xff;
      }
    }
  }
  return raw;
}

/**
 * Pure-TS synchronous PNG encoder (zero DOM / canvas dependency). Works identically in Node,
 * Vitest, Web Workers, and browsers.
 */
export function encodeRgbaToPngSync(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  rgbOnly = true,
): Uint8Array {
  const scanlines = buildFilteredPngScanlines(rgba, width, height, rgbOnly);
  const compressed = deflateZlibSync(scanlines);
  return assemblePngFromZlibStream(width, height, rgbOnly ? 2 : 6, compressed);
}

/**
 * Async PNG encoder that uses native `CompressionStream('deflate')` when available in browsers/workers,
 * falling back cleanly to `encodeRgbaToPngSync`.
 */
export async function encodeRgbaToPngAsync(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  rgbOnly = true,
): Promise<Uint8Array> {
  if (typeof CompressionStream === 'undefined') {
    return encodeRgbaToPngSync(rgba, width, height, rgbOnly);
  }
  try {
    const scanlines = buildFilteredPngScanlines(rgba, width, height, rgbOnly);
    const cs = new CompressionStream('deflate');
    const writer = cs.writable.getWriter();
    await writer.write(new Uint8Array(scanlines));
    await writer.close();
    const buf = await new Response(cs.readable).arrayBuffer();
    return assemblePngFromZlibStream(width, height, rgbOnly ? 2 : 6, new Uint8Array(buf));
  } catch {
    return encodeRgbaToPngSync(rgba, width, height, rgbOnly);
  }
}

/**
 * Unwraps a 3D mesh into an overlap-free 2-layer 6-direction UV atlas (`[0, 1]^2`), splitting
 * vertices along chart/layer seams while preserving vertex sharing inside each smooth surface chart.
 */
export function unwrapMeshToUvAtlas(
  positions: Float32Array,
  normals: Float32Array,
  colors: Float32Array,
  indices: Uint32Array,
  textureWidth = 256,
  textureHeight = 256,
): UnwrappedAtlasMesh {
  const triCount = indices.length / 3;
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const spanX = Math.max(1e-4, maxX - minX);
  const spanY = Math.max(1e-4, maxY - minY);
  const spanZ = Math.max(1e-4, maxZ - minZ);

  const projectToDir = (vx: number, vy: number, vz: number, dir: number): [number, number, number] => {
    const nx = (vx - minX) / spanX;
    const ny = (vy - minY) / spanY;
    const nz = (vz - minZ) / spanZ;
    switch (dir) {
      case 0: return [ny, 1 - nz, nx];       // +X
      case 1: return [1 - ny, 1 - nz, 1 - nx]; // -X
      case 2: return [1 - nx, 1 - nz, ny];   // +Y
      case 3: return [nx, 1 - nz, 1 - ny];   // -Y
      case 4: return [nx, ny, nz];           // +Z (top)
      default: return [nx, 1 - ny, 1 - nz];  // -Z (bottom)
    }
  };

  const triDirs = new Uint8Array(triCount);
  const triDepths = new Float32Array(triCount);
  const triOrder = new Int32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    const ia = indices[t * 3] * 3;
    const ib = indices[t * 3 + 1] * 3;
    const ic = indices[t * 3 + 2] * 3;

    const abx = positions[ib] - positions[ia];
    const aby = positions[ib + 1] - positions[ia + 1];
    const abz = positions[ib + 2] - positions[ia + 2];
    const acx = positions[ic] - positions[ia];
    const acy = positions[ic + 1] - positions[ia + 1];
    const acz = positions[ic + 2] - positions[ia + 2];
    const fnx = aby * acz - abz * acy;
    const fny = abz * acx - abx * acz;
    const fnz = abx * acy - aby * acx;

    const ax = Math.abs(fnx);
    const ay = Math.abs(fny);
    const az = Math.abs(fnz);
    let dir = 4;
    if (ax >= ay && ax >= az) dir = fnx >= 0 ? 0 : 1;
    else if (ay >= ax && ay >= az) dir = fny >= 0 ? 2 : 3;
    else dir = fnz >= 0 ? 4 : 5;

    triDirs[t] = dir;
    const mx = (positions[ia] + positions[ib] + positions[ic]) / 3;
    const my = (positions[ia + 1] + positions[ib + 1] + positions[ic + 1]) / 3;
    const mz = (positions[ia + 2] + positions[ib + 2] + positions[ic + 2]) / 3;
    triDepths[t] = projectToDir(mx, my, mz, dir)[2];
    triOrder[t] = t;
  }

  // Sort outer-most triangles first so primary charts hold exterior surfaces and overflow holds recessed pockets.
  triOrder.sort((a, b) => triDepths[b] - triDepths[a]);

  const OCC_RES = 64;
  const primaryOcc = Array.from({ length: 6 }, () => new Uint8Array(OCC_RES * OCC_RES));
  const triChart = new Uint8Array(triCount);
  let hasOverflow = false;

  for (let oi = 0; oi < triCount; oi++) {
    const t = triOrder[oi];
    const dir = triDirs[t];
    const ia = indices[t * 3] * 3;
    const ib = indices[t * 3 + 1] * 3;
    const ic = indices[t * 3 + 2] * 3;

    const [ua, va] = projectToDir(positions[ia], positions[ia + 1], positions[ia + 2], dir);
    const [ub, vb] = projectToDir(positions[ib], positions[ib + 1], positions[ib + 2], dir);
    const [uc, vc] = projectToDir(positions[ic], positions[ic + 1], positions[ic + 2], dir);

    const cx = Math.min(OCC_RES - 1, Math.max(0, Math.floor(((ua + ub + uc) / 3) * OCC_RES)));
    const cy = Math.min(OCC_RES - 1, Math.max(0, Math.floor(((va + vb + vc) / 3) * OCC_RES)));
    const occ = primaryOcc[dir];
    const cell = cy * OCC_RES + cx;

    if (occ[cell] === 0) {
      occ[cell] = 1;
      triChart[t] = dir;
    } else {
      triChart[t] = dir + 6;
      hasOverflow = true;
    }
  }

  // Pack active charts into a grid: 3x2 when 6 charts suffice, 4x3 when recessed overflow charts are used.
  const cols = hasOverflow ? 4 : 3;
  const rows = hasOverflow ? 3 : 2;
  const tileW = 1 / cols;
  const tileH = 1 / rows;
  const padU = 3 / Math.max(64, textureWidth);
  const padV = 3 / Math.max(64, textureHeight);
  const usableW = Math.max(1e-3, tileW - 2 * padU);
  const usableH = Math.max(1e-3, tileH - 2 * padV);

  const vertMap = new Map<number, number>();
  const outPos: number[] = [];
  const outNorm: number[] = [];
  const outCol: number[] = [];
  const outUv: number[] = [];
  const outIdx = new Uint32Array(indices.length);

  for (let t = 0; t < triCount; t++) {
    const chart = triChart[t];
    const dir = chart % 6;
    const colIdx = chart % cols;
    const rowIdx = Math.floor(chart / cols);
    const uOrigin = colIdx * tileW + padU;
    const vOrigin = rowIdx * tileH + padV;

    for (let c = 0; c < 3; c++) {
      const origV = indices[t * 3 + c];
      const key = origV * 16 + chart;
      let newV = vertMap.get(key);
      if (newV === undefined) {
        newV = outPos.length / 3;
        vertMap.set(key, newV);
        const vx = positions[origV * 3];
        const vy = positions[origV * 3 + 1];
        const vz = positions[origV * 3 + 2];
        outPos.push(vx, vy, vz);
        outNorm.push(normals[origV * 3], normals[origV * 3 + 1], normals[origV * 3 + 2]);
        outCol.push(colors[origV * 3], colors[origV * 3 + 1], colors[origV * 3 + 2]);
        const [lu, lv] = projectToDir(vx, vy, vz, dir);
        outUv.push(
          uOrigin + Math.max(0, Math.min(1, lu)) * usableW,
          vOrigin + Math.max(0, Math.min(1, lv)) * usableH,
        );
      }
      outIdx[t * 3 + c] = newV;
    }
  }

  return {
    positions: new Float32Array(outPos),
    normals: new Float32Array(outNorm),
    colors: new Float32Array(outCol),
    uvs: new Float32Array(outUv),
    indices: outIdx,
    vertexCount: outPos.length / 3,
  };
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linearToSrgbByte(lin: number): number {
  const c = Math.max(0, Math.min(1, lin));
  const s = c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(s * 255)));
}

/**
 * Bakes a visibility-checked, normal-weighted multi-view sRGB PNG texture atlas from calibrated
 * orbit views onto an unwrapped mesh, with gutter texel dilation to prevent mipmap seams.
 */
export function bakeUvTextureAtlas(
  positions: Float32Array,
  normals: Float32Array,
  colors: Float32Array,
  indices: Uint32Array,
  views: readonly OrbitScanView[],
  projectors: readonly FastViewProjector[],
  masks: readonly Uint8Array[],
  normRgbas: readonly Uint8ClampedArray[],
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  originX: number,
  originY: number,
  originZ: number,
  dx: number,
  dy: number,
  dz: number,
  threshold: number,
  textureWidth = 256,
  textureHeight = 256,
): BakedUvTextureResult {
  const unwrapped = unwrapMeshToUvAtlas(positions, normals, colors, indices, textureWidth, textureHeight);
  const texW = textureWidth;
  const texH = textureHeight;
  const textureRgba = new Uint8Array(texW * texH * 4);
  const covered = new Uint8Array(texW * texH);

  // Pre-erode masks by 1 px so background fringe never bleeds onto mesh seams.
  const erodedMasks = masks.map((m, k) => {
    const { width: w, height: h } = views[k];
    const e = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        if (m[r + x] && m[r + x - 1] && m[r + x + 1] && m[r - w + x] && m[r + w + x]) {
          e[r + x] = 1;
        }
      }
    }
    return e;
  });

  const alphas = views.map((v) =>
    v.alphaMask && v.alphaMask.length === v.width * v.height ? v.alphaMask : null,
  );
  const depths = views.map((v) =>
    v.depthMap && v.depthMap.length === v.width * v.height ? v.depthMap : null,
  );

  const stepDist = Math.min(dx, dy, dz) * 1.35;
  const maxBoxDiag = Math.hypot(px * dx, py * dy, pz * dz);
  const depthTol = Math.max(0.012, 3.2 * Math.max(dx, dy, dz));
  const tmpProj = new Float64Array(3);

  const isOccluded = (
    vx: number,
    vy: number,
    vz: number,
    ux: number,
    uy: number,
    uz: number,
    dist: number,
  ): boolean => {
    const maxMarch = Math.min(dist - stepDist * 2, maxBoxDiag);
    for (let s = stepDist * 1.6; s < maxMarch; s += stepDist) {
      const gx = Math.floor((vx + ux * s - originX) / dx);
      const gy = Math.floor((vy + uy * s - originY) / dy);
      const gz = Math.floor((vz + uz * s - originZ) / dz);
      if (gx < 0 || gx >= px || gy < 0 || gy >= py || gz < 0 || gz >= pz) return false;
      if (field[(gz * py + gy) * px + gx] >= threshold) return true;
    }
    return false;
  };

  const { positions: uPos, normals: uNorm, colors: uCol, uvs, indices: uIdx } = unwrapped;
  const triCount = uIdx.length / 3;

  for (let t = 0; t < triCount; t++) {
    const ia = uIdx[t * 3];
    const ib = uIdx[t * 3 + 1];
    const ic = uIdx[t * 3 + 2];

    const u0 = uvs[ia * 2] * texW;
    const v0 = uvs[ia * 2 + 1] * texH;
    const u1 = uvs[ib * 2] * texW;
    const v1 = uvs[ib * 2 + 1] * texH;
    const u2 = uvs[ic * 2] * texW;
    const v2 = uvs[ic * 2 + 1] * texH;

    const area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
    if (Math.abs(area2) < 1e-5) continue;

    const minPx = Math.max(0, Math.floor(Math.min(u0, u1, u2) - 0.5));
    const maxPx = Math.min(texW - 1, Math.ceil(Math.max(u0, u1, u2) + 0.5));
    const minPy = Math.max(0, Math.floor(Math.min(v0, v1, v2) - 0.5));
    const maxPy = Math.min(texH - 1, Math.ceil(Math.max(v0, v1, v2) + 0.5));
    const invArea2 = 1 / area2;

    for (let ty = minPy; ty <= maxPy; ty++) {
      const cy = ty + 0.5;
      for (let tx = minPx; tx <= maxPx; tx++) {
        const cx = tx + 0.5;
        let w0 = ((u1 - cx) * (v2 - cy) - (v1 - cy) * (u2 - cx)) * invArea2;
        let w1 = ((u2 - cx) * (v0 - cy) - (v2 - cy) * (u0 - cx)) * invArea2;
        let w2 = 1 - w0 - w1;
        if (w0 < -0.06 || w1 < -0.06 || w2 < -0.06) continue;

        if (w0 < 0) w0 = 0;
        if (w1 < 0) w1 = 0;
        if (w2 < 0) w2 = 0;
        const wNorm = w0 + w1 + w2 + 1e-9;
        w0 /= wNorm;
        w1 /= wNorm;
        w2 /= wNorm;

        const wx = uPos[ia * 3] * w0 + uPos[ib * 3] * w1 + uPos[ic * 3] * w2;
        const wy = uPos[ia * 3 + 1] * w0 + uPos[ib * 3 + 1] * w1 + uPos[ic * 3 + 1] * w2;
        const wz = uPos[ia * 3 + 2] * w0 + uPos[ib * 3 + 2] * w1 + uPos[ic * 3 + 2] * w2;

        let nx = uNorm[ia * 3] * w0 + uNorm[ib * 3] * w1 + uNorm[ic * 3] * w2;
        let ny = uNorm[ia * 3 + 1] * w0 + uNorm[ib * 3 + 1] * w1 + uNorm[ic * 3 + 1] * w2;
        let nz = uNorm[ia * 3 + 2] * w0 + uNorm[ib * 3 + 2] * w1 + uNorm[ic * 3 + 2] * w2;
        const nLen = Math.hypot(nx, ny, nz) + 1e-9;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let wSum = 0;

        for (let k = 0; k < views.length; k++) {
          const p = projectors[k];
          const toX = p.camX - wx;
          const toY = p.camY - wy;
          const toZ = p.camZ - wz;
          const dist = Math.hypot(toX, toY, toZ) + 1e-9;
          const ux = toX / dist;
          const uy = toY / dist;
          const uz = toZ / dist;

          const cosAngle = nx * ux + ny * uy + nz * uz;
          if (cosAngle < 0.15) continue;

          if (!projectFastInto(p, wx, wy, wz, tmpProj)) continue;
          const iu = tmpProj[0];
          const iv = tmpProj[1];
          const zCam = tmpProj[2];
          const ru = Math.round(iu);
          const rv = Math.round(iv);
          if (ru < 1 || ru >= p.width - 1 || rv < 1 || rv >= p.height - 1) continue;

          const mIdx = rv * p.width + ru;
          const fgAlpha = alphas[k] ? alphas[k]![mIdx] : masks[k][mIdx] > 0 ? 1 : 0;
          if (fgAlpha < 0.45 && masks[k][mIdx] === 0) continue;

          if (depths[k]) {
            const dMeas = depths[k]![mIdx];
            if (dMeas > 0.04 && Math.abs(dMeas - zCam) > depthTol) continue;
          } else if (isOccluded(wx, wy, wz, ux, uy, uz, dist)) {
            continue;
          }

          // Bilinear sample from exposure-normalized RGBA.
          const x0 = Math.floor(iu);
          const y0 = Math.floor(iv);
          const fx = iu - x0;
          const fy = iv - y0;
          const rgba = normRgbas[k];
          const p00 = (y0 * p.width + x0) * 4;
          const p10 = p00 + 4;
          const p01 = p00 + p.width * 4;
          const p11 = p01 + 4;

          const sr = ((rgba[p00] * (1 - fx) + rgba[p10] * fx) * (1 - fy) + (rgba[p01] * (1 - fx) + rgba[p11] * fx) * fy) / 255;
          const sg = ((rgba[p00 + 1] * (1 - fx) + rgba[p10 + 1] * fx) * (1 - fy) + (rgba[p01 + 1] * (1 - fx) + rgba[p11 + 1] * fx) * fy) / 255;
          const sb = ((rgba[p00 + 2] * (1 - fx) + rgba[p10 + 2] * fx) * (1 - fy) + (rgba[p01 + 2] * (1 - fx) + rgba[p11 + 2] * fx) * fy) / 255;

          const edgeWeight = erodedMasks[k][mIdx] > 0 ? 1.0 : Math.max(0.18, fgAlpha);
          const w = cosAngle * cosAngle * p.poseQuality * edgeWeight;
          rSum += srgbToLinear(sr) * w;
          gSum += srgbToLinear(sg) * w;
          bSum += srgbToLinear(sb) * w;
          wSum += w;
        }

        const outIdx = (ty * texW + tx) * 4;
        if (wSum > 1e-5) {
          textureRgba[outIdx] = linearToSrgbByte(rSum / wSum);
          textureRgba[outIdx + 1] = linearToSrgbByte(gSum / wSum);
          textureRgba[outIdx + 2] = linearToSrgbByte(bSum / wSum);
        } else {
          const lr = uCol[ia * 3] * w0 + uCol[ib * 3] * w1 + uCol[ic * 3] * w2;
          const lg = uCol[ia * 3 + 1] * w0 + uCol[ib * 3 + 1] * w1 + uCol[ic * 3 + 1] * w2;
          const lb = uCol[ia * 3 + 2] * w0 + uCol[ib * 3 + 2] * w1 + uCol[ic * 3 + 2] * w2;
          textureRgba[outIdx] = linearToSrgbByte(lr);
          textureRgba[outIdx + 1] = linearToSrgbByte(lg);
          textureRgba[outIdx + 2] = linearToSrgbByte(lb);
        }
        textureRgba[outIdx + 3] = 255;
        covered[ty * texW + tx] = 1;
      }
    }
  }

  // 3 passes of seam gutter dilation so bilinear/mipmap filtering never samples dark borders.
  const nextCovered = new Uint8Array(covered);
  for (let pass = 0; pass < 3; pass++) {
    let changed = false;
    for (let y = 0; y < texH; y++) {
      for (let x = 0; x < texW; x++) {
        const idx = y * texW + x;
        if (covered[idx]) continue;
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= texH) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= texW) continue;
            const nIdx = ny * texW + nx;
            if (!covered[nIdx]) continue;
            sr += textureRgba[nIdx * 4];
            sg += textureRgba[nIdx * 4 + 1];
            sb += textureRgba[nIdx * 4 + 2];
            cnt++;
          }
        }
        if (cnt > 0) {
          const p = idx * 4;
          textureRgba[p] = Math.round(sr / cnt);
          textureRgba[p + 1] = Math.round(sg / cnt);
          textureRgba[p + 2] = Math.round(sb / cnt);
          textureRgba[p + 3] = 255;
          nextCovered[idx] = 1;
          changed = true;
        }
      }
    }
    covered.set(nextCovered);
    if (!changed) break;
  }

  // Fill remaining distant background atlas texels with a neutral dark tone matching miniature crevices.
  for (let i = 0; i < texW * texH; i++) {
    if (!covered[i]) {
      const p = i * 4;
      textureRgba[p] = 36;
      textureRgba[p + 1] = 36;
      textureRgba[p + 2] = 40;
      textureRgba[p + 3] = 255;
    }
  }

  const texturePng = encodeRgbaToPngSync(textureRgba, texW, texH, true);

  return {
    ...unwrapped,
    textureRgba,
    texturePng,
    textureWidth: texW,
    textureHeight: texH,
  };
}
