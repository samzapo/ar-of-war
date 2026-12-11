import * as THREE from 'three';
import { extractSupportPlanesFromMesh } from '../render/models';
import { BoardCameraPose, BoardTagSpec, CameraIntrinsics, SupportPlane } from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';

export type ScanTargetKind = 'mini' | 'terrain';

export interface ScanVolume {
  /** Center of the scan volume base in board/coaster coordinates (meters, Z-up). */
  centerXM: number;
  centerYM: number;
  baseZM: number;
  /** Horizontal half-extent (radius) in meters. */
  radiusM: number;
  /** Vertical height of the scan box in meters. */
  heightM: number;
}

export interface OrbitScanView {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** Optional externally provided binary foreground mask (1 = object, 0 = background). */
  mask?: Uint8Array;
}

export interface ReconstructedMeshData {
  /** Interleaved xyz positions in object-local Z-up coordinates (meters, base centered at (0,0,0)). */
  positions: Float32Array;
  /** Interleaved unit normals. */
  normals: Float32Array;
  /** Interleaved linear RGB colors in [0, 1]. */
  colors: Float32Array;
  /** Triangle indices. */
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
  sizeM: [number, number, number];
  occupiedVoxels: number;
}

export interface OrbitScanResult {
  meshData: ReconstructedMeshData;
  glbBuffer: ArrayBuffer;
  supportPlanes: SupportPlane[];
  elapsedMs: number;
}

/**
 * Optional 1-page printable 360-degree Fiducial Scan Coaster tags (IDs 30..33), sized to fit
 * comfortably on standard US Letter (215.9x279.4 mm) and A4 (210x297 mm) paper at 100% scale:
 *  - Mini coaster (portrait 175x192 mm): 4 cardinal tags at r = 60 mm (80 mm open center stage)
 *  - Terrain coaster (landscape 228x182 mm): 4 corner tags at (+/-90 mm, +/-64 mm) (180x128 mm spacing, ~140 mm open center)
 */
export function getScanCoasterTags(kind: ScanTargetKind): BoardTagSpec[] {
  if (kind === 'mini') {
    const r = 0.06;
    return [
      { id: 30, xM: 0, yM: -r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-S' },
      { id: 31, xM: r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-E' },
      { id: 32, xM: 0, yM: r, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-N' },
      { id: 33, xM: -r, yM: 0, zM: 0, blackSizeM: 0.028, yawRad: 0, label: 'Coaster-W' },
    ];
  }
  const rx = 0.09;
  const ry = 0.064;
  return [
    { id: 30, xM: -rx, yM: -ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-SW' },
    { id: 31, xM: rx, yM: -ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-SE' },
    { id: 32, xM: rx, yM: ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-NE' },
    { id: 33, xM: -rx, yM: ry, zM: 0, blackSizeM: 0.03, yawRad: 0, label: 'Coaster-NW' },
  ];
}

/**
 * Computes a robust per-view binary foreground mask around the projected 3D scan volume.
 * Samples pixels on the perimeter ring just outside the projected scan volume to adapt automatically
 * to dark cutting mats, white desk paper, or wood tables (and subtracts an optional empty background).
 */
export function extractOrbitForegroundMask(
  view: OrbitScanView,
  volume: ScanVolume,
  emptyBackgroundView?: OrbitScanView | null,
): Uint8Array {
  if (view.mask && view.mask.length === view.width * view.height) {
    return view.mask;
  }

  const { width, height, rgba, pose, intrinsics } = view;
  const mask = new Uint8Array(width * height);

  // Project the 8 corners of the 3D scan bounding box to tighten ROI.
  const r = volume.radiusM;
  const boxCorners: [number, number, number][] = [
    [volume.centerXM - r, volume.centerYM - r, volume.baseZM],
    [volume.centerXM + r, volume.centerYM - r, volume.baseZM],
    [volume.centerXM + r, volume.centerYM + r, volume.baseZM],
    [volume.centerXM - r, volume.centerYM + r, volume.baseZM],
    [volume.centerXM - r, volume.centerYM - r, volume.baseZM + volume.heightM],
    [volume.centerXM + r, volume.centerYM - r, volume.baseZM + volume.heightM],
    [volume.centerXM + r, volume.centerYM + r, volume.baseZM + volume.heightM],
    [volume.centerXM - r, volume.centerYM + r, volume.baseZM + volume.heightM],
  ];

  let minU = width;
  let maxU = 0;
  let minV = height;
  let maxV = 0;
  for (const pt of boxCorners) {
    const p = projectBoardPoint(pose, intrinsics, pt);
    if (p.zCam <= 0.03) continue;
    minU = Math.min(minU, p.u);
    maxU = Math.max(maxU, p.u);
    minV = Math.min(minV, p.v);
    maxV = Math.max(maxV, p.v);
  }

  const x0 = Math.max(1, Math.floor(minU));
  const x1 = Math.min(width - 2, Math.ceil(maxU));
  const y0 = Math.max(1, Math.floor(minV));
  const y1 = Math.min(height - 2, Math.ceil(maxV));
  if (x1 <= x0 || y1 <= y0) return mask;

  // If we have a closely aligned empty background frame from the same angle, use direct diff!
  if (emptyBackgroundView && emptyBackgroundView.rgba.length === rgba.length) {
    const bg = emptyBackgroundView.rgba;
    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      for (let x = x0; x <= x1; x++) {
        const p = (row + x) * 4;
        const diff =
          Math.abs(rgba[p] - bg[p]) +
          Math.abs(rgba[p + 1] - bg[p + 1]) +
          Math.abs(rgba[p + 2] - bg[p + 2]);
        if (diff > 64) mask[row + x] = 1;
      }
    }
    return cleanSilhouetteMask(mask, width, height, x0, x1, y0, y1);
  }

  // Automatic local background model sampled around the outer rim of the projected scan volume.
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCnt = 0;
  const ringPts: [number, number][] = [];
  for (let a = 0; a < 24; a++) {
    const ang = (2 * Math.PI * a) / 24;
    const p = projectBoardPoint(pose, intrinsics, [
      volume.centerXM + Math.cos(ang) * r * 1.18,
      volume.centerYM + Math.sin(ang) * r * 1.18,
      volume.baseZM,
    ]);
    const px = Math.round(p.u);
    const py = Math.round(p.v);
    if (p.zCam > 0.04 && px >= 2 && px < width - 2 && py >= 2 && py < height - 2) {
      ringPts.push([px, py]);
      const idx = (py * width + px) * 4;
      bgR += rgba[idx];
      bgG += rgba[idx + 1];
      bgB += rgba[idx + 2];
      bgCnt++;
    }
  }

  if (bgCnt === 0) return mask;
  bgR /= bgCnt;
  bgG /= bgCnt;
  bgB /= bgCnt;

  // Compute robust background color dispersion.
  let varSum = 0;
  for (const [px, py] of ringPts) {
    const idx = (py * width + px) * 4;
    const d = Math.hypot(rgba[idx] - bgR, rgba[idx + 1] - bgG, rgba[idx + 2] - bgB);
    varSum += d;
  }
  const bgSpread = varSum / bgCnt;
  const distThresh = Math.max(34, Math.min(72, bgSpread * 1.65 + 24));
  const bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;

  for (let y = y0; y <= y1; y++) {
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const p = (row + x) * 4;
      const cr = rgba[p];
      const cg = rgba[p + 1];
      const cb = rgba[p + 2];

      const colorDist = Math.hypot(cr - bgR, cg - bgG, cb - bgB);
      const sat = Math.max(cr, cg, cb) - Math.min(cr, cg, cb);
      const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;

      // Ignore pure bright-white fiducial quiet-zone paper if scanning on dark mat.
      const isPaperGlare = bgLum < 100 && lum > 225 && sat < 20;
      if (!isPaperGlare && (colorDist > distThresh || (sat > 26 && Math.abs(lum - bgLum) > 12))) {
        mask[row + x] = 1;
      }
    }
  }

  return cleanSilhouetteMask(mask, width, height, x0, x1, y0, y1);
}

function cleanSilhouetteMask(
  mask: Uint8Array,
  w: number,
  h: number,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
): Uint8Array {
  // Closing (dilate -> erode) fills specular pinholes; opening removes 1-px cutting-mat grid lines.
  const tmp = new Uint8Array(w * h);
  const out = new Uint8Array(w * h);

  // 3x3 majority smooth pass 1 (removes thin grid lines).
  for (let y = Math.max(1, y0); y <= Math.min(h - 2, y1); y++) {
    const r = y * w;
    for (let x = Math.max(1, x0); x <= Math.min(w - 2, x1); x++) {
      const s =
        mask[r - w + x - 1] + mask[r - w + x] + mask[r - w + x + 1] +
        mask[r + x - 1] + mask[r + x] + mask[r + x + 1] +
        mask[r + w + x - 1] + mask[r + w + x] + mask[r + w + x + 1];
      if (s >= 5) tmp[r + x] = 1;
    }
  }

  // Dilate 1 px to keep slender weapons/banners/antennas intact during multi-view carving.
  for (let y = Math.max(1, y0); y <= Math.min(h - 2, y1); y++) {
    const r = y * w;
    for (let x = Math.max(1, x0); x <= Math.min(w - 2, x1); x++) {
      if (
        tmp[r + x] ||
        tmp[r + x - 1] ||
        tmp[r + x + 1] ||
        tmp[r - w + x] ||
        tmp[r + w + x]
      ) {
        out[r + x] = 1;
      }
    }
  }
  return out;
}

/**
 * Reconstructs a watertight, vertex-colored, metric 3D surface mesh from calibrated multi-view
 * orbit images around a fiducial anchor using:
 *  1. Soft-consensus 3D visual-hull voxel carving
 *  2. Largest-component 3D denoising + box smoothing
 *  3. Naive Surface Nets watertight quad/triangle extraction + Taubin zero-shrink smoothing
 *  4. Normal-weighted, visibility-checked multi-view RGB vertex coloring
 */
export function reconstructMeshDataFromOrbitViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: {
    gridXY?: number;
    gridZ?: number;
    consensusThreshold?: number;
    emptyBackgroundViews?: OrbitScanView[];
  } = {},
): ReconstructedMeshData {
  if (views.length < 3) {
    throw new Error('Need at least 3 orbit viewpoints to reconstruct a 3D mesh.');
  }

  const nx = options.gridXY ?? 44;
  const ny = options.gridXY ?? 44;
  const nz = options.gridZ ?? 48;
  const consensusThreshold = options.consensusThreshold ?? 0.78;

  // 1. Compute foreground silhouette masks for all views.
  const masks = views.map((v) => {
    let closestEmpty: OrbitScanView | null = null;
    if (options.emptyBackgroundViews && options.emptyBackgroundViews.length > 0) {
      const cV = getCameraCenterInBoard(v.pose);
      let bestD = 0.06;
      for (const eb of options.emptyBackgroundViews) {
        const cE = getCameraCenterInBoard(eb.pose);
        const d = Math.hypot(cV[0] - cE[0], cV[1] - cE[1], cV[2] - cE[2]);
        if (d < bestD) {
          bestD = d;
          closestEmpty = eb;
        }
      }
    }
    return extractOrbitForegroundMask(v, volume, closestEmpty);
  });

  // 2. Carve padded 3D occupancy scalar field (1-voxel zero border guarantees watertight surface).
  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const field = new Float32Array(px * py * pz);
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  const zStart = volume.baseZM;

  const idx3 = (ix: number, iy: number, iz: number) => (iz * py + iy) * px + ix;

  for (let iz = 0; iz < nz; iz++) {
    const wz = zStart + (iz + 0.5) * dz;
    for (let iy = 0; iy < ny; iy++) {
      const wy = yStart + (iy + 0.5) * dy;
      for (let ix = 0; ix < nx; ix++) {
        const wx = xStart + (ix + 0.5) * dx;
        // Cylindrical horizontal mask slightly tightens corners and cuts far-edge noise.
        const relX = wx - volume.centerXM;
        const relY = wy - volume.centerYM;
        if (relX * relX + relY * relY > volume.radiusM * volume.radiusM * 1.15) continue;

        let seen = 0;
        let hits = 0;
        for (let k = 0; k < views.length; k++) {
          const v = views[k];
          const p = projectBoardPoint(v.pose, v.intrinsics, [wx, wy, wz]);
          if (p.zCam <= 0.03) continue;
          const u = Math.round(p.u);
          const vp = Math.round(p.v);
          if (u < 0 || u >= v.width || vp < 0 || vp >= v.height) continue;
          seen++;
          if (masks[k][vp * v.width + u] > 0) hits++;
        }

        if (seen >= Math.min(3, views.length)) {
          const frac = hits / seen;
          if (frac >= consensusThreshold) {
            field[idx3(ix + 1, iy + 1, iz + 1)] = frac;
          }
        }
      }
    }
  }

  // Keep only the largest 3D connected component so stray background specks never become floating blobs.
  keepLargestConnectedComponent3D(field, px, py, pz, consensusThreshold);

  let occupiedVoxels = 0;
  for (let i = 0; i < field.length; i++) {
    if (field[i] >= consensusThreshold) occupiedVoxels++;
  }
  if (occupiedVoxels < 8) {
    throw new Error('Could not isolate a 3D object inside the scan ring. Ensure the unit stands inside the ring with clear background contrast.');
  }

  // 3. 1-pass 3D smoothing filter on the binary/scalar occupancy volume for organic curved surfaces.
  const smooth = smoothScalarField3D(field, px, py, pz);

  // 4. Extract watertight Surface Nets mesh at iso = 0.45.
  const rawMesh = extractSurfaceNets(smooth, px, py, pz, 0.45, xStart - dx, yStart - dy, zStart - dz, dx, dy, dz);
  if (rawMesh.indices.length === 0) {
    throw new Error('Surface extraction produced an empty mesh.');
  }

  // 5. Taubin zero-shrink smoothing (2 passes) removes voxel faceting cleanly.
  taubinSmoothMesh(rawMesh.positions, rawMesh.indices, 2);

  // 6. Compute smooth outward vertex normals in board coordinates.
  const normals = computeVertexNormals(rawMesh.positions, rawMesh.indices);

  // 7. Bake real painted colors from best facing, unoccluded orbit photos onto every vertex!
  const colors = projectVertexColorsFromViews(
    rawMesh.positions,
    normals,
    views,
    field,
    px,
    py,
    pz,
    xStart - dx,
    yStart - dy,
    zStart - dz,
    dx,
    dy,
    dz,
    consensusThreshold,
  );

  // 8. Shift vertices into object-local centered coordinates (base bottom cleanly at Z = 0, centered XY).
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  const vCount = rawMesh.positions.length / 3;
  for (let i = 0; i < vCount; i++) {
    const x = rawMesh.positions[i * 3];
    const y = rawMesh.positions[i * 3 + 1];
    const z = rawMesh.positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  for (let i = 0; i < vCount; i++) {
    rawMesh.positions[i * 3] -= cx;
    rawMesh.positions[i * 3 + 1] -= cy;
    rawMesh.positions[i * 3 + 2] -= minZ;
  }

  return {
    positions: rawMesh.positions,
    normals,
    colors,
    indices: rawMesh.indices,
    vertexCount: vCount,
    triangleCount: rawMesh.indices.length / 3,
    sizeM: [maxX - minX, maxY - minY, maxZ - minZ],
    occupiedVoxels,
  };
}

/** Builds a Three.js Mesh from ReconstructedMeshData (in Board Z-up coordinates). */
export function buildThreeMeshFromScan(meshData: ReconstructedMeshData): THREE.Mesh {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(meshData.positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(meshData.normals, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(meshData.colors, 3));
  geo.setIndex(new THREE.BufferAttribute(meshData.indices, 1));
  geo.computeBoundingSphere();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.72,
    metalness: 0.14,
  });
  return new THREE.Mesh(geo, mat);
}

/**
 * Encodes a Board Z-up ReconstructedMeshData into a standard glTF 2.0 binary (.glb) ArrayBuffer
 * (converted to glTF Y-up convention: x' = x, y' = z, z' = -y) with zero browser-only FileReader
 * dependencies—works identically on mobile browsers, Web Workers, and Node tests.
 */
export function encodeScanToGlbBinary(meshData: ReconstructedMeshData, name = 'scanned-asset'): ArrayBuffer {
  const vCount = meshData.vertexCount;
  const iCount = meshData.indices.length;

  // Convert Board Z-up -> glTF Y-up (-90 deg around X: [x, y, z] -> [x, z, -y]).
  const posGltf = new Float32Array(vCount * 3);
  const normGltf = new Float32Array(vCount * 3);
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < vCount; i++) {
    const x = meshData.positions[i * 3];
    const y = meshData.positions[i * 3 + 2];
    const z = -meshData.positions[i * 3 + 1];
    posGltf[i * 3] = x;
    posGltf[i * 3 + 1] = y;
    posGltf[i * 3 + 2] = z;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;

    const nx = meshData.normals[i * 3];
    const ny = meshData.normals[i * 3 + 2];
    const nz = -meshData.normals[i * 3 + 1];
    const nLen = Math.hypot(nx, ny, nz) + 1e-12;
    normGltf[i * 3] = nx / nLen;
    normGltf[i * 3 + 1] = ny / nLen;
    normGltf[i * 3 + 2] = nz / nLen;
  }

  const colGltf = new Float32Array(meshData.colors);
  const idxGltf = new Uint32Array(meshData.indices);

  const posBytes = posGltf.byteLength;
  const normBytes = normGltf.byteLength;
  const colBytes = colGltf.byteLength;
  const idxBytes = idxGltf.byteLength;
  const binRawLength = posBytes + normBytes + colBytes + idxBytes;
  const binPaddedLength = (binRawLength + 3) & ~3;

  const gltfJson = {
    asset: { version: '2.0', generator: 'AR-of-War OrbitScanner' },
    scene: 0,
    scenes: [{ name, nodes: [0] }],
    nodes: [{ name, mesh: 0 }],
    materials: [
      {
        name: 'ScannedVertexColorMat',
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          metallicFactor: 0.14,
          roughnessFactor: 0.72,
        },
      },
    ],
    meshes: [
      {
        name,
        primitives: [
          {
            attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
            indices: 3,
            material: 0,
          },
        ],
      },
    ],
    buffers: [{ byteLength: binRawLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes, byteLength: normBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes + normBytes, byteLength: colBytes, target: 34962 },
      { buffer: 0, byteOffset: posBytes + normBytes + colBytes, byteLength: idxBytes, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vCount, type: 'VEC3', min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      { bufferView: 1, componentType: 5126, count: vCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: vCount, type: 'VEC3' },
      { bufferView: 3, componentType: 5125, count: iCount, type: 'SCALAR' },
    ],
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(gltfJson));
  const jsonPaddedLength = (jsonBytes.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonPaddedLength + 8 + binPaddedLength;

  const glb = new ArrayBuffer(totalLength);
  const view = new DataView(glb);
  const u8 = new Uint8Array(glb);

  // 12-byte GLB header.
  view.setUint32(0, 0x46546c67, true); // "glTF"
  view.setUint32(4, 2, true); // version 2
  view.setUint32(8, totalLength, true);

  // JSON chunk (padded with ASCII space 0x20 per glTF 2.0 spec).
  let offset = 12;
  view.setUint32(offset, jsonPaddedLength, true);
  view.setUint32(offset + 4, 0x4e4f534a, true); // "JSON"
  offset += 8;
  u8.set(jsonBytes, offset);
  for (let i = jsonBytes.byteLength; i < jsonPaddedLength; i++) u8[offset + i] = 0x20;
  offset += jsonPaddedLength;

  // BIN chunk (padded with 0x00).
  view.setUint32(offset, binPaddedLength, true);
  view.setUint32(offset + 4, 0x004e4942, true); // "BIN\0"
  offset += 8;
  u8.set(new Uint8Array(posGltf.buffer), offset);
  offset += posBytes;
  u8.set(new Uint8Array(normGltf.buffer), offset);
  offset += normBytes;
  u8.set(new Uint8Array(colGltf.buffer), offset);
  offset += colBytes;
  u8.set(new Uint8Array(idxGltf.buffer), offset);

  return glb;
}

/**
 * Exports a reconstructed Board Z-up mesh into a standard binary .glb ArrayBuffer (glTF Y-up)
 * and extracts elevated horizontal support floors (e.g., 2nd-story ruin decks).
 */
export async function exportScanToGlb(
  meshData: ReconstructedMeshData,
  name = 'scanned-asset',
): Promise<{ glbBuffer: ArrayBuffer; supportPlanes: SupportPlane[] }> {
  const boardMesh = buildThreeMeshFromScan(meshData);
  boardMesh.name = name;
  const supportPlanes = extractSupportPlanesFromMesh(boardMesh, `scan-${name}`);
  boardMesh.geometry.dispose();

  const glbBuffer = encodeScanToGlbBinary(meshData, name);
  return { glbBuffer, supportPlanes };
}

/** Full convenience runner: reconstructs mesh + exports binary .glb + extracts terrain support planes. */
export async function runOrbitScanReconstruction(
  views: OrbitScanView[],
  volume: ScanVolume,
  kind: ScanTargetKind,
  name: string,
  emptyBackgroundViews?: OrbitScanView[],
): Promise<OrbitScanResult> {
  const t0 = performance.now();
  const meshData = reconstructMeshDataFromOrbitViews(views, volume, {
    gridXY: kind === 'mini' ? 44 : 52,
    gridZ: kind === 'mini' ? 52 : 42,
    consensusThreshold: views.length >= 8 ? 0.75 : 0.72,
    emptyBackgroundViews,
  });
  const { glbBuffer, supportPlanes } = await exportScanToGlb(meshData, name);
  return {
    meshData,
    glbBuffer,
    supportPlanes,
    elapsedMs: Math.round(performance.now() - t0),
  };
}

function keepLargestConnectedComponent3D(
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  threshold: number,
): void {
  const total = px * py * pz;
  const labels = new Int32Array(total);
  const queue = new Int32Array(total);
  let bestLabel = 0;
  let bestSize = 0;
  let nextLabel = 1;
  const slice = px * py;

  for (let i = 0; i < total; i++) {
    if (field[i] < threshold || labels[i] !== 0) continue;
    const lbl = nextLabel++;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    labels[i] = lbl;

    while (head < tail) {
      const cur = queue[head++];
      const iz = (cur / slice) | 0;
      const rem = cur - iz * slice;
      const iy = (rem / px) | 0;
      const ix = rem - iy * px;

      const neighbors = [
        ix > 0 ? cur - 1 : -1,
        ix + 1 < px ? cur + 1 : -1,
        iy > 0 ? cur - px : -1,
        iy + 1 < py ? cur + px : -1,
        iz > 0 ? cur - slice : -1,
        iz + 1 < pz ? cur + slice : -1,
      ];
      for (const nb of neighbors) {
        if (nb >= 0 && labels[nb] === 0 && field[nb] >= threshold) {
          labels[nb] = lbl;
          queue[tail++] = nb;
        }
      }
    }

    if (tail > bestSize) {
      bestSize = tail;
      bestLabel = lbl;
    }
  }

  for (let i = 0; i < total; i++) {
    if (labels[i] !== bestLabel) field[i] = 0;
  }
}

function smoothScalarField3D(
  src: Float32Array,
  px: number,
  py: number,
  pz: number,
): Float32Array {
  const dst = new Float32Array(src.length);
  const slice = px * py;
  for (let z = 1; z < pz - 1; z++) {
    for (let y = 1; y < py - 1; y++) {
      const base = z * slice + y * px;
      for (let x = 1; x < px - 1; x++) {
        const c = base + x;
        // 7-point Gaussian-like kernel keeps corners sharper than 27-point box blur.
        const val =
          src[c] * 0.4 +
          (src[c - 1] + src[c + 1] + src[c - px] + src[c + px] + src[c - slice] + src[c + slice]) * 0.1;
        dst[c] = val;
      }
    }
  }
  return dst;
}

/**
 * Watertight Naive Surface Nets isosurface extractor with verified outward triangle winding.
 */
function extractSurfaceNets(
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  iso: number,
  originX: number,
  originY: number,
  originZ: number,
  dx: number,
  dy: number,
  dz: number,
): { positions: Float32Array; indices: Uint32Array } {
  const cx = px - 1;
  const cy = py - 1;
  const cz = pz - 1;
  const cellVert = new Int32Array(cx * cy * cz).fill(-1);
  const positions: number[] = [];
  const indices: number[] = [];

  const fIdx = (x: number, y: number, z: number) => (z * py + y) * px + x;
  const cIdx = (x: number, y: number, z: number) => (z * cy + y) * cx + x;

  const cubeCorners: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const cubeEdges: [number, number][] = [
    [0, 1], [2, 3], [4, 5], [6, 7], // X edges
    [0, 2], [1, 3], [4, 6], [5, 7], // Y edges
    [0, 4], [1, 5], [2, 6], [3, 7], // Z edges
  ];

  // Pass 1: place one dual vertex inside every active surface cell.
  const vals = new Float32Array(8);
  for (let z = 0; z < cz; z++) {
    for (let y = 0; y < cy; y++) {
      for (let x = 0; x < cx; x++) {
        let mask = 0;
        for (let i = 0; i < 8; i++) {
          const [ox, oy, oz] = cubeCorners[i];
          const v = field[fIdx(x + ox, y + oy, z + oz)];
          vals[i] = v;
          if (v >= iso) mask |= 1 << i;
        }
        if (mask === 0 || mask === 255) continue;

        let sumX = 0;
        let sumY = 0;
        let sumZ = 0;
        let crossCount = 0;
        for (const [e0, e1] of cubeEdges) {
          const v0 = vals[e0];
          const v1 = vals[e1];
          if ((v0 >= iso) === (v1 >= iso)) continue;
          const t = (iso - v0) / (v1 - v0 + 1e-9);
          const p0 = cubeCorners[e0];
          const p1 = cubeCorners[e1];
          sumX += p0[0] + t * (p1[0] - p0[0]);
          sumY += p0[1] + t * (p1[1] - p0[1]);
          sumZ += p0[2] + t * (p1[2] - p0[2]);
          crossCount++;
        }

        if (crossCount > 0) {
          const vid = positions.length / 3;
          cellVert[cIdx(x, y, z)] = vid;
          positions.push(
            originX + (x + sumX / crossCount) * dx,
            originY + (y + sumY / crossCount) * dy,
            originZ + (z + sumZ / crossCount) * dz,
          );
        }
      }
    }
  }

  const emitQuad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (!flip) {
      indices.push(a, b, c, a, c, d);
    } else {
      indices.push(a, c, b, a, d, c);
    }
  };

  // Pass 2: emit two triangles for every interior grid edge crossing the isosurface.
  for (let z = 1; z < pz - 1; z++) {
    for (let y = 1; y < py - 1; y++) {
      for (let x = 1; x < px - 1; x++) {
        const v0 = field[fIdx(x, y, z)] >= iso;

        // +X edge: (x,y,z) -> (x+1,y,z)
        if (x + 1 < px - 1) {
          const vx = field[fIdx(x + 1, y, z)] >= iso;
          if (v0 !== vx) {
            emitQuad(
              cellVert[cIdx(x, y - 1, z - 1)],
              cellVert[cIdx(x, y, z - 1)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y - 1, z)],
              !v0,
            );
          }
        }

        // +Y edge: (x,y,z) -> (x,y+1,z)
        if (y + 1 < py - 1) {
          const vy = field[fIdx(x, y + 1, z)] >= iso;
          if (v0 !== vy) {
            emitQuad(
              cellVert[cIdx(x - 1, y, z - 1)],
              cellVert[cIdx(x - 1, y, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y, z - 1)],
              !v0,
            );
          }
        }

        // +Z edge: (x,y,z) -> (x,y,z+1)
        if (z + 1 < pz - 1) {
          const vz = field[fIdx(x, y, z + 1)] >= iso;
          if (v0 !== vz) {
            emitQuad(
              cellVert[cIdx(x - 1, y - 1, z)],
              cellVert[cIdx(x, y - 1, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x - 1, y, z)],
              !v0,
            );
          }
        }
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
  };
}

/** Zero-shrinkage Taubin mesh smoothing (alternating +lambda and -mu Laplacian steps). */
function taubinSmoothMesh(positions: Float32Array, indices: Uint32Array, iterations: number): void {
  const nVerts = positions.length / 3;
  const neighbors: Set<number>[] = Array.from({ length: nVerts }, () => new Set<number>());
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    neighbors[a].add(b).add(c);
    neighbors[b].add(a).add(c);
    neighbors[c].add(a).add(b);
  }

  const tmp = new Float32Array(positions.length);
  const step = (factor: number) => {
    tmp.set(positions);
    for (let v = 0; v < nVerts; v++) {
      const nb = neighbors[v];
      if (nb.size === 0) continue;
      let mx = 0;
      let my = 0;
      let mz = 0;
      for (const j of nb) {
        mx += tmp[j * 3];
        my += tmp[j * 3 + 1];
        mz += tmp[j * 3 + 2];
      }
      const inv = 1 / nb.size;
      positions[v * 3] = tmp[v * 3] + factor * (mx * inv - tmp[v * 3]);
      positions[v * 3 + 1] = tmp[v * 3 + 1] + factor * (my * inv - tmp[v * 3 + 1]);
      positions[v * 3 + 2] = tmp[v * 3 + 2] + factor * (mz * inv - tmp[v * 3 + 2]);
    }
  };

  for (let it = 0; it < iterations; it++) {
    step(0.38);
    step(-0.4);
  }
}

function computeVertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const abx = positions[ib] - positions[ia];
    const aby = positions[ib + 1] - positions[ia + 1];
    const abz = positions[ib + 2] - positions[ia + 2];
    const acx = positions[ic] - positions[ia];
    const acy = positions[ic + 1] - positions[ia + 1];
    const acz = positions[ic + 2] - positions[ia + 2];

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    normals[ia] += nx; normals[ia + 1] += ny; normals[ia + 2] += nz;
    normals[ib] += nx; normals[ib + 1] += ny; normals[ib + 2] += nz;
    normals[ic] += nx; normals[ic + 1] += ny; normals[ic + 2] += nz;
  }

  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) + 1e-12;
    normals[i] /= len;
    normals[i + 1] /= len;
    normals[i + 2] /= len;
  }
  return normals;
}

/**
 * Projects multi-view camera RGB onto every surface vertex, weighted by normal-to-camera alignment
 * and checked against the carved voxel volume for self-occlusion.
 */
function projectVertexColorsFromViews(
  positions: Float32Array,
  normals: Float32Array,
  views: OrbitScanView[],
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
): Float32Array {
  const nVerts = positions.length / 3;
  const colors = new Float32Array(nVerts * 3);
  const camCenters = views.map((v) => getCameraCenterInBoard(v.pose));
  const stepDist = Math.min(dx, dy, dz) * 1.35;

  const isOccluded = (vx: number, vy: number, vz: number, dirX: number, dirY: number, dirZ: number, dist: number): boolean => {
    const maxMarch = Math.min(dist - stepDist * 2, Math.max(px * dx, py * dy, pz * dz));
    for (let s = stepDist * 1.6; s < maxMarch; s += stepDist) {
      const gx = Math.floor((vx + dirX * s - originX) / dx);
      const gy = Math.floor((vy + dirY * s - originY) / dy);
      const gz = Math.floor((vz + dirZ * s - originZ) / dz);
      if (gx < 0 || gx >= px || gy < 0 || gy >= py || gz < 0 || gz >= pz) return false;
      if (field[(gz * py + gy) * px + gx] >= threshold) return true;
    }
    return false;
  };

  for (let i = 0; i < nVerts; i++) {
    const vx = positions[i * 3];
    const vy = positions[i * 3 + 1];
    const vz = positions[i * 3 + 2];
    const nx = normals[i * 3];
    const ny = normals[i * 3 + 1];
    const nz = normals[i * 3 + 2];

    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    let wSum = 0;

    for (let k = 0; k < views.length; k++) {
      const cam = camCenters[k];
      const toX = cam[0] - vx;
      const toY = cam[1] - vy;
      const toZ = cam[2] - vz;
      const dist = Math.hypot(toX, toY, toZ) + 1e-9;
      const ux = toX / dist;
      const uy = toY / dist;
      const uz = toZ / dist;

      const cosAngle = nx * ux + ny * uy + nz * uz;
      if (cosAngle < 0.08) continue;

      const v = views[k];
      const proj = projectBoardPoint(v.pose, v.intrinsics, [vx, vy, vz]);
      if (proj.zCam <= 0.03) continue;
      const u = Math.round(proj.u);
      const vp = Math.round(proj.v);
      if (u < 1 || u >= v.width - 1 || vp < 1 || vp >= v.height - 1) continue;

      if (isOccluded(vx, vy, vz, ux, uy, uz, dist)) continue;

      const w = cosAngle * cosAngle;
      const pIdx = (vp * v.width + u) * 4;
      // Convert sRGB [0..255] -> linear RGB [0..1] for physically correct Three.js PBR rendering.
      rSum += srgbToLinear(v.rgba[pIdx] / 255) * w;
      gSum += srgbToLinear(v.rgba[pIdx + 1] / 255) * w;
      bSum += srgbToLinear(v.rgba[pIdx + 2] / 255) * w;
      wSum += w;
    }

    if (wSum > 1e-5) {
      colors[i * 3] = rSum / wSum;
      colors[i * 3 + 1] = gSum / wSum;
      colors[i * 3 + 2] = bSum / wSum;
    } else {
      // Neutral primed miniature grey fallback for underside vertices hidden from all views.
      colors[i * 3] = 0.25;
      colors[i * 3 + 1] = 0.27;
      colors[i * 3 + 2] = 0.3;
    }
  }

  return colors;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}
