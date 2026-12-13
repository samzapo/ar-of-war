import * as THREE from 'three';
import { BoardTagSpec } from '../types/game';
import {
  encodeGaussianSplatGlb,
  extractSupportPlanesFromSplatData,
  GaussianSplatModelData,
} from './gaussianSplatGlb';
import {
  extractSurfaceNets,
  OrbitScanView,
  ScanTargetKind,
  ScanVolume,
  smoothScalarField3D,
  taubinSmoothMesh,
} from './orbitScanner';
import {
  buildFastViewProjectors,
  carvePhotometricConcavities,
  computeVisualHullField,
  FastViewProjector,
  fuseDepthMapsToTsdf,
  GridSpec,
  projectFastInto,
} from './tsdfFusion';

export interface GaussianSplatBuildOptions {
  kind?: ScanTargetKind;
  gridXY?: number;
  gridZ?: number;
  consensusThreshold?: number;
  tagSpecs?: BoardTagSpec[];
  precomputedMasks?: Uint8Array[];
  normalizedRgbas?: Uint8ClampedArray[];
  adaptiveResolution?: boolean;
  usePhotometricCarving?: boolean;
  /** Maximum splats retained in final exported model (default 14000 for minis, 16000 for terrain). */
  maxSplats?: number;
  /** Retained for option compatibility with callers. */
  optimizeEpochs?: number;
  onProgress?: (msg: string) => void;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function colorChromaDiff(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number,
): number {
  const dRgb = Math.hypot(r1 - r2, g1 - g2, b1 - b2);
  const lum1 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1;
  const lum2 = 0.299 * r2 + 0.587 * g2 + 0.114 * b2;
  const dChr = Math.hypot(
    (r1 - lum1) - (r2 - lum2),
    (g1 - lum1) - (g2 - lum2),
    (b1 - lum1) - (b2 - lum2),
  );
  return dRgb + 1.15 * dChr;
}

function sampleBilinearLinearAndSrgb(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  u: number,
  v: number,
): [number, number, number, number, number, number] {
  const x0 = clamp(Math.floor(u), 0, w - 2);
  const y0 = clamp(Math.floor(v), 0, h - 2);
  const fx = clamp(u - x0, 0, 1);
  const fy = clamp(v - y0, 0, 1);
  const p00 = (y0 * w + x0) * 4;
  const p10 = p00 + 4;
  const p01 = p00 + w * 4;
  const p11 = p01 + 4;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  const sr = rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11;
  const sg = rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11;
  const sb = rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11;
  return [srgbToLinear(sr / 255), srgbToLinear(sg / 255), srgbToLinear(sb / 255), sr, sg, sb];
}

function estimateOuterBorderPaperRgb(
  views: OrbitScanView[],
  masks: Uint8Array[],
  normRgbas: Uint8ClampedArray[],
): [number, number, number] | null {
  const rS: number[] = [];
  const gS: number[] = [];
  const bS: number[] = [];
  const sampleLimit = Math.min(views.length, 6);
  for (let vi = 0; vi < sampleLimit; vi++) {
    const { width: w, height: h } = views[vi];
    const rgba = normRgbas[vi];
    const m = masks[vi];
    const step = Math.max(4, Math.floor(Math.min(w, h) / 28));
    for (let y = Math.floor(h * 0.25); y < Math.floor(h * 0.85); y += step) {
      for (let x = Math.floor(w * 0.15); x < Math.floor(w * 0.85); x += step) {
        const idx = y * w + x;
        if (m[idx] !== 0) continue;
        const p4 = idx * 4;
        const r = rgba[p4];
        const g = rgba[p4 + 1];
        const b = rgba[p4 + 2];
        const sat = Math.max(r, g, b) - Math.min(r, g, b);
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (sat < 30 && lum > 145) {
          rS.push(r);
          gS.push(g);
          bS.push(b);
        }
      }
    }
  }
  if (rS.length < 16) return null;
  rS.sort((a, b) => a - b);
  gS.sort((a, b) => a - b);
  bS.sort((a, b) => a - b);
  const mid = rS.length >> 1;
  return [rS[mid], gS[mid], bS[mid]];
}

/**
 * Reconstructs a surface-aligned 2D Gaussian Splat model from calibrated multi-view orbit scans.
 *
 * Extracts a sub-voxel Surface Nets shell from the depth-fused / photometrically carved 3D field,
 * aligns anisotropic tangent splats along Taubin-smoothed surface normals, and fuses multi-view
 * linear RGB colors using voxel-raymarch occlusion checks, eroded interior masks, and Huber weights.
 */
export function reconstructGaussianSplatFromOrbitViews(
  views: OrbitScanView[],
  volume: ScanVolume,
  options: GaussianSplatBuildOptions = {},
): GaussianSplatModelData {
  if (views.length < 3) {
    throw new Error('Need at least 3 orbit viewpoints to reconstruct a 3D Gaussian Splat model.');
  }

  const kind = options.kind ?? 'mini';
  const hasDepth = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length >= 3;
  const nx = options.gridXY ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 92 : 68);
  const ny = nx;
  const nz = options.gridZ ?? (options.adaptiveResolution || hasDepth || views.length >= 16 ? 100 : 76);

  const defaultConsensus =
    views.length >= 11 ? 0.77 : views.length >= 9 ? 0.77 : views.length >= 7 ? 0.76 : 0.75;
  const consensusThreshold = Math.min(options.consensusThreshold ?? defaultConsensus, 0.77);

  const masks = options.precomputedMasks;
  if (!masks || masks.length !== views.length) {
    throw new Error('Gaussian Splat reconstruction requires foreground masks for all views.');
  }
  const normRgbas =
    options.normalizedRgbas && options.normalizedRgbas.length === views.length
      ? options.normalizedRgbas
      : views.map((v) => v.rgba);

  const projectors: FastViewProjector[] = buildFastViewProjectors(views);

  const px = nx + 2;
  const py = ny + 2;
  const pz = nz + 2;
  const dx = (volume.radiusM * 2) / nx;
  const dy = (volume.radiusM * 2) / ny;
  const dz = volume.heightM / nz;
  const xStart = volume.centerXM - volume.radiusM;
  const yStart = volume.centerYM - volume.radiusM;
  const zStart = volume.baseZM + 0.001;

  const grid: GridSpec = { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart };

  options.onProgress?.('Carving multi-view 3D silhouette & concave geometry...');
  const activeDepthCount = views.filter((v) => v.depthMap && v.depthMap.length === v.width * v.height).length;
  const maxPeelPasses = views.length >= 12 ? 12 : 6;
  const carved =
    activeDepthCount >= 3
      ? fuseDepthMapsToTsdf(views, projectors, masks, volume, grid, consensusThreshold)
      : (() => {
          const vh = computeVisualHullField(views, projectors, masks, volume, grid, consensusThreshold);
          if (options.usePhotometricCarving !== false && views.length >= 4 && vh.occupiedVoxels >= 28) {
            return carvePhotometricConcavities(
              vh,
              views,
              projectors,
              masks,
              normRgbas,
              grid,
              maxPeelPasses,
            );
          }
          return { ...vh, mode: 'visual-hull' as const, carvedConcavityVoxels: 0 };
        })();

  if (carved.occupiedVoxels < 10) {
    throw new Error(
      'Could not isolate the model inside the fiducial ring. Keep the coaster flat, avoid overlapping the tags, and ensure good lighting.',
    );
  }

  const field = carved.field;
  const thr = carved.effectiveThreshold;
  const voxelPitch = Math.cbrt(dx * dy * dz);

  // 1. Extract smoothed sub-voxel Surface Nets shell for continuous, hole-free surfel placement.
  const smoothField = smoothScalarField3D(field, px, py, pz);
  const isoLevel = Math.min(0.54, Math.max(0.32, thr * 0.68));
  const rawMesh = extractSurfaceNets(
    smoothField,
    px,
    py,
    pz,
    isoLevel,
    xStart - dx,
    yStart - dy,
    zStart - dz,
    dx,
    dy,
    dz,
  );
  taubinSmoothMesh(rawMesh.positions, rawMesh.indices, 1);

  const vCount = rawMesh.positions.length / 3;
  const triCount = rawMesh.indices.length / 3;
  if (vCount < 8) {
    throw new Error('Gaussian Splat surface extraction produced too few visible surfels.');
  }

  const pos = rawMesh.positions;
  const idx = rawMesh.indices;
  const vNormals = new Float32Array(vCount * 3);
  const vEdgeSum = new Float32Array(vCount);
  const vEdgeCnt = new Uint16Array(vCount);

  for (let t = 0; t < triCount; t++) {
    const i0 = idx[t * 3];
    const i1 = idx[t * 3 + 1];
    const i2 = idx[t * 3 + 2];
    const ax = pos[i0 * 3];
    const ay = pos[i0 * 3 + 1];
    const az = pos[i0 * 3 + 2];
    const bx = pos[i1 * 3];
    const by = pos[i1 * 3 + 1];
    const bz = pos[i1 * 3 + 2];
    const cx = pos[i2 * 3];
    const cy = pos[i2 * 3 + 1];
    const cz = pos[i2 * 3 + 2];
    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;
    const fnx = aby * acz - abz * acy;
    const fny = abz * acx - abx * acz;
    const fnz = abx * acy - aby * acx;
    for (const vi of [i0, i1, i2]) {
      vNormals[vi * 3] += fnx;
      vNormals[vi * 3 + 1] += fny;
      vNormals[vi * 3 + 2] += fnz;
    }
    const e01 = Math.hypot(abx, aby, abz);
    const e02 = Math.hypot(acx, acy, acz);
    const e12 = Math.hypot(cx - bx, cy - by, cz - bz);
    vEdgeSum[i0] += e01 + e02;
    vEdgeCnt[i0] += 2;
    vEdgeSum[i1] += e01 + e12;
    vEdgeCnt[i1] += 2;
    vEdgeSum[i2] += e02 + e12;
    vEdgeCnt[i2] += 2;
  }

  interface SurfaceSeed {
    x: number;
    y: number;
    z: number;
    nx: number;
    ny: number;
    nz: number;
    spacing: number;
  }

  const maxSplats = options.maxSplats ?? (kind === 'terrain' ? 16000 : 14000);
  const rawSurfels: SurfaceSeed[] = [];
  let subsampleStride = 1;

  if (vCount <= maxSplats) {
    for (let i = 0; i < vCount; i++) {
      const nxv = vNormals[i * 3];
      const nyv = vNormals[i * 3 + 1];
      const nzv = vNormals[i * 3 + 2];
      const nl = Math.hypot(nxv, nyv, nzv) || 1;
      const avgEdge = vEdgeCnt[i] > 0 ? vEdgeSum[i] / vEdgeCnt[i] : voxelPitch;
      rawSurfels.push({
        x: pos[i * 3],
        y: pos[i * 3 + 1],
        z: pos[i * 3 + 2],
        nx: nxv / nl,
        ny: nyv / nl,
        nz: nzv / nl,
        spacing: avgEdge,
      });
    }
    const remaining = maxSplats - vCount;
    if (remaining > 0 && triCount > 0) {
      const strideTri = Math.max(1, triCount / remaining);
      for (let tf = 0; tf < triCount && rawSurfels.length < maxSplats; tf += strideTri) {
        const t = Math.min(triCount - 1, Math.floor(tf));
        const i0 = idx[t * 3];
        const i1 = idx[t * 3 + 1];
        const i2 = idx[t * 3 + 2];
        const cx = (pos[i0 * 3] + pos[i1 * 3] + pos[i2 * 3]) / 3;
        const cy = (pos[i0 * 3 + 1] + pos[i1 * 3 + 1] + pos[i2 * 3 + 1]) / 3;
        const cz = (pos[i0 * 3 + 2] + pos[i1 * 3 + 2] + pos[i2 * 3 + 2]) / 3;
        const nxv = vNormals[i0 * 3] + vNormals[i1 * 3] + vNormals[i2 * 3];
        const nyv = vNormals[i0 * 3 + 1] + vNormals[i1 * 3 + 1] + vNormals[i2 * 3 + 1];
        const nzv = vNormals[i0 * 3 + 2] + vNormals[i1 * 3 + 2] + vNormals[i2 * 3 + 2];
        const nl = Math.hypot(nxv, nyv, nzv) || 1;
        rawSurfels.push({
          x: cx,
          y: cy,
          z: cz,
          nx: nxv / nl,
          ny: nyv / nl,
          nz: nzv / nl,
          spacing: voxelPitch,
        });
      }
    }
  } else {
    subsampleStride = vCount / maxSplats;
    const spacingBoost = Math.sqrt(subsampleStride);
    for (let k = 0; k < maxSplats; k++) {
      const i = Math.min(vCount - 1, Math.floor(k * subsampleStride));
      const nxv = vNormals[i * 3];
      const nyv = vNormals[i * 3 + 1];
      const nzv = vNormals[i * 3 + 2];
      const nl = Math.hypot(nxv, nyv, nzv) || 1;
      const avgEdge = vEdgeCnt[i] > 0 ? vEdgeSum[i] / vEdgeCnt[i] : voxelPitch;
      rawSurfels.push({
        x: pos[i * 3],
        y: pos[i * 3 + 1],
        z: pos[i * 3 + 2],
        nx: nxv / nl,
        ny: nyv / nl,
        nz: nzv / nl,
        spacing: avgEdge * spacingBoost,
      });
    }
  }

  // 2. Occlusion-aware multi-view bilinear color fusion using 1px eroded interior masks.
  options.onProgress?.(`Fusing crisp multi-view colors across ${rawSurfels.length} 2DGS surfels...`);
  const eroded1 = masks.map((m, vi) => {
    const { width: w, height: h } = views[vi];
    const em = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        if (m[r + x] && m[r + x - 1] && m[r + x + 1] && m[r - w + x] && m[r + w + x]) {
          em[r + x] = 1;
        }
      }
    }
    return em;
  });

  const paperRgb = estimateOuterBorderPaperRgb(views, masks, normRgbas);
  const originX = xStart - dx;
  const originY = yStart - dy;
  const originZ = zStart - dz;
  const stepDist = Math.min(dx, dy, dz) * 1.15;
  const maxBoxDiag = Math.hypot(px * dx, py * dy, pz * dz);

  const isOccluded = (
    vx: number,
    vy: number,
    vz: number,
    ux: number,
    uy: number,
    uz: number,
    dist: number,
  ): boolean => {
    const maxMarch = Math.min(dist - stepDist * 1.5, maxBoxDiag);
    for (let s = stepDist * 1.8; s < maxMarch; s += stepDist) {
      const gx = Math.floor((vx + ux * s - originX) / dx);
      const gy = Math.floor((vy + uy * s - originY) / dy);
      const gz = Math.floor((vz + uz * s - originZ) / dz);
      if (gx < 0 || gx >= px || gy < 0 || gy >= py || gz < 0 || gz >= pz) return false;
      if (field[(gz * py + gy) * px + gx] >= thr) return true;
    }
    return false;
  };

  const count = rawSurfels.length;
  const centers = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const colorsLinear = new Float32Array(count * 3);
  const hasColor = new Uint8Array(count);

  const uvOut = new Float64Array(3);
  const qTmp = new THREE.Quaternion();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const nVec = new THREE.Vector3();
  const obsR = new Float32Array(views.length);
  const obsG = new Float32Array(views.length);
  const obsB = new Float32Array(views.length);
  const obsW = new Float32Array(views.length);
  const maxTangentScale = subsampleStride > 1.2 || nx < 72 ? 0.0014 : 0.0007;

  for (let i = 0; i < count; i++) {
    const s = rawSurfels[i];
    const i3 = i * 3;
    const i4 = i * 4;
    centers[i3] = s.x;
    centers[i3 + 1] = s.y;
    centers[i3 + 2] = s.z;

    const tS = clamp(s.spacing * 0.68, 0.00038, maxTangentScale);
    const nS = clamp(tS * 0.45, 0.00018, 0.00055);
    scales[i3] = tS;
    scales[i3 + 1] = tS;
    scales[i3 + 2] = nS;

    nVec.set(s.nx, s.ny, s.nz).normalize();
    qTmp.setFromUnitVectors(zAxis, nVec);
    rotations[i4] = qTmp.x;
    rotations[i4 + 1] = qTmp.y;
    rotations[i4 + 2] = qTmp.z;
    rotations[i4 + 3] = qTmp.w;
    opacities[i] = 0.96;

    let obsCnt = 0;
    const sampleViews = (minAlign: number) => {
      obsCnt = 0;
      for (let vi = 0; vi < views.length; vi++) {
        const p = projectors[vi];
        projectFastInto(p, s.x, s.y, s.z, uvOut);
        const u = uvOut[0];
        const v = uvOut[1];
        const zCam = uvOut[2];
        if (zCam <= 0.03 || u < 1 || u >= p.width - 2 || v < 1 || v >= p.height - 2) continue;

        const pxI = Math.round(u);
        const pyI = Math.round(v);
        const mIdx = pyI * p.width + pxI;
        if (masks[vi][mIdx] === 0) continue;

        const toX = p.camX - s.x;
        const toY = p.camY - s.y;
        const toZ = p.camZ - s.z;
        const dist = Math.hypot(toX, toY, toZ) || 1;
        const ux = toX / dist;
        const uy = toY / dist;
        const uz = toZ / dist;
        const align = s.nx * ux + s.ny * uy + s.nz * uz;
        if (align <= minAlign) continue;
        if (isOccluded(s.x, s.y, s.z, ux, uy, uz, dist)) continue;

        const dm = views[vi].depthMap;
        if (dm && dm.length === p.width * p.height) {
          const obsZ = dm[mIdx];
          if (obsZ > 0.04 && zCam > obsZ + Math.max(0.012, voxelPitch * 3.5)) continue;
        }

        const [lr, lg, lb, sr, sg, sb] = sampleBilinearLinearAndSrgb(
          normRgbas[vi],
          p.width,
          p.height,
          u,
          v,
        );
        let interiorW = eroded1[vi][mIdx] ? 1.0 : 0.08;
        if (paperRgb && s.z > volume.baseZM + 0.006 && !eroded1[vi][mIdx]) {
          if (colorChromaDiff(sr, sg, sb, paperRgb[0], paperRgb[1], paperRgb[2]) < 45) {
            interiorW *= 0.02;
          }
        }
        const aW = Math.pow(Math.max(0.08, align + (minAlign < 0 ? 0.35 : 0)), 4);
        const w = (aW * interiorW) / (dist * dist);
        obsR[obsCnt] = lr;
        obsG[obsCnt] = lg;
        obsB[obsCnt] = lb;
        obsW[obsCnt] = w;
        obsCnt++;
      }
    };

    sampleViews(0.08);
    if (obsCnt === 0) {
      sampleViews(-0.28);
    }

    if (obsCnt > 0) {
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let wSum = 0;
      for (let j = 0; j < obsCnt; j++) {
        rSum += obsR[j] * obsW[j];
        gSum += obsG[j] * obsW[j];
        bSum += obsB[j] * obsW[j];
        wSum += obsW[j];
      }
      const rm = rSum / wSum;
      const gm = gSum / wSum;
      const bm = bSum / wSum;
      let r2 = 0;
      let g2 = 0;
      let b2 = 0;
      let w2 = 0;
      for (let j = 0; j < obsCnt; j++) {
        const d = Math.hypot(obsR[j] - rm, obsG[j] - gm, obsB[j] - bm);
        const rw = obsW[j] / (1 + (d / 0.12) ** 2);
        r2 += obsR[j] * rw;
        g2 += obsG[j] * rw;
        b2 += obsB[j] * rw;
        w2 += rw;
      }
      colorsLinear[i3] = clamp(r2 / w2, 0, 1);
      colorsLinear[i3 + 1] = clamp(g2 / w2, 0, 1);
      colorsLinear[i3 + 2] = clamp(b2 / w2, 0, 1);
      hasColor[i] = 1;
    }
  }

  // 3. Spatial nearest-neighbor color propagation for completely occluded crevices / base underside.
  const searchStep = Math.max(1, Math.floor(count / 2400));
  for (let i = 0; i < count; i++) {
    if (hasColor[i]) continue;
    const x = centers[i * 3];
    const y = centers[i * 3 + 1];
    const z = centers[i * 3 + 2];
    let bestD2 = Infinity;
    let bestJ = -1;
    for (let j = 0; j < count; j += searchStep) {
      if (!hasColor[j]) continue;
      const dxC = centers[j * 3] - x;
      const dyC = centers[j * 3 + 1] - y;
      const dzC = (centers[j * 3 + 2] - z) * 1.4;
      const d2 = dxC * dxC + dyC * dyC + dzC * dzC;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestJ = j;
      }
    }
    if (bestJ >= 0) {
      const ao = z < volume.baseZM + 0.0025 ? 0.85 : 0.72;
      colorsLinear[i * 3] = colorsLinear[bestJ * 3] * ao;
      colorsLinear[i * 3 + 1] = colorsLinear[bestJ * 3 + 1] * ao;
      colorsLinear[i * 3 + 2] = colorsLinear[bestJ * 3 + 2] * ao;
    } else {
      colorsLinear[i * 3] = 0.16;
      colorsLinear[i * 3 + 1] = 0.15;
      colorsLinear[i * 3 + 2] = 0.14;
    }
  }

  // 4. Center XY at 0 and ground Zmin at 0 for tabletop placement.
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = centers[i * 3];
    const y = centers[i * 3 + 1];
    const z = centers[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const cxObj = 0.5 * (minX + maxX);
  const cyObj = 0.5 * (minY + maxY);
  for (let i = 0; i < count; i++) {
    centers[i * 3] -= cxObj;
    centers[i * 3 + 1] -= cyObj;
    centers[i * 3 + 2] -= minZ;
  }

  return {
    count,
    centers,
    scales,
    rotations,
    opacities,
    colorsLinear,
    sizeM: [
      Math.max(0.004, maxX - minX),
      Math.max(0.004, maxY - minY),
      Math.max(0.004, maxZ - minZ),
    ],
  };
}

export async function exportGaussianSplatToGlb(
  splatData: GaussianSplatModelData,
  name = 'scanned-splat',
): Promise<{ glbBuffer: ArrayBuffer; supportPlanes: ReturnType<typeof extractSupportPlanesFromSplatData> }> {
  const glbBuffer = encodeGaussianSplatGlb(splatData, name);
  const supportPlanes = extractSupportPlanesFromSplatData(splatData, 'splat');
  return { glbBuffer, supportPlanes };
}
