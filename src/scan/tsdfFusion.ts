import { getCameraCenterInBoard } from '../vision/pnpSolver';
import type { OrbitScanView, ScanVolume } from './orbitScanner';

export interface FastViewProjector {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  k1: number;
  k2: number;
  hasDistortion: boolean;
  r0: number; r1: number; r2: number; t0: number;
  r3: number; r4: number; r5: number; t1: number;
  r6: number; r7: number; r8: number; t2: number;
  camX: number;
  camY: number;
  camZ: number;
  poseQuality: number;
}

export interface GridSpec {
  nx: number;
  ny: number;
  nz: number;
  px: number;
  py: number;
  pz: number;
  dx: number;
  dy: number;
  dz: number;
  xStart: number;
  yStart: number;
  zStart: number;
}

export interface VolumetricCarveResult {
  field: Float32Array;
  rawField: Float32Array;
  occupiedVoxels: number;
  effectiveThreshold: number;
  mode: 'tsdf' | 'photometric-vh' | 'visual-hull';
  carvedConcavityVoxels: number;
}

export function buildFastViewProjectors(views: readonly OrbitScanView[]): FastViewProjector[] {
  return views.map((v) => {
    const { R, t } = v.pose;
    const K = v.intrinsics as OrbitScanView['intrinsics'] & { k1?: number; k2?: number };
    const k1 = Number.isFinite(K.k1) ? K.k1! : 0;
    const k2 = Number.isFinite(K.k2) ? K.k2! : 0;
    const cam = getCameraCenterInBoard(v.pose);
    const err = Number.isFinite(v.pose.reprojErrorPx) ? v.pose.reprojErrorPx : 0.5;
    return {
      width: v.width,
      height: v.height,
      fx: K.fx,
      fy: K.fy,
      cx: K.cx,
      cy: K.cy,
      k1,
      k2,
      hasDistortion: Math.abs(k1) > 1e-8 || Math.abs(k2) > 1e-8,
      r0: R[0], r1: R[1], r2: R[2], t0: t[0],
      r3: R[3], r4: R[4], r5: R[5], t1: t[1],
      r6: R[6], r7: R[7], r8: R[8], t2: t[2],
      camX: cam[0],
      camY: cam[1],
      camZ: cam[2],
      poseQuality: 1 / (1 + (err / 0.75) ** 2),
    };
  });
}

/** Alloc-free projection helper matching `projectBoardPoint` (with optional k1/k2 radial distortion). */
export function projectFastInto(
  p: FastViewProjector,
  wx: number,
  wy: number,
  wz: number,
  out: Float64Array,
): boolean {
  const zCam = p.r6 * wx + p.r7 * wy + p.r8 * wz + p.t2;
  if (zCam <= 0.03) return false;
  const xCam = p.r0 * wx + p.r1 * wy + p.r2 * wz + p.t0;
  const yCam = p.r3 * wx + p.r4 * wy + p.r5 * wz + p.t1;
  let xn = xCam / zCam;
  let yn = yCam / zCam;
  if (p.hasDistortion) {
    const r2 = xn * xn + yn * yn;
    const radial = 1 + p.k1 * r2 + p.k2 * r2 * r2;
    xn *= radial;
    yn *= radial;
  }
  out[0] = p.fx * xn + p.cx;
  out[1] = p.fy * yn + p.cy;
  out[2] = zCam;
  return true;
}

export function keepLargestConnectedComponent3DField(
  field: Float32Array,
  px: number,
  py: number,
  pz: number,
  threshold: number,
): number {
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

      if (ix > 0) {
        const nb = cur - 1;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
      if (ix + 1 < px) {
        const nb = cur + 1;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
      if (iy > 0) {
        const nb = cur - px;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
      if (iy + 1 < py) {
        const nb = cur + px;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
      if (iz > 0) {
        const nb = cur - slice;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
      if (iz + 1 < pz) {
        const nb = cur + slice;
        if (labels[nb] === 0 && field[nb] >= threshold) { labels[nb] = lbl; queue[tail++] = nb; }
      }
    }

    if (tail > bestSize) {
      bestSize = tail;
      bestLabel = lbl;
    }
  }

  let kept = 0;
  for (let i = 0; i < total; i++) {
    if (labels[i] !== bestLabel) {
      field[i] = 0;
    } else if (field[i] >= threshold) {
      kept++;
    }
  }
  return kept;
}

/**
 * Computes a soft-alpha or binary Visual Hull occupancy field using zero-allocation projection
 * and early-exit miss culling (scales cleanly from 4 to 36+ views).
 */
export function computeVisualHullField(
  views: readonly OrbitScanView[],
  projectors: readonly FastViewProjector[],
  masks: readonly Uint8Array[],
  volume: ScanVolume,
  grid: GridSpec,
  consensusThreshold: number,
  useViewAlphaMasks = true,
): { rawField: Float32Array; field: Float32Array; occupiedVoxels: number; effectiveThreshold: number } {
  const { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart } = grid;
  const total = px * py * pz;
  const rawField = new Float32Array(total);
  const field = new Float32Array(total);

  const alphas = views.map((v) =>
    useViewAlphaMasks && v.alphaMask && v.alphaMask.length === v.width * v.height ? v.alphaMask : null,
  );
  const minSeen = Math.min(4, views.length);
  const minCandidateThresh = Math.min(consensusThreshold, 0.7);
  const maxAllowedMissTotal = Math.floor(views.length * (1 - minCandidateThresh)) + 1;
  const r2Lim = volume.radiusM * volume.radiusM * 1.05;
  const tmpProj = new Float64Array(3);
  const slice = px * py;

  const runVisualHullPass = (useAlpha: boolean): {
    occupiedVoxels: number;
    effectiveThreshold: number;
  } => {
    rawField.fill(0);
    for (let iz = 0; iz < nz; iz++) {
      const wz = zStart + (iz + 0.5) * dz;
      const zOff = (iz + 1) * slice;
      for (let iy = 0; iy < ny; iy++) {
        const wy = yStart + (iy + 0.5) * dy;
        const relY = wy - volume.centerYM;
        const yOff = zOff + (iy + 1) * px;
        for (let ix = 0; ix < nx; ix++) {
          const wx = xStart + (ix + 0.5) * dx;
          const relX = wx - volume.centerXM;
          if (relX * relX + relY * relY > r2Lim) continue;

          let seen = 0;
          let hitSum = 0;
          let missSum = 0;
          let aborted = false;

          for (let k = 0; k < views.length; k++) {
            const p = projectors[k];
            if (!projectFastInto(p, wx, wy, wz, tmpProj)) continue;
            const u = Math.round(tmpProj[0]);
            const vp = Math.round(tmpProj[1]);
            if (u < 0 || u >= p.width || vp < 0 || vp >= p.height) continue;

            seen++;
            const mIdx = vp * p.width + u;
            const aBuf = useAlpha ? alphas[k] : null;
            const fgVal = aBuf ? aBuf[mIdx] : masks[k][mIdx] > 0 ? 1 : 0;
            hitSum += fgVal;
            missSum += 1 - fgVal;

            // Early-exit: if total misses already guarantee score < minCandidateThresh even if all
            // remaining views hit 1.0, skip evaluating remaining views for this air voxel.
            if (missSum > maxAllowedMissTotal && seen >= minSeen) {
              aborted = true;
              break;
            }
          }

          if (!aborted && seen >= minSeen) {
            rawField[yOff + ix + 1] = hitSum / seen;
          }
        }
      }
    }

    let effectiveThreshold = consensusThreshold;
    let occupiedVoxels = 0;
    for (const candThresh of [consensusThreshold, Math.min(consensusThreshold, 0.78), 0.7]) {
      field.fill(0);
      for (let i = 0; i < total; i++) {
        if (rawField[i] >= candThresh) field[i] = rawField[i];
      }
      occupiedVoxels = keepLargestConnectedComponent3DField(field, px, py, pz, candThresh);
      effectiveThreshold = candThresh;
      if (occupiedVoxels >= 14) break;
    }
    return { occupiedVoxels, effectiveThreshold };
  };

  const hasAnyAlpha = alphas.some((a) => a !== null);
  let passResult = runVisualHullPass(hasAnyAlpha);
  // If neural/soft alpha masks wiped out the miniature silhouette, fall back to binary parallax masks.
  if (hasAnyAlpha && passResult.occupiedVoxels < 14) {
    passResult = runVisualHullPass(false);
  }

  return {
    rawField,
    field,
    occupiedVoxels: passResult.occupiedVoxels,
    effectiveThreshold: passResult.effectiveThreshold,
  };
}

function sampleMetricDepth(depthMap: Float32Array, width: number, height: number, u: number, v: number): number {
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  if (x0 >= 0 && x0 + 1 < width && y0 >= 0 && y0 + 1 < height) {
    const d00 = depthMap[y0 * width + x0];
    const d10 = depthMap[y0 * width + x0 + 1];
    const d01 = depthMap[(y0 + 1) * width + x0];
    const d11 = depthMap[(y0 + 1) * width + x0 + 1];
    if (d00 > 0.04 && d10 > 0.04 && d01 > 0.04 && d11 > 0.04) {
      const fx = u - x0;
      const fy = v - y0;
      return (d00 * (1 - fx) + d10 * fx) * (1 - fy) + (d01 * (1 - fx) + d11 * fx) * fy;
    }
  }
  const rx = Math.max(0, Math.min(width - 1, Math.round(u)));
  const ry = Math.max(0, Math.min(height - 1, Math.round(v)));
  return depthMap[ry * width + rx];
}

/**
 * Weighted Volumetric TSDF Fusion (Curless & Levoy 1996 / KinectFusion style) gated by
 * the Visual Hull so background wall/table depth never leaks in while concave surfaces carve cleanly.
 */
export function fuseDepthMapsToTsdf(
  views: readonly OrbitScanView[],
  projectors: readonly FastViewProjector[],
  masks: readonly Uint8Array[],
  volume: ScanVolume,
  grid: GridSpec,
  consensusThreshold: number,
  useViewAlphaMasks = true,
): VolumetricCarveResult {
  const vh = computeVisualHullField(views, projectors, masks, volume, grid, consensusThreshold, useViewAlphaMasks);
  if (vh.occupiedVoxels < 10) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  const depthIndices: number[] = [];
  for (let k = 0; k < views.length; k++) {
    const dm = views[k].depthMap;
    if (dm && dm.length === views[k].width * views[k].height) {
      depthIndices.push(k);
    }
  }
  if (depthIndices.length < 3) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  const { nx, ny, nz, px, py, pz, dx, dy, dz, xStart, yStart, zStart } = grid;
  const slice = px * py;
  const truncDist = Math.max(0.005, 2.8 * Math.max(dx, dy, dz));
  const tmpProj = new Float64Array(3);
  const alphas = views.map((v) =>
    useViewAlphaMasks && v.alphaMask && v.alphaMask.length === v.width * v.height ? v.alphaMask : null,
  );

  const fusedField = new Float32Array(vh.field.length);
  const gateThresh = vh.effectiveThreshold;
  let carvedCount = 0;

  for (let iz = 0; iz < nz; iz++) {
    const wz = zStart + (iz + 0.5) * dz;
    const zOff = (iz + 1) * slice;
    for (let iy = 0; iy < ny; iy++) {
      const wy = yStart + (iy + 0.5) * dy;
      const yOff = zOff + (iy + 1) * px;
      for (let ix = 0; ix < nx; ix++) {
        const idx = yOff + ix + 1;
        const vhVal = vh.field[idx];
        if (vhVal < gateThresh) continue;

        const wx = xStart + (ix + 0.5) * dx;
        let tsdfSum = 0;
        let weightSum = 0;
        let behindCount = 0;

        for (let di = 0; di < depthIndices.length; di++) {
          const k = depthIndices[di];
          const p = projectors[k];
          if (!projectFastInto(p, wx, wy, wz, tmpProj)) continue;
          const u = tmpProj[0];
          const vp = tmpProj[1];
          const zCam = tmpProj[2];
          const ru = Math.round(u);
          const rv = Math.round(vp);
          if (ru < 0 || ru >= p.width || rv < 0 || rv >= p.height) continue;

          const mIdx = rv * p.width + ru;
          const fgAlpha = alphas[k] ? alphas[k]![mIdx] : masks[k][mIdx] > 0 ? 1 : 0;

          if (fgAlpha < 0.25) {
            const w = p.poseQuality * 0.45;
            tsdfSum += w * 1.0;
            weightSum += w;
            continue;
          }

          const dMeas = sampleMetricDepth(views[k].depthMap!, p.width, p.height, u, vp);
          if (dMeas <= 0.04) continue;

          const sdf = dMeas - zCam;
          if (sdf >= -truncDist) {
            const tsdf = Math.max(-1, Math.min(1, sdf / truncDist));
            const w = (p.poseQuality * (0.4 + 0.6 * fgAlpha)) / (1 + zCam * 1.5);
            tsdfSum += w * tsdf;
            weightSum += w;
          } else {
            behindCount++;
          }
        }

        if (weightSum > 1e-5) {
          const tsdf = tsdfSum / weightSum;
          // Map tsdf = 0 cleanly onto Surface Nets iso = 0.52.
          const occ = Math.max(0, Math.min(1, 0.52 - 0.48 * tsdf));
          if (occ < 0.52) carvedCount++;
          fusedField[idx] = occ;
        } else if (behindCount > 0) {
          fusedField[idx] = Math.max(0.82, vhVal);
        } else {
          fusedField[idx] = vhVal;
        }
      }
    }
  }

  const kept = keepLargestConnectedComponent3DField(fusedField, px, py, pz, 0.52);
  if (kept < Math.max(14, vh.occupiedVoxels * 0.25)) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  return {
    field: fusedField,
    rawField: vh.rawField,
    occupiedVoxels: kept,
    effectiveThreshold: 0.52,
    mode: 'tsdf',
    carvedConcavityVoxels: carvedCount,
  };
}

/**
 * Multi-View Photometric Consistency Space Carving (Kutulakos & Seitz 2000) when depth maps are absent:
 * peels exposed surface voxels inside the Visual Hull whose unoccluded camera projections exhibit
 * genuine color dispersion / patch ZNCC disagreement (carving arches, hollow cloaks, recessed chests)
 * while preserving uniform untextured solids and thin silhouette limbs.
 */
export function carvePhotometricConcavities(
  vh: { rawField: Float32Array; field: Float32Array; occupiedVoxels: number; effectiveThreshold: number },
  views: readonly OrbitScanView[],
  projectors: readonly FastViewProjector[],
  masks: readonly Uint8Array[],
  normRgbas: readonly Uint8ClampedArray[],
  grid: GridSpec,
  maxPeelPasses = 4,
  useViewAlphaMasks = true,
): VolumetricCarveResult {
  if (views.length < 4 || vh.occupiedVoxels < 28) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  const { px, py, pz, dx, dy, dz, xStart, yStart, zStart } = grid;
  const slice = px * py;
  const thresh = vh.effectiveThreshold;
  const field = new Float32Array(vh.field);

  // Erode foreground masks by 1 px so silhouette boundary anti-aliasing never causes false disagreement.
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
    useViewAlphaMasks && v.alphaMask && v.alphaMask.length === v.width * v.height ? v.alphaMask : null,
  );

  const stepDist = Math.min(dx, dy, dz) * 1.3;
  const maxBoxDiag = Math.hypot(px * dx, py * dy, pz * dz);
  const originX = xStart - dx;
  const originY = yStart - dy;
  const originZ = zStart - dz;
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
    const maxMarch = Math.min(dist - stepDist * 1.8, maxBoxDiag);
    for (let s = stepDist * 1.65; s < maxMarch; s += stepDist) {
      const gx = Math.floor((vx + ux * s - originX) / dx);
      const gy = Math.floor((vy + uy * s - originY) / dy);
      const gz = Math.floor((vz + uz * s - originZ) / dz);
      if (gx < 0 || gx >= px || gy < 0 || gy >= py || gz < 0 || gz >= pz) return false;
      if (field[(gz * py + gy) * px + gx] >= thresh) return true;
    }
    return false;
  };

  const isBoundaryVoxel = (idx: number): boolean => {
    return (
      field[idx - 1] < thresh ||
      field[idx + 1] < thresh ||
      field[idx - px] < thresh ||
      field[idx + px] < thresh ||
      field[idx - slice] < thresh ||
      field[idx + slice] < thresh
    );
  };

  // Seed initial boundary queue (keep iz >= 3 to preserve base floor contact).
  let frontier: number[] = [];
  const inFrontier = new Uint8Array(field.length);
  for (let iz = 3; iz < pz - 2; iz++) {
    for (let iy = 1; iy < py - 1; iy++) {
      const rowBase = iz * slice + iy * px;
      for (let ix = 1; ix < px - 1; ix++) {
        const idx = rowBase + ix;
        if (field[idx] >= thresh && isBoundaryVoxel(idx)) {
          frontier.push(idx);
          inFrontier[idx] = 1;
        }
      }
    }
  }

  const rVals = new Float32Array(views.length);
  const gVals = new Float32Array(views.length);
  const bVals = new Float32Array(views.length);
  const rSort = new Float32Array(views.length);
  const gSort = new Float32Array(views.length);
  const bSort = new Float32Array(views.length);
  const patchLum = new Float32Array(views.length * 9);
  const patchStd = new Float32Array(views.length);
  let totalCarved = 0;
  const minKeepVoxels = Math.max(16, Math.floor(vh.occupiedVoxels * 0.4));

  for (let pass = 0; pass < maxPeelPasses && frontier.length > 0; pass++) {
    const toCarve: number[] = [];

    for (let fi = 0; fi < frontier.length; fi++) {
      const idx = frontier[fi];
      if (field[idx] < thresh) continue;

      const iz = (idx / slice) | 0;
      const rem = idx - iz * slice;
      const iy = (rem / px) | 0;
      const ix = rem - iy * px;
      if (iz < 3 || ix < 2 || ix >= px - 2 || iy < 2 || iy >= py - 2 || iz >= pz - 2) continue;

      // Require >= 4 occupied 6-neighbors or >= 11 occupied 26-neighbors so thin limbs/arms never sever.
      let occ26 = 0;
      for (let dz0 = -1; dz0 <= 1; dz0++) {
        for (let dy0 = -1; dy0 <= 1; dy0++) {
          const base = (iz + dz0) * slice + (iy + dy0) * px + ix;
          if (field[base - 1] >= thresh) occ26++;
          if (field[base] >= thresh) occ26++;
          if (field[base + 1] >= thresh) occ26++;
        }
      }
      if (occ26 < 12) continue;

      const wx = originX + (ix + 0.5) * dx;
      const wy = originY + (iy + 0.5) * dy;
      const wz = originZ + (iz + 0.5) * dz;

      // Outward surface normal from local occupancy gradient.
      const gnx = (field[idx - 1] >= thresh ? 1 : 0) - (field[idx + 1] >= thresh ? 1 : 0);
      const gny = (field[idx - px] >= thresh ? 1 : 0) - (field[idx + px] >= thresh ? 1 : 0);
      const gnz = (field[idx - slice] >= thresh ? 1 : 0) - (field[idx + slice] >= thresh ? 1 : 0);
      const gnLen = Math.hypot(gnx, gny, gnz);

      let bgUnoccluded = 0;
      let fgCount = 0;

      for (let k = 0; k < views.length; k++) {
        const p = projectors[k];
        const toX = p.camX - wx;
        const toY = p.camY - wy;
        const toZ = p.camZ - wz;
        const dist = Math.hypot(toX, toY, toZ) + 1e-9;
        const ux = toX / dist;
        const uy = toY / dist;
        const uz = toZ / dist;

        if (gnLen > 0.5 && (gnx * ux + gny * uy + gnz * uz) / gnLen < 0.05) continue;
        if (!projectFastInto(p, wx, wy, wz, tmpProj)) continue;
        const u = Math.round(tmpProj[0]);
        const vp = Math.round(tmpProj[1]);
        if (u < 2 || u >= p.width - 2 || vp < 2 || vp >= p.height - 2) continue;
        if (isOccluded(wx, wy, wz, ux, uy, uz, dist)) continue;

        const mIdx = vp * p.width + u;
        const aVal = alphas[k] ? alphas[k]![mIdx] : masks[k][mIdx] > 0 ? 1 : 0;
        if (aVal < 0.25) {
          bgUnoccluded++;
          continue;
        }
        if (erodedMasks[k][mIdx] === 0 && aVal < 0.72) continue;

        const rgba = normRgbas[k];
        const pIdx = mIdx * 4;
        rVals[fgCount] = rgba[pIdx] / 255;
        gVals[fgCount] = rgba[pIdx + 1] / 255;
        bVals[fgCount] = rgba[pIdx + 2] / 255;

        // Extract 3x3 luminance patch for ZNCC check.
        const pOff = fgCount * 9;
        let lSum = 0;
        let pi = 0;
        for (let oy = -1; oy <= 1; oy++) {
          const row = (vp + oy) * p.width;
          for (let ox = -1; ox <= 1; ox++) {
            const q = (row + u + ox) * 4;
            const lum = (0.299 * rgba[q] + 0.587 * rgba[q + 1] + 0.114 * rgba[q + 2]) / 255;
            patchLum[pOff + pi++] = lum;
            lSum += lum;
          }
        }
        const lMean = lSum / 9;
        let lVar = 0;
        for (let t = 0; t < 9; t++) {
          const d = patchLum[pOff + t] - lMean;
          patchLum[pOff + t] = d;
          lVar += d * d;
        }
        patchStd[fgCount] = Math.sqrt(lVar / 9);
        fgCount++;
      }

      // 1. Arch / through-pocket check: unoccluded cameras see background behind this voxel.
      if (bgUnoccluded >= 2 && bgUnoccluded + fgCount >= 3) {
        toCarve.push(idx);
        continue;
      }

      // 2. Blind concavity check: >= 3 unoccluded interior foreground cameras strongly disagree on color/texture.
      if (fgCount < 3) continue;

      for (let i = 0; i < fgCount; i++) {
        rSort[i] = rVals[i];
        gSort[i] = gVals[i];
        bSort[i] = bVals[i];
      }
      rSort.subarray(0, fgCount).sort();
      gSort.subarray(0, fgCount).sort();
      bSort.subarray(0, fgCount).sort();
      const mid = fgCount >> 1;
      const mr = rSort[mid];
      const mg = gSort[mid];
      const mb = bSort[mid];

      let distSum = 0;
      let maxDist = 0;
      for (let i = 0; i < fgCount; i++) {
        const d = Math.hypot(rVals[i] - mr, gVals[i] - mg, bVals[i] - mb);
        distSum += d;
        if (d > maxDist) maxDist = d;
      }
      const meanDispersion = distSum / fgCount;

      let znccSum = 0;
      let znccPairs = 0;
      for (let a = 0; a < fgCount; a++) {
        if (patchStd[a] < 0.035) continue;
        for (let b = a + 1; b < fgCount; b++) {
          if (patchStd[b] < 0.035) continue;
          let dot = 0;
          for (let t = 0; t < 9; t++) {
            dot += patchLum[a * 9 + t] * patchLum[b * 9 + t];
          }
          znccSum += dot / (9 * patchStd[a] * patchStd[b] + 1e-8);
          znccPairs++;
        }
      }
      const meanZncc = znccPairs > 0 ? znccSum / znccPairs : 1.0;

      const highColorDisagreement = meanDispersion > 0.24 && maxDist > 0.34;
      const textureDisagreement = znccPairs >= 2 && meanZncc < 0.16 && meanDispersion > 0.13;
      if (highColorDisagreement || textureDisagreement) {
        toCarve.push(idx);
      }
    }

    if (toCarve.length === 0) break;
    if (vh.occupiedVoxels - (totalCarved + toCarve.length) < minKeepVoxels) break;

    const nextFrontier: number[] = [];
    for (let i = 0; i < toCarve.length; i++) {
      const idx = toCarve[i];
      field[idx] = 0;
      totalCarved++;
      for (const nb of [idx - 1, idx + 1, idx - px, idx + px, idx - slice, idx + slice]) {
        if (field[nb] >= thresh && inFrontier[nb] === 0) {
          inFrontier[nb] = 1;
          nextFrontier.push(nb);
        }
      }
    }
    frontier = nextFrontier;
  }

  if (totalCarved === 0) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  const kept = keepLargestConnectedComponent3DField(field, px, py, pz, thresh);
  if (kept < minKeepVoxels) {
    return { ...vh, mode: 'visual-hull', carvedConcavityVoxels: 0 };
  }

  return {
    field,
    rawField: vh.rawField,
    occupiedVoxels: kept,
    effectiveThreshold: thresh,
    mode: 'photometric-vh',
    carvedConcavityVoxels: totalCarved,
  };
}
