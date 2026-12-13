import { BoardCameraPose, CameraIntrinsics, UnitAssetMeta } from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';
import { isPixelOccludedByTerrain, TerrainBoxPrimitive } from './terrainBaseline';

export interface RenderCompareFrame {
  width: number;
  height: number;
  mask: Uint8Array;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  terrainDepthM?: Float32Array;
}

export interface SilhouetteRenderInput {
  xM: number;
  yM: number;
  zM: number;
  yawRad: number;
  frameIndex: number;
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  width: number;
  height: number;
}

/**
 * Optional callback (e.g., from Three.js offscreen renderer) that renders the unit's
 * foreground silhouette (`> 0` = unit pixel) for candidate `(xM, yM, zM, yawRad)`.
 */
export type RenderSilhouetteCallback = (input: SilhouetteRenderInput) => Uint8Array | null;

export interface RenderCompareOptions {
  initialX: number;
  initialY: number;
  zM: number;
  initialYawRad: number;
  widthM: number;
  depthM: number;
  heightM: number;
  silhouetteKind?: UnitAssetMeta['silhouette'];
  renderSilhouette?: RenderSilhouetteCallback;
  /** Maximum XY translation radius from initial pose in meters (default 0.024 m). */
  maxShiftM?: number;
  /** Maximum yaw deviation from initialYawRad in radians (default pi/3; pass pi for full 360). */
  maxYawDeltaRad?: number;
  /** Maximum diverse frames to evaluate per refinement step (default 4). */
  maxFrames?: number;
}

export interface RenderCompareResult {
  xM: number;
  yM: number;
  yawRad: number;
  iouScore: number;
  chamferScore: number;
  combinedScore: number;
  iterations: number;
}

interface FrameRoiCache {
  frameIndex: number;
  frame: RenderCompareFrame;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  rw: number;
  rh: number;
  edgeDist: Float32Array;
  sigmaPx: number;
}

/**
 * Computes a fast 2-pass Chamfer `(1, sqrt(2))` distance transform (in pixels) to the nearest
 * boundary edge pixel of `mask` inside `roi`.
 */
export function computeChamferDistanceTransform(
  mask: Uint8Array,
  width: number,
  height: number,
  roi?: { x0: number; y0: number; x1: number; y1: number },
): Float32Array {
  const x0 = Math.max(0, roi ? roi.x0 : 0);
  const y0 = Math.max(0, roi ? roi.y0 : 0);
  const x1 = Math.min(width - 1, roi ? roi.x1 : width - 1);
  const y1 = Math.min(height - 1, roi ? roi.y1 : height - 1);
  const rw = Math.max(1, x1 - x0 + 1);
  const rh = Math.max(1, y1 - y0 + 1);
  const dist = new Float32Array(rw * rh);
  const INF = 1e4;
  dist.fill(INF);

  let anyEdge = false;
  for (let ly = 0; ly < rh; ly++) {
    const y = y0 + ly;
    const row = y * width;
    const rRow = ly * rw;
    for (let lx = 0; lx < rw; lx++) {
      const x = x0 + lx;
      const idx = row + x;
      if (mask[idx] === 0) continue;
      const isEdge =
        x === 0 ||
        x === width - 1 ||
        y === 0 ||
        y === height - 1 ||
        mask[idx - 1] === 0 ||
        mask[idx + 1] === 0 ||
        mask[idx - width] === 0 ||
        mask[idx + width] === 0;
      if (isEdge) {
        dist[rRow + lx] = 0;
        anyEdge = true;
      }
    }
  }

  if (!anyEdge) return dist;

  const diag = 1.41421356;
  // Forward pass
  for (let ly = 0; ly < rh; ly++) {
    const rRow = ly * rw;
    for (let lx = 0; lx < rw; lx++) {
      const idx = rRow + lx;
      let d = dist[idx];
      if (lx > 0) d = Math.min(d, dist[idx - 1] + 1);
      if (ly > 0) {
        d = Math.min(d, dist[idx - rw] + 1);
        if (lx > 0) d = Math.min(d, dist[idx - rw - 1] + diag);
        if (lx < rw - 1) d = Math.min(d, dist[idx - rw + 1] + diag);
      }
      dist[idx] = d;
    }
  }
  // Backward pass
  for (let ly = rh - 1; ly >= 0; ly--) {
    const rRow = ly * rw;
    for (let lx = rw - 1; lx >= 0; lx--) {
      const idx = rRow + lx;
      let d = dist[idx];
      if (lx < rw - 1) d = Math.min(d, dist[idx + 1] + 1);
      if (ly < rh - 1) {
        d = Math.min(d, dist[idx + rw] + 1);
        if (lx > 0) d = Math.min(d, dist[idx + rw - 1] + diag);
        if (lx < rw - 1) d = Math.min(d, dist[idx + rw + 1] + diag);
      }
      dist[idx] = d;
    }
  }

  return dist;
}

/**
 * Pure-TS 3D procedural silhouette projector fallback when no Three.js silhouette render callback is passed.
 * Projects oriented 3D parts (base, torso/hull, weapon/barrel along `+X`) via exact ray-OBB intersection.
 */
export function projectProceduralUnitSilhouette(
  input: SilhouetteRenderInput,
  widthM: number,
  depthM: number,
  heightM: number,
  silhouetteKind: UnitAssetMeta['silhouette'] = 'marine',
): { roi: { x0: number; y0: number; x1: number; y1: number }; mask: Uint8Array } | null {
  const boxes = buildUnitLocalBoxes(widthM, depthM, heightM, silhouetteKind, input.xM, input.yM, input.zM, input.yawRad);
  if (boxes.length === 0) return null;

  const { pose, intrinsics, width, height } = input;
  let minU = width;
  let maxU = -1;
  let minV = height;
  let maxV = -1;
  let anyInFront = false;

  for (const box of boxes) {
    for (let sx = -1; sx <= 1; sx += 2) {
      for (let sy = -1; sy <= 1; sy += 2) {
        for (let sz = -1; sz <= 1; sz += 2) {
          const lx = sx * box.hx;
          const ly = sy * box.hy;
          const wx = box.cx + lx * box.cosYaw - ly * box.sinYaw;
          const wy = box.cy + lx * box.sinYaw + ly * box.cosYaw;
          const wz = box.cz + sz * box.hz;
          const p = projectBoardPoint(pose, intrinsics, [wx, wy, wz]);
          if (p.zCam <= 0.04) continue;
          anyInFront = true;
          if (p.u < minU) minU = p.u;
          if (p.u > maxU) maxU = p.u;
          if (p.v < minV) minV = p.v;
          if (p.v > maxV) maxV = p.v;
        }
      }
    }
  }

  if (!anyInFront) return null;
  const x0 = Math.max(0, Math.floor(minU));
  const x1 = Math.min(width - 1, Math.ceil(maxU));
  const y0 = Math.max(0, Math.floor(minV));
  const y1 = Math.min(height - 1, Math.ceil(maxV));
  if (x1 < x0 || y1 < y0) return null;

  const rw = x1 - x0 + 1;
  const rh = y1 - y0 + 1;
  const mask = new Uint8Array(rw * rh);

  const { R } = pose;
  const cam = getCameraCenterInBoard(pose);
  const invFx = 1 / Math.max(1e-6, intrinsics.fx);
  const invFy = 1 / Math.max(1e-6, intrinsics.fy);

  for (const box of boxes) {
    const relX = cam[0] - box.cx;
    const relY = cam[1] - box.cy;
    const origX = relX * box.cosYaw + relY * box.sinYaw;
    const origY = -relX * box.sinYaw + relY * box.cosYaw;
    const origZ = cam[2] - box.cz;

    const r0x = R[0] * box.cosYaw + R[1] * box.sinYaw;
    const r0y = -R[0] * box.sinYaw + R[1] * box.cosYaw;
    const r0z = R[2];
    const r1x = R[3] * box.cosYaw + R[4] * box.sinYaw;
    const r1y = -R[3] * box.sinYaw + R[4] * box.cosYaw;
    const r1z = R[5];
    const r2x = R[6] * box.cosYaw + R[7] * box.sinYaw;
    const r2y = -R[6] * box.sinYaw + R[7] * box.cosYaw;
    const r2z = R[8];

    const stepDx = r0x * invFx;
    const stepDy = r0y * invFx;
    const stepDz = r0z * invFx;

    for (let ly = 0; ly < rh; ly++) {
      const y = y0 + ly;
      const dCamY = (y + 0.5 - intrinsics.cy) * invFy;
      const dCamX0 = (x0 + 0.5 - intrinsics.cx) * invFx;
      let dx = r0x * dCamX0 + r1x * dCamY + r2x;
      let dy = r0y * dCamX0 + r1y * dCamY + r2y;
      let dz = r0z * dCamX0 + r1z * dCamY + r2z;
      const rRow = ly * rw;

      for (let lx = 0; lx < rw; lx++) {
        if (mask[rRow + lx] === 0 && rayIntersectsAabb(origX, origY, origZ, dx, dy, dz, box.hx, box.hy, box.hz)) {
          mask[rRow + lx] = 1;
        }
        dx += stepDx;
        dy += stepDy;
        dz += stepDz;
      }
    }
  }

  return { roi: { x0, y0, x1, y1 }, mask };
}

function rayIntersectsAabb(
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number,
  hx: number, hy: number, hz: number,
): boolean {
  let tMin = 0.04;
  let tMax = 10.0;

  if (Math.abs(dx) < 1e-8) {
    if (ox < -hx || ox > hx) return false;
  } else {
    const inv = 1 / dx;
    let t1 = (-hx - ox) * inv;
    let t2 = (hx - ox) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dy) < 1e-8) {
    if (oy < -hy || oy > hy) return false;
  } else {
    const inv = 1 / dy;
    let t1 = (-hy - oy) * inv;
    let t2 = (hy - oy) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dz) < 1e-8) {
    if (oz < -hz || oz > hz) return false;
  } else {
    const inv = 1 / dz;
    let t1 = (-hz - oz) * inv;
    let t2 = (hz - oz) * inv;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  return tMin <= tMax;
}

function buildUnitLocalBoxes(
  widthM: number,
  depthM: number,
  heightM: number,
  kind: UnitAssetMeta['silhouette'],
  xM: number,
  yM: number,
  zM: number,
  yawRad: number,
): TerrainBoxPrimitive[] {
  const cosYaw = Math.cos(yawRad);
  const sinYaw = Math.sin(yawRad);
  const boxes: TerrainBoxPrimitive[] = [];
  const add = (lx: number, ly: number, lz: number, bw: number, bd: number, bh: number) => {
    boxes.push({
      cx: xM + lx * cosYaw - ly * sinYaw,
      cy: yM + lx * sinYaw + ly * cosYaw,
      cz: zM + lz,
      hx: Math.max(0.002, bw * 0.5),
      hy: Math.max(0.002, bd * 0.5),
      hz: Math.max(0.002, bh * 0.5),
      cosYaw,
      sinYaw,
    });
  };

  const w = Math.max(0.018, widthM);
  const d = Math.max(0.018, depthM);
  const h = Math.max(0.02, heightM);

  // Base disc proxy
  add(0, 0, 0.002, w * 0.88, d * 0.88, 0.004);

  if (kind === 'tank') {
    add(0, 0, h * 0.26, w * 0.96, d * 0.9, h * 0.5);
    add(-w * 0.05, 0, h * 0.68, w * 0.48, d * 0.54, h * 0.34);
    add(w * 0.38, 0, h * 0.72, w * 0.52, d * 0.14, h * 0.14);
  } else if (kind === 'dreadnought') {
    const s = Math.min(w, d) * 0.72;
    add(0, 0, h * 0.64, s * 0.75, s * 0.9, h * 0.48);
    add(0, 0, h * 0.22, s * 0.45, s * 0.72, h * 0.42);
    add(s * 0.42, -s * 0.45, h * 0.62, s * 0.75, s * 0.22, h * 0.24);
  } else if (kind === 'monster') {
    const r = Math.min(w, d) * 0.64;
    add(0, 0, h * 0.46, r * 0.85, r * 0.65, h * 0.58);
    add(r * 0.35, 0, h * 0.8, r * 0.45, r * 0.42, h * 0.32);
  } else {
    // Infantry / marine / terminator / custom-glb proxy with +X facing protrusion
    const torsoW = Math.min(w, d) * (kind === 'terminator' ? 0.6 : 0.48);
    add(0, 0, h * 0.48, torsoW * 0.86, torsoW * 1.05, h * 0.82);
    add(-torsoW * 0.42, 0, h * 0.62, torsoW * 0.4, torsoW * 0.68, h * 0.32);
    add(torsoW * 0.58, -torsoW * 0.16, h * 0.58, torsoW * 0.95, torsoW * 0.24, h * 0.16);
  }

  return boxes;
}

/**
 * Optimizes continuous `(xM, yM, yawRad)` locally via Silhouette IoU + Chamfer edge alignment
 * against calibrated sweep foreground masks.
 */
export function refinePoseRenderAndCompare(
  frames: readonly RenderCompareFrame[],
  options: RenderCompareOptions,
): RenderCompareResult {
  const maxShiftM = options.maxShiftM ?? 0.024;
  const maxYawDeltaRad = options.maxYawDeltaRad ?? Math.PI / 3;
  const maxFrames = options.maxFrames ?? 4;

  const caches = selectAndCacheRoiFrames(frames, options, maxShiftM, maxFrames);
  if (caches.length === 0) {
    return {
      xM: options.initialX,
      yM: options.initialY,
      yawRad: wrapAngle2Pi(options.initialYawRad),
      iouScore: 0,
      chamferScore: 0,
      combinedScore: 0,
      iterations: 0,
    };
  }

  const evaluate = (x: number, y: number, yaw: number) => {
    let iouSum = 0;
    let chamferSum = 0;
    let used = 0;

    for (const c of caches) {
      let predRoi = c.frame.mask;
      let rx0 = c.x0;
      let ry0 = c.y0;
      let rx1 = c.x1;
      let ry1 = c.y1;
      let rw = c.rw;
      let rh = c.rh;
      let isFullFrame = true;

      if (options.renderSilhouette) {
        const rendered = options.renderSilhouette({
          xM: x,
          yM: y,
          zM: options.zM,
          yawRad: yaw,
          frameIndex: c.frameIndex,
          pose: c.frame.pose,
          intrinsics: c.frame.intrinsics,
          width: c.frame.width,
          height: c.frame.height,
        });
        if (!rendered) continue;
        predRoi = rendered;
      } else {
        const proj = projectProceduralUnitSilhouette(
          {
            xM: x,
            yM: y,
            zM: options.zM,
            yawRad: yaw,
            frameIndex: c.frameIndex,
            pose: c.frame.pose,
            intrinsics: c.frame.intrinsics,
            width: c.frame.width,
            height: c.frame.height,
          },
          options.widthM,
          options.depthM,
          options.heightM,
          options.silhouetteKind,
        );
        if (!proj) continue;
        predRoi = proj.mask;
        rx0 = proj.roi.x0;
        ry0 = proj.roi.y0;
        rx1 = proj.roi.x1;
        ry1 = proj.roi.y1;
        rw = rx1 - rx0 + 1;
        rh = ry1 - ry0 + 1;
        isFullFrame = false;
      }

      // Compute local ROI IoU and Chamfer edge alignment inside c's cached ROI
      let inter = 0;
      let union = 0;
      let edgeSum = 0;
      let edgeCnt = 0;
      const obs = c.frame.mask;
      const W = c.frame.width;

      for (let ly = 0; ly < c.rh; ly++) {
        const py = c.y0 + ly;
        const obsRow = py * W;
        const cRow = ly * c.rw;
        for (let lx = 0; lx < c.rw; lx++) {
          const px = c.x0 + lx;
          const oFg = obs[obsRow + px] > 0 ? 1 : 0;

          let pFg = 0;
          if (isFullFrame) {
            pFg = predRoi[obsRow + px] > 0 ? 1 : 0;
          } else if (px >= rx0 && px <= rx1 && py >= ry0 && py <= ry1) {
            pFg = predRoi[(py - ry0) * rw + (px - rx0)] > 0 ? 1 : 0;
          }

          if (oFg && pFg) inter++;
          if (oFg || pFg) union++;

          if (pFg) {
            let isPredEdge = false;
            if (isFullFrame) {
              isPredEdge =
                px === 0 || px === W - 1 || py === 0 || py === c.frame.height - 1 ||
                predRoi[obsRow + px - 1] === 0 || predRoi[obsRow + px + 1] === 0 ||
                predRoi[obsRow + px - W] === 0 || predRoi[obsRow + px + W] === 0;
            } else {
              const plx = px - rx0;
              const ply = py - ry0;
              isPredEdge =
                plx === 0 || plx === rw - 1 || ply === 0 || ply === rh - 1 ||
                predRoi[ply * rw + plx - 1] === 0 || predRoi[ply * rw + plx + 1] === 0 ||
                predRoi[(ply - 1) * rw + plx] === 0 || predRoi[(ply + 1) * rw + plx] === 0;
            }
            if (isPredEdge) {
              const d = c.edgeDist[cRow + lx];
              edgeSum += Math.exp(-d / c.sigmaPx);
              edgeCnt++;
            }
          }
        }
      }

      const iou = union > 0 ? inter / union : 0;
      const chamfer = edgeCnt > 0 ? edgeSum / edgeCnt : 0;
      iouSum += iou;
      chamferSum += chamfer;
      used++;
    }

    if (used === 0) {
      return { iou: 0, chamfer: 0, combined: 0 };
    }
    const iou = iouSum / used;
    const chamfer = chamferSum / used;
    return { iou, chamfer, combined: 0.65 * iou + 0.35 * chamfer };
  };

  let curX = options.initialX;
  let curY = options.initialY;
  let curYaw = wrapAngle2Pi(options.initialYawRad);
  let curEval = evaluate(curX, curY, curYaw);
  let iterations = 1;

  // Coarse yaw scan if search window is wide
  if (maxYawDeltaRad >= 0.35) {
    const yawSteps = maxYawDeltaRad >= Math.PI * 0.9 ? 8 : 5;
    let bestYaw = curYaw;
    let bestEval = curEval;
    for (let k = 0; k < yawSteps; k++) {
      const delta =
        maxYawDeltaRad >= Math.PI * 0.9
          ? (2 * Math.PI * k) / yawSteps
          : -maxYawDeltaRad + (2 * maxYawDeltaRad * k) / Math.max(1, yawSteps - 1);
      const candYaw = wrapAngle2Pi(options.initialYawRad + delta);
      const ev = evaluate(curX, curY, candYaw);
      iterations++;
      if (ev.combined > bestEval.combined) {
        bestEval = ev;
        bestYaw = candYaw;
      }
    }
    curYaw = bestYaw;
    curEval = bestEval;
  }

  // Multi-scale coordinate descent on continuous (x, y, yaw)
  const schedule: [number, number][] = [
    [0.008, 0.24],
    [0.004, 0.12],
    [0.002, 0.05],
    [0.001, 0.02],
  ];

  const clampShift = (nx: number, ny: number): [number, number] => {
    const dx = nx - options.initialX;
    const dy = ny - options.initialY;
    const d = Math.hypot(dx, dy);
    if (d <= maxShiftM || d < 1e-9) return [nx, ny];
    const s = maxShiftM / d;
    return [options.initialX + dx * s, options.initialY + dy * s];
  };

  const clampYaw = (nyaw: number): number => {
    const diff = Math.atan2(Math.sin(nyaw - options.initialYawRad), Math.cos(nyaw - options.initialYawRad));
    if (Math.abs(diff) <= maxYawDeltaRad) return wrapAngle2Pi(nyaw);
    return wrapAngle2Pi(options.initialYawRad + Math.sign(diff) * maxYawDeltaRad);
  };

  for (const [stepM, stepYaw] of schedule) {
    let improved = true;
    let passes = 0;
    while (improved && passes < 3) {
      improved = false;
      passes++;

      // X step
      for (const sgn of [-1, 1]) {
        const [nx, ny] = clampShift(curX + sgn * stepM, curY);
        const ev = evaluate(nx, ny, curYaw);
        iterations++;
        if (ev.combined > curEval.combined + 1e-4) {
          curX = nx;
          curY = ny;
          curEval = ev;
          improved = true;
        }
      }

      // Y step
      for (const sgn of [-1, 1]) {
        const [nx, ny] = clampShift(curX, curY + sgn * stepM);
        const ev = evaluate(nx, ny, curYaw);
        iterations++;
        if (ev.combined > curEval.combined + 1e-4) {
          curX = nx;
          curY = ny;
          curEval = ev;
          improved = true;
        }
      }

      // Yaw step
      if (maxYawDeltaRad > 1e-4) {
        for (const sgn of [-1, 1]) {
          const nyaw = clampYaw(curYaw + sgn * stepYaw);
          const ev = evaluate(curX, curY, nyaw);
          iterations++;
          if (ev.combined > curEval.combined + 1e-4) {
            curYaw = nyaw;
            curEval = ev;
            improved = true;
          }
        }
      }
    }
  }

  return {
    xM: curX,
    yM: curY,
    yawRad: curYaw,
    iouScore: curEval.iou,
    chamferScore: curEval.chamfer,
    combinedScore: curEval.combined,
    iterations,
  };
}

function selectAndCacheRoiFrames(
  frames: readonly RenderCompareFrame[],
  options: RenderCompareOptions,
  maxShiftM: number,
  maxFrames: number,
): FrameRoiCache[] {
  const candidates: { idx: number; az: number; cache: FrameRoiCache }[] = [];
  const r = Math.max(options.widthM, options.depthM) * 0.65 + maxShiftM + 0.014;

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const centerProj = projectBoardPoint(f.pose, f.intrinsics, [
      options.initialX,
      options.initialY,
      options.zM + options.heightM * 0.45,
    ]);
    if (centerProj.zCam <= 0.05) continue;
    if (
      isPixelOccludedByTerrain(
        f.terrainDepthM,
        f.width,
        f.height,
        centerProj.u,
        centerProj.v,
        centerProj.zCam,
        0.012,
      )
    ) {
      continue;
    }

    const corners: [number, number, number][] = [
      [options.initialX - r, options.initialY - r, options.zM],
      [options.initialX + r, options.initialY + r, options.zM],
      [options.initialX - r, options.initialY + r, options.zM + options.heightM + 0.01],
      [options.initialX + r, options.initialY - r, options.zM + options.heightM + 0.01],
    ];
    let minU = f.width;
    let maxU = -1;
    let minV = f.height;
    let maxV = -1;
    for (const c of corners) {
      const p = projectBoardPoint(f.pose, f.intrinsics, c);
      if (p.zCam <= 0.05) continue;
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.v < minV) minV = p.v;
      if (p.v > maxV) maxV = p.v;
    }

    const x0 = Math.max(0, Math.floor(minU) - 4);
    const x1 = Math.min(f.width - 1, Math.ceil(maxU) + 4);
    const y0 = Math.max(0, Math.floor(minV) - 4);
    const y1 = Math.min(f.height - 1, Math.ceil(maxV) + 4);
    const rw = x1 - x0 + 1;
    const rh = y1 - y0 + 1;
    if (rw < 8 || rh < 8) continue;

    // Require at least a handful of observed foreground pixels inside the local ROI
    let fgCount = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * f.width;
      for (let x = x0; x <= x1; x++) {
        fgCount += f.mask[row + x] > 0 ? 1 : 0;
      }
    }
    if (fgCount < 12) continue;

    const edgeDist = computeChamferDistanceTransform(f.mask, f.width, f.height, { x0, y0, x1, y1 });
    const cam = getCameraCenterInBoard(f.pose);
    const az = Math.atan2(cam[1] - options.initialY, cam[0] - options.initialX);
    candidates.push({
      idx: i,
      az,
      cache: {
        frameIndex: i,
        frame: f,
        x0,
        y0,
        x1,
        y1,
        rw,
        rh,
        edgeDist,
        sigmaPx: Math.max(2.5, Math.min(8, Math.max(rw, rh) * 0.05)),
      },
    });
  }

  if (candidates.length <= maxFrames) {
    return candidates.map((c) => c.cache);
  }

  // Pick azimuth-diverse subset
  const selected: typeof candidates = [candidates[0]];
  const used = new Set<number>([0]);
  while (selected.length < maxFrames) {
    let bestIdx = -1;
    let bestMinDist = -1;
    for (let i = 0; i < candidates.length; i++) {
      if (used.has(i)) continue;
      let minD = Infinity;
      for (const s of selected) {
        const d = Math.abs(Math.atan2(Math.sin(candidates[i].az - s.az), Math.cos(candidates[i].az - s.az)));
        if (d < minD) minD = d;
      }
      if (minD > bestMinDist) {
        bestMinDist = minD;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    used.add(bestIdx);
    selected.push(candidates[bestIdx]);
  }

  return selected.map((s) => s.cache);
}

function wrapAngle2Pi(a: number): number {
  const tau = Math.PI * 2;
  return ((a % tau) + tau) % tau;
}
