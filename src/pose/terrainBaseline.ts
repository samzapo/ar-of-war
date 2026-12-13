import {
  BoardCameraPose,
  CameraIntrinsics,
  SupportPlane,
  TerrainPiece,
} from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';

/** Oriented 3D axis-aligned box in local frame, rotated by yaw around Z in board coordinates. */
export interface TerrainBoxPrimitive {
  cx: number;
  cy: number;
  cz: number;
  hx: number;
  hy: number;
  hz: number;
  cosYaw: number;
  sinYaw: number;
}

export interface TerrainMaskInputs {
  currRgba: Uint8ClampedArray;
  currPose: BoardCameraPose;
  currK: CameraIntrinsics;
  width: number;
  height: number;
  /** Metric camera-space Z depth of static terrain surfaces (Infinity or <=0 means open mat / no terrain). */
  terrainDepthM?: Float32Array | null;
  /** Expected RGB (3ch) or RGBA (4ch) of static terrain rendered in `currPose` / `currK`. */
  terrainRgb?: Uint8ClampedArray | Uint8Array | null;
  /** Optional captured empty-terrain baseline frame. */
  baselineRgba?: Uint8ClampedArray | null;
  baselinePose?: BoardCameraPose | null;
  baselineK?: CameraIntrinsics | null;
  baselineWidth?: number;
  baselineHeight?: number;
}

/** Converts board `TerrainPiece`s and elevated `SupportPlane`s into oriented 3D box primitives for pure-TS depth rendering. */
export function extractTerrainBoxesFromPieces(
  terrainPieces: readonly TerrainPiece[] = [],
  supportPlanes: readonly SupportPlane[] = [],
): TerrainBoxPrimitive[] {
  const boxes: TerrainBoxPrimitive[] = [];

  const pushPieceBox = (
    piece: TerrainPiece,
    lx: number,
    ly: number,
    lz: number,
    bw: number,
    bd: number,
    bh: number,
  ) => {
    const cosYaw = Math.cos(piece.yawRad);
    const sinYaw = Math.sin(piece.yawRad);
    boxes.push({
      cx: piece.xM + lx * cosYaw - ly * sinYaw,
      cy: piece.yM + lx * sinYaw + ly * cosYaw,
      cz: piece.zM + lz,
      hx: Math.max(0.002, bw * 0.5),
      hy: Math.max(0.002, bd * 0.5),
      hz: Math.max(0.002, bh * 0.5),
      cosYaw,
      sinYaw,
    });
  };

  for (const piece of terrainPieces) {
    const w = piece.widthM;
    const d = piece.depthM;
    const h = piece.heightM;
    const wallT = 0.012;

    if (piece.kind === 'ruin-2story' || piece.kind === 'ruin-1story') {
      const floor2Z = piece.kind === 'ruin-2story' ? h * 0.55 : h * 0.88;
      // Base footprint slab
      pushPieceBox(piece, 0, 0, 0.002, w, d, 0.004);
      // L-shaped gothic walls along -X and +Y edges
      pushPieceBox(piece, -w * 0.5 + wallT * 0.5, 0, h * 0.5, wallT, d, h);
      pushPieceBox(piece, 0, d * 0.5 - wallT * 0.5, h * 0.5, w, wallT, h);
      // Elevated walkable floor deck
      pushPieceBox(piece, -w * 0.12, d * 0.14, floor2Z, w * 0.72, d * 0.68, 0.008);
      // Top merlons
      for (let i = 0; i < 4; i++) {
        const t = -0.36 + (0.72 * i) / 3;
        pushPieceBox(piece, t * w, d * 0.5 - wallT * 0.5, h + 0.009, 0.022, wallT * 1.15, 0.018);
      }
    } else if (piece.kind === 'crate-stack') {
      pushPieceBox(piece, 0, 0, h * 0.3, w, d, h * 0.6);
      pushPieceBox(piece, -w * 0.1, 0, h * 0.8, w * 0.65, d * 0.7, h * 0.4);
    } else if (piece.kind === 'crater') {
      const rimT = Math.max(0.014, Math.min(w, d) * 0.18);
      const rimH = Math.max(0.008, h * 0.55);
      pushPieceBox(piece, -w * 0.42, 0, rimH * 0.5, rimT, d * 0.84, rimH);
      pushPieceBox(piece, w * 0.42, 0, rimH * 0.5, rimT, d * 0.84, rimH);
      pushPieceBox(piece, 0, -d * 0.42, rimH * 0.5, w * 0.84, rimT, rimH);
      pushPieceBox(piece, 0, d * 0.42, rimH * 0.5, w * 0.84, rimT, rimH);
    } else {
      // Custom GLB fallback: use its support planes if present, else a conservative low slab
      if (piece.supportPlanes.length > 0) {
        for (const sp of piece.supportPlanes) {
          if (sp.zM <= 0.008) continue;
          boxes.push({
            cx: (sp.minXM + sp.maxXM) * 0.5,
            cy: (sp.minYM + sp.maxYM) * 0.5,
            cz: sp.zM - 0.004,
            hx: Math.max(0.005, (sp.maxXM - sp.minXM) * 0.5),
            hy: Math.max(0.005, (sp.maxYM - sp.minYM) * 0.5),
            hz: 0.004,
            cosYaw: 1,
            sinYaw: 0,
          });
        }
      } else if (h > 0.012) {
        pushPieceBox(piece, 0, 0, h * 0.5, w, d, h);
      }
    }
  }

  // Ensure any elevated support planes passed standalone (without TerrainPieces) still cast floor occlusion.
  for (const sp of supportPlanes) {
    if (sp.zM <= 0.01) continue;
    const cx = (sp.minXM + sp.maxXM) * 0.5;
    const cy = (sp.minYM + sp.maxYM) * 0.5;
    const cz = sp.zM - 0.004;
    const alreadyCovered = boxes.some(
      (b) => Math.abs(b.cz - cz) < 0.018 && Math.hypot(b.cx - cx, b.cy - cy) < 0.05,
    );
    if (!alreadyCovered) {
      boxes.push({
        cx,
        cy,
        cz,
        hx: Math.max(0.005, (sp.maxXM - sp.minXM) * 0.5),
        hy: Math.max(0.005, (sp.maxYM - sp.minYM) * 0.5),
        hz: 0.004,
        cosYaw: 1,
        sinYaw: 0,
      });
    }
  }

  return boxes;
}

/**
 * Pure-TS ray-OBB Z-buffer rasterizer for `TerrainBoxPrimitive`s into a calibrated camera view.
 * Produces metric camera-space Z depth (`zCam` in meters; `Infinity` where no terrain intersects).
 */
export function rasterizePureTsTerrainDepthMap(
  width: number,
  height: number,
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  boxes: readonly TerrainBoxPrimitive[],
): Float32Array {
  const depth = new Float32Array(width * height);
  depth.fill(Infinity);
  if (boxes.length === 0 || width <= 0 || height <= 0) return depth;

  const { R, t } = pose;
  const cam = getCameraCenterInBoard(pose);
  const invFx = 1 / Math.max(1e-6, intrinsics.fx);
  const invFy = 1 / Math.max(1e-6, intrinsics.fy);
  // Suppress unused warning on t while keeping signature consistent
  void t;

  for (const box of boxes) {
    // Project 8 OBB corners to compute tight 2D screen bounding box
    let minU = width;
    let maxU = -1;
    let minV = height;
    let maxV = -1;
    let anyInFront = false;

    for (let sx = -1; sx <= 1; sx += 2) {
      for (let sy = -1; sy <= 1; sy += 2) {
        for (let sz = -1; sz <= 1; sz += 2) {
          const lx = sx * box.hx;
          const ly = sy * box.hy;
          const wx = box.cx + lx * box.cosYaw - ly * box.sinYaw;
          const wy = box.cy + lx * box.sinYaw + ly * box.cosYaw;
          const wz = box.cz + sz * box.hz;
          const p = projectBoardPoint(pose, intrinsics, [wx, wy, wz]);
          if (p.zCam <= 0.02) continue;
          anyInFront = true;
          if (p.u < minU) minU = p.u;
          if (p.u > maxU) maxU = p.u;
          if (p.v < minV) minV = p.v;
          if (p.v > maxV) maxV = p.v;
        }
      }
    }
    if (!anyInFront) continue;

    const x0 = Math.max(0, Math.floor(minU) - 1);
    const x1 = Math.min(width - 1, Math.ceil(maxU) + 1);
    const y0 = Math.max(0, Math.floor(minV) - 1);
    const y1 = Math.min(height - 1, Math.ceil(maxV) + 1);
    if (x1 < x0 || y1 < y0) continue;

    // Camera origin in box-local frame
    const relX = cam[0] - box.cx;
    const relY = cam[1] - box.cy;
    const origX = relX * box.cosYaw + relY * box.sinYaw;
    const origY = -relX * box.sinYaw + relY * box.cosYaw;
    const origZ = cam[2] - box.cz;

    // Basis vectors of R^T in box-local frame:
    // Board ray dir = R^T * [dCamX, dCamY, 1]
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

    for (let y = y0; y <= y1; y++) {
      const dCamY = (y + 0.5 - intrinsics.cy) * invFy;
      const dCamX0 = (x0 + 0.5 - intrinsics.cx) * invFx;
      let dx = r0x * dCamX0 + r1x * dCamY + r2x;
      let dy = r0y * dCamX0 + r1y * dCamY + r2y;
      let dz = r0z * dCamX0 + r1z * dCamY + r2z;
      const row = y * width;

      for (let x = x0; x <= x1; x++) {
        let tMin = 0.04;
        let tMax = depth[row + x];
        let hit = true;

        // X slab
        if (Math.abs(dx) < 1e-8) {
          if (origX < -box.hx || origX > box.hx) hit = false;
        } else {
          const invD = 1 / dx;
          let t1 = (-box.hx - origX) * invD;
          let t2 = (box.hx - origX) * invD;
          if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
          if (t1 > tMin) tMin = t1;
          if (t2 < tMax) tMax = t2;
          if (tMin > tMax) hit = false;
        }

        // Y slab
        if (hit) {
          if (Math.abs(dy) < 1e-8) {
            if (origY < -box.hy || origY > box.hy) hit = false;
          } else {
            const invD = 1 / dy;
            let t1 = (-box.hy - origY) * invD;
            let t2 = (box.hy - origY) * invD;
            if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > tMin) tMin = t1;
            if (t2 < tMax) tMax = t2;
            if (tMin > tMax) hit = false;
          }
        }

        // Z slab
        if (hit) {
          if (Math.abs(dz) < 1e-8) {
            if (origZ < -box.hz || origZ > box.hz) hit = false;
          } else {
            const invD = 1 / dz;
            let t1 = (-box.hz - origZ) * invD;
            let t2 = (box.hz - origZ) * invD;
            if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > tMin) tMin = t1;
            if (t2 < tMax) tMax = t2;
            if (tMin > tMax) hit = false;
          }
        }

        if (hit && tMin <= tMax && tMin > 0.04 && tMin < depth[row + x]) {
          // Since dCam.z === 1, ray parameter t === zCam in meters!
          depth[row + x] = tMin;
        }

        dx += stepDx;
        dy += stepDy;
        dz += stepDz;
      }
    }
  }

  return depth;
}

/**
 * Checks whether a 3D point at image pixel `(u, v)` and metric camera Z depth `zCam` is occluded
 * behind a static terrain surface (`zCam > terrainDepth + epsM`).
 */
export function isPixelOccludedByTerrain(
  terrainDepthM: Float32Array | undefined | null,
  width: number,
  height: number,
  u: number,
  v: number,
  zCam: number,
  epsM = 0.012,
): boolean {
  if (!terrainDepthM || terrainDepthM.length < width * height) return false;
  const px = Math.round(u);
  const py = Math.round(v);
  if (px < 0 || px >= width || py < 0 || py >= height) return false;
  const td = terrainDepthM[py * width + px];
  if (!Number.isFinite(td) || td <= 0.04) return false;
  return zCam > td + epsM;
}

/** Checks if a 3D board point is occluded by terrain in a calibrated camera view. */
export function isBoardPointOccludedByTerrain(
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  width: number,
  height: number,
  terrainDepthM: Float32Array | undefined | null,
  ptBoard: [number, number, number],
  epsM = 0.012,
): { inView: boolean; occluded: boolean; u: number; v: number; zCam: number } {
  const proj = projectBoardPoint(pose, intrinsics, ptBoard);
  if (proj.zCam <= 0.04) {
    return { inView: false, occluded: false, u: proj.u, v: proj.v, zCam: proj.zCam };
  }
  const px = Math.round(proj.u);
  const py = Math.round(proj.v);
  if (px < 0 || px >= width || py < 0 || py >= height) {
    return { inView: false, occluded: false, u: proj.u, v: proj.v, zCam: proj.zCam };
  }
  const occluded = isPixelOccludedByTerrain(terrainDepthM, width, height, px, py, proj.zCam, epsM);
  return { inView: true, occluded, u: proj.u, v: proj.v, zCam: proj.zCam };
}

/** Computes a 3x3 ground-plane homography mapping `src` pixel (x, y, 1) on z = 0 to `dst` pixel. */
export function computeGroundHomography3x3(
  srcPose: BoardCameraPose,
  srcK: CameraIntrinsics,
  dstPose: BoardCameraPose,
  dstK: CameraIntrinsics,
): number[] | null {
  const build = (pose: BoardCameraPose, K: CameraIntrinsics) => {
    const { R, t } = pose;
    return [
      K.fx * R[0] + K.cx * R[6],
      K.fx * R[1] + K.cx * R[7],
      K.fx * t[0] + K.cx * t[2],
      K.fy * R[3] + K.cy * R[6],
      K.fy * R[4] + K.cy * R[7],
      K.fy * t[1] + K.cy * t[2],
      R[6],
      R[7],
      t[2],
    ];
  };

  const mSrc = build(srcPose, srcK);
  const a = mSrc[0], b = mSrc[1], c = mSrc[2];
  const d = mSrc[3], e = mSrc[4], f = mSrc[5];
  const g = mSrc[6], h = mSrc[7], i = mSrc[8];
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;
  const invSrc = [
    A * invDet, D * invDet, G * invDet,
    B * invDet, E * invDet, H * invDet,
    C * invDet, F * invDet, I * invDet,
  ];

  const mDst = build(dstPose, dstK);
  const out = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    for (let col = 0; col < 3; col++) {
      out[r * 3 + col] =
        mDst[r * 3] * invSrc[col] +
        mDst[r * 3 + 1] * invSrc[3 + col] +
        mDst[r * 3 + 2] * invSrc[6 + col];
    }
  }
  return out;
}

/** 3x3 morphological majority filter removing thin 1-px grid lines while keeping silhouettes intact. */
export function morphOpenClose3x3(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const sum =
        mask[row - w + x - 1] +
        mask[row - w + x] +
        mask[row - w + x + 1] +
        mask[row + x - 1] +
        mask[row + x] +
        mask[row + x + 1] +
        mask[row + w + x - 1] +
        mask[row + w + x] +
        mask[row + w + x + 1];
      if (sum >= 5) out[row + x] = 1;
    }
  }
  return out;
}

function isForegroundDiff(
  cr: number,
  cg: number,
  cb: number,
  br: number,
  bg: number,
  bb: number,
  minRgbDiff: number,
  strongRgbDiff: number,
): boolean {
  const rgbDiff = Math.abs(cr - br) + Math.abs(cg - bg) + Math.abs(cb - bb);
  if (rgbDiff <= minRgbDiff) return false;
  const sumC = cr + cg + cb + 24;
  const sumB = br + bg + bb + 24;
  const chromaDiff =
    Math.abs(cr / sumC - br / sumB) +
    Math.abs(cg / sumC - bg / sumB) +
    Math.abs(cb / sumC - bb / sumB);
  return chromaDiff >= 0.042 || rgbDiff > strongRgbDiff;
}

/**
 * Computes a foreground silhouette mask using 3D-reprojected baseline where terrain exists
 * (`terrainDepthM` finite and > 4 cm, or `terrainRgb` alpha > 128) and falling back to `z = 0`
 * homography (or adaptive mat color segmentation) only on open mat regions (`z = 0`).
 *
 * This eliminates the `z = 0` homography parallax artifact where 3D ruin walls flood the foreground mask.
 */
export function computeTerrainAwareForegroundMask(inputs: TerrainMaskInputs): Uint8Array {
  const {
    currRgba,
    currPose,
    currK,
    width,
    height,
    terrainDepthM,
    terrainRgb,
    baselineRgba,
    baselinePose,
    baselineK,
    baselineWidth,
    baselineHeight,
  } = inputs;

  const n = width * height;
  const hasDepth = Boolean(terrainDepthM && terrainDepthM.length >= n);
  const terrainStride =
    terrainRgb && terrainRgb.length >= n * 4 ? 4 : terrainRgb && terrainRgb.length >= n * 3 ? 3 : 0;
  const hasTerrainRgb = terrainStride > 0;
  const hasBaseline = Boolean(
    baselineRgba &&
      baselinePose &&
      baselineK &&
      baselineWidth &&
      baselineHeight &&
      baselineRgba.length >= baselineWidth * baselineHeight * 4,
  );

  // Determine which pixels belong to static 3D terrain.
  const isTerrainPixel = (idx: number): boolean => {
    if (hasDepth) {
      const td = terrainDepthM![idx];
      return Number.isFinite(td) && td > 0.04 && td < 50;
    }
    if (terrainStride === 4) {
      return terrainRgb![idx * 4 + 3] > 128;
    }
    return false;
  };

  let anyTerrain = false;
  if (hasDepth || terrainStride === 4) {
    for (let i = 0; i < n; i += 4) {
      if (isTerrainPixel(i)) {
        anyTerrain = true;
        break;
      }
    }
    if (!anyTerrain) {
      for (let i = 0; i < n; i++) {
        if (isTerrainPixel(i)) {
          anyTerrain = true;
          break;
        }
      }
    }
  }

  // Fast path: same-pose baseline without terrain overrides
  if (!anyTerrain && hasBaseline) {
    const camCurr = getCameraCenterInBoard(currPose);
    const camBase = getCameraCenterInBoard(baselinePose!);
    const dist = Math.hypot(
      camCurr[0] - camBase[0],
      camCurr[1] - camBase[1],
      camCurr[2] - camBase[2],
    );
    if (dist < 0.035 && baselineRgba!.length === currRgba.length) {
      return computeAdaptiveOrBaselineMask(currRgba, width, height, baselineRgba!, null);
    }
  }

  const mask = new Uint8Array(n);
  const H = hasBaseline
    ? computeGroundHomography3x3(currPose, currK, baselinePose!, baselineK!)
    : null;

  // Estimate global exposure gain between current frame and baseline (on open mat or terrain)
  let baseGain = 1.0;
  if (hasBaseline && H) {
    let sumCurr = 0;
    let sumBase = 0;
    let gainSamples = 0;
    const bW = baselineWidth!;
    const bH = baselineHeight!;
    for (let y = 12; y < height; y += 24) {
      for (let x = 12; x < width; x += 24) {
        const idx = y * width + x;
        if (anyTerrain && isTerrainPixel(idx)) continue;
        const w = H[6] * x + H[7] * y + H[8];
        if (Math.abs(w) < 1e-6) continue;
        const bu = Math.round((H[0] * x + H[1] * y + H[2]) / w);
        const bv = Math.round((H[3] * x + H[4] * y + H[5]) / w);
        if (bu < 1 || bu >= bW - 1 || bv < 1 || bv >= bH - 1) continue;
        const cp = idx * 4;
        const bp = (bv * bW + bu) * 4;
        sumCurr += (77 * currRgba[cp] + 150 * currRgba[cp + 1] + 29 * currRgba[cp + 2]) >> 8;
        sumBase += (77 * baselineRgba![bp] + 150 * baselineRgba![bp + 1] + 29 * baselineRgba![bp + 2]) >> 8;
        gainSamples++;
      }
    }
    if (gainSamples >= 12 && sumBase > 200) {
      baseGain = Math.max(0.65, Math.min(1.5, sumCurr / sumBase));
    }
  }

  // Estimate illumination gain for synthetic terrainRgb if used without real baseline
  let terrainRgbGain = 1.0;
  if (anyTerrain && hasTerrainRgb) {
    let sumCurr = 0;
    let sumTerm = 0;
    let tSamples = 0;
    for (let y = 8; y < height; y += 16) {
      for (let x = 8; x < width; x += 16) {
        const idx = y * width + x;
        if (!isTerrainPixel(idx)) continue;
        const cp = idx * 4;
        const tp = idx * terrainStride;
        sumCurr += (77 * currRgba[cp] + 150 * currRgba[cp + 1] + 29 * currRgba[cp + 2]) >> 8;
        sumTerm += (77 * terrainRgb![tp] + 150 * terrainRgb![tp + 1] + 29 * terrainRgb![tp + 2]) >> 8;
        tSamples++;
      }
    }
    if (tSamples >= 12 && sumTerm > 200) {
      terrainRgbGain = Math.max(0.55, Math.min(1.8, sumCurr / sumTerm));
    }
  }

  // Precompute adaptive mat model for open-mat pixels when no baseline exists
  let matModel: MatBackgroundModel | null = null;
  if (!hasBaseline || !H) {
    matModel = estimateMatBackgroundModel(
      currRgba,
      width,
      height,
      anyTerrain ? isTerrainPixel : null,
    );
  }

  // Precompute 3D unprojection matrices for terrain-depth reprojection into baseline
  const { R: cR } = currPose;
  const cCam = getCameraCenterInBoard(currPose);
  const invFx = 1 / Math.max(1e-6, currK.fx);
  const invFy = 1 / Math.max(1e-6, currK.fy);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const dCamY = (y + 0.5 - currK.cy) * invFy;

    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const cp = idx * 4;
      const cr = currRgba[cp];
      const cg = currRgba[cp + 1];
      const cb = currRgba[cp + 2];

      if (anyTerrain && isTerrainPixel(idx)) {
        // 1. Prefer 3D-reprojected real baseline via terrainDepthM when available
        let handledBy3dBaseline = false;
        if (hasDepth && hasBaseline) {
          const zCam = terrainDepthM![idx];
          const dCamX = (x + 0.5 - currK.cx) * invFx;
          const xCam = dCamX * zCam;
          const yCam = dCamY * zCam;
          // p_board = cCam + R^T * p_cam
          const wx = cCam[0] + cR[0] * xCam + cR[3] * yCam + cR[6] * zCam;
          const wy = cCam[1] + cR[1] * xCam + cR[4] * yCam + cR[7] * zCam;
          const wz = cCam[2] + cR[2] * xCam + cR[5] * yCam + cR[8] * zCam;

          const bpProj = projectBoardPoint(baselinePose!, baselineK!, [wx, wy, wz]);
          if (bpProj.zCam > 0.04) {
            const buCenter = Math.round(bpProj.u);
            const bvCenter = Math.round(bpProj.v);
            const bW = baselineWidth!;
            const bH = baselineHeight!;
            if (buCenter >= 1 && buCenter < bW - 1 && bvCenter >= 1 && bvCenter < bH - 1) {
              handledBy3dBaseline = true;
              let minDiff = Infinity;
              let bestBr = cr;
              let bestBg = cg;
              let bestBb = cb;
              for (let dy = -1; dy <= 1; dy++) {
                const bRow = (bvCenter + dy) * bW;
                for (let dx = -1; dx <= 1; dx++) {
                  const bp = (bRow + buCenter + dx) * 4;
                  const br = Math.min(255, baselineRgba![bp] * baseGain);
                  const bg = Math.min(255, baselineRgba![bp + 1] * baseGain);
                  const bb = Math.min(255, baselineRgba![bp + 2] * baseGain);
                  const d = Math.abs(cr - br) + Math.abs(cg - bg) + Math.abs(cb - bb);
                  if (d < minDiff) {
                    minDiff = d;
                    bestBr = br;
                    bestBg = bg;
                    bestBb = bb;
                  }
                }
              }
              if (minDiff > 82 && isForegroundDiff(cr, cg, cb, bestBr, bestBg, bestBb, 82, 135)) {
                mask[idx] = 1;
              }
            }
          }
        }

        if (handledBy3dBaseline) continue;

        // 2. Otherwise compare against 3D-rendered terrainRgb in the exact current camera pose
        if (hasTerrainRgb) {
          let minDiff = Infinity;
          let bestTr = cr;
          let bestTg = cg;
          let bestTb = cb;
          const xStart = Math.max(0, x - 1);
          const xEnd = Math.min(width - 1, x + 1);
          const yStart = Math.max(0, y - 1);
          const yEnd = Math.min(height - 1, y + 1);
          for (let ty = yStart; ty <= yEnd; ty++) {
            const tRow = ty * width;
            for (let tx = xStart; tx <= xEnd; tx++) {
              const tIdx = tRow + tx;
              if (hasDepth && !isTerrainPixel(tIdx)) continue;
              const tp = tIdx * terrainStride;
              const tr = Math.min(255, terrainRgb![tp] * terrainRgbGain);
              const tg = Math.min(255, terrainRgb![tp + 1] * terrainRgbGain);
              const tb = Math.min(255, terrainRgb![tp + 2] * terrainRgbGain);
              const d = Math.abs(cr - tr) + Math.abs(cg - tg) + Math.abs(cb - tb);
              if (d < minDiff) {
                minDiff = d;
                bestTr = tr;
                bestTg = tg;
                bestTb = tb;
              }
            }
          }
          if (minDiff > 84 && isForegroundDiff(cr, cg, cb, bestTr, bestTg, bestTb, 84, 140)) {
            mask[idx] = 1;
          }
          continue;
        }
      }

      // Open mat region (z = 0): fall back to z = 0 ground homography or adaptive mat segmenter
      if (hasBaseline && H) {
        const w = H[6] * x + H[7] * y + H[8];
        if (Math.abs(w) < 1e-6) continue;
        const buCenter = Math.round((H[0] * x + H[1] * y + H[2]) / w);
        const bvCenter = Math.round((H[3] * x + H[4] * y + H[5]) / w);
        const bW = baselineWidth!;
        const bH = baselineHeight!;
        if (buCenter < 1 || buCenter >= bW - 1 || bvCenter < 1 || bvCenter >= bH - 1) continue;

        let minDiff = Infinity;
        let bestBr = cr;
        let bestBg = cg;
        let bestBb = cb;
        for (let dy = -1; dy <= 1; dy++) {
          const bRow = (bvCenter + dy) * bW;
          for (let dx = -1; dx <= 1; dx++) {
            const bp = (bRow + buCenter + dx) * 4;
            const br = Math.min(255, baselineRgba![bp] * baseGain);
            const bg = Math.min(255, baselineRgba![bp + 1] * baseGain);
            const bb = Math.min(255, baselineRgba![bp + 2] * baseGain);
            const d = Math.abs(cr - br) + Math.abs(cg - bg) + Math.abs(cb - bb);
            if (d < minDiff) {
              minDiff = d;
              bestBr = br;
              bestBg = bg;
              bestBb = bb;
            }
          }
        }
        if (minDiff > 82 && isForegroundDiff(cr, cg, cb, bestBr, bestBg, bestBb, 82, 135)) {
          mask[idx] = 1;
        }
      } else if (matModel) {
        if (classifyPixelAgainstMatModel(cr, cg, cb, matModel)) {
          mask[idx] = 1;
        }
      }
    }
  }

  return morphOpenClose3x3(mask, width, height);
}

interface MatBackgroundModel {
  kind: 'dark-mat' | 'adaptive' | 'fallback';
  bgR: number;
  bgG: number;
  bgB: number;
  lumLo: number;
  lumThresh: number;
  chromaThresh: number;
  bgRg: number;
  bgGb: number;
  bgBr: number;
}

function estimateMatBackgroundModel(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  excludePixel: ((idx: number) => boolean) | null,
): MatBackgroundModel {
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  const cols = 28;
  const rows = 28;
  for (let ry = 0; ry < rows; ry++) {
    const y = Math.floor(((ry + 0.5) / rows) * height);
    for (let rx = 0; rx < cols; rx++) {
      const x = Math.floor(((rx + 0.5) / cols) * width);
      const idx = y * width + x;
      if (excludePixel && excludePixel(idx)) continue;
      const p = idx * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      if (lum >= 8 && lum <= 245) {
        rs.push(r);
        gs.push(g);
        bs.push(b);
      }
    }
  }

  if (rs.length < 24) {
    return {
      kind: 'fallback',
      bgR: 0, bgG: 0, bgB: 0,
      lumLo: 68, lumThresh: 205, chromaThresh: 24,
      bgRg: 0, bgGb: 0, bgBr: 0,
    };
  }

  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  const bgR = rs[mid];
  const bgG = gs[mid];
  const bgB = bs[mid];
  const medLum = (77 * bgR + 150 * bgG + 29 * bgB) >> 8;
  const bgSat = Math.max(bgR, bgG, bgB) - Math.min(bgR, bgG, bgB);

  if (medLum < 58 && bgSat < 22) {
    return {
      kind: 'dark-mat',
      bgR, bgG, bgB,
      lumLo: Math.max(66, medLum + 24),
      lumThresh: 238,
      chromaThresh: 24,
      bgRg: 0, bgGb: 0, bgBr: 0,
    };
  }

  const diffs: number[] = [];
  const chromaDevs: number[] = [];
  const bgRg = bgR - bgG;
  const bgGb = bgG - bgB;
  const bgBr = bgB - bgR;
  for (let k = 0; k < rs.length; k++) {
    diffs.push(Math.abs(rs[k] - bgR) + Math.abs(gs[k] - bgG) + Math.abs(bs[k] - bgB));
    chromaDevs.push(
      Math.abs((rs[k] - gs[k]) - bgRg) +
        Math.abs((gs[k] - bs[k]) - bgGb) +
        Math.abs((bs[k] - rs[k]) - bgBr),
    );
  }
  diffs.sort((a, b) => a - b);
  chromaDevs.sort((a, b) => a - b);
  const madRgb = diffs[diffs.length >> 1];
  const madChroma = chromaDevs[chromaDevs.length >> 1];
  const lumThresh =
    madRgb > 18
      ? Math.max(122, Math.min(185, madRgb * 4.8))
      : Math.max(58, Math.min(130, madRgb * 3.1));
  const chromaThresh = Math.max(46, Math.min(105, madChroma * 3.2 + 24));

  return {
    kind: 'adaptive',
    bgR, bgG, bgB,
    lumLo: 0,
    lumThresh,
    chromaThresh,
    bgRg, bgGb, bgBr,
  };
}

function classifyPixelAgainstMatModel(r: number, g: number, b: number, m: MatBackgroundModel): boolean {
  if (m.kind === 'dark-mat') {
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    return sat > m.chromaThresh || (lum > m.lumLo && lum < m.lumThresh);
  }
  if (m.kind === 'adaptive') {
    const d = Math.abs(r - m.bgR) + Math.abs(g - m.bgG) + Math.abs(b - m.bgB);
    const cDev = Math.abs((r - g) - m.bgRg) + Math.abs((g - b) - m.bgGb) + Math.abs((b - r) - m.bgBr);
    return cDev > m.chromaThresh || d > m.lumThresh;
  }
  const sat = Math.max(r, g, b) - Math.min(r, g, b);
  const lum = (77 * r + 150 * g + 29 * b) >> 8;
  return sat > 24 || (lum > 68 && lum < 205);
}

/** Direct same-viewpoint or fallback mask helper (shared by computeForegroundMaskFromRgba). */
export function computeAdaptiveOrBaselineMask(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  baselineRgba: Uint8ClampedArray | null | undefined,
  excludeTerrain: ((idx: number) => boolean) | null,
): Uint8Array {
  const n = width * height;
  const mask = new Uint8Array(n);

  if (baselineRgba && baselineRgba.length === rgba.length) {
    let sumCurr = 0;
    let sumBase = 0;
    const step = Math.max(4, Math.floor(n / 900) * 4);
    for (let p = 0; p < rgba.length; p += step) {
      sumCurr += (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
      sumBase += (77 * baselineRgba[p] + 150 * baselineRgba[p + 1] + 29 * baselineRgba[p + 2]) >> 8;
    }
    const gain = sumBase > 200 ? Math.max(0.65, Math.min(1.5, sumCurr / sumBase)) : 1.0;

    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const cr = rgba[p];
      const cg = rgba[p + 1];
      const cb = rgba[p + 2];
      const br = Math.min(255, baselineRgba[p] * gain);
      const bg = Math.min(255, baselineRgba[p + 1] * gain);
      const bb = Math.min(255, baselineRgba[p + 2] * gain);
      if (isForegroundDiff(cr, cg, cb, br, bg, bb, 76, 130)) {
        mask[i] = 1;
      }
    }
  } else {
    const model = estimateMatBackgroundModel(rgba, width, height, excludeTerrain);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      if (classifyPixelAgainstMatModel(rgba[p], rgba[p + 1], rgba[p + 2], model)) {
        mask[i] = 1;
      }
    }
  }

  return morphOpenClose3x3(mask, width, height);
}
