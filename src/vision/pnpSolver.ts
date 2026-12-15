import { getTagBoardCorners } from '../board/boardConfig';
import { BoardCameraPose, BoardTagSpec, CameraIntrinsics } from '../types/game';
import { DetectedAprilTag } from './apriltagDetector';

export interface DistortedCameraIntrinsics extends CameraIntrinsics {
  /** First Brown-Conrady radial distortion coefficient (dimensionless, on normalized image plane). */
  k1?: number;
  /** Second Brown-Conrady radial distortion coefficient (dimensionless, on normalized image plane). */
  k2?: number;
}

export interface MultiTagCalibrationFrame {
  detections: DetectedAprilTag[];
  /** Optional per-frame board tag specs; defaults to the shared `boardTags` argument. */
  boardTags?: BoardTagSpec[];
  /** Optional initial pose guess for this frame. */
  priorPose?: BoardCameraPose | null;
}

export interface IntrinsicsCalibrationOptions {
  initialFovDeg?: number;
  minFovDeg?: number;
  maxFovDeg?: number;
  optimizeK2?: boolean;
  maxIterations?: number;
}

export interface IntrinsicsCalibrationResult {
  intrinsics: DistortedCameraIntrinsics;
  fovDeg: number;
  k1: number;
  k2: number;
  reprojErrorPx: number;
  frameCount: number;
  observationCount: number;
}

export interface Correspondence2D3D {
  /** World point on board (meters, Z-up). */
  X: number;
  Y: number;
  Z: number;
  /** Observed image pixel coordinates. */
  u: number;
  v: number;
}

/** Creates reasonable pinhole camera intrinsics from video resolution and vertical FOV (default ~60 deg). */
export function estimateCameraIntrinsics(
  width: number,
  height: number,
  verticalFovDeg = 60,
): CameraIntrinsics {
  const f = (height * 0.5) / Math.tan((verticalFovDeg * Math.PI) / 360);
  return {
    fx: f,
    fy: f,
    cx: width * 0.5,
    cy: height * 0.5,
    width,
    height,
  };
}

/**
 * Inverts Brown-Conrady radial distortion `(k1, k2)` from distorted pixel `(u, v)` to
 * undistorted normalized camera coordinates `(xn, yn)`.
 */
export function undistortPixelToNormalized(
  u: number,
  v: number,
  K: DistortedCameraIntrinsics,
): [number, number] {
  const xd = (u - K.cx) / K.fx;
  const yd = (v - K.cy) / K.fy;
  const k1 = K.k1 ?? 0;
  const k2 = K.k2 ?? 0;
  if (k1 === 0 && k2 === 0) return [xd, yd];

  const rd = Math.hypot(xd, yd);
  if (rd < 1e-12) return [xd, yd];

  let r = rd;
  for (let iter = 0; iter < 10; iter++) {
    const r2 = r * r;
    const r4 = r2 * r2;
    const f = r * (1 + k1 * r2 + k2 * r4) - rd;
    const df = 1 + 3 * k1 * r2 + 5 * k2 * r4;
    if (df <= 0.1) break;
    const step = f / df;
    r = Math.max(0, r - step);
    if (Math.abs(step) < 1e-11) break;
  }

  const scale = r / rd;
  return [xd * scale, yd * scale];
}

/**
 * Sanitizes Brown-Conrady radial distortion `(k1, k2)` so non-monotonic or runaway
 * online calibration values (e.g. `k2 = -0.5` from unconstrained planar tags) cannot
 * fold off-board 3D points back into the image center.
 */
export function sanitizeCameraIntrinsicsDistortion(
  K: DistortedCameraIntrinsics,
): DistortedCameraIntrinsics {
  const k1 = Number.isFinite(K.k1) ? K.k1! : 0;
  const k2 = Number.isFinite(K.k2) ? K.k2! : 0;
  if (k1 === 0 && k2 === 0) return K;

  const rxMax = Math.max(K.cx, Math.max(1, K.width) - K.cx) / Math.max(1, K.fx);
  const ryMax = Math.max(K.cy, Math.max(1, K.height) - K.cy) / Math.max(1, K.fy);
  const r2Max = Math.min(2.0, rxMax * rxMax + ryMax * ryMax);
  // Check monotonicity d(r * (1 + k1*r^2 + k2*r^4))/dr = 1 + 3*k1*r^2 + 5*k2*r^4 across [0, 1.15 * rMax].
  let monotonic = Math.abs(k1) <= 0.35 && Math.abs(k2) <= 0.25;
  if (monotonic) {
    for (const frac of [0.5, 0.8, 1.0, 1.25]) {
      const r2 = r2Max * frac;
      const r4 = r2 * r2;
      const radial = 1 + k1 * r2 + k2 * r4;
      const df = 1 + 3 * k1 * r2 + 5 * k2 * r4;
      if (radial < 0.35 || df < 0.25) {
        monotonic = false;
        break;
      }
    }
  }
  if (monotonic) return K;

  // Drop runaway quartic k2 and clamp quadratic k1 to a physically monotonic range.
  const safeK1 = Math.max(-0.22, Math.min(0.22, k1));
  const safeDf = 1 + 3 * safeK1 * r2Max * 1.25;
  return {
    ...K,
    k1: safeDf >= 0.35 ? safeK1 : 0,
    k2: 0,
  };
}

/** Projects a 3D board point (meters, Z-up) into camera pixel coordinates (supporting optional k1, k2). */
export function projectBoardPoint(
  pose: BoardCameraPose,
  K: DistortedCameraIntrinsics,
  pt: [number, number, number],
): { u: number; v: number; zCam: number } {
  const { R, t } = pose;
  const xCam = R[0] * pt[0] + R[1] * pt[1] + R[2] * pt[2] + t[0];
  const yCam = R[3] * pt[0] + R[4] * pt[1] + R[5] * pt[2] + t[1];
  const zCam = R[6] * pt[0] + R[7] * pt[1] + R[8] * pt[2] + t[2];
  const k1 = K.k1 ?? 0;
  const k2 = K.k2 ?? 0;
  if (k1 === 0 && k2 === 0) {
    return {
      u: (K.fx * xCam) / zCam + K.cx,
      v: (K.fy * yCam) / zCam + K.cy,
      zCam,
    };
  }
  const xn = xCam / zCam;
  const yn = yCam / zCam;
  const r2 = xn * xn + yn * yn;
  const r4 = r2 * r2;
  const radial = 1 + k1 * r2 + k2 * r4;
  const df = 1 + 3 * k1 * r2 + 5 * k2 * r4;
  // Guard against Brown-Conrady polynomial foldback: only when the radial curve actually
  // flattens or turns non-monotonic (radial <= 0.25 or d(r*radial)/dr <= 0.15) fall back to
  // monotonic pinhole projection so outside-FOV 3D points can never fold back into the image.
  if (radial <= 0.25 || df <= 0.15) {
    return {
      u: K.fx * xn + K.cx,
      v: K.fy * yn + K.cy,
      zCam,
    };
  }
  return {
    u: K.fx * xn * radial + K.cx,
    v: K.fy * yn * radial + K.cy,
    zCam,
  };
}

/**
 * Intersects the camera ray through pixel (u, v) with a horizontal board plane Z = zPlaneM.
 * Supports optional Brown-Conrady radial distortion `(k1, k2)`.
 * Returns null if the ray is parallel to or points away from the plane.
 */
export function unprojectPixelToPlaneZ(
  pose: BoardCameraPose,
  K: DistortedCameraIntrinsics,
  u: number,
  v: number,
  zPlaneM = 0,
): [number, number, number] | null {
  const { R, t } = pose;
  // Undistorted camera ray direction in camera frame:
  const [dCamX, dCamY] = undistortPixelToNormalized(u, v, K);
  const dCamZ = 1.0;

  // Transform ray direction & camera center into board frame: p_board = R^T * (p_cam - t).
  const dirX = R[0] * dCamX + R[3] * dCamY + R[6] * dCamZ;
  const dirY = R[1] * dCamX + R[4] * dCamY + R[7] * dCamZ;
  const dirZ = R[2] * dCamX + R[5] * dCamY + R[8] * dCamZ;

  const camX = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
  const camY = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
  const camZ = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);

  if (Math.abs(dirZ) < 1e-6) return null;
  const lambda = (zPlaneM - camZ) / dirZ;
  if (lambda <= 0.01) return null;

  return [camX + lambda * dirX, camY + lambda * dirY, zPlaneM];
}

/** Returns camera position in board coordinates (meters, Z-up). */
export function getCameraCenterInBoard(pose: BoardCameraPose): [number, number, number] {
  const { R, t } = pose;
  return [
    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
  ];
}

/**
 * Solves 6-DoF board-to-camera pose from all visible board AprilTags using:
 *   1. Hartley-normalized planar homography DLT across all 4*N tag corners.
 *   2. Exact camera-intrinsic decomposition + polar projection onto SO(3).
 *   3. Robust Huber-weighted Levenberg-Marquardt refinement on se(3).
 */
export function solveBoardPoseFromTags(
  detections: DetectedAprilTag[],
  boardTags: BoardTagSpec[],
  K: DistortedCameraIntrinsics,
  timestampMs = Date.now(),
  priorPose?: BoardCameraPose | null,
): BoardCameraPose | null {
  const tagMap = new Map<number, BoardTagSpec>();
  for (const tag of boardTags) {
    tagMap.set(tag.id, tag);
  }

  const corrs: Correspondence2D3D[] = [];
  const visibleTagIds: number[] = [];

  for (const det of detections) {
    const spec = tagMap.get(det.id);
    if (!spec) continue;
    const worldCorners = getTagBoardCorners(spec);
    visibleTagIds.push(det.id);
    for (let i = 0; i < 4; i++) {
      corrs.push({
        X: worldCorners[i][0],
        Y: worldCorners[i][1],
        Z: worldCorners[i][2],
        u: det.corners[i].x,
        v: det.corners[i].y,
      });
    }
  }

  if (corrs.length < 4) return null;

  // Initialize from planar homography (all board tags lie on Z = 0).
  const init = initializePoseFromPlanarHomography(corrs, K);
  const startPose = init ?? (priorPose ? { R: priorPose.R.slice(), t: [...priorPose.t] as [number, number, number] } : null);
  if (!startPose) return null;

  // Refine with Huber-weighted Levenberg-Marquardt on se(3).
  const refined = refinePoseLM(corrs, K, startPose.R, startPose.t, 18);

  // Also refine from priorPose when available so single planar tags cannot jump between
  // the two mirrored Schweighofer-Pinz planar ambiguity branches.
  let best = refined;
  if (priorPose && priorPose.R.length === 9) {
    const fromPrior = refinePoseLM(corrs, K, priorPose.R, priorPose.t, 18);
    const priorCam = getCameraCenterInBoard({
      R: fromPrior.R,
      t: fromPrior.t,
      reprojErrorPx: fromPrior.reprojErrorPx,
      visibleTagIds,
      timestampMs,
    });
    if (priorCam[2] > 0.02 && Number.isFinite(fromPrior.reprojErrorPx)) {
      const refAngleDeg = rotationAngleDeg(refined.R, priorPose.R);
      const priorAngleDeg = rotationAngleDeg(fromPrior.R, priorPose.R);
      const planarFlipRisk = visibleTagIds.length === 1 && refAngleDeg > 12 && priorAngleDeg < refAngleDeg * 0.6;
      const comparableResidual =
        fromPrior.reprojErrorPx <= Math.min(2.2, refined.reprojErrorPx + 0.45) ||
        (planarFlipRisk && fromPrior.reprojErrorPx <= Math.min(2.6, refined.reprojErrorPx * 2.2 + 0.3));
      if (
        refined.t[2] <= 0.02 ||
        fromPrior.reprojErrorPx < refined.reprojErrorPx ||
        comparableResidual
      ) {
        best = fromPrior;
      }
    }
  }

  // Sanity-check camera is above the board looking down (camZ > 0.03 m) and reasonable reprojection error.
  const camCenter = getCameraCenterInBoard({
    R: best.R,
    t: best.t,
    reprojErrorPx: best.reprojErrorPx,
    visibleTagIds,
    timestampMs,
  });
  if (camCenter[2] < 0.01 || best.reprojErrorPx > 25) {
    return null;
  }

  return {
    R: best.R,
    t: best.t,
    reprojErrorPx: best.reprojErrorPx,
    visibleTagIds,
    timestampMs,
  };
}

/**
 * Estimates initial [R | t] from planar correspondences (Z = 0) via normalized DLT homography.
 */
function initializePoseFromPlanarHomography(
  corrs: Correspondence2D3D[],
  K: DistortedCameraIntrinsics,
): { R: number[]; t: [number, number, number] } | null {
  const n = corrs.length;

  // Hartley normalization for world (X, Y) and undistorted normalized camera coords (xn, yn).
  let mx = 0;
  let my = 0;
  let mun = 0;
  let mvn = 0;
  const xnArr = new Float64Array(n);
  const ynArr = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    mx += corrs[i].X;
    my += corrs[i].Y;
    const [xn, yn] = undistortPixelToNormalized(corrs[i].u, corrs[i].v, K);
    xnArr[i] = xn;
    ynArr[i] = yn;
    mun += xn;
    mvn += yn;
  }
  mx /= n;
  my /= n;
  mun /= n;
  mvn /= n;

  let dWorld = 0;
  let dCam = 0;
  for (let i = 0; i < n; i++) {
    dWorld += Math.hypot(corrs[i].X - mx, corrs[i].Y - my);
    dCam += Math.hypot(xnArr[i] - mun, ynArr[i] - mvn);
  }
  if (dWorld < 1e-9 || dCam < 1e-9) return null;

  const sW = (Math.SQRT2 * n) / dWorld;
  const sC = (Math.SQRT2 * n) / dCam;

  // Build 8x8 normal equations for h = [h0..h7] with h8 = 1 using normalized points.
  // Actually, solve smallest singular vector of A^T A (9x9 symmetric PSD) via inverse iteration!
  // That avoids any division-by-zero when h8 ~ 0.
  const ATA = new Float64Array(81);
  const addRow = (row: number[]) => {
    for (let r = 0; r < 9; r++) {
      const rv = row[r];
      if (rv === 0) continue;
      for (let c = r; c < 9; c++) {
        ATA[r * 9 + c] += rv * row[c];
      }
    }
  };

  for (let i = 0; i < n; i++) {
    const X = (corrs[i].X - mx) * sW;
    const Y = (corrs[i].Y - my) * sW;
    const u = (xnArr[i] - mun) * sC;
    const v = (ynArr[i] - mvn) * sC;

    addRow([-X, -Y, -1, 0, 0, 0, u * X, u * Y, u]);
    addRow([0, 0, 0, -X, -Y, -1, v * X, v * Y, v]);
  }
  // Symmetrize ATA.
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < r; c++) {
      ATA[r * 9 + c] = ATA[c * 9 + r];
    }
  }

  const hNorm = smallestEigenvectorSymmetric(ATA, 9);
  if (!hNorm) return null;

  // Denormalize H = T_c^{-1} * H_norm * T_w where H maps [X, Y, 1] -> [xn, yn, 1].
  const Tw = [sW, 0, -sW * mx, 0, sW, -sW * my, 0, 0, 1];
  const TcInv = [1 / sC, 0, mun, 0, 1 / sC, mvn, 0, 0, 1];
  const H = mat3Mul(TcInv, mat3Mul(hNorm, Tw));

  // Extract columns of H: H ~ [r1, r2, t].
  const c1: [number, number, number] = [H[0], H[3], H[6]];
  const c2: [number, number, number] = [H[1], H[4], H[7]];
  const c3: [number, number, number] = [H[2], H[5], H[8]];

  const n1 = Math.hypot(c1[0], c1[1], c1[2]);
  const n2 = Math.hypot(c2[0], c2[1], c2[2]);
  if (n1 < 1e-9 || n2 < 1e-9) return null;

  const scale = 0.5 * (n1 + n2);
  let sign = 1;
  // Ensure board origin or centroid lies in front of camera (z_cam > 0).
  const centroidZ = (H[6] * mx + H[7] * my + H[8]) / scale;
  if (centroidZ < 0) sign = -1;

  const r1: [number, number, number] = [(sign * c1[0]) / n1, (sign * c1[1]) / n1, (sign * c1[2]) / n1];
  const r2: [number, number, number] = [(sign * c2[0]) / n2, (sign * c2[1]) / n2, (sign * c2[2]) / n2];
  const r3: [number, number, number] = [
    r1[1] * r2[2] - r1[2] * r2[1],
    r1[2] * r2[0] - r1[0] * r2[2],
    r1[0] * r2[1] - r1[1] * r2[0],
  ];

  const R = projectToSO3([
    r1[0], r2[0], r3[0],
    r1[1], r2[1], r3[1],
    r1[2], r2[2], r3[2],
  ]);
  const t: [number, number, number] = [
    (sign * c3[0]) / scale,
    (sign * c3[1]) / scale,
    (sign * c3[2]) / scale,
  ];

  return { R, t };
}

/**
 * Huber-weighted Levenberg-Marquardt refinement on SE(3) with optional Brown-Conrady `(k1, k2)`:
 *   R_new = exp([w]_x) * R,  t_new = t + dt
 */
export function refinePoseLM(
  corrs: Correspondence2D3D[],
  K: DistortedCameraIntrinsics,
  initR: number[],
  initT: [number, number, number],
  maxIters = 20,
): { R: number[]; t: [number, number, number]; reprojErrorPx: number } {
  let R = projectToSO3(initR);
  let t: [number, number, number] = [initT[0], initT[1], initT[2]];
  let lambda = 1e-3;
  const huberDelta = 3.0; // pixels
  const k1 = K.k1 ?? 0;
  const k2 = K.k2 ?? 0;
  const hasDist = k1 !== 0 || k2 !== 0;

  const evalCost = (Rc: number[], tc: [number, number, number]) => {
    let huberLoss = 0;
    let errSum = 0;
    let valid = 0;
    for (let i = 0; i < corrs.length; i++) {
      const c = corrs[i];
      const xc = Rc[0] * c.X + Rc[1] * c.Y + Rc[2] * c.Z + tc[0];
      const yc = Rc[3] * c.X + Rc[4] * c.Y + Rc[5] * c.Z + tc[1];
      const zc = Rc[6] * c.X + Rc[7] * c.Y + Rc[8] * c.Z + tc[2];
      if (zc <= 1e-4) return { huberLoss: Infinity, meanErr: Infinity };
      const xn = xc / zc;
      const yn = yc / zc;
      let xd = xn;
      let yd = yn;
      if (hasDist) {
        const r2 = xn * xn + yn * yn;
        const radial = 1 + k1 * r2 + k2 * r2 * r2;
        xd *= radial;
        yd *= radial;
      }
      const ru = K.fx * xd + K.cx - c.u;
      const rv = K.fy * yd + K.cy - c.v;
      const e = Math.hypot(ru, rv);
      errSum += e;
      valid++;
      huberLoss += e <= huberDelta ? 0.5 * e * e : huberDelta * (e - 0.5 * huberDelta);
    }
    return { huberLoss, meanErr: valid > 0 ? errSum / valid : Infinity };
  };

  let cur = evalCost(R, t);

  for (let iter = 0; iter < maxIters; iter++) {
    // 6x6 normal matrix H = J^T W J, 6-vector g = J^T W r.
    const H = new Float64Array(36);
    const g = new Float64Array(6);

    for (let i = 0; i < corrs.length; i++) {
      const c = corrs[i];
      const rx = R[0] * c.X + R[1] * c.Y + R[2] * c.Z;
      const ry = R[3] * c.X + R[4] * c.Y + R[5] * c.Z;
      const rz = R[6] * c.X + R[7] * c.Y + R[8] * c.Z;
      const xc = rx + t[0];
      const yc = ry + t[1];
      const zc = rz + t[2];
      if (zc <= 1e-4) continue;

      const invZ = 1 / zc;
      const xn = xc * invZ;
      const yn = yc * invZ;

      let dux: number;
      let duy: number;
      let duz: number;
      let dvx: number;
      let dvy: number;
      let dvz: number;
      let ru: number;
      let rv: number;

      if (!hasDist) {
        const invZ2 = invZ * invZ;
        ru = K.fx * xn + K.cx - c.u;
        rv = K.fy * yn + K.cy - c.v;
        dux = K.fx * invZ;
        duy = 0;
        duz = -K.fx * xc * invZ2;
        dvx = 0;
        dvy = K.fy * invZ;
        dvz = -K.fy * yc * invZ2;
      } else {
        const r2 = xn * xn + yn * yn;
        const D = 1 + k1 * r2 + k2 * r2 * r2;
        const dDdr2 = k1 + 2 * k2 * r2;
        const xd = xn * D;
        const yd = yn * D;
        ru = K.fx * xd + K.cx - c.u;
        rv = K.fy * yd + K.cy - c.v;

        const dxd_dxn = D + 2 * xn * xn * dDdr2;
        const dxd_dyn = 2 * xn * yn * dDdr2;
        const dyd_dxn = dxd_dyn;
        const dyd_dyn = D + 2 * yn * yn * dDdr2;

        // dxn/d(xc,yc,zc) = [invZ, 0, -xn*invZ], dyn/d(xc,yc,zc) = [0, invZ, -yn*invZ]
        dux = K.fx * dxd_dxn * invZ;
        duy = K.fx * dxd_dyn * invZ;
        duz = -K.fx * (dxd_dxn * xn + dxd_dyn * yn) * invZ;

        dvx = K.fy * dyd_dxn * invZ;
        dvy = K.fy * dyd_dyn * invZ;
        dvz = -K.fy * (dyd_dxn * xn + dyd_dyn * yn) * invZ;
      }

      const e = Math.hypot(ru, rv);
      const w = e <= huberDelta ? 1.0 : huberDelta / e;

      // d(rx, ry, rz)/d(wx, wy, wz) = [[0, rz, -ry], [-rz, 0, rx], [ry, -rx, 0]]
      const Ju = [
        -duy * rz + duz * ry,
        dux * rz - duz * rx,
        -dux * ry + duy * rx,
        dux,
        duy,
        duz,
      ];
      const Jv = [
        -dvy * rz + dvz * ry,
        dvx * rz - dvz * rx,
        -dvx * ry + dvy * rx,
        dvx,
        dvy,
        dvz,
      ];

      for (let a = 0; a < 6; a++) {
        g[a] += w * (Ju[a] * ru + Jv[a] * rv);
        for (let b = a; b < 6; b++) {
          H[a * 6 + b] += w * (Ju[a] * Ju[b] + Jv[a] * Jv[b]);
        }
      }
    }

    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < a; b++) {
        H[a * 6 + b] = H[b * 6 + a];
      }
      H[a * 6 + a] += lambda * (H[a * 6 + a] + 1e-6);
    }

    // Solve H * delta = -g
    const rhs = new Float64Array(6);
    for (let a = 0; a < 6; a++) rhs[a] = -g[a];
    const delta = solveLinearSystem(H, rhs, 6);
    if (!delta) break;

    const dR = expSO3(delta[0], delta[1], delta[2]);
    const candR = projectToSO3(mat3Mul(dR, R));
    const candT: [number, number, number] = [
      t[0] + delta[3],
      t[1] + delta[4],
      t[2] + delta[5],
    ];
    const cand = evalCost(candR, candT);

    if (cand.huberLoss < cur.huberLoss) {
      const stepNorm = Math.hypot(delta[0], delta[1], delta[2], delta[3], delta[4], delta[5]);
      R = candR;
      t = candT;
      cur = cand;
      lambda = Math.max(1e-7, lambda * 0.3);
      if (stepNorm < 1e-7) break;
    } else {
      lambda = Math.min(1e6, lambda * 5.0);
    }
  }

  return { R, t, reprojErrorPx: cur.meanErr };
}

/** Rodrigues exponential map so(3) -> SO(3). */
export function expSO3(wx: number, wy: number, wz: number): number[] {
  const theta = Math.hypot(wx, wy, wz);
  if (theta < 1e-10) {
    return [1, -wz, wy, wz, 1, -wx, -wy, wx, 1];
  }
  const ux = wx / theta;
  const uy = wy / theta;
  const uz = wz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const omc = 1 - c;
  return [
    c + ux * ux * omc,
    ux * uy * omc - uz * s,
    ux * uz * omc + uy * s,
    uy * ux * omc + uz * s,
    c + uy * uy * omc,
    uy * uz * omc - ux * s,
    uz * ux * omc - uy * s,
    uz * uy * omc + ux * s,
    c + uz * uz * omc,
  ];
}

/** Projects a near-orthogonal 3x3 matrix onto SO(3) via polar decomposition iterations. */
export function projectToSO3(M: number[]): number[] {
  let R = M.slice();
  for (let iter = 0; iter < 6; iter++) {
    const invT = mat3InverseTranspose(R);
    if (!invT) break;
    for (let i = 0; i < 9; i++) {
      R[i] = 0.5 * (R[i] + invT[i]);
    }
  }
  if (mat3Det(R) < 0) {
    R = R.map((v) => -v);
  }
  return R;
}

export function mat3Mul(A: number[], B: number[]): number[] {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

function mat3Det(M: number[]): number {
  return (
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6])
  );
}

function mat3InverseTranspose(M: number[]): number[] | null {
  const det = mat3Det(M);
  if (Math.abs(det) < 1e-12) return null;
  const invD = 1 / det;
  // Cofactor matrix divided by det is exactly (M^{-1})^T.
  return [
    (M[4] * M[8] - M[5] * M[7]) * invD,
    -(M[3] * M[8] - M[5] * M[6]) * invD,
    (M[3] * M[7] - M[4] * M[6]) * invD,
    -(M[1] * M[8] - M[2] * M[7]) * invD,
    (M[0] * M[8] - M[2] * M[6]) * invD,
    -(M[0] * M[7] - M[1] * M[6]) * invD,
    (M[1] * M[5] - M[2] * M[4]) * invD,
    -(M[0] * M[5] - M[2] * M[3]) * invD,
    (M[0] * M[4] - M[1] * M[3]) * invD,
  ];
}

/** Gaussian elimination with partial pivoting for small n x n systems. */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = M[col * n + c];
        M[col * n + c] = M[pivotRow * n + c];
        M[pivotRow * n + c] = tmp;
      }
      const tmpB = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpB;
    }

    const diag = M[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * n + col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) {
        M[r * n + c] -= factor * M[col * n + c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rhs[r];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r * n + c] * x[c];
    }
    x[r] = sum / M[r * n + r];
  }
  return x;
}

/**
 * Computes the unit eigenvector corresponding to the smallest eigenvalue of a small symmetric PSD
 * matrix using Jacobi eigenvalue iteration (guaranteed stable for n = 9).
 */
function smallestEigenvectorSymmetric(S: Float64Array, n: number): number[] | null {
  const A = new Float64Array(S);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < 50; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-13) continue;

        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        const s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r !== p && r !== q) {
            const arp = A[r * n + p];
            const arq = A[r * n + q];
            A[r * n + p] = c * arp - s * arq;
            A[p * n + r] = A[r * n + p];
            A[r * n + q] = s * arp + c * arq;
            A[q * n + r] = A[r * n + q];
          }
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-12) break;
  }

  let minIdx = 0;
  let minVal = A[0];
  for (let i = 1; i < n; i++) {
    if (A[i * n + i] < minVal) {
      minVal = A[i * n + i];
      minIdx = i;
    }
  }

  const eigVec: number[] = new Array(n);
  for (let r = 0; r < n; r++) {
    eigVec[r] = V[r * n + minIdx];
  }
  return eigVec;
}

/** Returns angular difference in degrees between two 3x3 rotation matrices. */
export function rotationAngleDeg(R1: readonly number[], R2: readonly number[]): number {
  if (R1.length !== 9 || R2.length !== 9) return 180;
  // tr(R1 * R2^T) = sum_i,j R1[i,j] * R2[i,j]
  let trace = 0;
  for (let i = 0; i < 9; i++) trace += R1[i] * R2[i];
  const cosTheta = Math.max(-1, Math.min(1, (trace - 1) * 0.5));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

/**
 * Estimates vertical camera FOV (degrees) from a single frame containing >= 2 spatially separated
 * board AprilTags via golden-section minimization of multi-tag reprojection residual.
 */
export function calibrateFovFromMultiTagFrame(
  detections: DetectedAprilTag[],
  boardTags: BoardTagSpec[],
  width: number,
  height: number,
  loFov = 36,
  hiFov = 92,
): { fovDeg: number; reprojErrorPx: number } | null {
  const tagMap = new Map(boardTags.map((t) => [t.id, t]));
  const matched = detections.filter((d) => tagMap.has(d.id));
  if (matched.length < 2) return null;

  // Require at least 6 cm center-to-center tag baseline so focal length is observable.
  let maxSpanM = 0;
  for (let i = 0; i < matched.length; i++) {
    const a = tagMap.get(matched[i].id)!;
    for (let j = i + 1; j < matched.length; j++) {
      const b = tagMap.get(matched[j].id)!;
      const d = Math.hypot(a.xM - b.xM, a.yM - b.yM);
      if (d > maxSpanM) maxSpanM = d;
    }
  }
  if (maxSpanM < 0.06) return null;

  const evalFov = (fovDeg: number): number => {
    const K = estimateCameraIntrinsics(width, height, fovDeg);
    const pose = solveBoardPoseFromTags(matched, boardTags, K, 0);
    return pose && Number.isFinite(pose.reprojErrorPx) ? pose.reprojErrorPx : 50;
  };

  let lo = loFov;
  let hi = hiFov;
  const invPhi = (Math.sqrt(5) - 1) / 2;
  let c = hi - invPhi * (hi - lo);
  let d = lo + invPhi * (hi - lo);
  let fc = evalFov(c);
  let fd = evalFov(d);

  for (let iter = 0; iter < 11; iter++) {
    if (fc < fd) {
      hi = d;
      d = c;
      fd = fc;
      c = hi - invPhi * (hi - lo);
      fc = evalFov(c);
    } else {
      lo = c;
      c = d;
      fc = fd;
      d = lo + invPhi * (hi - lo);
      fd = evalFov(d);
    }
  }

  const bestFov = 0.5 * (lo + hi);
  const reprojErrorPx = evalFov(bestFov);
  if (!Number.isFinite(reprojErrorPx) || reprojErrorPx > 1.8) return null;
  return { fovDeg: bestFov, reprojErrorPx };
}

/**
 * Jointly optimizes camera focal length (vertical FOV), Brown-Conrady radial distortion `(k1, k2)`,
 * and per-frame `SE(3)` board poses across one or more multi-tag views using Schur-complement
 * Huber-weighted Levenberg-Marquardt bundle adjustment.
 */
export function calibrateIntrinsicsAndDistortionFromMultiTagFrames(
  frames: MultiTagCalibrationFrame[],
  boardTags: BoardTagSpec[],
  width: number,
  height: number,
  options: IntrinsicsCalibrationOptions = {},
): IntrinsicsCalibrationResult | null {
  if (width <= 0 || height <= 0 || frames.length === 0) return null;

  const minFov = options.minFovDeg ?? 32;
  const maxFov = options.maxFovDeg ?? 96;
  const optimizeK2 = options.optimizeK2 ?? true;
  const maxIters = options.maxIterations ?? 24;
  const numIntr = optimizeK2 ? 3 : 2;
  const cx = width * 0.5;
  const cy = height * 0.5;

  const preparedFrames: {
    corrs: Correspondence2D3D[];
    detections: DetectedAprilTag[];
    tags: BoardTagSpec[];
    priorPose?: BoardCameraPose | null;
    R: number[];
    t: [number, number, number];
  }[] = [];

  let totalObs = 0;
  let maxSingleFrameBaseline = 0;
  const allTagCenters = new Map<number, [number, number]>();

  for (const frame of frames) {
    const tags = frame.boardTags ?? boardTags;
    const tagMap = new Map(tags.map((t) => [t.id, t]));
    const corrs: Correspondence2D3D[] = [];
    const matchedDets: DetectedAprilTag[] = [];

    for (const det of frame.detections) {
      const spec = tagMap.get(det.id);
      if (!spec) continue;
      matchedDets.push(det);
      allTagCenters.set(spec.id, [spec.xM, spec.yM]);
      const wc = getTagBoardCorners(spec);
      for (let i = 0; i < 4; i++) {
        corrs.push({
          X: wc[i][0],
          Y: wc[i][1],
          Z: wc[i][2],
          u: det.corners[i].x,
          v: det.corners[i].y,
        });
      }
    }

    if (corrs.length < 4) continue;
    for (let i = 0; i < matchedDets.length; i++) {
      const a = tagMap.get(matchedDets[i].id)!;
      for (let j = i + 1; j < matchedDets.length; j++) {
        const b = tagMap.get(matchedDets[j].id)!;
        maxSingleFrameBaseline = Math.max(maxSingleFrameBaseline, Math.hypot(a.xM - b.xM, a.yM - b.yM));
      }
    }
    totalObs += corrs.length;
    preparedFrames.push({
      corrs,
      detections: matchedDets,
      tags,
      priorPose: frame.priorPose,
      R: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      t: [0, 0, 0.5],
    });
  }

  if (preparedFrames.length === 0 || totalObs < 8) return null;
  // Require geometric observability: either >= 2 separated tags in one view or >= 2 distinct frames.
  if (preparedFrames.length === 1 && maxSingleFrameBaseline < 0.06) return null;

  // 1. Coarse FOV initialization across candidate angles.
  const fovCandidates: number[] = [];
  if (options.initialFovDeg !== undefined && Number.isFinite(options.initialFovDeg)) {
    fovCandidates.push(Math.max(minFov, Math.min(maxFov, options.initialFovDeg)));
  }
  for (let f = minFov + 4; f <= maxFov - 4; f += 8) {
    fovCandidates.push(f);
  }

  let bestInitFov = fovCandidates[0] ?? 60;
  let bestInitErr = Infinity;

  for (const candFov of fovCandidates) {
    const K0 = estimateCameraIntrinsics(width, height, candFov);
    let errSum = 0;
    let solvedCount = 0;
    for (let j = 0; j < preparedFrames.length; j++) {
      const fr = preparedFrames[j];
      const p = solveBoardPoseFromTags(fr.detections, fr.tags, K0, 0, fr.priorPose);
      if (p && Number.isFinite(p.reprojErrorPx)) {
        errSum += p.reprojErrorPx * fr.corrs.length;
        solvedCount += fr.corrs.length;
      }
    }
    if (solvedCount >= 8) {
      const meanErr = errSum / solvedCount;
      if (meanErr < bestInitErr) {
        bestInitErr = meanErr;
        bestInitFov = candFov;
      }
    }
  }

  // Initialize each frame's SE(3) pose at bestInitFov.
  const initK = estimateCameraIntrinsics(width, height, bestInitFov);
  const activeFrames: typeof preparedFrames = [];
  for (const fr of preparedFrames) {
    const p = solveBoardPoseFromTags(fr.detections, fr.tags, initK, 0, fr.priorPose);
    if (p) {
      fr.R = p.R;
      fr.t = p.t;
      activeFrames.push(fr);
    }
  }
  if (activeFrames.length === 0) return null;

  const activeObs = activeFrames.reduce((acc, fr) => acc + fr.corrs.length, 0);
  if (activeObs < 8) return null;

  // Parameterize focal length via normalized alphaF = f / height so [alphaF, k1, k2] are O(1).
  const fMin = (height * 0.5) / Math.tan((maxFov * Math.PI) / 360);
  const fMax = (height * 0.5) / Math.tan((minFov * Math.PI) / 360);
  let alphaF = initK.fx / height;
  let k1 = 0;
  let k2 = 0;

  const huberDelta = 3.0;
  const kPriorW = 0.25; // gentle regularizer if radial span is narrow

  const evalBundle = (
    aF: number,
    ck1: number,
    ck2: number,
    poses: { R: number[]; t: [number, number, number] }[],
  ): { huberLoss: number; meanErr: number } => {
    const f = aF * height;
    let huberLoss = 0.5 * kPriorW * (ck1 * ck1 + ck2 * ck2);
    let errSum = 0;
    let cnt = 0;

    for (let j = 0; j < activeFrames.length; j++) {
      const corrs = activeFrames[j].corrs;
      const { R, t } = poses[j];
      for (let i = 0; i < corrs.length; i++) {
        const c = corrs[i];
        const xc = R[0] * c.X + R[1] * c.Y + R[2] * c.Z + t[0];
        const yc = R[3] * c.X + R[4] * c.Y + R[5] * c.Z + t[1];
        const zc = R[6] * c.X + R[7] * c.Y + R[8] * c.Z + t[2];
        if (zc <= 1e-4) return { huberLoss: Infinity, meanErr: Infinity };
        const xn = xc / zc;
        const yn = yc / zc;
        const r2 = xn * xn + yn * yn;
        const radial = 1 + ck1 * r2 + ck2 * r2 * r2;
        const ru = f * xn * radial + cx - c.u;
        const rv = f * yn * radial + cy - c.v;
        const e = Math.hypot(ru, rv);
        errSum += e;
        cnt++;
        huberLoss += e <= huberDelta ? 0.5 * e * e : huberDelta * (e - 0.5 * huberDelta);
      }
    }
    return { huberLoss, meanErr: cnt > 0 ? errSum / cnt : Infinity };
  };

  let curPoses = activeFrames.map((fr) => ({ R: fr.R.slice(), t: [...fr.t] as [number, number, number] }));
  let curCost = evalBundle(alphaF, k1, k2, curPoses);
  let lambda = 1e-3;

  // 2. Schur-complement Levenberg-Marquardt joint optimization over [alphaF, k1, k2] + all frame poses.
  for (let iter = 0; iter < maxIters; iter++) {
    const f = alphaF * height;
    const Hcc = new Float64Array(numIntr * numIntr);
    const gc = new Float64Array(numIntr);
    if (numIntr >= 2) {
      Hcc[1 * numIntr + 1] += kPriorW;
      gc[1] += kPriorW * k1;
    }
    if (numIntr >= 3) {
      Hcc[2 * numIntr + 2] += kPriorW;
      gc[2] += kPriorW * k2;
    }

    const HcpList: Float64Array[] = [];
    const HppInvList: Float64Array[] = [];
    const gpList: Float64Array[] = [];

    let abortStep = false;
    for (let j = 0; j < activeFrames.length; j++) {
      const corrs = activeFrames[j].corrs;
      const { R, t } = curPoses[j];
      const Hpp = new Float64Array(36);
      const Hcp = new Float64Array(numIntr * 6);
      const gp = new Float64Array(6);

      for (let i = 0; i < corrs.length; i++) {
        const c = corrs[i];
        const rx = R[0] * c.X + R[1] * c.Y + R[2] * c.Z;
        const ry = R[3] * c.X + R[4] * c.Y + R[5] * c.Z;
        const rz = R[6] * c.X + R[7] * c.Y + R[8] * c.Z;
        const xc = rx + t[0];
        const yc = ry + t[1];
        const zc = rz + t[2];
        if (zc <= 1e-4) continue;

        const invZ = 1 / zc;
        const xn = xc * invZ;
        const yn = yc * invZ;
        const r2 = xn * xn + yn * yn;
        const r4 = r2 * r2;
        const D = 1 + k1 * r2 + k2 * r4;
        const dDdr2 = k1 + 2 * k2 * r2;
        const xd = xn * D;
        const yd = yn * D;

        const ru = f * xd + cx - c.u;
        const rv = f * yd + cy - c.v;
        const e = Math.hypot(ru, rv);
        const w = e <= huberDelta ? 1.0 : huberDelta / e;

        // Pose Jacobian (2x6)
        const dxd_dxn = D + 2 * xn * xn * dDdr2;
        const dxd_dyn = 2 * xn * yn * dDdr2;
        const dyd_dxn = dxd_dyn;
        const dyd_dyn = D + 2 * yn * yn * dDdr2;

        const dux = f * dxd_dxn * invZ;
        const duy = f * dxd_dyn * invZ;
        const duz = -f * (dxd_dxn * xn + dxd_dyn * yn) * invZ;
        const dvx = f * dyd_dxn * invZ;
        const dvy = f * dyd_dyn * invZ;
        const dvz = -f * (dyd_dxn * xn + dyd_dyn * yn) * invZ;

        const Jpu = [-duy * rz + duz * ry, dux * rz - duz * rx, -dux * ry + duy * rx, dux, duy, duz];
        const Jpv = [-dvy * rz + dvz * ry, dvx * rz - dvz * rx, -dvx * ry + dvy * rx, dvx, dvy, dvz];

        // Intrinsics Jacobian (2xnumIntr): [alphaF, k1, (k2)]
        const Jcu = [height * xd, f * xn * r2, f * xn * r4];
        const Jcv = [height * yd, f * yn * r2, f * yn * r4];

        for (let a = 0; a < numIntr; a++) {
          gc[a] += w * (Jcu[a] * ru + Jcv[a] * rv);
          for (let b = a; b < numIntr; b++) {
            Hcc[a * numIntr + b] += w * (Jcu[a] * Jcu[b] + Jcv[a] * Jcv[b]);
          }
          for (let b = 0; b < 6; b++) {
            Hcp[a * 6 + b] += w * (Jcu[a] * Jpu[b] + Jcv[a] * Jpv[b]);
          }
        }

        for (let a = 0; a < 6; a++) {
          gp[a] += w * (Jpu[a] * ru + Jpv[a] * rv);
          for (let b = a; b < 6; b++) {
            Hpp[a * 6 + b] += w * (Jpu[a] * Jpu[b] + Jpv[a] * Jpv[b]);
          }
        }
      }

      for (let a = 0; a < 6; a++) {
        for (let b = 0; b < a; b++) Hpp[a * 6 + b] = Hpp[b * 6 + a];
        Hpp[a * 6 + a] += lambda * (Hpp[a * 6 + a] + 1e-6);
      }

      const invHpp = invertSymmetric6x6(Hpp);
      if (!invHpp) {
        abortStep = true;
        break;
      }

      HcpList.push(Hcp);
      HppInvList.push(invHpp);
      gpList.push(gp);
    }

    if (abortStep) {
      lambda = Math.min(1e6, lambda * 5);
      continue;
    }

    for (let a = 0; a < numIntr; a++) {
      for (let b = 0; b < a; b++) Hcc[a * numIntr + b] = Hcc[b * numIntr + a];
      Hcc[a * numIntr + a] += lambda * (Hcc[a * numIntr + a] + 1e-4);
    }

    // Schur complement: S = Hcc - sum_j Hcp_j * invHpp_j * Hcp_j^T
    const S = new Float64Array(Hcc);
    const rhsC = new Float64Array(numIntr);
    for (let a = 0; a < numIntr; a++) rhsC[a] = -gc[a];

    for (let j = 0; j < activeFrames.length; j++) {
      const Hcp = HcpList[j];
      const invHpp = HppInvList[j];
      const gp = gpList[j];

      // tmp = invHpp * gp (6x1)
      const invGp = new Float64Array(6);
      for (let r = 0; r < 6; r++) {
        let sum = 0;
        for (let c = 0; c < 6; c++) sum += invHpp[r * 6 + c] * gp[c];
        invGp[r] = sum;
      }
      for (let a = 0; a < numIntr; a++) {
        let sum = 0;
        for (let c = 0; c < 6; c++) sum += Hcp[a * 6 + c] * invGp[c];
        rhsC[a] += sum;
      }

      // M = Hcp * invHpp (numIntr x 6)
      const M = new Float64Array(numIntr * 6);
      for (let a = 0; a < numIntr; a++) {
        for (let c = 0; c < 6; c++) {
          let sum = 0;
          for (let k = 0; k < 6; k++) sum += Hcp[a * 6 + k] * invHpp[k * 6 + c];
          M[a * 6 + c] = sum;
        }
      }

      for (let a = 0; a < numIntr; a++) {
        for (let b = 0; b < numIntr; b++) {
          let sum = 0;
          for (let c = 0; c < 6; c++) sum += M[a * 6 + c] * Hcp[b * 6 + c];
          S[a * numIntr + b] -= sum;
        }
      }
    }

    const dc = solveLinearSystem(S, rhsC, numIntr);
    if (!dc) {
      lambda = Math.min(1e6, lambda * 5);
      continue;
    }

    const candAlphaF = Math.max(fMin / height, Math.min(fMax / height, alphaF + dc[0]));
    const candK1 = Math.max(-0.85, Math.min(0.85, k1 + (numIntr >= 2 ? dc[1] : 0)));
    const candK2 = Math.max(-0.85, Math.min(0.85, k2 + (numIntr >= 3 ? dc[2] : 0)));
    const actualDc = [candAlphaF - alphaF, candK1 - k1, candK2 - k2];

    const candPoses: { R: number[]; t: [number, number, number] }[] = [];
    let maxStep = Math.hypot(actualDc[0], actualDc[1], actualDc[2]);

    for (let j = 0; j < activeFrames.length; j++) {
      const Hcp = HcpList[j];
      const invHpp = HppInvList[j];
      const gp = gpList[j];

      const rhsP = new Float64Array(6);
      for (let c = 0; c < 6; c++) {
        let sum = -gp[c];
        for (let a = 0; a < numIntr; a++) sum -= Hcp[a * 6 + c] * actualDc[a];
        rhsP[c] = sum;
      }

      const dp = new Float64Array(6);
      for (let r = 0; r < 6; r++) {
        let sum = 0;
        for (let c = 0; c < 6; c++) sum += invHpp[r * 6 + c] * rhsP[c];
        dp[r] = sum;
      }
      maxStep = Math.max(maxStep, Math.hypot(dp[0], dp[1], dp[2], dp[3], dp[4], dp[5]));

      const dR = expSO3(dp[0], dp[1], dp[2]);
      candPoses.push({
        R: projectToSO3(mat3Mul(dR, curPoses[j].R)),
        t: [curPoses[j].t[0] + dp[3], curPoses[j].t[1] + dp[4], curPoses[j].t[2] + dp[5]],
      });
    }

    const candCost = evalBundle(candAlphaF, candK1, candK2, candPoses);
    if (candCost.huberLoss < curCost.huberLoss) {
      alphaF = candAlphaF;
      k1 = candK1;
      k2 = candK2;
      curPoses = candPoses;
      curCost = candCost;
      lambda = Math.max(1e-7, lambda * 0.3);
      if (maxStep < 1e-6) break;
    } else {
      lambda = Math.min(1e6, lambda * 5);
    }
  }

  if (!Number.isFinite(curCost.meanErr) || curCost.meanErr > 4.5) return null;

  const finalF = alphaF * height;
  const fovDeg = (2 * Math.atan(height / (2 * finalF)) * 180) / Math.PI;
  const cleanK1 = Math.abs(k1) < 1e-6 ? 0 : k1;
  const cleanK2 = optimizeK2 && Math.abs(k2) < 1e-6 ? 0 : optimizeK2 ? k2 : 0;

  return {
    intrinsics: {
      fx: finalF,
      fy: finalF,
      cx,
      cy,
      width,
      height,
      k1: cleanK1,
      k2: cleanK2,
    },
    fovDeg,
    k1: cleanK1,
    k2: cleanK2,
    reprojErrorPx: curCost.meanErr,
    frameCount: activeFrames.length,
    observationCount: activeObs,
  };
}

function invertSymmetric6x6(A: Float64Array): Float64Array | null {
  const inv = new Float64Array(36);
  const M = new Float64Array(A);
  for (let i = 0; i < 6; i++) inv[i * 6 + i] = 1;

  for (let col = 0; col < 6; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col * 6 + col]);
    for (let r = col + 1; r < 6; r++) {
      const v = Math.abs(M[r * 6 + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = 0; c < 6; c++) {
        const tmpM = M[col * 6 + c];
        M[col * 6 + c] = M[pivotRow * 6 + c];
        M[pivotRow * 6 + c] = tmpM;
        const tmpI = inv[col * 6 + c];
        inv[col * 6 + c] = inv[pivotRow * 6 + c];
        inv[pivotRow * 6 + c] = tmpI;
      }
    }

    const diag = M[col * 6 + col];
    const invDiag = 1 / diag;
    for (let c = 0; c < 6; c++) {
      M[col * 6 + c] *= invDiag;
      inv[col * 6 + c] *= invDiag;
    }

    for (let r = 0; r < 6; r++) {
      if (r === col) continue;
      const factor = M[r * 6 + col];
      if (factor === 0) continue;
      for (let c = 0; c < 6; c++) {
        M[r * 6 + c] -= factor * M[col * 6 + c];
        inv[r * 6 + c] -= factor * inv[col * 6 + c];
      }
    }
  }
  return inv;
}
