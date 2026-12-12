import { getTagBoardCorners } from '../board/boardConfig';
import { BoardCameraPose, BoardTagSpec, CameraIntrinsics } from '../types/game';
import { DetectedAprilTag } from './apriltagDetector';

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

/** Projects a 3D board point (meters, Z-up) into camera pixel coordinates. */
export function projectBoardPoint(
  pose: BoardCameraPose,
  K: CameraIntrinsics,
  pt: [number, number, number],
): { u: number; v: number; zCam: number } {
  const { R, t } = pose;
  const xCam = R[0] * pt[0] + R[1] * pt[1] + R[2] * pt[2] + t[0];
  const yCam = R[3] * pt[0] + R[4] * pt[1] + R[5] * pt[2] + t[1];
  const zCam = R[6] * pt[0] + R[7] * pt[1] + R[8] * pt[2] + t[2];
  return {
    u: (K.fx * xCam) / zCam + K.cx,
    v: (K.fy * yCam) / zCam + K.cy,
    zCam,
  };
}

/**
 * Intersects the camera ray through pixel (u, v) with a horizontal board plane Z = zPlaneM.
 * Returns null if the ray is parallel to or points away from the plane.
 */
export function unprojectPixelToPlaneZ(
  pose: BoardCameraPose,
  K: CameraIntrinsics,
  u: number,
  v: number,
  zPlaneM = 0,
): [number, number, number] | null {
  const { R, t } = pose;
  // Camera ray direction in camera frame:
  const dCamX = (u - K.cx) / K.fx;
  const dCamY = (v - K.cy) / K.fy;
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
  K: CameraIntrinsics,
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
        fromPrior.reprojErrorPx <= Math.max(2.4, refined.reprojErrorPx + 0.45) ||
        (planarFlipRisk && fromPrior.reprojErrorPx <= Math.max(2.8, refined.reprojErrorPx * 2.2));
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
  K: CameraIntrinsics,
): { R: number[]; t: [number, number, number] } | null {
  const n = corrs.length;

  // Hartley normalization for world (X, Y) and normalized camera coords (xn, yn).
  let mx = 0;
  let my = 0;
  let mun = 0;
  let mvn = 0;
  const xnArr = new Float64Array(n);
  const ynArr = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    mx += corrs[i].X;
    my += corrs[i].Y;
    const xn = (corrs[i].u - K.cx) / K.fx;
    const yn = (corrs[i].v - K.cy) / K.fy;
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
 * Huber-weighted Levenberg-Marquardt refinement on SE(3):
 *   R_new = exp([w]_x) * R,  t_new = t + dt
 */
export function refinePoseLM(
  corrs: Correspondence2D3D[],
  K: CameraIntrinsics,
  initR: number[],
  initT: [number, number, number],
  maxIters = 20,
): { R: number[]; t: [number, number, number]; reprojErrorPx: number } {
  let R = projectToSO3(initR);
  let t: [number, number, number] = [initT[0], initT[1], initT[2]];
  let lambda = 1e-3;
  const huberDelta = 3.0; // pixels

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
      const ru = (K.fx * xc) / zc + K.cx - c.u;
      const rv = (K.fy * yc) / zc + K.cy - c.v;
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
      const invZ2 = invZ * invZ;
      const ru = K.fx * xc * invZ + K.cx - c.u;
      const rv = K.fy * yc * invZ + K.cy - c.v;
      const e = Math.hypot(ru, rv);
      const w = e <= huberDelta ? 1.0 : huberDelta / e;

      // d(p_cam)/d(w) = -[R*p_w]_x,  d(p_cam)/d(dt) = I
      // Note: p_cam' = (I + [w]_x) R p_w + t + dt = p_cam + w x (R p_w) + dt.
      // For row u: du/d(xc, yc, zc) = [fx/z, 0, -fx*x/z^2]
      const dux = K.fx * invZ;
      const duz = -K.fx * xc * invZ2;
      // For row v: dv/d(xc, yc, zc) = [0, fy/z, -fy*y/z^2]
      const dvy = K.fy * invZ;
      const dvz = -K.fy * yc * invZ2;

      // w x r = [wy*rz - wz*ry, wz*rx - wx*rz, wx*ry - wy*rx]
      // d(rx, ry, rz)/d(wx, wy, wz) =
      //   [ 0,  rz, -ry]
      //   [-rz,  0,  rx]
      //   [ ry, -rx,  0]
      const Ju = [
        duz * ry,
        dux * rz - duz * rx,
        -dux * ry,
        dux,
        0,
        duz,
      ];
      const Jv = [
        -dvy * rz + dvz * ry,
        -dvz * rx,
        dvy * rx,
        0,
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
function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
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
