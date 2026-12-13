import { BoardCameraPose } from '../types/game';
import { expSO3, mat3Mul, projectToSO3, rotationAngleDeg } from './pnpSolver';

export interface WebXrDepthSample {
  width: number;
  height: number;
  /** Depth values in meters (Float32Array) or raw Uint16Array scaled by `rawValueToMeters`. */
  data: Float32Array | Uint16Array;
  rawValueToMeters?: number;
  timestampMs?: number;
}

export interface WebXrViewerSample {
  /** Camera position [x, y, z] in WebXR reference space (meters, Y-up right-handed). */
  position: [number, number, number];
  /** Camera orientation quaternion [qx, qy, qz, qw] in WebXR reference space (WebGL Y-up, -Z forward). */
  orientation: [number, number, number, number];
  timestampMs: number;
  /** Optional WebXR depth buffer from XRFrame.getDepthInformation(view). */
  depth?: WebXrDepthSample | null;
}

export interface WebXrFusionHook {
  /** Calibrates or refines the rigid XR-world -> Board alignment from a paired board pose + XR viewer pose. */
  anchorBoardFromXr(boardPose: BoardCameraPose, xrSample: WebXrViewerSample): void;
  /** Predicts a BoardCameraPose from a new WebXR viewer pose (returns null if not yet anchored). */
  updateFromWebXr(xrSample: WebXrViewerSample): BoardCameraPose | null;
  /** Returns true once XR-world -> Board alignment is established. */
  isAnchored(): boolean;
  /** Returns the most recent optional WebXR depth sample, if provided. */
  getLatestDepth(): WebXrDepthSample | null;
  /** Resets WebXR alignment and cached depth. */
  reset(): void;
}

interface XrBoardAlignment {
  /** Rotation mapping board coords -> XR reference coords. */
  R_xr_from_board: number[];
  /** Translation mapping board coords -> XR reference coords. */
  t_xr_from_board: [number, number, number];
}

/**
 * Smooths AprilTag / SLAM poses on SE(3), fuses browser `DeviceMotionEvent` gyro deltas
 * continuously as an attitude prediction prior (never waiting for a 50 ms vision dropout),
 * and exposes a clean hook for optional WebXR `immersive-ar` pose/depth fusion.
 */
export class PoseTrackerFilter {
  private current: BoardCameraPose | null = null;
  private lastVisionMs = 0;
  private gyroEnabled = false;
  private lastGyroMs = 0;
  private gyroStepsSinceVision = 0;
  private readonly maxHoldMs = 1600;

  private xrAlignment: XrBoardAlignment | null = null;
  private latestXrSample: WebXrViewerSample | null = null;
  private latestXrDepth: WebXrDepthSample | null = null;

  private readonly onMotion = (ev: DeviceMotionEvent) => {
    const rr = ev.rotationRate;
    if (!rr) return;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (this.lastGyroMs === 0) {
      this.lastGyroMs = now;
      return;
    }
    const dt = Math.min(0.05, Math.max(0, (now - this.lastGyroMs) / 1000));
    this.lastGyroMs = now;
    if (dt <= 0) return;

    this.applyGyroRateDegPerSec(
      { alpha: rr.alpha ?? 0, beta: rr.beta ?? 0, gamma: rr.gamma ?? 0 },
      dt,
      now,
    );
  };

  /**
   * Integrates a `DeviceMotionEvent`-convention gyro sample (deg/s) continuously as an
   * attitude prediction prior on `this.current.R` (both between vision frames and during dropouts).
   */
  applyGyroRateDegPerSec(
    rate: { alpha: number; beta: number; gamma: number },
    dtSec: number,
    nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
  ): BoardCameraPose | null {
    const deg2rad = Math.PI / 180;
    const wx = -rate.beta * deg2rad;
    const wy = rate.gamma * deg2rad;
    const wz = -rate.alpha * deg2rad;
    return this.applyGyroAngularVelocityRad(wx, wy, wz, dtSec, nowMs);
  }

  /**
   * Integrates camera-frame angular velocity (rad/s) over `dtSec` into the continuous
   * attitude prediction prior. Safe for deterministic Node/Vitest invocation.
   */
  applyGyroAngularVelocityRad(
    wxRadPerSec: number,
    wyRadPerSec: number,
    wzRadPerSec: number,
    dtSec: number,
    nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
  ): BoardCameraPose | null {
    if (!this.current || dtSec <= 0) return this.current;
    if (this.lastVisionMs > 0 && nowMs - this.lastVisionMs > this.maxHoldMs) {
      return null;
    }

    const clampedDt = Math.min(0.1, dtSec);
    const dR = expSO3(wxRadPerSec * clampedDt, wyRadPerSec * clampedDt, wzRadPerSec * clampedDt);
    const inDropout = nowMs - this.lastVisionMs >= 50;

    this.current = {
      ...this.current,
      R: projectToSO3(mat3Mul(dR, this.current.R)),
      visibleTagIds: inDropout ? [] : this.current.visibleTagIds,
      timestampMs: nowMs,
    };
    this.gyroStepsSinceVision++;
    return this.current;
  }

  async enableGyro(): Promise<boolean> {
    if (this.gyroEnabled || typeof window === 'undefined') return this.gyroEnabled;
    try {
      const dm = (typeof DeviceMotionEvent !== 'undefined' ? DeviceMotionEvent : null) as unknown as {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      } | null;
      if (dm && typeof dm.requestPermission === 'function') {
        const res = await dm.requestPermission();
        if (res !== 'granted') return false;
      }
      window.addEventListener('devicemotion', this.onMotion);
      this.gyroEnabled = true;
      return true;
    } catch {
      return false;
    }
  }

  disableGyro(): void {
    if (this.gyroEnabled && typeof window !== 'undefined') {
      window.removeEventListener('devicemotion', this.onMotion);
      this.gyroEnabled = false;
    }
  }

  reset(): void {
    this.current = null;
    this.lastVisionMs = 0;
    this.lastGyroMs = 0;
    this.gyroStepsSinceVision = 0;
    this.xrAlignment = null;
    this.latestXrSample = null;
    this.latestXrDepth = null;
  }

  /**
   * Returns the current continuous gyro-predicted (or WebXR-bridged) attitude rotation matrix
   * for use as a prior before running PnP/SLAM on the next camera frame.
   */
  getAttitudePrior(): number[] | null {
    return this.current ? this.current.R.slice() : null;
  }

  /**
   * Updates filter with a fresh vision PnP/SLAM measurement (or returns gyro/WebXR-held pose if null).
   * Because `this.current.R` is continuously propagated by gyro deltas between frames, complementary
   * fusion blends `measured.R` with the forward-predicted attitude prior rather than a stale pose.
   */
  update(
    measured: BoardCameraPose | null,
    nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now(),
  ): BoardCameraPose | null {
    if (!measured) {
      if (this.current && nowMs - this.lastVisionMs <= this.maxHoldMs) {
        return this.current;
      }
      if (this.latestXrSample && this.xrAlignment && nowMs - this.latestXrSample.timestampMs <= 400) {
        return this.predictBoardPoseFromXrSample(this.latestXrSample);
      }
      return null;
    }

    const hadGyroPrior = this.gyroStepsSinceVision > 0;
    this.gyroStepsSinceVision = 0;

    if (!this.current || nowMs - this.lastVisionMs > 400) {
      this.lastVisionMs = nowMs;
      this.current = { ...measured, R: measured.R.slice(), t: [...measured.t], timestampMs: nowMs };
      if (this.latestXrSample && Math.abs(nowMs - this.latestXrSample.timestampMs) < 120) {
        this.anchorBoardFromXr(this.current, this.latestXrSample);
      }
      return this.current;
    }

    this.lastVisionMs = nowMs;

    // Adaptive SE(3) complementary fusion against the continuous gyro-predicted attitude prior.
    const multiTagClean = measured.visibleTagIds.length >= 2 && measured.reprojErrorPx < 2.0;
    const baseAlpha = multiTagClean ? 0.58 : 0.36;
    const rotDisagreementDeg = rotationAngleDeg(this.current.R, measured.R);
    // When gyro prediction is active and vision is single/no-tag, lean slightly more on smooth gyro attitude.
    const alphaR =
      hadGyroPrior && !multiTagClean && rotDisagreementDeg < 18 ? baseAlpha * 0.85 : baseAlpha;
    const alphaT = baseAlpha;

    const R = projectToSO3(
      this.current.R.map((v, i) => (1 - alphaR) * v + alphaR * measured.R[i]),
    );
    const t: [number, number, number] = [
      (1 - alphaT) * this.current.t[0] + alphaT * measured.t[0],
      (1 - alphaT) * this.current.t[1] + alphaT * measured.t[1],
      (1 - alphaT) * this.current.t[2] + alphaT * measured.t[2],
    ];

    this.current = {
      R,
      t,
      reprojErrorPx: measured.reprojErrorPx,
      visibleTagIds: measured.visibleTagIds,
      timestampMs: nowMs,
    };

    // Keep optional WebXR->Board alignment calibrated whenever strong vision & XR coincide.
    if (
      this.latestXrSample &&
      Math.abs(nowMs - this.latestXrSample.timestampMs) < 100 &&
      (measured.visibleTagIds.length >= 1 || measured.reprojErrorPx < 1.5)
    ) {
      this.anchorBoardFromXr(this.current, this.latestXrSample);
    }

    return this.current;
  }

  getLatest(): BoardCameraPose | null {
    return this.current;
  }

  /** Anchors or smoothly updates the rigid WebXR-world -> Board alignment. */
  anchorBoardFromXr(boardPose: BoardCameraPose, xrSample: WebXrViewerSample): void {
    this.latestXrSample = xrSample;
    if (xrSample.depth) {
      this.latestXrDepth = xrSample.depth;
    }
    const { R_cv_from_xr, t_cv_from_xr } = webXrPoseToOpenCvExtrinsics(
      xrSample.position,
      xrSample.orientation,
    );
    const R_xr_from_cv = transpose3x3(R_cv_from_xr);
    const R_xr_from_board = projectToSO3(mat3Mul(R_xr_from_cv, boardPose.R));
    const dt: [number, number, number] = [
      boardPose.t[0] - t_cv_from_xr[0],
      boardPose.t[1] - t_cv_from_xr[1],
      boardPose.t[2] - t_cv_from_xr[2],
    ];
    const t_xr_from_board = mulMat3Vec(R_xr_from_cv, dt);

    if (!this.xrAlignment) {
      this.xrAlignment = { R_xr_from_board, t_xr_from_board };
      return;
    }

    const alpha = 0.25;
    this.xrAlignment = {
      R_xr_from_board: projectToSO3(
        this.xrAlignment.R_xr_from_board.map((v, i) => (1 - alpha) * v + alpha * R_xr_from_board[i]),
      ),
      t_xr_from_board: [
        (1 - alpha) * this.xrAlignment.t_xr_from_board[0] + alpha * t_xr_from_board[0],
        (1 - alpha) * this.xrAlignment.t_xr_from_board[1] + alpha * t_xr_from_board[1],
        (1 - alpha) * this.xrAlignment.t_xr_from_board[2] + alpha * t_xr_from_board[2],
      ],
    };
  }

  /** Ingests an optional WebXR `immersive-ar` viewer + depth sample and fuses/returns board pose. */
  updateFromWebXr(xrSample: WebXrViewerSample): BoardCameraPose | null {
    this.latestXrSample = xrSample;
    if (xrSample.depth) {
      this.latestXrDepth = xrSample.depth;
    }
    if (!this.xrAlignment) return null;

    const xrBoardPose = this.predictBoardPoseFromXrSample(xrSample);
    if (!this.current || xrSample.timestampMs - this.lastVisionMs >= 45) {
      this.current = xrBoardPose;
    } else {
      // Complementary blend with XR pose between vision frames.
      const a = 0.25;
      this.current = {
        R: projectToSO3(this.current.R.map((v, i) => (1 - a) * v + a * xrBoardPose.R[i])),
        t: [
          (1 - a) * this.current.t[0] + a * xrBoardPose.t[0],
          (1 - a) * this.current.t[1] + a * xrBoardPose.t[1],
          (1 - a) * this.current.t[2] + a * xrBoardPose.t[2],
        ],
        reprojErrorPx: this.current.reprojErrorPx,
        visibleTagIds: this.current.visibleTagIds,
        timestampMs: xrSample.timestampMs,
      };
    }
    return this.current;
  }

  isWebXrAnchored(): boolean {
    return this.xrAlignment !== null;
  }

  getLatestWebXrDepth(): WebXrDepthSample | null {
    return this.latestXrDepth;
  }

  /** Exposes a clean adapter interface for WebXR `immersive-ar` XRFrame pose/depth fusion. */
  getWebXrHook(): WebXrFusionHook {
    return {
      anchorBoardFromXr: (boardPose, xrSample) => this.anchorBoardFromXr(boardPose, xrSample),
      updateFromWebXr: (xrSample) => this.updateFromWebXr(xrSample),
      isAnchored: () => this.isWebXrAnchored(),
      getLatestDepth: () => this.getLatestWebXrDepth(),
      reset: () => {
        this.xrAlignment = null;
        this.latestXrSample = null;
        this.latestXrDepth = null;
      },
    };
  }

  private predictBoardPoseFromXrSample(xrSample: WebXrViewerSample): BoardCameraPose {
    const align = this.xrAlignment!;
    const { R_cv_from_xr, t_cv_from_xr } = webXrPoseToOpenCvExtrinsics(
      xrSample.position,
      xrSample.orientation,
    );
    const R = projectToSO3(mat3Mul(R_cv_from_xr, align.R_xr_from_board));
    const rt = mulMat3Vec(R_cv_from_xr, align.t_xr_from_board);
    const t: [number, number, number] = [
      rt[0] + t_cv_from_xr[0],
      rt[1] + t_cv_from_xr[1],
      rt[2] + t_cv_from_xr[2],
    ];
    return {
      R,
      t,
      reprojErrorPx: this.current?.reprojErrorPx ?? 1.2,
      visibleTagIds: [],
      timestampMs: xrSample.timestampMs,
    };
  }
}

function webXrPoseToOpenCvExtrinsics(
  posXr: [number, number, number],
  quat: [number, number, number, number],
): { R_cv_from_xr: number[]; t_cv_from_xr: [number, number, number] } {
  const [qx, qy, qz, qw] = quat;
  const norm = Math.hypot(qx, qy, qz, qw) || 1;
  const x = qx / norm;
  const y = qy / norm;
  const z = qz / norm;
  const w = qw / norm;

  // R_xr_from_glcam (row-major).
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;

  const r00 = 1 - 2 * (yy + zz);
  const r01 = 2 * (xy - wz);
  const r02 = 2 * (xz + wy);
  const r10 = 2 * (xy + wz);
  const r11 = 1 - 2 * (xx + zz);
  const r12 = 2 * (yz - wx);
  const r20 = 2 * (xz - wy);
  const r21 = 2 * (yz + wx);
  const r22 = 1 - 2 * (xx + yy);

  // OpenCV camera = diag(1, -1, -1) * WebGL camera, so R_cv_from_xr = (R_xr_from_gl * diag(1,-1,-1))^T.
  const R_cv_from_xr = [
    r00, r10, r20,
    -r01, -r11, -r21,
    -r02, -r12, -r22,
  ];
  const negPos: [number, number, number] = [-posXr[0], -posXr[1], -posXr[2]];
  const t_cv_from_xr = mulMat3Vec(R_cv_from_xr, negPos);
  return { R_cv_from_xr, t_cv_from_xr };
}

function transpose3x3(M: number[]): number[] {
  return [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];
}

function mulMat3Vec(M: number[], v: [number, number, number]): [number, number, number] {
  return [
    M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
    M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
    M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
  ];
}
