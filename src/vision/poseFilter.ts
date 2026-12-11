import { BoardCameraPose } from '../types/game';
import { expSO3, mat3Mul, projectToSO3 } from './pnpSolver';

/**
 * Smooths AprilTag PnP poses on SE(3) and uses browser DeviceMotion gyroscope deltas to bridge
 * brief tag dropouts (up to ~1.5 s) cleanly on iOS Safari and Android Chrome.
 */
export class PoseTrackerFilter {
  private current: BoardCameraPose | null = null;
  private lastVisionMs = 0;
  private gyroEnabled = false;
  private lastGyroMs = 0;
  private readonly maxHoldMs = 1600;

  private readonly onMotion = (ev: DeviceMotionEvent) => {
    const rr = ev.rotationRate;
    if (!rr || !this.current) return;
    const now = performance.now();
    if (this.lastGyroMs === 0) {
      this.lastGyroMs = now;
      return;
    }
    const dt = Math.min(0.05, (now - this.lastGyroMs) / 1000);
    this.lastGyroMs = now;
    if (dt <= 0) return;

    // Only integrate gyro dead-reckoning while vision hasn't updated in the last 50 ms.
    if (now - this.lastVisionMs < 50 || now - this.lastVisionMs > this.maxHoldMs) return;

    // DeviceMotionEvent rotationRate is deg/s on most browsers (alpha=Z, beta=X, gamma=Y).
    const deg2rad = Math.PI / 180;
    const wx = -(rr.beta ?? 0) * deg2rad * dt;
    const wy = (rr.gamma ?? 0) * deg2rad * dt;
    const wz = -(rr.alpha ?? 0) * deg2rad * dt;
    const dR = expSO3(wx, wy, wz);
    this.current = {
      ...this.current,
      R: projectToSO3(mat3Mul(dR, this.current.R)),
      visibleTagIds: [],
      timestampMs: now,
    };
  };

  async enableGyro(): Promise<boolean> {
    if (this.gyroEnabled || typeof window === 'undefined') return this.gyroEnabled;
    try {
      const dm = DeviceMotionEvent as unknown as {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      };
      if (typeof dm.requestPermission === 'function') {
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
  }

  /** Updates filter with a fresh vision PnP measurement (or returns gyro-held pose if null). */
  update(measured: BoardCameraPose | null, nowMs = performance.now()): BoardCameraPose | null {
    if (!measured) {
      if (this.current && nowMs - this.lastVisionMs <= this.maxHoldMs) {
        return this.current;
      }
      return null;
    }

    this.lastVisionMs = nowMs;

    if (!this.current || nowMs - this.current.timestampMs > 400) {
      this.current = { ...measured, timestampMs: nowMs };
      return this.current;
    }

    // Adaptive smoothing: jump faster when multiple tags agree with low reprojection error.
    const alpha = measured.visibleTagIds.length >= 2 && measured.reprojErrorPx < 2.0 ? 0.55 : 0.35;
    const R = projectToSO3(
      this.current.R.map((v, i) => (1 - alpha) * v + alpha * measured.R[i]),
    );
    const t: [number, number, number] = [
      (1 - alpha) * this.current.t[0] + alpha * measured.t[0],
      (1 - alpha) * this.current.t[1] + alpha * measured.t[1],
      (1 - alpha) * this.current.t[2] + alpha * measured.t[2],
    ];

    this.current = {
      R,
      t,
      reprojErrorPx: measured.reprojErrorPx,
      visibleTagIds: measured.visibleTagIds,
      timestampMs: nowMs,
    };
    return this.current;
  }

  getLatest(): BoardCameraPose | null {
    return this.current;
  }
}
