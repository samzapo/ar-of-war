import { BoardCameraPose, CameraIntrinsics, PlacedUnit } from '../types/game';
import { getCameraCenterInBoard, unprojectPixelToPlaneZ } from '../vision/pnpSolver';

export interface SyncFocusTarget {
  centerXM: number;
  centerYM: number;
  centerZM: number;
  radiusM: number;
  label: string;
  unitCount: number;
}

export interface SweepParallaxStats {
  count: number;
  spreadM: number;
  azimuthSpanDeg: number;
}

export interface HoldSweepPrompt {
  tone: 'need-pan' | 'good-arc' | 'ready';
  headline: string;
  detail: string;
}

/**
 * Computes the 3D centroid and enclosing guide radius for the unit(s) being synced so Live AR
 * highlights the exact pivot point the player should pan/arc around.
 */
export function computeSyncFocusTarget(
  units: PlacedUnit[],
  selectedUnitIds: string[],
): SyncFocusTarget | null {
  if (units.length === 0) return null;
  const selectedSet = new Set(selectedUnitIds);
  const selected = selectedSet.size > 0 ? units.filter((u) => selectedSet.has(u.id)) : [];
  const targets = selected.length > 0 ? selected : units;

  let sx = 0;
  let sy = 0;
  let minZ = Infinity;
  for (const u of targets) {
    sx += u.xM;
    sy += u.yM;
    if (u.zM < minZ) minZ = u.zM;
  }
  const cx = sx / targets.length;
  const cy = sy / targets.length;

  let maxR = 0;
  for (const u of targets) {
    const d = Math.hypot(u.xM - cx, u.yM - cy);
    if (d > maxR) maxR = d;
  }

  const radiusM = Math.max(0.055, Math.min(0.45, maxR + 0.045));
  const label =
    targets.length === 1
      ? targets[0].label
      : selected.length > 0
        ? `${targets.length} selected units`
        : `${targets.length} units`;

  return {
    centerXM: cx,
    centerYM: cy,
    centerZM: Number.isFinite(minZ) ? minZ : 0,
    radiusM,
    label,
    unitCount: targets.length,
  };
}

/**
 * Computes camera translation spread (meters) and horizontal viewing arc (degrees) around `focus`
 * across collected sweep frames.
 */
export function computeSweepParallaxStats(
  frames: { pose: BoardCameraPose }[],
  focus?: Pick<SyncFocusTarget, 'centerXM' | 'centerYM'> | null,
): SweepParallaxStats {
  const count = frames.length;
  if (count <= 1) return { count, spreadM: 0, azimuthSpanDeg: 0 };

  const centers = frames.map((f) => getCameraCenterInBoard(f.pose));
  let spreadM = 0;
  for (let i = 0; i < centers.length; i++) {
    for (let j = i + 1; j < centers.length; j++) {
      const d = Math.hypot(
        centers[i][0] - centers[j][0],
        centers[i][1] - centers[j][1],
        centers[i][2] - centers[j][2],
      );
      if (d > spreadM) spreadM = d;
    }
  }

  let azimuthSpanDeg = 0;
  if (focus) {
    const angles = centers
      .map((c) => Math.atan2(c[1] - focus.centerYM, c[0] - focus.centerXM))
      .sort((a, b) => a - b);
    if (angles.length >= 2) {
      // Smallest enclosing circular arc = 2*pi minus the largest gap between consecutive angles.
      let maxGap = angles[0] + Math.PI * 2 - angles[angles.length - 1];
      for (let i = 1; i < angles.length; i++) {
        const gap = angles[i] - angles[i - 1];
        if (gap > maxGap) maxGap = gap;
      }
      azimuthSpanDeg = Math.round(((Math.PI * 2 - maxGap) * 180) / Math.PI);
    }
  }

  return { count, spreadM, azimuthSpanDeg };
}

/**
 * Decides whether the current live camera frame adds a sharp, geometrically useful viewpoint
 * during a hold-to-pan Sync sweep.
 */
export function shouldAcceptHoldSweepFrame(
  existingCenters: [number, number, number][],
  candidateCenter: [number, number, number],
  lastCapturedMs: number,
  nowMs: number,
  motionDelta: number,
  maxFrames = 14,
): boolean {
  if (existingCenters.length >= maxFrames) return false;
  if (existingCenters.length === 0) return true;

  const dt = nowMs - lastCapturedMs;
  if (dt < 140) return false;

  // Reject sudden motion-blurred frames unless we haven't captured in > 750 ms.
  if (motionDelta > 14 && dt < 750) return false;

  let minDist = Infinity;
  for (const prev of existingCenters) {
    const d = Math.hypot(
      candidateCenter[0] - prev[0],
      candidateCenter[1] - prev[1],
      candidateCenter[2] - prev[2],
    );
    if (d < minDist) minDist = d;
  }

  // Capture whenever the camera moved >= 4 cm to a fresh angle, or periodically every 320 ms.
  return minDist >= 0.04 || dt >= 320;
}

/**
 * Formats live player instructions while holding the Sync button to sweep around the focus target.
 */
export function formatHoldSweepPrompt(
  stats: SweepParallaxStats,
  focus: SyncFocusTarget | null,
  hasPoseLock: boolean,
): HoldSweepPrompt {
  const targetName = focus ? focus.label : 'target area';
  if (!hasPoseLock && stats.count === 0) {
    return {
      tone: 'need-pan',
      headline: 'Aim at an AprilTag to lock',
      detail: `Hold Sync & point briefly at a board tag, then pan smoothly around ${targetName}.`,
    };
  }
  const spreadCm = Math.round(stats.spreadM * 100);
  if (stats.spreadM < 0.09 || stats.count < 3) {
    return {
      tone: 'need-pan',
      headline: `Pan around glowing ring (${targetName})`,
      detail: `Keep target centered & slide camera 15–30 cm sideways while holding (${spreadCm} cm · ${stats.count} views)`,
    };
  }
  if (stats.spreadM < 0.18 || stats.count < 5) {
    return {
      tone: 'good-arc',
      headline: `3D parallax active — keep panning slightly`,
      detail: `Sweep another step around ${targetName} or release to locate (${spreadCm} cm · ${stats.azimuthSpanDeg}° · ${stats.count} views)`,
    };
  }
  return {
    tone: 'ready',
    headline: 'Great 3D arc — release Sync to locate!',
    detail: `Captured ${stats.count} crisp angles (${spreadCm} cm spread · ${stats.azimuthSpanDeg}° around ${targetName})`,
  };
}

/**
 * Projects the center of the camera frame onto the floor plane (`z = 0`) so the hold-to-pan
 * Sync pivot circle starts directly where the player is aiming and stays affixed in world space.
 */
export function computeCameraCenterFloorFocusTarget(
  pose: BoardCameraPose | null | undefined,
  intrinsics: CameraIntrinsics | null | undefined,
  radiusM = 0.095,
  label = 'target area',
  unitCount = 1,
): SyncFocusTarget | null {
  if (!pose || !intrinsics || intrinsics.width <= 0 || intrinsics.height <= 0) return null;
  if (!Number.isFinite(pose.R[8]) || pose.R[8] >= -0.05) return null;

  const cam = getCameraCenterInBoard(pose);
  if (!cam.every(Number.isFinite) || cam[2] < 0.08) return null;

  let hit = unprojectPixelToPlaneZ(pose, intrinsics, intrinsics.width * 0.5, intrinsics.height * 0.5, 0);
  if (hit) {
    const rayDist = Math.hypot(hit[0] - cam[0], hit[1] - cam[1], hit[2] - cam[2]);
    if (rayDist > 3.2 || !Number.isFinite(hit[0]) || !Number.isFinite(hit[1])) {
      hit = null;
    }
  }

  if (!hit) {
    // Shallow downward aim near horizon: project 1.2x height ahead along camera horizontal look axis.
    const hx = pose.R[6];
    const hy = pose.R[7];
    const hLen = Math.hypot(hx, hy);
    if (hLen < 1e-4) return null;
    const ahead = Math.min(2.0, Math.max(0.35, cam[2] * 1.4));
    hit = [cam[0] + (hx / hLen) * ahead, cam[1] + (hy / hLen) * ahead, 0];
  }

  return {
    centerXM: Math.max(-2.5, Math.min(2.5, hit[0])),
    centerYM: Math.max(-2.5, Math.min(2.5, hit[1])),
    centerZM: 0,
    radiusM: Math.max(0.06, Math.min(0.32, radiusM)),
    label,
    unitCount,
  };
}
