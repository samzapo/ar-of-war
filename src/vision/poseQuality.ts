import { BoardCameraPose, CameraIntrinsics, LocalizedFrameSnapshot } from '../types/game';
import { getCameraCenterInBoard } from './pnpSolver';
import type { SlamTrackingMode } from './visualSlam';

export interface LocalizationQualityResult {
  valid: boolean;
  reason: string;
  score: number;
  reprojErrorPx: number;
  tagCount: number;
  slamInliers: number;
}

/**
 * Evaluates whether a tracked pose is geometrically sane, low-residual, and sharp enough to display
 * as a well-localized frame or share with other players in the room.
 */
export function assessPoseLocalizationQuality(
  pose: BoardCameraPose | null,
  slamMode: SlamTrackingMode,
  slamInliers: number,
  motionDelta = 0,
): LocalizationQualityResult {
  if (!pose) {
    return { valid: false, reason: 'no_pose', score: -Infinity, reprojErrorPx: 999, tagCount: 0, slamInliers };
  }
  const tagCount = pose.visibleTagIds.length;
  const reproj = pose.reprojErrorPx;
  if (!Number.isFinite(reproj)) {
    return { valid: false, reason: 'invalid_reproj', score: -Infinity, reprojErrorPx: 999, tagCount, slamInliers };
  }

  const camCenter = getCameraCenterInBoard(pose);
  if (!camCenter.every((v) => Number.isFinite(v))) {
    return { valid: false, reason: 'non_finite_pose', score: -Infinity, reprojErrorPx: reproj, tagCount, slamInliers };
  }

  // Reject inverted/underground cameras and unphysically distant horizon PnP explosions.
  if (camCenter[2] < 0.12) {
    return { valid: false, reason: 'camera_too_low', score: -Infinity, reprojErrorPx: reproj, tagCount, slamInliers };
  }
  const distFromOrigin = Math.hypot(camCenter[0], camCenter[1], camCenter[2]);
  if (distFromOrigin > 4.5) {
    return { valid: false, reason: 'camera_too_far', score: -Infinity, reprojErrorPx: reproj, tagCount, slamInliers };
  }

  // Camera +Z in board coordinates (R[8]) must point noticeably downward toward the board.
  if (pose.R.length !== 9 || pose.R[8] >= -0.1) {
    return { valid: false, reason: 'invalid_view_angle', score: -Infinity, reprojErrorPx: reproj, tagCount, slamInliers };
  }

  // Skip blurry frames captured mid whip-pan.
  if (motionDelta > 10.5) {
    return { valid: false, reason: 'motion_blur', score: -Infinity, reprojErrorPx: reproj, tagCount, slamInliers };
  }

  let valid = false;
  let reason = 'ok';
  if (tagCount >= 2) {
    valid = reproj <= 2.4;
    if (!valid) reason = 'high_reproj_multitag';
  } else if (tagCount === 1) {
    const strongSlamSupport = slamMode === 'tag+slam' && slamInliers >= 10 && reproj <= 1.75;
    const tightSingleTag = reproj <= 1.3;
    valid = strongSlamSupport || tightSingleTag;
    if (!valid) reason = 'weak_single_tag';
  } else if (slamMode === 'slam') {
    valid = slamInliers >= 22 && reproj <= 2.0;
    if (!valid) reason = 'weak_slam';
  } else {
    valid = false;
    reason = 'no_vision_lock';
  }

  const score =
    tagCount * 20 +
    Math.min(40, slamInliers * 0.5) -
    reproj * 10 -
    motionDelta * 0.5;

  return {
    valid,
    reason,
    score,
    reprojErrorPx: reproj,
    tagCount,
    slamInliers,
  };
}

/**
 * Validates an incoming or persisted `LocalizedFrameSnapshot` before displaying it in the viewport.
 */
export function isValidLocalizedSnapshot(snap: LocalizedFrameSnapshot | null | undefined): snap is LocalizedFrameSnapshot {
  if (!snap || typeof snap.jpegDataUrl !== 'string' || !snap.jpegDataUrl.startsWith('data:image/')) {
    return false;
  }
  if (
    !snap.intrinsics ||
    snap.width <= 0 ||
    snap.height <= 0 ||
    !Number.isFinite(snap.intrinsics.fx) ||
    snap.intrinsics.fx <= 0
  ) {
    return false;
  }
  const slamMode: SlamTrackingMode =
    snap.tagCount > 0 && snap.slamInliers > 0
      ? 'tag+slam'
      : snap.tagCount > 0
        ? 'tag-lock'
        : 'slam';
  return assessPoseLocalizationQuality(snap.pose, slamMode, snap.slamInliers, 0).valid;
}

export interface OrbitCameraView {
  position: [number, number, number];
  target: [number, number, number];
}

/**
 * Converts a tracked AR camera pose (and optional pinhole intrinsics) into an equivalent
 * Z-up OrbitControls camera `position` + `target` looking at the same region of the table.
 */
export function computeOrbitViewFromArPose(
  pose: BoardCameraPose | null | undefined,
  intrinsics?: CameraIntrinsics | null,
  orbitFovDeg = 48,
): OrbitCameraView | null {
  if (!pose || pose.R.length !== 9 || pose.t.length !== 3) return null;
  if (!pose.R.every(Number.isFinite) || !pose.t.every(Number.isFinite)) return null;

  const [cx, cy, cz] = getCameraCenterInBoard(pose);
  if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz) || cz < 0.08) {
    return null;
  }

  const fwdLen = Math.hypot(pose.R[6], pose.R[7], pose.R[8]) || 1;
  const fxDir = pose.R[6] / fwdLen;
  const fyDir = pose.R[7] / fwdLen;
  const fzDir = pose.R[8] / fwdLen;
  // Camera must be looking downward toward the tabletop.
  if (fzDir >= -0.05) return null;

  const rawDistToBoard = cz / -fzDir;
  const distToBoard = Math.min(3.5, Math.max(0.2, rawDistToBoard));
  const tz = rawDistToBoard <= 3.5 ? 0 : Math.max(0, cz + fzDir * distToBoard);
  const target: [number, number, number] = [
    cx + fxDir * distToBoard,
    cy + fyDir * distToBoard,
    tz,
  ];

  let scale = 1;
  if (intrinsics && Number.isFinite(intrinsics.fy) && intrinsics.fy > 1 && intrinsics.height > 1) {
    const arTanHalf = intrinsics.height / (2 * intrinsics.fy);
    const orbitTanHalf = Math.tan(((orbitFovDeg * Math.PI) / 180) * 0.5);
    if (Number.isFinite(arTanHalf) && orbitTanHalf > 0) {
      scale = Math.min(1.8, Math.max(0.65, arTanHalf / orbitTanHalf));
    }
  }

  const position: [number, number, number] = [
    target[0] + (cx - target[0]) * scale,
    target[1] + (cy - target[1]) * scale,
    Math.max(target[2] + 0.08, target[2] + (cz - target[2]) * scale),
  ];

  // Avoid straight-down OrbitControls gimbal singularity at exact polarAngle = 0.
  if (Math.hypot(position[0] - target[0], position[1] - target[1]) < 1e-3) {
    position[1] -= 1e-3;
  }

  return { position, target };
}
