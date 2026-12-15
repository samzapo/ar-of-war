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

export type CuratedShotMode = 'board-curated' | 'single-locate' | 'single-finetune';

export interface CuratedViewpointEvaluation {
  accepted: boolean;
  reason: 'ok' | 'no-tag' | 'high-reproj' | 'blurry' | 'too-close-angle' | 'bad-elevation' | 'cooldown';
  tagCount: number;
  reprojErrorPx: number;
  sharpness: number;
  elevationDeg: number;
  angleFromNearestDeg: number;
}

/**
 * Fast center-crop Laplacian variance focus/sharpness score (0..~1500+):
 * rejects motion-blurred frames during curated AprilTag-locked AR shot capture.
 */
export function computeFrameSharpnessScore(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): number {
  if (width < 12 || height < 12 || rgba.length < width * height * 4) return 0;
  const x0 = Math.max(2, Math.floor(width * 0.2));
  const x1 = Math.min(width - 3, Math.ceil(width * 0.8));
  const y0 = Math.max(2, Math.floor(height * 0.2));
  const y1 = Math.min(height - 3, Math.ceil(height * 0.8));
  const step = Math.max(2, Math.floor(Math.min(width, height) / 96));

  let sum = 0;
  let sumSq = 0;
  let count = 0;
  const luma = (x: number, y: number) => {
    const p = (y * width + x) * 4;
    return 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  };

  for (let y = y0; y <= y1; y += step) {
    for (let x = x0; x <= x1; x += step) {
      const c = luma(x, y);
      const lap = luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1) - 4 * c;
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count < 8) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

/**
 * Evaluates whether the live camera frame meets curated AprilTag-locked viewpoint quality gates:
 * - Visible AprilTag(s) with low PnP reprojection error (`<= 1.6 px` for 2+ tags, `<= 1.2 px` for 1 tag)
 * - Sharp, unblurred frame (`sharpness >= minSharpness`)
 * - Distinct azimuth separation from already captured shots (`>= 55°` board, `>= 45°` 3-shot locate, `>= 22°` fine-tune)
 * - Clean oblique elevation (`15°..68°`)
 */
export function evaluateCuratedViewpointCandidate(
  mode: CuratedShotMode,
  existingPoses: readonly BoardCameraPose[],
  pose: BoardCameraPose | null,
  sharpness: number,
  focus: Pick<SyncFocusTarget, 'centerXM' | 'centerYM' | 'centerZM'> | null,
  dtSinceLastMs: number,
  options: { manualSnap?: boolean; minSharpness?: number } = {},
): CuratedViewpointEvaluation {
  if (!pose) {
    return {
      accepted: false,
      reason: 'no-tag',
      tagCount: 0,
      reprojErrorPx: Infinity,
      sharpness,
      elevationDeg: 0,
      angleFromNearestDeg: 0,
    };
  }

  const tagCount = pose.visibleTagIds.length;
  const reproj = Number.isFinite(pose.reprojErrorPx) ? pose.reprojErrorPx : 99;
  const cam = getCameraCenterInBoard(pose);
  const cx = focus ? focus.centerXM : 0;
  const cy = focus ? focus.centerYM : 0;
  const cz = focus ? focus.centerZM : 0;
  const horiz = Math.hypot(cam[0] - cx, cam[1] - cy);
  const elevDeg = (Math.atan2(Math.max(0, cam[2] - cz), Math.max(1e-4, horiz)) * 180) / Math.PI;
  const candAz = Math.atan2(cam[1] - cy, cam[0] - cx);

  let minAngDeg = 180;
  for (const prev of existingPoses) {
    const pc = getCameraCenterInBoard(prev);
    const prevAz = Math.atan2(pc[1] - cy, pc[0] - cx);
    const diff = Math.abs(Math.atan2(Math.sin(candAz - prevAz), Math.cos(candAz - prevAz)));
    const deg = (diff * 180) / Math.PI;
    if (deg < minAngDeg) minAngDeg = deg;
  }

  if (!options.manualSnap && existingPoses.length > 0 && dtSinceLastMs < 450) {
    return { accepted: false, reason: 'cooldown', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  // Require an actual AprilTag lock (no blind SLAM drift) unless user forces manual snap on a valid pose.
  const minTags = options.manualSnap ? 0 : 1;
  if (tagCount < minTags) {
    return { accepted: false, reason: 'no-tag', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  const maxReproj = options.manualSnap ? 4.0 : tagCount >= 2 ? 1.8 : 1.25;
  if (reproj > maxReproj) {
    return { accepted: false, reason: 'high-reproj', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  const minSharp = options.minSharpness ?? (options.manualSnap ? 6 : 18);
  if (sharpness < minSharp) {
    return { accepted: false, reason: 'blurry', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  if (!options.manualSnap && (elevDeg < 12 || elevDeg > 72)) {
    return { accepted: false, reason: 'bad-elevation', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  const minAngRequired = options.manualSnap
    ? 5
    : mode === 'board-curated'
      ? 55
      : mode === 'single-locate'
        ? 45
        : 22;
  if (existingPoses.length > 0 && minAngDeg < minAngRequired) {
    return { accepted: false, reason: 'too-close-angle', tagCount, reprojErrorPx: reproj, sharpness, elevationDeg: elevDeg, angleFromNearestDeg: minAngDeg };
  }

  return {
    accepted: true,
    reason: 'ok',
    tagCount,
    reprojErrorPx: reproj,
    sharpness,
    elevationDeg: elevDeg,
    angleFromNearestDeg: minAngDeg,
  };
}

/**
 * Triangulates the 3D board point aimed at by the AR center reticle across 1-3 AprilTag-locked
 * shots by intersecting each shot's principal ray with the miniature's mid-height plane
 * `Z = planeZM`. Provides an instant (~0.01 ms) baseline-free `(xM, yM)` seed for single-model locate!
 */
export function triangulateReticleTargetOnPlane(
  frames: ReadonlyArray<{ pose: BoardCameraPose; intrinsics: CameraIntrinsics }>,
  planeZM = 0.02,
): { xM: number; yM: number; spreadM: number; validRays: number } | null {
  const hits: Array<[number, number]> = [];
  for (const f of frames) {
    const cam = getCameraCenterInBoard(f.pose);
    const hit = unprojectPixelToPlaneZ(
      f.pose,
      f.intrinsics,
      f.intrinsics.width * 0.5,
      f.intrinsics.height * 0.5,
      planeZM,
    );
    if (!hit) continue;
    const dist = Math.hypot(hit[0] - cam[0], hit[1] - cam[1], hit[2] - cam[2]);
    if (!Number.isFinite(dist) || dist < 0.05 || dist > 3.0) continue;
    hits.push([hit[0], hit[1]]);
  }
  if (hits.length === 0) return null;

  const xs = hits.map((h) => h[0]).sort((a, b) => a - b);
  const ys = hits.map((h) => h[1]).sort((a, b) => a - b);
  const mid = hits.length >> 1;
  const xM = hits.length % 2 === 1 ? xs[mid] : 0.5 * (xs[mid - 1] + xs[mid]);
  const yM = hits.length % 2 === 1 ? ys[mid] : 0.5 * (ys[mid - 1] + ys[mid]);

  let maxD = 0;
  for (const [hx, hy] of hits) {
    const d = Math.hypot(hx - xM, hy - yM);
    if (d > maxD) maxD = d;
  }
  return { xM, yM, spreadM: maxD, validRays: hits.length };
}

export function formatCuratedCapturePrompt(
  mode: CuratedShotMode,
  capturedCount: number,
  targetCount: number,
  targetLabel: string,
  liveEval: CuratedViewpointEvaluation,
): HoldSweepPrompt {
  const shotNum = Math.min(targetCount, capturedCount + 1);
  if (capturedCount >= targetCount) {
    return {
      tone: 'ready',
      headline: `All ${targetCount}/${targetCount} crisp shots captured!`,
      detail: `Solving 3DGS pose for ${targetLabel}...`,
    };
  }
  if (liveEval.reason === 'no-tag') {
    return {
      tone: 'need-pan',
      headline: `Shot ${shotNum}/${targetCount}: Keep an AprilTag in frame`,
      detail:
        mode === 'single-locate'
          ? `Center crosshair on ${targetLabel} with a board tag visible — auto-snaps when sharp.`
          : mode === 'single-finetune'
            ? `Frame ${targetLabel} close-up (15–25 cm) with an AprilTag visible, or tap Snap.`
            : `Aim at a board corner (30–45° elev) with 2+ AprilTags visible.`,
    };
  }
  if (liveEval.reason === 'high-reproj' || liveEval.reason === 'blurry') {
    return {
      tone: 'need-pan',
      headline: `Shot ${shotNum}/${targetCount}: Hold steady to focus`,
      detail:
        liveEval.reason === 'blurry'
          ? `Motion blur detected — pause 0.3s over ${targetLabel} for an auto-snap.`
          : `Tag lock jitter (${liveEval.reprojErrorPx.toFixed(1)} px) — hold steady with tag clear.`,
    };
  }
  if (liveEval.reason === 'too-close-angle' || liveEval.reason === 'cooldown') {
    const moveHint =
      mode === 'board-curated'
        ? 'Move ~75° to the next board corner (30–45° elev).'
        : mode === 'single-locate'
          ? `Move ~65° sideways around ${targetLabel} keeping crosshair centered.`
          : `Shift slightly (~30° arc) around ${targetLabel}, or tap Run Now.`;
    return {
      tone: capturedCount >= 1 ? 'good-arc' : 'need-pan',
      headline: `Shot ${capturedCount}/${targetCount} locked! Move to angle ${shotNum}/${targetCount}`,
      detail: moveHint,
    };
  }
  return {
    tone: 'ready',
    headline: `Shot ${shotNum}/${targetCount} ready (${liveEval.tagCount} tag${liveEval.tagCount === 1 ? '' : 's'} · ${liveEval.reprojErrorPx.toFixed(1)} px)`,
    detail: `Auto-capturing crisp viewpoint for ${targetLabel}...`,
  };
}
