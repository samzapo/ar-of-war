import { getBattlefieldBoundsM } from '../board/boardConfig';
import { BoardCameraPose, BoardPreset, CameraIntrinsics } from '../types/game';
import {
  Correspondence2D3D,
  getCameraCenterInBoard,
  mat3Mul,
  projectBoardPoint,
  projectToSO3,
  refinePoseLM,
  rotationAngleDeg,
  unprojectPixelToPlaneZ,
} from './pnpSolver';

export type SlamTrackingMode = 'tag-lock' | 'tag+slam' | 'slam' | 'lost';

export interface SlamFeatureViz {
  x: number;
  y: number;
  kind: 'triangulated-3d' | 'plane-z0';
  inlier: boolean;
}

export interface SlamUpdateResult {
  pose: BoardCameraPose | null;
  mode: SlamTrackingMode;
  trackedFeatures: SlamFeatureViz[];
  inlierCount: number;
  mapPointCount: number;
}

interface GrayPyramid {
  levels: { width: number; height: number; data: Uint8Array }[];
}

interface ActiveTrack {
  id: number;
  u: number;
  v: number;
  X: number;
  Y: number;
  Z: number;
  kind: 'triangulated-3d' | 'plane-z0';
  anchorPose: BoardCameraPose;
  anchorU: number;
  anchorV: number;
  age: number;
  inlier: boolean;
  /** 5x5 zero-mean normalized patch descriptor (25 floats) for local map re-observation. */
  patch?: Float32Array;
}

interface PersistentMapPoint {
  id: number;
  X: number;
  Y: number;
  Z: number;
  kind: 'triangulated-3d' | 'plane-z0';
  patch: Float32Array;
  observations: number;
}

/**
 * Single-tag-anchored monocular Visual Feature SLAM engine for tabletop AR.
 *
 * Workflow:
 *  1. Point the camera once at a single AprilTag (#0 / #20) to lock exact metric scale and origin.
 *  2. As the phone pans across the rest of the cutting mat (tag completely out of view), tracks
 *     100+ Shi-Tomasi corners via 3-level pyramidal KLT optical flow with forward-backward checks,
 *     triangulates elevated 3D static terrain landmarks via multi-view parallax, and solves 6-DoF
 *     board pose using RANSAC + Huber Levenberg-Marquardt on SE(3).
 *  3. Maintains a persistent board landmark map for local re-observation when panning back, and
 *     fuses/snaps drift cleanly whenever the anchor tag re-enters the camera frame.
 */
export class VisualFeatureSlam {
  private prevPyr: GrayPyramid | null = null;
  private prevPose: BoardCameraPose | null = null;
  private prevPrevPose: BoardCameraPose | null = null;
  private tracks: ActiveTrack[] = [];
  private readonly mapPoints = new Map<number, PersistentMapPoint>();
  private nextTrackId = 1;
  private readonly maxTracks = 140;
  private readonly maxMapPoints = 600;
  private boardBounds: [number, number, number, number] = getBattlefieldBoundsM();
  private waypointDriftFrames = 0;

  getLatestPose(): BoardCameraPose | null {
    return this.prevPose;
  }

  setBoardPreset(preset: BoardPreset): void {
    this.boardBounds = getBattlefieldBoundsM(preset);
    this.reset();
  }

  reset(): void {
    this.prevPyr = null;
    this.prevPose = null;
    this.prevPrevPose = null;
    this.tracks = [];
    this.mapPoints.clear();
    this.waypointDriftFrames = 0;
  }

  /**
   * Processes one camera frame, fusing optional AprilTag PnP (anchor / loop closure) with
   * pyramidal KLT visual feature SLAM.
   */
  processFrame(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    K: CameraIntrinsics,
    tagPose: BoardCameraPose | null,
    tagCorrs: Correspondence2D3D[],
    nowMs = Date.now(),
  ): SlamUpdateResult {
    const pyr = buildGrayPyramid(rgba, width, height, 5);

    // First lock ever: require tagPose to anchor metric scale and coordinate origin.
    if (!this.prevPyr || !this.prevPose) {
      if (!tagPose) {
        this.prevPyr = pyr;
        return {
          pose: null,
          mode: 'lost',
          trackedFeatures: [],
          inlierCount: 0,
          mapPointCount: this.mapPoints.size,
        };
      }
      this.prevPyr = pyr;
      this.prevPrevPose = null;
      this.prevPose = tagPose;
      this.seedNewTracks(pyr.levels[0], K, tagPose);
      return {
        pose: tagPose,
        mode: 'tag-lock',
        trackedFeatures: this.toVizList(),
        inlierCount: this.tracks.length,
        mapPointCount: this.mapPoints.size,
      };
    }

    // Constant-velocity SE(3) frame-to-frame motion prediction keeps optical flow immune to single-frame tag spikes.
    const predictedPose = predictConstantVelocityPose(this.prevPose, this.prevPrevPose, nowMs);

    // 1. Track active 3D features from previous frame -> current frame using pyramidal KLT + FB + ZNCC check.
    const margin = 8;
    const runKltWithShift = (globalDu: number, globalDv: number, usePosePred: boolean): ActiveTrack[] => {
      const out: ActiveTrack[] = [];
      for (const tr of this.tracks) {
        let guessU = tr.u + globalDu;
        let guessV = tr.v + globalDv;
        if (usePosePred) {
          const pred = projectBoardPoint(predictedPose, K, [tr.X, tr.Y, tr.Z]);
          if (
            pred.zCam > 0.05 &&
            pred.u > margin &&
            pred.u < width - margin &&
            pred.v > margin &&
            pred.v < height - margin
          ) {
            guessU = pred.u;
            guessV = pred.v;
          }
        }

        const flow = trackPointPyramidalKlt(this.prevPyr!, pyr, tr.u, tr.v, guessU, guessV);
        if (!flow) continue;
        if (flow.u < margin || flow.u >= width - margin || flow.v < margin || flow.v >= height - margin) {
          continue;
        }

        // Forward-backward consistency check eliminates sliding edges and repetitive grid mismatches.
        const back = trackPointPyramidalKlt(pyr, this.prevPyr!, flow.u, flow.v, tr.u, tr.v);
        if (!back || Math.hypot(back.u - tr.u, back.v - tr.v) > 1.25) {
          continue;
        }

        // Patch appearance ZNCC verification prevents jumping onto a different grid corner.
        const zncc = computePatchZncc(this.prevPyr!.levels[0], pyr.levels[0], tr.u, tr.v, flow.u, flow.v, 3);
        if (zncc < 0.78) {
          continue;
        }

        out.push({
          ...tr,
          u: flow.u,
          v: flow.v,
          age: tr.age + 1,
          inlier: true,
        });
      }
      return out;
    };

    // On bootstrap step (no constant velocity yet) or low survival, use whole-frame coarse pyramid flow so repeating grids never alias.
    let tracked: ActiveTrack[];
    if (!this.prevPrevPose) {
      const [gdu, gdv] = estimateCoarseGlobalFlow(this.prevPyr, pyr);
      const fromGlobal = runKltWithShift(gdu, gdv, false);
      const fromZero = Math.abs(gdu) + Math.abs(gdv) > 1 ? runKltWithShift(0, 0, true) : [];
      tracked = fromGlobal.length >= fromZero.length ? fromGlobal : fromZero;
    } else {
      tracked = runKltWithShift(0, 0, true);
      if (tracked.length < Math.min(24, Math.floor(this.tracks.length * 0.35))) {
        const [gdu, gdv] = estimateCoarseGlobalFlow(this.prevPyr, pyr);
        const recovered = runKltWithShift(gdu, gdv, false);
        if (recovered.length > tracked.length) {
          tracked = recovered;
        }
      }
    }

    // Re-observe persisted board map points prior to solving pose if active KLT tracks thinned out.
    if (tracked.length < 36 && this.mapPoints.size > 0) {
      this.reobserveMapPoints(pyr.levels[0], K, predictedPose, tracked);
    }

    // 2A. Solve frame-to-frame keypoint SLAM first so camera pose comes from distributed scene features.
    let slamPose: BoardCameraPose | null = null;
    const slamInlierCorrs: Correspondence2D3D[] = [];
    if (tracked.length >= 8) {
      const solved = solvePoseRansacLm(tracked, K, predictedPose);
      if (solved && solved.inlierIndices.length >= 8 && solved.reprojErrorPx < 4.5) {
        const camCenter = getCameraCenterInBoard({
          R: solved.R,
          t: solved.t,
          reprojErrorPx: solved.reprojErrorPx,
          visibleTagIds: [],
          timestampMs: nowMs,
        });
        const prevCenter = getCameraCenterInBoard(this.prevPose);
        const jumpM = Math.hypot(
          camCenter[0] - prevCenter[0],
          camCenter[1] - prevCenter[1],
          camCenter[2] - prevCenter[2],
        );

        // Sanity guard against wild single-frame pose explosions (> 35 cm jump or underground camera).
        if (camCenter[2] > 0.025 && camCenter[2] < 3.5 && jumpM < 0.35) {
          const inlierSet = new Set(solved.inlierIndices);
          for (let i = 0; i < tracked.length; i++) {
            const isInlier = inlierSet.has(i);
            tracked[i].inlier = isInlier;
            if (isInlier) {
              slamInlierCorrs.push({
                X: tracked[i].X,
                Y: tracked[i].Y,
                Z: tracked[i].Z,
                u: tracked[i].u,
                v: tracked[i].v,
              });
            }
          }
          slamPose = {
            R: solved.R,
            t: solved.t,
            reprojErrorPx: solved.reprojErrorPx,
            visibleTagIds: [],
            timestampMs: nowMs,
          };
        }
      }
    }

    // 2B. Treat AprilTags strictly as bounded metric waypoints — never overwrite clean keypoint SLAM with noisy tag spikes.
    let currentPose: BoardCameraPose | null = null;
    let mode: SlamTrackingMode = 'lost';
    let inlierCount = 0;

    if (slamPose) {
      if (tagPose && tagCorrs.length >= 4) {
        const isMultiTag = tagPose.visibleTagIds.length >= 2;
        const slamCam = getCameraCenterInBoard(slamPose);
        const tagCam = getCameraCenterInBoard(tagPose);
        const camJumpM = Math.hypot(tagCam[0] - slamCam[0], tagCam[1] - slamCam[1], tagCam[2] - slamCam[2]);
        const rotJumpDeg = rotationAngleDeg(tagPose.R, slamPose.R);
        const slamStrong = slamInlierCorrs.length >= 16 && slamPose.reprojErrorPx < 2.2;

        const isTagSpike = isMultiTag
          ? slamStrong && (camJumpM > 0.35 || rotJumpDeg > 25 || tagPose.reprojErrorPx > 3.2)
          : slamStrong && (tagPose.reprojErrorPx > 1.35 || camJumpM > 0.075 || rotJumpDeg > 9.5);

        if (isTagSpike) {
          // Only pull gradually if clean tag waypoints consistently disagree across many frames (real drift).
          if (!isMultiTag && tagPose.reprojErrorPx <= 1.0 && camJumpM <= 0.25 && rotJumpDeg <= 22) {
            this.waypointDriftFrames++;
          } else {
            this.waypointDriftFrames = 0;
          }

          if (this.waypointDriftFrames >= 8 && slamInlierCorrs.length >= 10) {
            const fused = [...slamInlierCorrs, ...slamInlierCorrs, ...tagCorrs];
            const refined = refinePoseLM(fused, K, slamPose.R, slamPose.t, 10);
            const pulled = blendPoses(slamPose, refined, 0.16, tagPose.visibleTagIds, nowMs);
            currentPose = pulled;
            mode = 'tag+slam';
            inlierCount = slamInlierCorrs.length;
            this.waypointDriftFrames = 4;
          } else {
            currentPose = slamPose;
            mode = 'slam';
            inlierCount = slamInlierCorrs.length;
          }
        } else if (slamInlierCorrs.length >= 12) {
          this.waypointDriftFrames = 0;
          // Anchor scale & drift gently from the keypoint SLAM initial state.
          const fused = isMultiTag
            ? [...slamInlierCorrs, ...tagCorrs, ...tagCorrs]
            : [...slamInlierCorrs, ...slamInlierCorrs, ...tagCorrs];
          const refined = refinePoseLM(fused, K, slamPose.R, slamPose.t, 10);
          const blendAlpha = isMultiTag ? 0.65 : 0.24;
          currentPose = blendPoses(slamPose, refined, blendAlpha, tagPose.visibleTagIds, nowMs);
          mode = 'tag+slam';
          inlierCount = slamInlierCorrs.length;
        } else {
          this.waypointDriftFrames = 0;
          currentPose = tagPose;
          mode = 'tag-lock';
          inlierCount = slamInlierCorrs.length;
        }
      } else {
        this.waypointDriftFrames = 0;
        currentPose = slamPose;
        mode = 'slam';
        inlierCount = slamInlierCorrs.length;
      }
    } else if (tagPose) {
      this.waypointDriftFrames = 0;
      // Keypoint tracks exhausted -> relocalize cleanly from the AprilTag waypoint.
      for (const tr of tracked) {
        const proj = projectBoardPoint(tagPose, K, [tr.X, tr.Y, tr.Z]);
        tr.inlier = proj.zCam > 0.04 && Math.hypot(proj.u - tr.u, proj.v - tr.v) < 4.0;
      }
      currentPose = { ...tagPose, timestampMs: nowMs };
      mode = 'tag-lock';
      inlierCount = tracked.filter((t) => t.inlier).length;
    }

    if (!currentPose) {
      // Tracking lost temporarily; keep previous mapPoints so relocalizing via Tag #0 is instant.
      this.prevPyr = pyr;
      this.tracks = [];
      return {
        pose: null,
        mode: 'lost',
        trackedFeatures: [],
        inlierCount: 0,
        mapPointCount: this.mapPoints.size,
      };
    }

    // 3. Filter out rejected outlier tracks & upgrade 3D coordinates via 2-view parallax triangulation!
    const survivors: ActiveTrack[] = [];
    const curCam = getCameraCenterInBoard(currentPose);
    const level0 = pyr.levels[0];

    for (const tr of tracked) {
      const proj = projectBoardPoint(currentPose, K, [tr.X, tr.Y, tr.Z]);
      const errPx = Math.hypot(proj.u - tr.u, proj.v - tr.v);

      // Try 2-view 3D triangulation if camera moved >= 3.5 cm from anchor pose.
      const ancCam = getCameraCenterInBoard(tr.anchorPose);
      const baseline = Math.hypot(curCam[0] - ancCam[0], curCam[1] - ancCam[1], curCam[2] - ancCam[2]);

      if (baseline >= 0.035 && tr.kind === 'plane-z0') {
        const tri = triangulateTwoView(tr.anchorPose, currentPose, K, tr.anchorU, tr.anchorV, tr.u, tr.v);
        if (tri && tri.parallaxDeg >= 2.2 && tri.reprojErrPx < 1.8 && tri.Z >= -0.025 && tri.Z <= 0.45) {
          if (Math.abs(tri.Z) < 0.014) {
            // Confirmed floor feature: lock Z = 0 and use triangulated (X, Y).
            tr.X = tri.X;
            tr.Y = tri.Y;
            tr.Z = 0;
            tr.kind = 'triangulated-3d';
          } else {
            // Elevated static terrain feature (ruin wall / 2nd story)!
            tr.X = tri.X;
            tr.Y = tri.Y;
            tr.Z = tri.Z;
            tr.kind = 'triangulated-3d';
          }
        }
      }

      // Drop points with large reprojection error after triangulation check.
      const projAfter = projectBoardPoint(currentPose, K, [tr.X, tr.Y, tr.Z]);
      if (projAfter.zCam <= 0.04 || Math.hypot(projAfter.u - tr.u, projAfter.v - tr.v) > 3.8) {
        if (errPx > 3.8) continue;
      }

      // Promote stable tracks into the persistent board landmark map for local loop closure!
      if (tr.age >= 4 && tr.inlier) {
        const patch = tr.patch ?? extractNormalizedPatch5x5(level0, tr.u, tr.v);
        if (patch) {
          tr.patch = patch;
          this.upsertMapPoint(tr, patch);
        }
      }

      survivors.push(tr);
    }

    this.tracks = survivors;

    // 4. Re-observe persistent map points when panning back over previously mapped areas!
    if (this.tracks.length < this.maxTracks - 12 && this.mapPoints.size > 0) {
      this.reobserveMapPoints(level0, K, currentPose);
    }

    // 5. Replenish fresh Shi-Tomasi corners in empty image buckets to keep tracking uniform.
    if (this.tracks.length < this.maxTracks - 16) {
      this.seedNewTracks(level0, K, currentPose);
    }

    this.prevPyr = pyr;
    this.prevPrevPose = this.prevPose;
    this.prevPose = currentPose;

    return {
      pose: currentPose,
      mode,
      trackedFeatures: this.toVizList(),
      inlierCount,
      mapPointCount: this.mapPoints.size,
    };
  }

  private upsertMapPoint(tr: ActiveTrack, patch: Float32Array): void {
    const existing = this.mapPoints.get(tr.id);
    if (existing) {
      // Smooth update for triangulated points.
      const w = 1 / Math.min(10, existing.observations + 1);
      existing.X = existing.X * (1 - w) + tr.X * w;
      existing.Y = existing.Y * (1 - w) + tr.Y * w;
      existing.Z = existing.Z * (1 - w) + tr.Z * w;
      existing.kind = tr.kind;
      existing.observations++;
      return;
    }

    if (this.mapPoints.size >= this.maxMapPoints) {
      // Evict oldest low-observation entry.
      let evictKey: number | null = null;
      let minObs = Infinity;
      for (const [k, mp] of this.mapPoints) {
        if (mp.observations < minObs) {
          minObs = mp.observations;
          evictKey = k;
        }
      }
      if (evictKey !== null) this.mapPoints.delete(evictKey);
    }

    this.mapPoints.set(tr.id, {
      id: tr.id,
      X: tr.X,
      Y: tr.Y,
      Z: tr.Z,
      kind: tr.kind,
      patch,
      observations: 1,
    });
  }

  private reobserveMapPoints(
    level0: { width: number; height: number; data: Uint8Array },
    K: CameraIntrinsics,
    pose: BoardCameraPose,
    targetList: ActiveTrack[] = this.tracks,
  ): void {
    const activeIds = new Set(targetList.map((t) => t.id));
    const margin = 12;

    for (const mp of this.mapPoints.values()) {
      if (targetList.length >= this.maxTracks) break;
      if (activeIds.has(mp.id)) continue;

      const proj = projectBoardPoint(pose, K, [mp.X, mp.Y, mp.Z]);
      if (
        proj.zCam <= 0.05 ||
        proj.u < margin ||
        proj.u >= level0.width - margin ||
        proj.v < margin ||
        proj.v >= level0.height - margin
      ) {
        continue;
      }

      // Skip if another active track is already within 8 px.
      if (targetList.some((t) => Math.hypot(t.u - proj.u, t.v - proj.v) < 8)) {
        continue;
      }

      // Search a small +/- 5 px window for high ZNCC patch match (> 0.88).
      const match = matchPatchLocalWindow(level0, mp.patch, proj.u, proj.v, 5);
      if (match && match.zncc > 0.88) {
        targetList.push({
          id: mp.id,
          u: match.u,
          v: match.v,
          X: mp.X,
          Y: mp.Y,
          Z: mp.Z,
          kind: mp.kind,
          anchorPose: pose,
          anchorU: match.u,
          anchorV: match.v,
          age: 5,
          inlier: true,
          patch: mp.patch,
        });
        activeIds.add(mp.id);
      }
    }
  }

  private seedNewTracks(
    level0: { width: number; height: number; data: Uint8Array },
    K: CameraIntrinsics,
    pose: BoardCameraPose,
  ): void {
    const needed = this.maxTracks - this.tracks.length;
    if (needed <= 0) return;

    const corners = detectShiTomasiBucketed(level0, this.tracks, needed);
    const [minX, maxX, minY, maxY] = this.boardBounds;

    for (const pt of corners) {
      const ground = unprojectPixelToPlaneZ(pose, K, pt.x, pt.y, 0);
      if (!ground) continue;
      if (ground[0] < minX || ground[0] > maxX || ground[1] < minY || ground[1] > maxY) {
        continue;
      }
      this.tracks.push({
        id: this.nextTrackId++,
        u: pt.x,
        v: pt.y,
        X: ground[0],
        Y: ground[1],
        Z: 0,
        kind: 'plane-z0',
        anchorPose: pose,
        anchorU: pt.x,
        anchorV: pt.y,
        age: 1,
        inlier: true,
      });
    }
  }

  private toVizList(): SlamFeatureViz[] {
    return this.tracks.map((t) => ({
      x: t.u,
      y: t.v,
      kind: t.kind,
      inlier: t.inlier,
    }));
  }
}

/**
 * Mini-RANSAC + Huber Levenberg-Marquardt SE(3) solver over tracked 3D-2D correspondences.
 */
function solvePoseRansacLm(
  tracks: ActiveTrack[],
  K: CameraIntrinsics,
  priorPose: BoardCameraPose,
): { R: number[]; t: [number, number, number]; reprojErrorPx: number; inlierIndices: number[] } | null {
  const n = tracks.length;
  if (n < 6) return null;

  const allCorrs: Correspondence2D3D[] = tracks.map((tr) => ({
    X: tr.X,
    Y: tr.Y,
    Z: tr.Z,
    u: tr.u,
    v: tr.v,
  }));

  // First try direct Huber LM from priorPose (succeeds immediately in ~90% of smooth frames).
  const direct = refinePoseLM(allCorrs, K, priorPose.R, priorPose.t, 12);
  let bestR = direct.R;
  let bestT = direct.t;
  let bestInliers = collectInliers(allCorrs, K, bestR, bestT, 2.8);

  // If < 70% of points agree, run deterministic subset RANSAC to cleanly reject moving hands/outliers.
  if (bestInliers.length < Math.max(12, Math.floor(n * 0.7))) {
    const trials = 14;
    let seed = 1337;
    const nextRand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let t = 0; t < trials; t++) {
      const sample: Correspondence2D3D[] = [];
      const used = new Set<number>();
      while (sample.length < 6 && used.size < n) {
        const idx = Math.floor(nextRand() * n);
        if (!used.has(idx)) {
          used.add(idx);
          sample.push(allCorrs[idx]);
        }
      }
      const cand = refinePoseLM(sample, K, priorPose.R, priorPose.t, 7);
      const inliers = collectInliers(allCorrs, K, cand.R, cand.t, 2.8);
      if (inliers.length > bestInliers.length) {
        bestInliers = inliers;
        bestR = cand.R;
        bestT = cand.t;
      }
    }
  }

  if (bestInliers.length < 6) return null;

  // Final refinement over all inliers (weighting confirmed 3D triangulated landmarks 2x).
  const finalCorrs: Correspondence2D3D[] = [];
  for (const idx of bestInliers) {
    finalCorrs.push(allCorrs[idx]);
    if (tracks[idx].kind === 'triangulated-3d') {
      finalCorrs.push(allCorrs[idx]);
    }
  }
  const refined = refinePoseLM(finalCorrs, K, bestR, bestT, 14);
  const refinedInliers = collectInliers(allCorrs, K, refined.R, refined.t, 3.0);

  return {
    R: refined.R,
    t: refined.t,
    reprojErrorPx: refined.reprojErrorPx,
    inlierIndices: refinedInliers,
  };
}

function collectInliers(
  corrs: Correspondence2D3D[],
  K: CameraIntrinsics,
  R: number[],
  t: [number, number, number],
  threshPx: number,
): number[] {
  const pose: BoardCameraPose = { R, t, reprojErrorPx: 0, visibleTagIds: [], timestampMs: 0 };
  const inliers: number[] = [];
  for (let i = 0; i < corrs.length; i++) {
    const c = corrs[i];
    const p = projectBoardPoint(pose, K, [c.X, c.Y, c.Z]);
    if (p.zCam > 0.04 && Math.hypot(p.u - c.u, p.v - c.v) <= threshPx) {
      inliers.push(i);
    }
  }
  return inliers;
}

/**
 * Closed-form two-view ray midpoint triangulation in board coordinates.
 */
function triangulateTwoView(
  pose1: BoardCameraPose,
  pose2: BoardCameraPose,
  K: CameraIntrinsics,
  u1: number,
  v1: number,
  u2: number,
  v2: number,
): { X: number; Y: number; Z: number; parallaxDeg: number; reprojErrPx: number } | null {
  const c1 = getCameraCenterInBoard(pose1);
  const c2 = getCameraCenterInBoard(pose2);
  const d1 = pixelRayBoardDir(pose1, K, u1, v1);
  const d2 = pixelRayBoardDir(pose2, K, u2, v2);

  const cosAngle = Math.max(-1, Math.min(1, d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]));
  const parallaxDeg = (Math.acos(cosAngle) * 180) / Math.PI;
  if (parallaxDeg < 1.5) return null;

  // Closest point between lines c1 + s*d1 and c2 + t*d2.
  const wx = c1[0] - c2[0];
  const wy = c1[1] - c2[1];
  const wz = c1[2] - c2[2];
  const b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
  const d = d1[0] * wx + d1[1] * wy + d1[2] * wz;
  const e = d2[0] * wx + d2[1] * wy + d2[2] * wz;
  const denom = 1 - b * b;
  if (Math.abs(denom) < 1e-6) return null;

  const s = (b * e - d) / denom;
  const t = (e - b * d) / denom;
  if (s <= 0.04 || t <= 0.04 || s > 6.0 || t > 6.0) return null;

  const X = 0.5 * (c1[0] + s * d1[0] + c2[0] + t * d2[0]);
  const Y = 0.5 * (c1[1] + s * d1[1] + c2[1] + t * d2[1]);
  const Z = 0.5 * (c1[2] + s * d1[2] + c2[2] + t * d2[2]);

  const p1 = projectBoardPoint(pose1, K, [X, Y, Z]);
  const p2 = projectBoardPoint(pose2, K, [X, Y, Z]);
  if (p1.zCam <= 0.04 || p2.zCam <= 0.04) return null;

  const err1 = Math.hypot(p1.u - u1, p1.v - v1);
  const err2 = Math.hypot(p2.u - u2, p2.v - v2);
  return { X, Y, Z, parallaxDeg, reprojErrPx: Math.max(err1, err2) };
}

function pixelRayBoardDir(
  pose: BoardCameraPose,
  K: CameraIntrinsics,
  u: number,
  v: number,
): [number, number, number] {
  const { R } = pose;
  const dx = (u - K.cx) / K.fx;
  const dy = (v - K.cy) / K.fy;
  const dz = 1;
  const bx = R[0] * dx + R[3] * dy + R[6] * dz;
  const by = R[1] * dx + R[4] * dy + R[7] * dz;
  const bz = R[2] * dx + R[5] * dy + R[8] * dz;
  const norm = Math.hypot(bx, by, bz) + 1e-12;
  return [bx / norm, by / norm, bz / norm];
}

function buildGrayPyramid(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  numLevels: number,
): GrayPyramid {
  const n = width * height;
  const base = new Uint8Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    base[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }

  const levels: { width: number; height: number; data: Uint8Array }[] = [
    { width, height, data: base },
  ];

  for (let l = 1; l < numLevels; l++) {
    const prev = levels[l - 1];
    const w = prev.width >> 1;
    const h = prev.height >> 1;
    if (w < 32 || h < 28) break;
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const r0 = y * 2 * prev.width;
      const r1 = r0 + prev.width;
      const dst = y * w;
      for (let x = 0; x < w; x++) {
        const sx = x * 2;
        out[dst + x] = (prev.data[r0 + sx] + prev.data[r0 + sx + 1] + prev.data[r1 + sx] + prev.data[r1 + sx + 1]) >> 2;
      }
    }
    levels.push({ width: w, height: h, data: out });
  }

  return { levels };
}

/**
 * 3-level coarse-to-fine pyramidal Lucas-Kanade optical flow (7x7 patch).
 */
function trackPointPyramidalKlt(
  prevPyr: GrayPyramid,
  currPyr: GrayPyramid,
  xPrev: number,
  yPrev: number,
  xInit: number,
  yInit: number,
): { u: number; v: number } | null {
  const maxLvl = Math.min(prevPyr.levels.length, currPyr.levels.length) - 1;
  const scaleTop = 1 / (1 << maxLvl);
  let gx = xInit * scaleTop;
  let gy = yInit * scaleTop;

  for (let lvl = maxLvl; lvl >= 0; lvl--) {
    const prev = prevPyr.levels[lvl];
    const curr = currPyr.levels[lvl];
    const sc = 1 / (1 << lvl);
    const px = xPrev * sc;
    const py = yPrev * sc;
    const halfWin = Math.min(prev.width, prev.height) < 70 ? 2 : lvl >= 2 || prev.width < 280 ? 3 : 4;
    const minDet = halfWin <= 2 ? 20 : halfWin === 3 ? 50 : 100;

    if (
      px < halfWin + 2 ||
      px >= prev.width - halfWin - 2 ||
      py < halfWin + 2 ||
      py >= prev.height - halfWin - 2
    ) {
      if (lvl > 0) {
        gx *= 2;
        gy *= 2;
        continue;
      }
      return null;
    }

    // Precompute template values and spatial gradients (Ix, Iy) in prev frame (inverse-compositional).
    let gxx = 0;
    let gxy = 0;
    let gyy = 0;
    const tmpl: number[] = [];
    const ixArr: number[] = [];
    const iyArr: number[] = [];

    for (let dy = -halfWin; dy <= halfWin; dy++) {
      for (let dx = -halfWin; dx <= halfWin; dx++) {
        const sx = px + dx;
        const sy = py + dy;
        const val = sampleGrayBilinear(prev.data, prev.width, prev.height, sx, sy);
        const ix =
          0.5 *
          (sampleGrayBilinear(prev.data, prev.width, prev.height, sx + 1, sy) -
            sampleGrayBilinear(prev.data, prev.width, prev.height, sx - 1, sy));
        const iy =
          0.5 *
          (sampleGrayBilinear(prev.data, prev.width, prev.height, sx, sy + 1) -
            sampleGrayBilinear(prev.data, prev.width, prev.height, sx, sy - 1));
        tmpl.push(val);
        ixArr.push(ix);
        iyArr.push(iy);
        gxx += ix * ix;
        gxy += ix * iy;
        gyy += iy * iy;
      }
    }

    const det = gxx * gyy - gxy * gxy;
    if (det < minDet) {
      if (lvl > 0) {
        gx *= 2;
        gy *= 2;
        continue;
      }
      return null; // flat / textureless patch
    }
    const invDet = 1 / det;

    let diverged = false;
    for (let iter = 0; iter < 9; iter++) {
      if (
        gx < halfWin + 1 ||
        gx >= curr.width - halfWin - 1 ||
        gy < halfWin + 1 ||
        gy >= curr.height - halfWin - 1
      ) {
        diverged = true;
        break;
      }

      let bx = 0;
      let by = 0;
      let k = 0;
      for (let dy = -halfWin; dy <= halfWin; dy++) {
        for (let dx = -halfWin; dx <= halfWin; dx++) {
          const curVal = sampleGrayBilinear(curr.data, curr.width, curr.height, gx + dx, gy + dy);
          const diff = tmpl[k] - curVal;
          bx += ixArr[k] * diff;
          by += iyArr[k] * diff;
          k++;
        }
      }

      const du = (gyy * bx - gxy * by) * invDet;
      const dv = (gxx * by - gxy * bx) * invDet;
      gx += du;
      gy += dv;
      if (du * du + dv * dv < 1e-3) break;
    }

    if (diverged) {
      if (lvl === 0) return null;
      gx = xInit * (1 / (1 << (lvl - 1)));
      gy = yInit * (1 / (1 << (lvl - 1)));
      continue;
    }

    if (lvl > 0) {
      gx *= 2;
      gy *= 2;
    }
  }

  return { u: gx, v: gy };
}

/**
 * Detects strong Shi-Tomasi corners distributed uniformly across an 8x6 spatial grid,
 * avoiding overlap with already-active tracks.
 */
function detectShiTomasiBucketed(
  img: { width: number; height: number; data: Uint8Array },
  existing: ActiveTrack[],
  maxNew: number,
): { x: number; y: number }[] {
  const { width, height, data } = img;
  const gridCols = 8;
  const gridRows = 6;
  const bucketCounts = new Int32Array(gridCols * gridRows);

  for (const tr of existing) {
    const bc = Math.min(gridCols - 1, Math.max(0, Math.floor((tr.u / width) * gridCols)));
    const br = Math.min(gridRows - 1, Math.max(0, Math.floor((tr.v / height) * gridRows)));
    bucketCounts[br * gridCols + bc]++;
  }

  const maxPerBucket = Math.max(3, Math.ceil((existing.length + maxNew) / (gridCols * gridRows)));
  const bucketCandidates: { x: number; y: number; score: number }[][] = Array.from(
    { length: gridCols * gridRows },
    () => [],
  );

  // Stride 3 px scan for blazing speed (~1.5 ms on 640x480).
  const margin = 12;
  for (let y = margin; y < height - margin; y += 3) {
    const br = Math.floor((y / height) * gridRows);
    for (let x = margin; x < width - margin; x += 3) {
      const bc = Math.floor((x / width) * gridCols);
      const bIdx = br * gridCols + bc;
      if (bucketCounts[bIdx] >= maxPerBucket) continue;

      let gxx = 0;
      let gxy = 0;
      let gyy = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const r = (y + dy) * width;
        for (let dx = -1; dx <= 1; dx++) {
          const idx = r + x + dx;
          const ix = (data[idx + 1] - data[idx - 1]) * 0.5;
          const iy = (data[idx + width] - data[idx - width]) * 0.5;
          gxx += ix * ix;
          gxy += ix * iy;
          gyy += iy * iy;
        }
      }
      // Shi-Tomasi minimum eigenvalue: 0.5 * ((gxx + gyy) - sqrt((gxx - gyy)^2 + 4 gxy^2))
      const trace = gxx + gyy;
      const diff = gxx - gyy;
      const lambdaMin = 0.5 * (trace - Math.hypot(diff, 2 * gxy));
      if (lambdaMin > 220) {
        bucketCandidates[bIdx].push({ x, y, score: lambdaMin });
      }
    }
  }

  const added: { x: number; y: number }[] = [];
  const minDistSq = 11 * 11;

  for (let b = 0; b < bucketCandidates.length && added.length < maxNew; b++) {
    const cands = bucketCandidates[b];
    if (cands.length === 0) continue;
    cands.sort((a, c) => c.score - a.score);
    let countInBucket = bucketCounts[b];

    for (const pt of cands) {
      if (countInBucket >= maxPerBucket || added.length >= maxNew) break;
      let tooClose = false;
      for (const ex of existing) {
        if ((ex.u - pt.x) ** 2 + (ex.v - pt.y) ** 2 < minDistSq) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) {
        for (const ad of added) {
          if ((ad.x - pt.x) ** 2 + (ad.y - pt.y) ** 2 < minDistSq) {
            tooClose = true;
            break;
          }
        }
      }
      if (!tooClose) {
        added.push({ x: pt.x, y: pt.y });
        countInBucket++;
      }
    }
  }

  return added;
}

function extractNormalizedPatch5x5(
  img: { width: number; height: number; data: Uint8Array },
  cx: number,
  cy: number,
): Float32Array | null {
  if (cx < 3 || cx >= img.width - 3 || cy < 3 || cy >= img.height - 3) return null;
  const out = new Float32Array(25);
  let mean = 0;
  let k = 0;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const v = sampleGrayBilinear(img.data, img.width, img.height, cx + dx, cy + dy);
      out[k++] = v;
      mean += v;
    }
  }
  mean /= 25;
  let normSq = 0;
  for (let i = 0; i < 25; i++) {
    out[i] -= mean;
    normSq += out[i] * out[i];
  }
  if (normSq < 400) return null; // low-contrast patch
  const inv = 1 / Math.sqrt(normSq);
  for (let i = 0; i < 25; i++) out[i] *= inv;
  return out;
}

function matchPatchLocalWindow(
  img: { width: number; height: number; data: Uint8Array },
  refPatch: Float32Array,
  u0: number,
  v0: number,
  radius: number,
): { u: number; v: number; zncc: number } | null {
  let bestZncc = -1;
  let bestU = u0;
  let bestV = v0;

  const cu = Math.round(u0);
  const cv = Math.round(v0);
  for (let dv = -radius; dv <= radius; dv++) {
    for (let du = -radius; du <= radius; du++) {
      const patch = extractNormalizedPatch5x5(img, cu + du, cv + dv);
      if (!patch) continue;
      let dot = 0;
      for (let i = 0; i < 25; i++) dot += patch[i] * refPatch[i];
      if (dot > bestZncc) {
        bestZncc = dot;
        bestU = cu + du;
        bestV = cv + dv;
      }
    }
  }
  return bestZncc > -1 ? { u: bestU, v: bestV, zncc: bestZncc } : null;
}

function sampleGrayBilinear(
  data: Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  const cx = Math.max(0, Math.min(width - 1.001, x));
  const cy = Math.max(0, Math.min(height - 1.001, y));
  const x0 = cx | 0;
  const y0 = cy | 0;
  const fx = cx - x0;
  const fy = cy - y0;
  const r0 = y0 * width;
  const r1 = r0 + width;
  return (
    (1 - fy) * ((1 - fx) * data[r0 + x0] + fx * data[r0 + x0 + 1]) +
    fy * ((1 - fx) * data[r1 + x0] + fx * data[r1 + x0 + 1])
  );
}

/** Predicts the next camera pose using a damped constant-velocity SE(3) motion model. */
function predictConstantVelocityPose(
  prev: BoardCameraPose,
  prevPrev: BoardCameraPose | null,
  nowMs: number,
): BoardCameraPose {
  if (!prevPrev) return prev;
  const dtPrev = prev.timestampMs - prevPrev.timestampMs;
  const dtCurr = nowMs - prev.timestampMs;
  if (dtPrev <= 0 || dtCurr <= 0 || dtCurr > 250) return prev;

  // Compute relative camera-frame transform: T_delta = T_prev * T_prevPrev^{-1}
  const R2T = [
    prevPrev.R[0], prevPrev.R[3], prevPrev.R[6],
    prevPrev.R[1], prevPrev.R[4], prevPrev.R[7],
    prevPrev.R[2], prevPrev.R[5], prevPrev.R[8],
  ];
  const dR = projectToSO3(mat3Mul(prev.R, R2T));
  const Rpred = projectToSO3(mat3Mul(dR, prev.R));

  // Extrapolate camera center smoothly in board coordinates.
  const cPrev = getCameraCenterInBoard(prev);
  const cPrevPrev = getCameraCenterInBoard(prevPrev);
  const ratio = Math.min(1.2, dtCurr / dtPrev);
  const dx = cPrev[0] - cPrevPrev[0];
  const dy = cPrev[1] - cPrevPrev[1];
  const dz = cPrev[2] - cPrevPrev[2];
  if (Math.hypot(dx, dy, dz) > 0.15) return prev;

  const cx = cPrev[0] + dx * ratio;
  const cy = cPrev[1] + dy * ratio;
  const cz = Math.max(0.03, cPrev[2] + dz * ratio);
  const tPred: [number, number, number] = [
    -(Rpred[0] * cx + Rpred[1] * cy + Rpred[2] * cz),
    -(Rpred[3] * cx + Rpred[4] * cy + Rpred[5] * cz),
    -(Rpred[6] * cx + Rpred[7] * cy + Rpred[8] * cz),
  ];

  return {
    R: Rpred,
    t: tPred,
    reprojErrorPx: prev.reprojErrorPx,
    visibleTagIds: [],
    timestampMs: nowMs,
  };
}

/** Zero-mean normalized cross-correlation between two grayscale patches. */
function computePatchZncc(
  imgA: { width: number; height: number; data: Uint8Array },
  imgB: { width: number; height: number; data: Uint8Array },
  ax: number,
  ay: number,
  bx: number,
  by: number,
  radius: number,
): number {
  let sumA = 0;
  let sumB = 0;
  const side = 2 * radius + 1;
  const count = side * side;
  const bufA = new Float32Array(count);
  const bufB = new Float32Array(count);

  let k = 0;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const va = sampleGrayBilinear(imgA.data, imgA.width, imgA.height, ax + dx, ay + dy);
      const vb = sampleGrayBilinear(imgB.data, imgB.width, imgB.height, bx + dx, by + dy);
      bufA[k] = va;
      bufB[k] = vb;
      sumA += va;
      sumB += vb;
      k++;
    }
  }
  const meanA = sumA / count;
  const meanB = sumB / count;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < count; i++) {
    const da = bufA[i] - meanA;
    const db = bufB[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  if (denA < 25 || denB < 25) return 0;
  return num / Math.sqrt(denA * denB);
}

function estimateCoarseGlobalFlow(prevPyr: GrayPyramid, currPyr: GrayPyramid): [number, number] {
  const lvlIdx = Math.min(prevPyr.levels.length, currPyr.levels.length) - 1;
  if (lvlIdx < 1) return [0, 0];
  const prev = prevPyr.levels[lvlIdx];
  const curr = currPyr.levels[lvlIdx];
  const scale = 1 << lvlIdx;
  const maxShift = Math.max(4, Math.min(8, Math.floor(Math.min(prev.width, prev.height) * 0.28)));
  const padX = Math.max(2, Math.floor(prev.width * 0.16));
  const padY = Math.max(2, Math.floor(prev.height * 0.16));

  let bestDx = 0;
  let bestDy = 0;
  let bestSad = Infinity;

  for (let dy = -maxShift; dy <= maxShift; dy++) {
    for (let dx = -maxShift; dx <= maxShift; dx++) {
      let sad = 0;
      let cnt = 0;
      for (let y = padY; y < prev.height - padY; y++) {
        const ny = y + dy;
        if (ny < 0 || ny >= curr.height) continue;
        const rowA = y * prev.width;
        const rowB = ny * curr.width;
        for (let x = padX; x < prev.width - padX; x++) {
          const nx = x + dx;
          if (nx < 0 || nx >= curr.width) continue;
          sad += Math.abs(prev.data[rowA + x] - curr.data[rowB + nx]);
          cnt++;
        }
      }
      if (cnt > 16) {
        const meanSad = sad / cnt + 0.02 * (Math.abs(dx) + Math.abs(dy));
        if (meanSad < bestSad) {
          bestSad = meanSad;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
  }

  return [bestDx * scale, bestDy * scale];
}

/** Smoothly blends a frame-to-frame keypoint SLAM pose toward a refined waypoint constraint on SE(3). */
function blendPoses(
  base: BoardCameraPose,
  target: { R: number[]; t: [number, number, number]; reprojErrorPx: number },
  alpha: number,
  visibleTagIds: number[],
  timestampMs: number,
): BoardCameraPose {
  const a = Math.max(0, Math.min(1, alpha));
  const R = projectToSO3(base.R.map((v, i) => (1 - a) * v + a * target.R[i]));
  const t: [number, number, number] = [
    (1 - a) * base.t[0] + a * target.t[0],
    (1 - a) * base.t[1] + a * target.t[1],
    (1 - a) * base.t[2] + a * target.t[2],
  ];
  return {
    R,
    t,
    reprojErrorPx: Math.min(target.reprojErrorPx, base.reprojErrorPx),
    visibleTagIds,
    timestampMs,
  };
}
