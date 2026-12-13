import {
  BoardCameraPose,
  CameraIntrinsics,
  getEffectiveFootprintM,
  TemplateViewEmbedding,
  UnitAssetMeta,
} from '../types/game';
import { projectBoardPoint, unprojectPixelToPlaneZ } from '../vision/pnpSolver';
import { dotProduct, poolDINOv2Embedding } from './dinov2Matcher';

/** Extended template view supporting FoundPose spatial patch descriptors and 3D surface points. */
export interface FoundPoseTemplateView extends TemplateViewEmbedding {
  /** Spatial patch grid dimension (e.g. 16 for 16x16 patches). */
  patchGridSize?: number;
  /** Flattened L2-normalized spatial patch embeddings, length = `gridSize * gridSize * dim`. */
  patchTokens?: number[] | Float32Array;
  /**
   * Model-local 3D surface coordinates `(mx, my, mz)` in meters (Z-up, base center at `(0, 0, 0)`)
   * for each spatial patch, length = `gridSize * gridSize * 3`. Non-foreground patches use `NaN`.
   */
  patchPoints?: number[] | Float32Array;
  /** Optional binary/soft foreground mask per patch, length = `gridSize * gridSize`. */
  patchMask?: number[] | Uint8Array;
}

export interface FoundPoseAssetMeta extends Omit<UnitAssetMeta, 'templates'> {
  templates?: FoundPoseTemplateView[];
}

export interface FoundPoseCropObservation {
  cameraAzimuthRad: number;
  cameraElevationDeg: number;
  embedding: number[];
  /** Optional bounding rectangle of the crop in full sweep frame coordinates. */
  cropRect?: { x0: number; y0: number; width: number; height: number };
  pose?: BoardCameraPose;
  intrinsics?: CameraIntrinsics;
  patchGridSize?: number;
  patchTokens?: Float32Array | number[];
  /** Foreground coverage per patch in `[0, 1]`, length = `patchGridSize * patchGridSize`. */
  patchFgMask?: Float32Array | Uint8Array | number[];
}

export interface FoundPoseMatchResult {
  asset: UnitAssetMeta;
  yawRad: number;
  /** Estimated board X/Y when 2D-3D PnP-RANSAC succeeds (undefined on global fallback). */
  xM?: number;
  yM?: number;
  confidence: number;
  inliers: number;
  usedPatchPnp: boolean;
}

interface PatchCorr2D3D {
  obsIdx: number;
  u: number;
  v: number;
  mx: number;
  my: number;
  mz: number;
  bx: number;
  by: number;
  sim: number;
  threshPx: number;
}

/**
 * Estimates unit identity and continuous `(x, y, yaw)` using FoundPose-style dense DINOv2
 * patch-to-patch cosine correspondence + planar-constrained 2D-3D PnP-RANSAC when templates
 * provide `patchTokens` & `patchPoints`, falling back cleanly to masked global template matching.
 */
export function estimateFoundPose(
  observations: FoundPoseCropObservation[],
  candidates: FoundPoseAssetMeta[],
  measuredBaseDiamM: number,
  measuredHeightM: number,
  options: {
    supportZM?: number;
    initialCenterM?: { xM: number; yM: number };
    patchDim?: number;
  } = {},
): FoundPoseMatchResult | null {
  if (candidates.length === 0) return null;

  const supportZM = options.supportZM ?? 0;
  const patchDim = options.patchDim ?? 384;

  let bestResult: FoundPoseMatchResult | null = null;
  let bestTotalScore = -Infinity;

  for (const asset of candidates) {
    const footprint = getEffectiveFootprintM(asset);
    const sizePenalty =
      Math.abs(measuredBaseDiamM - footprint.nominalDiamM) * 8.0 +
      Math.abs(measuredHeightM - asset.heightM) * 4.5;

    const templates = asset.templates;
    if (!templates || templates.length === 0 || observations.length === 0) {
      const geomScore = Math.max(0.05, 0.7 - sizePenalty);
      if (geomScore > bestTotalScore) {
        bestTotalScore = geomScore;
        bestResult = {
          asset: asset as UnitAssetMeta,
          yawRad: 0,
          confidence: Math.max(0.1, Math.min(0.99, (geomScore + 1) * 0.5)),
          inliers: 0,
          usedPatchPnp: false,
        };
      }
      continue;
    }

    // 1. Always compute global 16-yaw baseline score (with optional patch-grid similarity boost).
    const globalRes = scoreGlobalAndPatchSimilarity(observations, templates, patchDim);

    // 2. Attempt FoundPose 2D-3D PnP-RANSAC when patch tokens + 3D patch points + camera geometry exist.
    const pnpRes = trySolveFoundPosePnp(
      observations,
      templates,
      supportZM,
      patchDim,
      options.initialCenterM,
    );

    let chosenYaw = globalRes.yawRad;
    let chosenX: number | undefined;
    let chosenY: number | undefined;
    let visualScore = globalRes.meanSim;
    let inliers = 0;
    let usedPatchPnp = false;

    if (pnpRes && pnpRes.inliers >= 4) {
      // Verify PnP yaw consistency with multi-view global appearance, preferring PnP when supported.
      const pnpGlobalSim = evaluateYawGlobalSim(observations, templates, pnpRes.yawRad);
      const pnpScore = 0.55 * pnpRes.meanInlierSim + 0.25 * pnpGlobalSim + Math.min(0.25, pnpRes.inliers * 0.012);
      if (pnpScore >= globalRes.meanSim - 0.08) {
        chosenYaw = pnpRes.yawRad;
        chosenX = pnpRes.xM;
        chosenY = pnpRes.yM;
        visualScore = Math.max(globalRes.meanSim, pnpScore);
        inliers = pnpRes.inliers;
        usedPatchPnp = true;
      }
    }

    const totalScore = visualScore - sizePenalty * 0.25;
    if (totalScore > bestTotalScore) {
      bestTotalScore = totalScore;
      bestResult = {
        asset: asset as UnitAssetMeta,
        yawRad: chosenYaw,
        xM: chosenX,
        yM: chosenY,
        confidence: Math.max(0.1, Math.min(0.99, (totalScore + 1) * 0.5)),
        inliers,
        usedPatchPnp,
      };
    }
  }

  return bestResult;
}

function scoreGlobalAndPatchSimilarity(
  observations: FoundPoseCropObservation[],
  templates: FoundPoseTemplateView[],
  patchDim: number,
): { yawRad: number; meanSim: number } {
  let bestYaw = 0;
  let bestSim = -Infinity;

  for (let k = 0; k < 16; k++) {
    const yawHyp = (2 * Math.PI * k) / 16;
    const sim = evaluateYawGlobalSim(observations, templates, yawHyp, patchDim);
    if (sim > bestSim) {
      bestSim = sim;
      bestYaw = yawHyp;
    }
  }

  return { yawRad: bestYaw, meanSim: bestSim };
}

function evaluateYawGlobalSim(
  observations: FoundPoseCropObservation[],
  templates: FoundPoseTemplateView[],
  yawHyp: number,
  patchDim = 384,
): number {
  let simSum = 0;
  for (const obs of observations) {
    const relAz = wrapAngle2Pi(obs.cameraAzimuthRad - yawHyp);
    const tmpl = findNearestTemplate(templates, obs.cameraElevationDeg, relAz);
    if (!tmpl) continue;

    const tmplVec =
      tmpl.embedding.length > patchDim && tmpl.embedding.length % patchDim === 0
        ? poolDINOv2Embedding(tmpl.embedding, patchDim)
        : tmpl.embedding;
    const globalSim = dotProduct(obs.embedding, tmplVec);

    if (
      obs.patchTokens &&
      tmpl.patchTokens &&
      obs.patchTokens.length >= patchDim &&
      tmpl.patchTokens.length >= patchDim
    ) {
      const patchSim = computeDensePatchSimilarity(
        obs.patchTokens,
        obs.patchFgMask,
        tmpl.patchTokens,
        tmpl.patchMask,
        patchDim,
      );
      simSum += 0.55 * globalSim + 0.45 * patchSim;
    } else {
      simSum += globalSim;
    }
  }
  return observations.length > 0 ? simSum / observations.length : 0;
}

/** Computes mean max-cosine patch-to-patch similarity across foreground patches. */
export function computeDensePatchSimilarity(
  queryPatches: Float32Array | number[],
  queryFgMask: Float32Array | Uint8Array | number[] | undefined,
  tmplPatches: Float32Array | number[],
  tmplMask: number[] | Uint8Array | undefined,
  dim = 384,
): number {
  const nQ = Math.floor(queryPatches.length / dim);
  const nT = Math.floor(tmplPatches.length / dim);
  if (nQ === 0 || nT === 0) return 0;

  let sum = 0;
  let count = 0;

  for (let p = 0; p < nQ; p++) {
    if (queryFgMask && (queryFgMask[p] ?? 1) < 0.25) continue;
    const qOff = p * dim;
    let maxDot = -1;
    for (let q = 0; q < nT; q++) {
      if (tmplMask && tmplMask[q] === 0) continue;
      const tOff = q * dim;
      let dot = 0;
      for (let d = 0; d < dim; d++) {
        dot += queryPatches[qOff + d] * tmplPatches[tOff + d];
      }
      if (dot > maxDot) maxDot = dot;
    }
    if (maxDot > -1) {
      sum += maxDot;
      count++;
    }
  }

  return count > 0 ? sum / count : 0;
}

function trySolveFoundPosePnp(
  observations: FoundPoseCropObservation[],
  templates: FoundPoseTemplateView[],
  supportZM: number,
  patchDim: number,
  initialCenterM?: { xM: number; yM: number },
): { xM: number; yM: number; yawRad: number; inliers: number; meanInlierSim: number } | null {
  const corrs: PatchCorr2D3D[] = [];

  for (let obsIdx = 0; obsIdx < observations.length; obsIdx++) {
    const obs = observations[obsIdx];
    if (
      !obs.patchTokens ||
      !obs.cropRect ||
      !obs.pose ||
      !obs.intrinsics ||
      obs.cropRect.width <= 4 ||
      obs.cropRect.height <= 4
    ) {
      continue;
    }

    const qCount = Math.floor(obs.patchTokens.length / patchDim);
    const qGrid = obs.patchGridSize ?? Math.round(Math.sqrt(qCount));
    if (qGrid <= 0 || qGrid * qGrid > qCount) continue;

    // Pick top-2 templates by global embedding similarity to build dense patch correspondences.
    const rankedTmpls = templates
      .filter((t) => t.patchTokens && t.patchPoints && t.patchTokens.length >= patchDim)
      .map((t) => {
        const vec =
          t.embedding.length > patchDim && t.embedding.length % patchDim === 0
            ? poolDINOv2Embedding(t.embedding, patchDim)
            : t.embedding;
        return { tmpl: t, sim: dotProduct(obs.embedding, vec) };
      })
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 2);

    if (rankedTmpls.length === 0) continue;
    const bestTmpl = rankedTmpls[0].tmpl;
    const tPatches = bestTmpl.patchTokens!;
    const tPoints = bestTmpl.patchPoints!;
    const tCount = Math.min(
      Math.floor(tPatches.length / patchDim),
      Math.floor(tPoints.length / 3),
    );
    if (tCount === 0) continue;

    // Collect valid foreground query & template patch indices.
    const validQ: number[] = [];
    for (let p = 0; p < qGrid * qGrid; p++) {
      if (!obs.patchFgMask || (obs.patchFgMask[p] ?? 0) >= 0.25) {
        validQ.push(p);
      }
    }
    const validT: number[] = [];
    for (let q = 0; q < tCount; q++) {
      if (bestTmpl.patchMask && bestTmpl.patchMask[q] === 0) continue;
      const mx = tPoints[q * 3];
      const my = tPoints[q * 3 + 1];
      const mz = tPoints[q * 3 + 2];
      if (!Number.isFinite(mx) || !Number.isFinite(my) || !Number.isFinite(mz) || mz < -0.05) {
        continue;
      }
      validT.push(q);
    }
    if (validQ.length < 3 || validT.length < 3) continue;

    // Compute similarity matrix & mutual nearest neighbors.
    const bestTForQ = new Int32Array(qGrid * qGrid).fill(-1);
    const bestSimForQ = new Float32Array(qGrid * qGrid).fill(-1);
    const bestQForT = new Int32Array(tCount).fill(-1);
    const bestSimForT = new Float32Array(tCount).fill(-1);

    for (const p of validQ) {
      const qOff = p * patchDim;
      for (const q of validT) {
        const tOff = q * patchDim;
        let dot = 0;
        for (let d = 0; d < patchDim; d++) {
          dot += obs.patchTokens[qOff + d] * tPatches[tOff + d];
        }
        if (dot > bestSimForQ[p]) {
          bestSimForQ[p] = dot;
          bestTForQ[p] = q;
        }
        if (dot > bestSimForT[q]) {
          bestSimForT[q] = dot;
          bestQForT[q] = p;
        }
      }
    }

    const threshPx = Math.max(6, Math.min(24, obs.cropRect.width * 0.095));
    const localCorrs: PatchCorr2D3D[] = [];

    const pushCorr = (p: number, q: number, sim: number) => {
      const row = Math.floor(p / qGrid);
      const col = p - row * qGrid;
      const u = obs.cropRect!.x0 + ((col + 0.5) / qGrid) * obs.cropRect!.width;
      const v = obs.cropRect!.y0 + ((row + 0.5) / qGrid) * obs.cropRect!.height;
      const mx = tPoints[q * 3];
      const my = tPoints[q * 3 + 1];
      const mz = tPoints[q * 3 + 2];
      const bPt = unprojectPixelToPlaneZ(obs.pose!, obs.intrinsics!, u, v, supportZM + mz);
      if (!bPt) return;
      if (
        initialCenterM &&
        Math.hypot(bPt[0] - initialCenterM.xM, bPt[1] - initialCenterM.yM) > 0.28
      ) {
        return;
      }
      localCorrs.push({
        obsIdx,
        u,
        v,
        mx,
        my,
        mz,
        bx: bPt[0],
        by: bPt[1],
        sim,
        threshPx,
      });
    };

    // Prefer mutual nearest neighbors with sim >= 0.42.
    for (const p of validQ) {
      const q = bestTForQ[p];
      if (q >= 0 && bestQForT[q] === p && bestSimForQ[p] >= 0.42) {
        pushCorr(p, q, bestSimForQ[p]);
      }
    }
    // If MNN yield is sparse, supplement with strong unidirectional matches >= 0.52.
    if (localCorrs.length < 6) {
      for (const p of validQ) {
        const q = bestTForQ[p];
        if (q >= 0 && bestQForT[q] !== p && bestSimForQ[p] >= 0.52) {
          pushCorr(p, q, bestSimForQ[p]);
        }
      }
    }

    corrs.push(...localCorrs);
  }

  if (corrs.length < 4) return null;

  // Deterministic 2-point planar-constrained PnP-RANSAC.
  let bestScore = -1;
  let bestInliers: PatchCorr2D3D[] = [];
  let bestPose = { xM: 0, yM: 0, yawRad: 0 };

  let rng = 0x517cc1b7;
  const nextRand = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return rng / 4294967296;
  };

  const maxIters = Math.min(160, corrs.length * (corrs.length - 1));
  for (let it = 0; it < maxIters; it++) {
    const i1 = Math.floor(nextRand() * corrs.length);
    const i2 = Math.floor(nextRand() * corrs.length);
    if (i1 === i2) continue;

    const c1 = corrs[i1];
    const c2 = corrs[i2];
    const dmx = c2.mx - c1.mx;
    const dmy = c2.my - c1.my;
    const dModel = Math.hypot(dmx, dmy);
    if (dModel < 0.005) continue;

    const dbx = c2.bx - c1.bx;
    const dby = c2.by - c1.by;
    const dBoard = Math.hypot(dbx, dby);
    if (Math.abs(dBoard - dModel) > Math.max(0.015, dModel * 0.35)) continue;

    const yaw = wrapAngle2Pi(Math.atan2(dby, dbx) - Math.atan2(dmy, dmx));
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);

    const tx = 0.5 * (c1.bx - (cosY * c1.mx - sinY * c1.my) + (c2.bx - (cosY * c2.mx - sinY * c2.my)));
    const ty = 0.5 * (c1.by - (sinY * c1.mx + cosY * c1.my) + (c2.by - (sinY * c2.mx + cosY * c2.my)));

    if (
      initialCenterM &&
      Math.hypot(tx - initialCenterM.xM, ty - initialCenterM.yM) > 0.12
    ) {
      continue;
    }

    let score = 0;
    const inliers: PatchCorr2D3D[] = [];
    for (const c of corrs) {
      const obs = observations[c.obsIdx];
      const wx = tx + cosY * c.mx - sinY * c.my;
      const wy = ty + sinY * c.mx + cosY * c.my;
      const wz = supportZM + c.mz;
      const proj = projectBoardPoint(obs.pose!, obs.intrinsics!, [wx, wy, wz]);
      if (proj.zCam <= 0.04) continue;
      const errPx = Math.hypot(proj.u - c.u, proj.v - c.v);
      if (errPx <= c.threshPx) {
        inliers.push(c);
        score += c.sim * (1 - 0.5 * (errPx / c.threshPx));
      }
    }

    if (score > bestScore && inliers.length >= 4) {
      bestScore = score;
      bestInliers = inliers;
      bestPose = { xM: tx, yM: ty, yawRad: yaw };
    }
  }

  if (bestInliers.length < 4) return null;

  // Closed-form 2D SE(2) Procrustes polish over all inliers.
  const refined = refineSe2Procrustes(bestInliers, bestPose);
  let finalScore = 0;
  let finalInliers = 0;
  const cosR = Math.cos(refined.yawRad);
  const sinR = Math.sin(refined.yawRad);
  for (const c of corrs) {
    const obs = observations[c.obsIdx];
    const wx = refined.xM + cosR * c.mx - sinR * c.my;
    const wy = refined.yM + sinR * c.mx + cosR * c.my;
    const wz = supportZM + c.mz;
    const proj = projectBoardPoint(obs.pose!, obs.intrinsics!, [wx, wy, wz]);
    if (proj.zCam <= 0.04) continue;
    const errPx = Math.hypot(proj.u - c.u, proj.v - c.v);
    if (errPx <= c.threshPx) {
      finalInliers++;
      finalScore += c.sim;
    }
  }

  if (finalInliers < 4) return null;
  return {
    xM: refined.xM,
    yM: refined.yM,
    yawRad: refined.yawRad,
    inliers: finalInliers,
    meanInlierSim: finalScore / finalInliers,
  };
}

function refineSe2Procrustes(
  inliers: PatchCorr2D3D[],
  fallback: { xM: number; yM: number; yawRad: number },
): { xM: number; yM: number; yawRad: number } {
  let wSum = 0;
  let meanMx = 0;
  let meanMy = 0;
  let meanBx = 0;
  let meanBy = 0;

  for (const c of inliers) {
    const w = Math.max(0.1, c.sim);
    wSum += w;
    meanMx += w * c.mx;
    meanMy += w * c.my;
    meanBx += w * c.bx;
    meanBy += w * c.by;
  }
  if (wSum <= 1e-6) return fallback;
  meanMx /= wSum;
  meanMy /= wSum;
  meanBx /= wSum;
  meanBy /= wSum;

  let sCos = 0;
  let sSin = 0;
  for (const c of inliers) {
    const w = Math.max(0.1, c.sim);
    const dmx = c.mx - meanMx;
    const dmy = c.my - meanMy;
    const dbx = c.bx - meanBx;
    const dby = c.by - meanBy;
    sCos += w * (dmx * dbx + dmy * dby);
    sSin += w * (dmx * dby - dmy * dbx);
  }
  if (Math.hypot(sCos, sSin) < 1e-8) return fallback;

  const yawRad = wrapAngle2Pi(Math.atan2(sSin, sCos));
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const xM = meanBx - (cosY * meanMx - sinY * meanMy);
  const yM = meanBy - (sinY * meanMx + cosY * meanMy);
  return { xM, yM, yawRad };
}

function findNearestTemplate(
  templates: FoundPoseTemplateView[],
  elevationDeg: number,
  relAzimuthRad: number,
): FoundPoseTemplateView | null {
  let best: FoundPoseTemplateView | null = null;
  let bestDist = Infinity;
  for (const t of templates) {
    const dYaw = Math.abs(Math.atan2(Math.sin(t.yawRad - relAzimuthRad), Math.cos(t.yawRad - relAzimuthRad)));
    const dElev = Math.abs(t.elevationDeg - elevationDeg) * (Math.PI / 180);
    const d = dYaw + dElev * 0.5;
    if (d < bestDist) {
      bestDist = d;
      best = t;
    }
  }
  return best;
}

function wrapAngle2Pi(a: number): number {
  const tau = Math.PI * 2;
  return ((a % tau) + tau) % tau;
}
