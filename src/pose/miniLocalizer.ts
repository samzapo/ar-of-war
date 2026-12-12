import { getBoardPreset, getTagBoardCorners } from '../board/boardConfig';
import {
  BoardCameraPose,
  BoardPreset,
  BoardTagSpec,
  CameraIntrinsics,
  ColorSignature,
  getEffectiveFootprintM,
  LocalizationRequest,
  LocalizationResult,
  PlacedUnit,
  SupportPlane,
  UnitAssetMeta,
} from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint, unprojectPixelToPlaneZ } from '../vision/pnpSolver';
import { DinoV2Matcher } from './dinov2Matcher';

export interface BinaryMaskFrame {
  width: number;
  height: number;
  /** 1 = foreground miniature pixel, 0 = background (mat / static terrain). */
  mask: Uint8Array;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** Optional RGB pixels for dominant color / DINOv2 crop extraction. */
  rgba?: Uint8ClampedArray;
}

export interface DetectedMiniCandidate {
  xM: number;
  yM: number;
  zM: number;
  estimatedDiameterM: number;
  estimatedHeightM: number;
  occupancyScore: number;
  supportPlaneId: string;
  colorSignature?: ColorSignature;
}

export interface MultiViewCarvingOptions {
  /** Voxel / grid horizontal resolution in meters (default 5 mm). */
  cellSizeM?: number;
  /** Minimum fraction of observing views that must see foreground along the vertical column. */
  minOccupancy?: number;
  /** Minimum number of cameras observing a cell for valid triangulation. */
  minViews?: number;
  /** Region bounds to search [minX, maxX, minY, maxY] in meters. */
  boundsM?: [number, number, number, number];
}

/**
 * Multi-view vertical-column space carving over known horizontal support planes (floor + elevated ruins).
 *
 * Because Warhammer 40k miniatures stand upright (> 2 cm tall) on known horizontal surfaces:
 *   1. Each candidate cell (X, Y, z_plane) is tested across multiple vertical heights along the
 *      upright column (z_plane + 6 mm, +16 mm, +26 mm) in every calibrated sweep camera.
 *   2. Shadows and flat glare on the cutting mat fail the elevated column checks and vanish.
 *   3. Higher support planes (e.g., 2nd-story ruins) are resolved first and claim their rays so
 *      elevated models don't create false ghost blobs on the floor below.
 *   4. Tightly packed melee clusters are separated via peak detection and non-overlapping base packing.
 */
export function localizeMinisFromMasks(
  frames: BinaryMaskFrame[],
  supportPlanes: SupportPlane[],
  options: MultiViewCarvingOptions = {},
): DetectedMiniCandidate[] {
  if (frames.length === 0) return [];

  const cellSizeM = options.cellSizeM ?? 0.005; // 5 mm grid -> sub-cm accuracy
  const minOccupancy = options.minOccupancy ?? 0.62;
  const minViews = Math.min(frames.length, options.minViews ?? (frames.length >= 2 ? 2 : 1));

  // Ensure floor plane z = 0 is always present.
  const planes: SupportPlane[] = supportPlanes.slice();
  const hasFloor = planes.some((p) => Math.abs(p.zM) < 0.005);
  if (!hasFloor) {
    const [minX, maxX, minY, maxY] = options.boundsM ?? [0, 1.8, 0, 1.2];
    planes.push({
      id: 'floor-0',
      zM: 0,
      minXM: minX,
      maxXM: maxX,
      minYM: minY,
      maxYM: maxY,
      label: 'Mat Floor',
    });
  }

  // Sort highest support planes first so minis on 2nd-story ruins claim their foreground pixels before floor.
  planes.sort((a, b) => b.zM - a.zM);

  // Clone masks so higher-plane confirmed detections can mask out their silhouettes before checking floor.
  const workingMasks = frames.map((f) => new Uint8Array(f.mask));
  const camSpreadM = computeCameraSpreadM(frames);

  // Low-parallax sweeps (e.g., stationary TV webcam or steady handheld pose) lack baseline parallax to carve
  // vertical rays; unprojecting 2D foreground connected components to their ground-contact pixel avoids
  // slicing one tall mini into dozens of oblique trailing streak clusters.
  if (camSpreadM < 0.09) {
    const lowParallax = localizeLowParallaxComponents(frames, workingMasks, planes, options.boundsM);
    if (lowParallax.length > 0) {
      return resolveBaseOverlaps(lowParallax);
    }
  }

  const candidates: DetectedMiniCandidate[] = [];

  const columnOffsetsM = [0.004, 0.013, 0.024];

  for (const plane of planes) {
    const minX = options.boundsM ? Math.max(plane.minXM, options.boundsM[0]) : plane.minXM;
    const maxX = options.boundsM ? Math.min(plane.maxXM, options.boundsM[1]) : plane.maxXM;
    const minY = options.boundsM ? Math.max(plane.minYM, options.boundsM[2]) : plane.minYM;
    const maxY = options.boundsM ? Math.min(plane.maxYM, options.boundsM[3]) : plane.maxYM;
    if (maxX <= minX || maxY <= minY) continue;

    const cols = Math.ceil((maxX - minX) / cellSizeM);
    const rows = Math.ceil((maxY - minY) / cellSizeM);
    if (cols <= 0 || rows <= 0 || cols * rows > 400_000) continue;

    const scoreGrid = new Float32Array(cols * rows);

    for (let r = 0; r < rows; r++) {
      const yM = minY + (r + 0.5) * cellSizeM;
      for (let c = 0; c < cols; c++) {
        const xM = minX + (c + 0.5) * cellSizeM;
        let seenViews = 0;
        let hitScoreSum = 0;

        for (let fIdx = 0; fIdx < frames.length; fIdx++) {
          const f = frames[fIdx];
          const mask = workingMasks[fIdx];
          let visibleSamples = 0;
          let hitSamples = 0;

          for (let s = 0; s < columnOffsetsM.length; s++) {
            const proj = projectBoardPoint(f.pose, f.intrinsics, [xM, yM, plane.zM + columnOffsetsM[s]]);
            if (proj.zCam <= 0.04) continue;
            const px = Math.round(proj.u);
            const py = Math.round(proj.v);
            if (px < 0 || px >= f.width || py < 0 || py >= f.height) continue;
            visibleSamples++;
            if (mask[py * f.width + px] > 0) {
              hitSamples++;
            }
          }

          if (visibleSamples >= 2) {
            seenViews++;
            hitScoreSum += hitSamples / visibleSamples;
          }
        }

        if (seenViews >= minViews) {
          scoreGrid[r * cols + c] = hitScoreSum / seenViews;
        }
      }
    }

    // Extract connected clusters & split merged base-to-base blobs into individual peaks.
    const blobs = extractPeaksFromScoreGrid(scoreGrid, cols, rows, minX, minY, cellSizeM, minOccupancy);

    for (const blob of blobs) {
      // Estimate physical height H by probing upward along the vertical axis from plane.zM.
      const estHeightM = estimateColumnHeight(frames, workingMasks, blob.xM, blob.yM, plane.zM, minViews);
      if (estHeightM < 0.016) continue; // reject flat < 16 mm noise

      const colorSignature = extractCandidateColorFromFrames(
        frames,
        workingMasks,
        blob.xM,
        blob.yM,
        plane.zM,
        blob.diameterM,
        estHeightM,
      );

      candidates.push({
        xM: blob.xM,
        yM: blob.yM,
        zM: plane.zM,
        estimatedDiameterM: blob.diameterM,
        estimatedHeightM: estHeightM,
        occupancyScore: blob.score,
        supportPlaneId: plane.id,
        colorSignature,
      });

      // Suppress foreground pixels belonging to this confirmed elevated model so it doesn't ghost onto floor 0.
      if (plane.zM > 0.01) {
        suppressCylinderInMasks(frames, workingMasks, blob.xM, blob.yM, plane.zM, blob.diameterM * 0.6, estHeightM);
      }
    }
  }

  // Enforce non-overlapping Citadel base separation on identical support levels.
  return resolveBaseOverlaps(candidates);
}

function computeCameraSpreadM(frames: BinaryMaskFrame[]): number {
  if (frames.length <= 1) return 0;
  const centers = frames.map((f) => getCameraCenterInBoard(f.pose));
  let maxDist = 0;
  for (let i = 0; i < centers.length; i++) {
    for (let j = i + 1; j < centers.length; j++) {
      const d = Math.hypot(
        centers[i][0] - centers[j][0],
        centers[i][1] - centers[j][1],
        centers[i][2] - centers[j][2],
      );
      if (d > maxDist) maxDist = d;
    }
  }
  return maxDist;
}

function localizeLowParallaxComponents(
  frames: BinaryMaskFrame[],
  workingMasks: Uint8Array[],
  planes: SupportPlane[],
  boundsM?: [number, number, number, number],
): DetectedMiniCandidate[] {
  const refIdx = frames.length >> 1;
  const ref = frames[refIdx];
  const W = ref.width;
  const H = ref.height;
  const n = W * H;

  // Build temporal consensus mask aligned to the reference view so single-frame flicker vanishes.
  const consensus = new Uint8Array(n);
  const minVoteCount = frames.length >= 3 ? Math.ceil(frames.length * 0.55) : 1;
  const homographies = frames.map((f, idx) =>
    idx === refIdx ? null : computeGroundHomography3x3(ref.pose, ref.intrinsics, f.pose, f.intrinsics),
  );

  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (workingMasks[refIdx][row + x] === 0) continue;
      let votes = 1;
      for (let fIdx = 0; fIdx < frames.length; fIdx++) {
        if (fIdx === refIdx) continue;
        const Hm = homographies[fIdx];
        let ux = x;
        let vy = y;
        if (Hm) {
          const w = Hm[6] * x + Hm[7] * y + Hm[8];
          if (Math.abs(w) < 1e-6) continue;
          ux = Math.round((Hm[0] * x + Hm[1] * y + Hm[2]) / w);
          vy = Math.round((Hm[3] * x + Hm[4] * y + Hm[5]) / w);
        }
        const fm = workingMasks[fIdx];
        let hit = false;
        for (let dy = -1; dy <= 1 && !hit; dy++) {
          const ny = vy + dy;
          if (ny < 0 || ny >= frames[fIdx].height) continue;
          const fRow = ny * frames[fIdx].width;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = ux + dx;
            if (nx >= 0 && nx < frames[fIdx].width && fm[fRow + nx] > 0) {
              hit = true;
              break;
            }
          }
        }
        if (hit) votes++;
      }
      if (votes >= minVoteCount) {
        consensus[row + x] = 1;
      }
    }
  }

  // Extract 2D connected components (with 2-px bridge radius so thin limbs/bases stay unified).
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const camCenter = getCameraCenterInBoard(ref.pose);
  const candidates: DetectedMiniCandidate[] = [];

  const maxNoiseArea = Math.round(n * 0.16);
  for (let i = 0; i < n; i++) {
    if (consensus[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    const ys: number[] = [];
    const xs: number[] = [];
    let minU = W;
    let maxU = 0;
    let minV = H;
    let maxV = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let satR = 0;
    let satG = 0;
    let satB = 0;
    let satCnt = 0;

    while (head < tail) {
      const idx = queue[head++];
      const py = (idx / W) | 0;
      const px = idx - py * W;
      xs.push(px);
      ys.push(py);
      if (px < minU) minU = px;
      if (px > maxU) maxU = px;
      if (py < minV) minV = py;
      if (py > maxV) maxV = py;

      if (ref.rgba) {
        const rp = idx * 4;
        const r = ref.rgba[rp] / 255;
        const g = ref.rgba[rp + 1] / 255;
        const b = ref.rgba[rp + 2] / 255;
        sumR += r;
        sumG += g;
        sumB += b;
        if (Math.max(r, g, b) - Math.min(r, g, b) > 0.12) {
          satR += r;
          satG += g;
          satB += b;
          satCnt++;
        }
      }

      for (let dy = -2; dy <= 2; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= H) continue;
        const nRow = ny * W;
        for (let dx = -2; dx <= 2; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = px + dx;
          if (nx < 0 || nx >= W) continue;
          const nIdx = nRow + nx;
          if (visited[nIdx] === 0 && consensus[nIdx] > 0) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    const area = xs.length;
    if (area < 45 || area > maxNoiseArea) continue;

    // Locate the ground-contact pixel at bottom 94th percentile of the 2D silhouette.
    const sortedY = ys.slice().sort((a, b) => a - b);
    const vBot = sortedY[Math.min(sortedY.length - 1, Math.floor(sortedY.length * 0.94))];
    const bottomBandXs: number[] = [];
    for (let k = 0; k < area; k++) {
      if (ys[k] >= vBot - 5 && ys[k] <= maxV) {
        bottomBandXs.push(xs[k]);
      }
    }
    bottomBandXs.sort((a, b) => a - b);
    const uBot = bottomBandXs.length > 0 ? bottomBandXs[bottomBandXs.length >> 1] : (minU + maxU) * 0.5;

    // Pick matching horizontal support plane (highest elevated plane containing projection, else floor z=0).
    let chosenPt: [number, number, number] | null = null;
    let chosenPlane: SupportPlane | null = null;
    for (const plane of planes) {
      const minX = boundsM ? Math.max(plane.minXM, boundsM[0]) : plane.minXM;
      const maxX = boundsM ? Math.min(plane.maxXM, boundsM[1]) : plane.maxXM;
      const minY = boundsM ? Math.max(plane.minYM, boundsM[2]) : plane.minYM;
      const maxY = boundsM ? Math.min(plane.maxYM, boundsM[3]) : plane.maxYM;
      if (maxX <= minX || maxY <= minY) continue;
      const pt = unprojectPixelToPlaneZ(ref.pose, ref.intrinsics, uBot, vBot, plane.zM);
      if (!pt) continue;
      if (pt[0] < minX || pt[0] > maxX || pt[1] < minY || pt[1] > maxY) continue;
      chosenPt = pt;
      chosenPlane = plane;
      break;
    }
    if (!chosenPt || !chosenPlane) continue;

    const camDist = Math.hypot(
      chosenPt[0] - camCenter[0],
      chosenPt[1] - camCenter[1],
      chosenPt[2] - camCenter[2],
    );
    if (camDist < 0.1 || camDist > 1.75) continue;

    // Binary search physical height h above support plane so [x, y, z + h] projects to top row minV.
    let lo = 0.004;
    let hi = 0.25;
    for (let it = 0; it < 14; it++) {
      const mid = (lo + hi) * 0.5;
      const topProj = projectBoardPoint(ref.pose, ref.intrinsics, [
        chosenPt[0],
        chosenPt[1],
        chosenPlane.zM + mid,
      ]);
      if (topProj.zCam <= 0.04 || topProj.v > minV) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const estHeightM = (lo + hi) * 0.5;
    if (estHeightM < 0.016 || estHeightM > 0.23) continue;

    const estDiamM = Math.max(
      0.024,
      Math.min(0.24, ((maxU - minU + 1) * camDist) / Math.max(120, ref.intrinsics.fx)),
    );
    if (estDiamM > 0.22 && area > n * 0.08) continue;

    // Nudge ground contact ~25% of base radius along the horizontal camera ray so base center matches ground contact.
    const rayDx = chosenPt[0] - camCenter[0];
    const rayDy = chosenPt[1] - camCenter[1];
    const rayLen = Math.hypot(rayDx, rayDy);
    const nudgeM = Math.min(0.014, estDiamM * 0.16);
    const xM = rayLen > 1e-4 ? chosenPt[0] + (rayDx / rayLen) * nudgeM : chosenPt[0];
    const yM = rayLen > 1e-4 ? chosenPt[1] + (rayDy / rayLen) * nudgeM : chosenPt[1];

    const colorSignature: ColorSignature | undefined = ref.rgba
      ? {
          meanRgb: [sumR / area, sumG / area, sumB / area],
          accentRgb: satCnt > 0 ? [satR / satCnt, satG / satCnt, satB / satCnt] : undefined,
          saturatedFrac: satCnt / area,
        }
      : undefined;

    candidates.push({
      xM,
      yM,
      zM: chosenPlane.zM,
      estimatedDiameterM: estDiamM,
      estimatedHeightM: estHeightM,
      occupancyScore: Math.min(1, 0.72 + Math.min(0.28, area / 1800)),
      supportPlaneId: chosenPlane.id,
      colorSignature,
    });
  }

  return candidates;
}

function extractCandidateColorFromFrames(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  xM: number,
  yM: number,
  zM: number,
  diameterM: number,
  heightM: number,
): ColorSignature | undefined {
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let cnt = 0;
  let satR = 0;
  let satG = 0;
  let satB = 0;
  let satCnt = 0;
  const r = Math.max(0.025, diameterM * 0.55);

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f.rgba) continue;
    const pts: [number, number, number][] = [
      [xM - r, yM - r, zM],
      [xM + r, yM + r, zM],
      [xM - r, yM + r, zM + heightM],
      [xM + r, yM - r, zM + heightM],
    ];
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const pt of pts) {
      const p = projectBoardPoint(f.pose, f.intrinsics, pt);
      if (p.zCam <= 0.04) continue;
      minU = Math.min(minU, p.u);
      maxU = Math.max(maxU, p.u);
      minV = Math.min(minV, p.v);
      maxV = Math.max(maxV, p.v);
    }
    const x0 = Math.max(0, Math.floor(minU));
    const x1 = Math.min(f.width - 1, Math.ceil(maxU));
    const y0 = Math.max(0, Math.floor(minV));
    const y1 = Math.min(f.height - 1, Math.ceil(maxV));
    for (let y = y0; y <= y1; y += 2) {
      const row = y * f.width;
      for (let x = x0; x <= x1; x += 2) {
        if (masks[i][row + x] === 0) continue;
        const p = (row + x) * 4;
        const cr = f.rgba[p] / 255;
        const cg = f.rgba[p + 1] / 255;
        const cb = f.rgba[p + 2] / 255;
        sumR += cr;
        sumG += cg;
        sumB += cb;
        cnt++;
        if (Math.max(cr, cg, cb) - Math.min(cr, cg, cb) > 0.12) {
          satR += cr;
          satG += cg;
          satB += cb;
          satCnt++;
        }
      }
    }
  }

  if (cnt < 8) return undefined;
  return {
    meanRgb: [sumR / cnt, sumG / cnt, sumB / cnt],
    accentRgb: satCnt > 0 ? [satR / satCnt, satG / satCnt, satB / satCnt] : undefined,
    saturatedFrac: satCnt / cnt,
  };
}

function extractPeaksFromScoreGrid(
  grid: Float32Array,
  cols: number,
  rows: number,
  minX: number,
  minY: number,
  cellSizeM: number,
  threshold: number,
): { xM: number; yM: number; diameterM: number; score: number }[] {
  const visited = new Uint8Array(cols * rows);
  const queue = new Int32Array(cols * rows);
  const out: { xM: number; yM: number; diameterM: number; score: number }[] = [];

  for (let i = 0; i < cols * rows; i++) {
    if (grid[i] < threshold || visited[i] === 1) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    const cells: { c: number; r: number; s: number }[] = [];
    while (head < tail) {
      const idx = queue[head++];
      const r = (idx / cols) | 0;
      const c = idx - r * cols;
      cells.push({ c, r, s: grid[idx] });

      const neighbors = [
        r > 0 ? idx - cols : -1,
        r < rows - 1 ? idx + cols : -1,
        c > 0 ? idx - 1 : -1,
        c < cols - 1 ? idx + 1 : -1,
      ];
      for (const nb of neighbors) {
        if (nb >= 0 && visited[nb] === 0 && grid[nb] >= threshold) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }

    const areaM2 = cells.length * cellSizeM * cellSizeM;
    // Ignore tiny speckle (< 14 mm equiv diameter).
    if (areaM2 < 0.00015) continue;

    // Only attempt splitting if blob is wide enough to hold multiple touching bases (> 54 mm equiv diameter)
    // AND contains distinct local maxima separated by a score valley (so single 50-60 mm hulls stay intact).
    const eqDiam = 2 * Math.sqrt(areaM2 / Math.PI);
    const localPeaks =
      eqDiam > 0.054
        ? findSeparatedPeaks(cells, grid, cols, rows, cellSizeM, 0.028)
        : [];

    if (localPeaks.length > 1) {
      for (const pk of localPeaks) {
        out.push({
          xM: minX + (pk.c + 0.5) * cellSizeM,
          yM: minY + (pk.r + 0.5) * cellSizeM,
          diameterM: Math.max(0.025, Math.min(0.06, eqDiam / Math.sqrt(localPeaks.length))),
          score: pk.s,
        });
      }
    } else {
      // Concentrate centroid on the dense visual-hull core so partial-arc silhouette tails do not skew base position.
      let maxS = 0;
      for (const cell of cells) {
        if (cell.s > maxS) maxS = cell.s;
      }
      const coreCutoff = maxS * 0.92;
      let wSum = 0;
      let cx = 0;
      let cy = 0;
      for (const cell of cells) {
        const baseW = cell.s * cell.s;
        const w = cell.s >= coreCutoff ? baseW * baseW : baseW * 0.15;
        wSum += w;
        cx += (cell.c + 0.5) * w;
        cy += (cell.r + 0.5) * w;
      }
      out.push({
        xM: minX + (cx / wSum) * cellSizeM,
        yM: minY + (cy / wSum) * cellSizeM,
        diameterM: Math.max(0.025, Math.min(0.16, eqDiam)),
        score: maxS,
      });
    }
  }

  return out;
}

function findSeparatedPeaks(
  cells: { c: number; r: number; s: number }[],
  grid: Float32Array,
  cols: number,
  rows: number,
  cellSizeM: number,
  minSepM: number,
): { c: number; r: number; s: number }[] {
  // Smooth score with a 3x3 box filter to locate interior peak maxima rather than fringe rim cells.
  const smooth = new Float32Array(cols * rows);
  for (const { c, r } of cells) {
    let sum = 0;
    let cnt = 0;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
          sum += grid[nr * cols + nc];
          cnt++;
        }
      }
    }
    smooth[r * cols + c] = cnt > 0 ? sum / cnt : 0;
  }

  const scored = cells
    .map(({ c, r }) => ({ c, r, s: smooth[r * cols + c], raw: grid[r * cols + c] }))
    .filter((pt) => pt.raw >= 0.72)
    .sort((a, b) => b.s - a.s);

  const minSepCellsSq = (minSepM / cellSizeM) ** 2;
  const peaks: { c: number; r: number; s: number }[] = [];

  for (const pt of scored) {
    // Reject rim slope cells that are strictly lower than a close neighbor.
    let isLocalMax = true;
    for (let dr = -1; dr <= 1 && isLocalMax; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nr = pt.r + dr;
        const nc = pt.c + dc;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && smooth[nr * cols + nc] > pt.s + 0.015) {
          isLocalMax = false;
          break;
        }
      }
    }
    if (!isLocalMax) continue;

    // Accept the top peak, and any additional peak separated by both minSepM and a measurable valley dip.
    let validSecondary = peaks.length === 0;
    if (!validSecondary) {
      validSecondary = peaks.every((p) => {
        if ((p.c - pt.c) ** 2 + (p.r - pt.r) ** 2 < minSepCellsSq) return false;
        const steps = Math.max(4, Math.ceil(Math.hypot(p.c - pt.c, p.r - pt.r)));
        let minOnLine = Infinity;
        for (let k = 1; k < steps; k++) {
          const t = k / steps;
          const lc = Math.round(p.c + (pt.c - p.c) * t);
          const lr = Math.round(p.r + (pt.r - p.r) * t);
          minOnLine = Math.min(minOnLine, smooth[lr * cols + lc]);
        }
        return minOnLine < Math.min(p.s, pt.s) * 0.92;
      });
    }
    if (validSecondary) {
      peaks.push({ c: pt.c, r: pt.r, s: pt.s });
    }
  }
  return peaks;
}

function estimateColumnHeight(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  xM: number,
  yM: number,
  zBaseM: number,
  minViews: number,
): number {
  let maxZ = 0;
  for (let h = 0.008; h <= 0.16; h += 0.004) {
    let seen = 0;
    let hits = 0;
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      const proj = projectBoardPoint(f.pose, f.intrinsics, [xM, yM, zBaseM + h]);
      if (proj.zCam <= 0.04) continue;
      const px = Math.round(proj.u);
      const py = Math.round(proj.v);
      if (px < 0 || px >= f.width || py < 0 || py >= f.height) continue;
      seen++;
      // Check 3x3 neighborhood to tolerate slender banners/helmets.
      let found = false;
      for (let dy = -1; dy <= 1 && !found; dy++) {
        for (let dx = -1; dx <= 1 && !found; dx++) {
          const nx = px + dx;
          const ny = py + dy;
          if (nx >= 0 && nx < f.width && ny >= 0 && ny < f.height && masks[i][ny * f.width + nx] > 0) {
            found = true;
          }
        }
      }
      if (found) hits++;
    }
    if (seen >= minViews && hits / seen >= 0.5) {
      maxZ = h;
    } else if (h > 0.024 && maxZ > 0) {
      break;
    }
  }
  return maxZ;
}

function suppressCylinderInMasks(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  cx: number,
  cy: number,
  cz: number,
  radiusM: number,
  heightM: number,
): void {
  const samplePts: [number, number, number][] = [];
  for (const dz of [0, heightM]) {
    for (let a = 0; a < 8; a++) {
      const ang = (Math.PI * 2 * a) / 8;
      samplePts.push([cx + Math.cos(ang) * radiusM, cy + Math.sin(ang) * radiusM, cz + dz]);
    }
  }

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const mask = masks[i];
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const pt of samplePts) {
      const p = projectBoardPoint(f.pose, f.intrinsics, pt);
      if (p.zCam <= 0.04) continue;
      minU = Math.min(minU, Math.floor(p.u));
      maxU = Math.max(maxU, Math.ceil(p.u));
      minV = Math.min(minV, Math.floor(p.v));
      maxV = Math.max(maxV, Math.ceil(p.v));
    }
    minU = Math.max(0, minU);
    maxU = Math.min(f.width - 1, maxU);
    minV = Math.max(0, minV);
    maxV = Math.min(f.height - 1, maxV);
    for (let y = minV; y <= maxV; y++) {
      const row = y * f.width;
      for (let x = minU; x <= maxU; x++) {
        mask[row + x] = 0;
      }
    }
  }
}

/**
 * Light iterative repulsion ensuring adjacent detected minis on the same floor don't physically overlap
 * beyond their base radii (preserves sub-cm contact accuracy in melee clusters).
 */
export function resolveBaseOverlaps(candidates: DetectedMiniCandidate[]): DetectedMiniCandidate[] {
  const out = candidates.map((c) => ({ ...c }));
  for (let iter = 0; iter < 6; iter++) {
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        if (Math.abs(out[i].zM - out[j].zM) > 0.02) continue;
        const minDist = 0.5 * (out[i].estimatedDiameterM + out[j].estimatedDiameterM) * 0.9;
        const dx = out[j].xM - out[i].xM;
        const dy = out[j].yM - out[i].yM;
        const d = Math.hypot(dx, dy);
        if (d > 1e-5 && d < minDist) {
          const push = (minDist - d) * 0.5;
          const ux = dx / d;
          const uy = dy / d;
          out[i].xM -= ux * push;
          out[i].yM -= uy * push;
          out[j].xM += ux * push;
          out[j].yM += uy * push;
        }
      }
    }
  }
  return out;
}

/**
 * Computes the horizontal [minX, maxX, minY, maxY] ground region actually observed across sweep
 * frames, clamped to a generous padded perimeter around the mat (including marginal anchor tags
 * like Tag #0 on 44x60" Strike Force presets).
 */
export function computeSweepVisibleFloorBounds(
  frames: { width: number; height: number; intrinsics: CameraIntrinsics; pose: BoardCameraPose }[],
  preset: BoardPreset,
  marginM = 0.14,
): [number, number, number, number] {
  const padPerimeter = 0.05;
  const fullMinX = -padPerimeter;
  const fullMaxX = preset.matWidthM + padPerimeter;
  const fullMinY = -padPerimeter;
  const fullMaxY = preset.matDepthM + padPerimeter;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let hits = 0;

  for (const f of frames) {
    const cam = getCameraCenterInBoard(f.pose);
    for (let ry = 1; ry <= 5; ry++) {
      const v = (ry / 6) * (f.height - 1);
      for (let rx = 0; rx <= 6; rx++) {
        const u = (rx / 6) * (f.width - 1);
        const pt = unprojectPixelToPlaneZ(f.pose, f.intrinsics, u + 0.5, v + 0.5, 0);
        if (!pt) continue;
        const dist = Math.hypot(pt[0] - cam[0], pt[1] - cam[1], pt[2] - cam[2]);
        if (dist > 1.6) continue;
        minX = Math.min(minX, pt[0]);
        maxX = Math.max(maxX, pt[0]);
        minY = Math.min(minY, pt[1]);
        maxY = Math.max(maxY, pt[1]);
        hits++;
      }
    }
  }

  if (hits < 3 || !Number.isFinite(minX)) {
    return [fullMinX, fullMaxX, fullMinY, fullMaxY];
  }

  const bx0 = Math.max(fullMinX, minX - marginM);
  const bx1 = Math.min(fullMaxX, maxX + marginM);
  const by0 = Math.max(fullMinY, minY - marginM);
  const by1 = Math.min(fullMaxY, maxY + marginM);
  if (bx1 <= bx0 + 0.04 || by1 <= by0 + 0.04) {
    return [fullMinX, fullMaxX, fullMinY, fullMaxY];
  }
  return [bx0, bx1, by0, by1];
}

/**
 * Zeroes out projected AprilTag paper regions (including white quiet-zone border) from a binary
 * foreground mask so high-contrast fiducials never register as miniature foreground blobs.
 */
export function clearTagQuadsFromMask(
  mask: Uint8Array,
  width: number,
  height: number,
  pose: BoardCameraPose,
  K: CameraIntrinsics,
  tags: BoardTagSpec[],
): void {
  const expand = 1.34;
  for (const tag of tags) {
    const worldCorners = getTagBoardCorners(tag);
    const pts: { x: number; y: number }[] = [];
    let minU = width;
    let maxU = -1;
    let minV = height;
    let maxV = -1;
    let valid = true;

    for (const c of worldCorners) {
      const ex: [number, number, number] = [
        tag.xM + (c[0] - tag.xM) * expand,
        tag.yM + (c[1] - tag.yM) * expand,
        tag.zM + (c[2] - tag.zM) * expand,
      ];
      const p = projectBoardPoint(pose, K, ex);
      if (p.zCam <= 0.04) {
        valid = false;
        break;
      }
      pts.push({ x: p.u, y: p.v });
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.v < minV) minV = p.v;
      if (p.v > maxV) maxV = p.v;
    }
    if (!valid) continue;

    const x0 = Math.max(0, Math.floor(minU));
    const x1 = Math.min(width - 1, Math.ceil(maxU));
    const y0 = Math.max(0, Math.floor(minV));
    const y1 = Math.min(height - 1, Math.ceil(maxV));
    if (x1 < x0 || y1 < y0) continue;

    const sign = (ax: number, ay: number, bx: number, by: number, px: number, py: number) =>
      (bx - ax) * (py - ay) - (by - ay) * (px - ax);

    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      const row = y * width;
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const s0 = sign(pts[0].x, pts[0].y, pts[1].x, pts[1].y, px, py);
        const s1 = sign(pts[1].x, pts[1].y, pts[2].x, pts[2].y, px, py);
        const s2 = sign(pts[2].x, pts[2].y, pts[3].x, pts[3].y, px, py);
        const s3 = sign(pts[3].x, pts[3].y, pts[0].x, pts[0].y, px, py);
        if ((s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0 && s3 <= 0)) {
          mask[row + x] = 0;
        }
      }
    }
  }
}

/**
 * Computes a foreground mask from an RGBA sweep image.
 * If a matching empty-terrain baseline image is available (similar viewpoint), performs
 * illumination-normalized difference; otherwise adapts cleanly to dark cutting mats or general desks.
 */
export function computeForegroundMaskFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  baselineRgba?: Uint8ClampedArray | null,
): Uint8Array {
  const n = width * height;
  const mask = new Uint8Array(n);

  if (baselineRgba && baselineRgba.length === rgba.length) {
    // Illumination-compensated absolute RGB difference vs empty-terrain baseline.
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
      const rgbDiff = Math.abs(cr - br) + Math.abs(cg - bg) + Math.abs(cb - bb);
      if (rgbDiff <= 76) continue;
      // Reject mild lighting/shadow shifts that preserve normalized pixel chromaticity.
      const sumC = cr + cg + cb + 24;
      const sumB = br + bg + bb + 24;
      const chromaDiff =
        Math.abs(cr / sumC - br / sumB) +
        Math.abs(cg / sumC - bg / sumB) +
        Math.abs(cb / sumC - bb / sumB);
      if (chromaDiff >= 0.042 || rgbDiff > 130) {
        mask[i] = 1;
      }
    }
  } else {
    // Estimate dominant planar table color from a coarse stratified sample across the frame.
    const rs: number[] = [];
    const gs: number[] = [];
    const bs: number[] = [];
    const cols = 28;
    const rows = 28;
    for (let ry = 0; ry < rows; ry++) {
      const y = Math.floor(((ry + 0.5) / rows) * height);
      for (let rx = 0; rx < cols; rx++) {
        const x = Math.floor(((rx + 0.5) / cols) * width);
        const p = (y * width + x) * 4;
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

    if (rs.length >= 24) {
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
        // Dark neutral cutting mat: preserve high sensitivity to painted and grey miniatures.
        const lumLo = Math.max(66, medLum + 24);
        for (let i = 0, p = 0; i < n; i++, p += 4) {
          const r = rgba[p];
          const g = rgba[p + 1];
          const b = rgba[p + 2];
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          const lum = (77 * r + 150 * g + 29 * b) >> 8;
          if (sat > 24 || (lum > lumLo && lum < 238)) {
            mask[i] = 1;
          }
        }
      } else {
        // Light mat, wood desk, grey felt, or patterned rug: combine chromaticity + adaptive brightness deviation.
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
        // On high-texture neutral rugs (madRgb > 18), prevent grey/cream pattern swirls from flooding foreground
        // while keeping painted miniatures (chroma contrast) and deep shadows clearly separated.
        const lumThresh =
          madRgb > 18
            ? Math.max(122, Math.min(185, madRgb * 4.8))
            : Math.max(58, Math.min(130, madRgb * 3.1));
        const chromaThresh = Math.max(46, Math.min(105, madChroma * 3.2 + 24));
        for (let i = 0, p = 0; i < n; i++, p += 4) {
          const r = rgba[p];
          const g = rgba[p + 1];
          const b = rgba[p + 2];
          const d = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
          const cDev =
            Math.abs((r - g) - bgRg) + Math.abs((g - b) - bgGb) + Math.abs((b - r) - bgBr);
          if (cDev > chromaThresh || d > lumThresh) {
            mask[i] = 1;
          }
        }
      }
    } else {
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const sat = Math.max(r, g, b) - Math.min(r, g, b);
        const lum = (77 * r + 150 * g + 29 * b) >> 8;
        if (sat > 24 || (lum > 68 && lum < 205)) {
          mask[i] = 1;
        }
      }
    }
  }

  return morphOpenClose3x3(mask, width, height);
}

/**
 * Computes a foreground mask by reprojecting a nearby baseline view through the z = 0 tabletop
 * plane via exact 3x3 homography, tolerating +/- 1.5 px calibration jitter and lighting gain.
 */
function computeForegroundMaskViaGroundHomography(
  currRgba: Uint8ClampedArray,
  currPose: BoardCameraPose,
  currK: CameraIntrinsics,
  width: number,
  height: number,
  baseRgba: Uint8ClampedArray,
  basePose: BoardCameraPose,
  baseK: CameraIntrinsics,
  baseWidth: number,
  baseHeight: number,
): Uint8Array | null {
  const H = computeGroundHomography3x3(currPose, currK, basePose, baseK);
  if (!H) return null;

  const mask = new Uint8Array(width * height);
  // Sample brightness gain over in-bounds ground correspondences.
  let sumCurr = 0;
  let sumBase = 0;
  let gainSamples = 0;
  for (let y = 12; y < height; y += 24) {
    for (let x = 12; x < width; x += 24) {
      const w = H[6] * x + H[7] * y + H[8];
      if (Math.abs(w) < 1e-6) continue;
      const bu = Math.round((H[0] * x + H[1] * y + H[2]) / w);
      const bv = Math.round((H[3] * x + H[4] * y + H[5]) / w);
      if (bu < 1 || bu >= baseWidth - 1 || bv < 1 || bv >= baseHeight - 1) continue;
      const cp = (y * width + x) * 4;
      const bp = (bv * baseWidth + bu) * 4;
      sumCurr += (77 * currRgba[cp] + 150 * currRgba[cp + 1] + 29 * currRgba[cp + 2]) >> 8;
      sumBase += (77 * baseRgba[bp] + 150 * baseRgba[bp + 1] + 29 * baseRgba[bp + 2]) >> 8;
      gainSamples++;
    }
  }
  const gain = gainSamples >= 12 && sumBase > 200 ? Math.max(0.65, Math.min(1.5, sumCurr / sumBase)) : 1.0;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const w = H[6] * x + H[7] * y + H[8];
      if (Math.abs(w) < 1e-6) continue;
      const buCenter = Math.round((H[0] * x + H[1] * y + H[2]) / w);
      const bvCenter = Math.round((H[3] * x + H[4] * y + H[5]) / w);
      if (buCenter < 1 || buCenter >= baseWidth - 1 || bvCenter < 1 || bvCenter >= baseHeight - 1) continue;

      const cp = (row + x) * 4;
      const cr = currRgba[cp];
      const cg = currRgba[cp + 1];
      const cb = currRgba[cp + 2];

      // Compare against 3x3 neighborhood in baseline to tolerate sub-pixel alignment jitter on grid lines.
      let minDiff = Infinity;
      let bestBr = cr;
      let bestBg = cg;
      let bestBb = cb;
      for (let dy = -1; dy <= 1; dy++) {
        const bRow = (bvCenter + dy) * baseWidth;
        for (let dx = -1; dx <= 1; dx++) {
          const bp = (bRow + buCenter + dx) * 4;
          const br = Math.min(255, baseRgba[bp] * gain);
          const bg = Math.min(255, baseRgba[bp + 1] * gain);
          const bb = Math.min(255, baseRgba[bp + 2] * gain);
          const d = Math.abs(cr - br) + Math.abs(cg - bg) + Math.abs(cb - bb);
          if (d < minDiff) {
            minDiff = d;
            bestBr = br;
            bestBg = bg;
            bestBb = bb;
          }
        }
      }
      if (minDiff > 82) {
        const sumC = cr + cg + cb + 24;
        const sumB = bestBr + bestBg + bestBb + 24;
        const chromaDiff =
          Math.abs(cr / sumC - bestBr / sumB) +
          Math.abs(cg / sumC - bestBg / sumB) +
          Math.abs(cb / sumC - bestBb / sumB);
        if (chromaDiff >= 0.042 || minDiff > 135) {
          mask[row + x] = 1;
        }
      }
    }
  }

  return morphOpenClose3x3(mask, width, height);
}

function buildGroundToCameraMatrix3x3(pose: BoardCameraPose, K: CameraIntrinsics): number[] {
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
}

function invertMatrix3x3(m: number[]): number[] | null {
  const a = m[0], b = m[1], c = m[2];
  const d = m[3], e = m[4], f = m[5];
  const g = m[6], h = m[7], i = m[8];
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
  return [A * invDet, D * invDet, G * invDet, B * invDet, E * invDet, H * invDet, C * invDet, F * invDet, I * invDet];
}

function computeGroundHomography3x3(
  srcPose: BoardCameraPose,
  srcK: CameraIntrinsics,
  dstPose: BoardCameraPose,
  dstK: CameraIntrinsics,
): number[] | null {
  const mSrc = buildGroundToCameraMatrix3x3(srcPose, srcK);
  const invSrc = invertMatrix3x3(mSrc);
  if (!invSrc) return null;
  const mDst = buildGroundToCameraMatrix3x3(dstPose, dstK);
  const out = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        mDst[r * 3] * invSrc[c] +
        mDst[r * 3 + 1] * invSrc[3 + c] +
        mDst[r * 3 + 2] * invSrc[6 + c];
    }
  }
  return out;
}

function morphOpenClose3x3(mask: Uint8Array, w: number, h: number): Uint8Array {
  // Single 3x3 majority filter removes thin 1-px white cutting-mat grid lines while preserving mini silhouettes.
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      let sum =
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

/**
 * End-to-end localization runner executed identically on either:
 *   - Local Phone WebGPU/CPU, OR
 *   - Remote Desktop Compute Peer (via P2P WebRTC RPC).
 */
export async function executeLocalizationJob(
  req: LocalizationRequest,
  matcher: DinoV2Matcher,
  computeBackend: LocalizationResult['computeBackend'],
  onProgress?: (msg: string) => void,
): Promise<LocalizationResult> {
  const t0 = performance.now();
  const preset = getBoardPreset(req.boardPresetId);

  onProgress?.(`Decoding ${req.sweepFrames.length} calibrated sweep frames...`);
  const decodedSweeps: BinaryMaskFrame[] = [];
  let fgSum = 0;

  // Decode baseline frames if provided.
  const baselineImages = await Promise.all(
    req.baselineFrames.map(async (bf) => ({
      pose: bf.pose,
      intrinsics: bf.intrinsics,
      width: bf.width,
      height: bf.height,
      camCenter: getCameraCenterInBoard(bf.pose),
      img: await decodeDataUrlToRgba(bf.jpegDataUrl, bf.width, bf.height),
    })),
  );

  let baselineMatchedFrames = 0;
  for (const sf of req.sweepFrames) {
    const rgba = await decodeDataUrlToRgba(sf.jpegDataUrl, sf.width, sf.height);
    const camC = getCameraCenterInBoard(sf.pose);

    // Pick closest calibrated baseline view within 0.45 m.
    let bestBase: (typeof baselineImages)[number] | null = null;
    let bestDist = 0.45;
    for (const b of baselineImages) {
      const d = Math.hypot(
        camC[0] - b.camCenter[0],
        camC[1] - b.camCenter[1],
        camC[2] - b.camCenter[2],
      );
      if (d < bestDist) {
        bestDist = d;
        bestBase = b;
      }
    }

    let mask: Uint8Array;
    if (bestBase && bestDist < 0.035 && bestBase.img.length === rgba.length) {
      mask = computeForegroundMaskFromRgba(rgba, sf.width, sf.height, bestBase.img);
      baselineMatchedFrames++;
    } else if (bestBase) {
      const warpedMask = computeForegroundMaskViaGroundHomography(
        rgba,
        sf.pose,
        sf.intrinsics,
        sf.width,
        sf.height,
        bestBase.img,
        bestBase.pose,
        bestBase.intrinsics,
        bestBase.width,
        bestBase.height,
      );
      if (warpedMask) {
        mask = warpedMask;
        baselineMatchedFrames++;
      } else {
        mask = computeForegroundMaskFromRgba(rgba, sf.width, sf.height, null);
      }
    } else {
      mask = computeForegroundMaskFromRgba(rgba, sf.width, sf.height, null);
    }

    // Remove projected AprilTags + white border paper from foreground mask before 3D carving.
    clearTagQuadsFromMask(mask, sf.width, sf.height, sf.pose, sf.intrinsics, preset.tags);

    let count = 0;
    for (let i = 0; i < mask.length; i++) count += mask[i];
    fgSum += count;

    decodedSweeps.push({
      width: sf.width,
      height: sf.height,
      mask,
      intrinsics: sf.intrinsics,
      pose: sf.pose,
      rgba,
    });
  }

  onProgress?.('Running multi-view support-plane space carving...');
  const isDesk = preset.id === 'desk-test-letter' || preset.id === 'desk-test-1tag-slam';
  const searchBoundsM = computeSweepVisibleFloorBounds(decodedSweeps, preset);
  const searchAreaM2 = Math.max(0.01, (searchBoundsM[1] - searchBoundsM[0]) * (searchBoundsM[3] - searchBoundsM[2]));
  const adaptiveCellSizeM = Math.max(isDesk ? 0.004 : 0.005, Math.sqrt(searchAreaM2 / 40_000));
  const camSpreadM = computeCameraSpreadM(decodedSweeps);
  const detected = localizeMinisFromMasks(decodedSweeps, req.supportPlanes, {
    cellSizeM: adaptiveCellSizeM,
    boundsM: searchBoundsM,
  });
  const clusterSummary = detected.slice(0, 8).map((d) => ({
    xM: Math.round(d.xM * 1000) / 1000,
    yM: Math.round(d.yM * 1000) / 1000,
    zM: Math.round(d.zM * 1000) / 1000,
    diameterM: Math.round(d.estimatedDiameterM * 1000) / 1000,
    heightM: Math.round(d.estimatedHeightM * 1000) / 1000,
    occ: Math.round(d.occupancyScore * 100) / 100,
  }));

  if (req.existingUnits !== undefined) {
    if (req.existingUnits.length === 0 || detected.length === 0) {
      return {
        jobId: req.jobId,
        siteId: req.siteId,
        units: req.existingUnits.map((u) => ({ ...u })),
        computeBackend,
        elapsedMs: Math.round(performance.now() - t0),
        diagnostics: {
          framesUsed: decodedSweeps.length,
          foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
          clustersFound: detected.length,
          matchedUnits: 0,
          dinov2Used: false,
          searchBoundsM,
          baselineMatchedFrames,
          camSpreadM: Math.round(camSpreadM * 1000) / 1000,
          clusters: clusterSummary,
        },
      };
    }

    let dinov2Used = false;
    const assetById = new Map(req.candidateAssets.map((a) => [a.id, a]));
    const hasUnitTemplates = req.existingUnits.some((u) => (assetById.get(u.assetId)?.templates?.length ?? 0) > 0);
    if (req.useDinov2 && hasUnitTemplates) {
      try {
        await matcher.ensureLoaded(onProgress);
        dinov2Used = true;
      } catch {
        dinov2Used = false;
      }
    }

    const detObs: Array<{ cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[] | null> = [];
    if (dinov2Used) {
      for (let j = 0; j < detected.length; j++) {
        const crops = extractBestMiniCrops(decodedSweeps, detected[j], 2);
        const obs: { cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[] = [];
        for (const crop of crops) {
          const embedding = await matcher.embedCanvas(crop.canvas);
          obs.push({
            cameraAzimuthRad: crop.cameraAzimuthRad,
            cameraElevationDeg: crop.cameraElevationDeg,
            embedding,
          });
        }
        detObs.push(obs);
      }
    }

    const { units, matchedCount } = relocatePlacedUnits(
      req.existingUnits,
      detected,
      assetById,
      dinov2Used ? { matcher, detObs } : undefined,
      [0, preset.matWidthM, 0, preset.matDepthM],
      req.selectedUnitIds,
    );

    return {
      jobId: req.jobId,
      siteId: req.siteId,
      units,
      computeBackend,
      elapsedMs: Math.round(performance.now() - t0),
      diagnostics: {
        framesUsed: decodedSweeps.length,
        foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
        clustersFound: detected.length,
        matchedUnits: matchedCount,
        dinov2Used,
        searchBoundsM,
        baselineMatchedFrames,
        camSpreadM: Math.round(camSpreadM * 1000) / 1000,
        clusters: clusterSummary,
      },
    };
  }

  let dinov2Used = false;
  if (req.useDinov2 && detected.length > 0 && req.candidateAssets.some((a) => (a.templates?.length ?? 0) > 0)) {
    try {
      await matcher.ensureLoaded(onProgress);
      dinov2Used = true;
    } catch {
      dinov2Used = false;
    }
  }

  const units: PlacedUnit[] = [];
  for (let i = 0; i < detected.length; i++) {
    const det = detected[i];
    let matchedAsset: UnitAssetMeta | undefined;
    let yawRad = 0;
    let confidence = det.occupancyScore;

    if (dinov2Used && req.candidateAssets.length > 0) {
      const crops = extractBestMiniCrops(decodedSweeps, det, 2);
      const obs: { cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[] = [];
      for (const crop of crops) {
        const embedding = await matcher.embedCanvas(crop.canvas);
        obs.push({
          cameraAzimuthRad: crop.cameraAzimuthRad,
          cameraElevationDeg: crop.cameraElevationDeg,
          embedding,
        });
      }
      const match = matcher.matchMultiViewCrops(obs, req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
      if (match) {
        matchedAsset = match.asset;
        yawRad = match.yawRad;
        confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * match.confidence);
      }
    }

    if (!matchedAsset) {
      matchedAsset = matchAssetByGeometry(req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
    }

    const baseId = matchedAsset?.baseId ?? `circle-r${Math.max(5, Math.round(det.estimatedDiameterM * 500))}`;
    units.push({
      id: `${req.siteId}-scan-${Date.now()}-${i}`,
      siteId: req.siteId,
      assetId: matchedAsset?.id ?? 'generic-mini',
      label: matchedAsset?.name ?? `Detected Unit ${i + 1}`,
      xM: det.xM,
      yM: det.yM,
      zM: det.zM,
      yawRad,
      baseId,
      baseRotationDeg: matchedAsset?.baseRotationDeg ?? 0,
      heightM: matchedAsset?.heightM ?? det.estimatedHeightM,
      footprintWidthM: matchedAsset?.footprintWidthM ?? det.estimatedDiameterM,
      footprintDepthM: matchedAsset?.footprintDepthM ?? det.estimatedDiameterM,
      colorHex: matchedAsset?.colorHex ?? '#3b82f6',
      silhouette: matchedAsset?.silhouette ?? 'marine',
      glbHash: matchedAsset?.glbHash,
      confidence,
    });
  }

  return {
    jobId: req.jobId,
    siteId: req.siteId,
    units,
    computeBackend,
    elapsedMs: Math.round(performance.now() - t0),
    diagnostics: {
      framesUsed: decodedSweeps.length,
      foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
      clustersFound: detected.length,
      matchedUnits: units.length,
      dinov2Used,
      searchBoundsM,
      baselineMatchedFrames,
    },
  };
}

/**
 * Matches detected 3D physical clusters 1-to-1 onto already-placed board units and returns
 * relocated copies without ever adding new units, removing existing units, or changing assets.
 *
 * When `selectedUnitIds` is non-empty, only those selected units may move; unselected units keep
 * their positions and reserve any physical cluster detected near their expected footprint so
 * stationary minis are not stolen by moved/selected units.
 */
export function relocatePlacedUnits(
  existingUnits: PlacedUnit[],
  detections: DetectedMiniCandidate[],
  assetById: ReadonlyMap<string, UnitAssetMeta>,
  visual?: {
    matcher: DinoV2Matcher;
    detObs: ({ cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[] | null)[];
  },
  boardBoundsM?: [number, number, number, number],
  selectedUnitIds?: string[],
): { units: PlacedUnit[]; matchedCount: number } {
  const out = existingUnits.map((u) => ({ ...u }));
  if (out.length === 0 || detections.length === 0) {
    return { units: out, matchedCount: 0 };
  }

  const targetFilter = selectedUnitIds && selectedUnitIds.length > 0 ? new Set(selectedUnitIds) : null;
  const usedUnits = new Set<number>();
  const usedDets = new Set<number>();

  // Reserve clusters near unselected units first so they act as stationary physical anchors.
  if (targetFilter) {
    for (let ui = 0; ui < out.length; ui++) {
      if (targetFilter.has(out[ui].id)) continue;
      usedUnits.add(ui);
      const u = out[ui];
      const footprint = getEffectiveFootprintM(u);
      const claimRadiusM = Math.max(0.055, footprint.nominalDiamM * 0.75 + 0.03);
      let bestDi = -1;
      let bestDist = Infinity;
      for (let di = 0; di < detections.length; di++) {
        if (usedDets.has(di)) continue;
        const det = detections[di];
        if (Math.abs(det.zM - u.zM) > 0.04) continue;
        const d = Math.hypot(det.xM - u.xM, det.yM - u.yM);
        if (d <= claimRadiusM && d < bestDist) {
          bestDist = d;
          bestDi = di;
        }
      }
      if (bestDi >= 0) {
        usedDets.add(bestDi);
      }
    }
  }

  const pairs: Array<{
    unitIdx: number;
    detIdx: number;
    score: number;
    colorScore: number;
    yawRad?: number;
    confidence: number;
  }> = [];
  for (let ui = 0; ui < out.length; ui++) {
    if (usedUnits.has(ui)) continue;
    const unit = out[ui];
    const footprint = getEffectiveFootprintM(unit);
    const asset = assetById.get(unit.assetId);
    const modelColorSig = asset?.colorSignature ?? unit.colorSignature;

    for (let di = 0; di < detections.length; di++) {
      if (usedDets.has(di)) continue;
      const det = detections[di];
      const sizeErr =
        Math.abs(footprint.nominalDiamM - det.estimatedDiameterM) * 1.8 +
        Math.abs(unit.heightM - det.estimatedHeightM) * 1.2;
      let score = det.occupancyScore * 1.2 - sizeErr;

      // Prefer relocating user's scanned/uploaded custom GLB models cleanly ahead of generic defaults.
      if (unit.silhouette === 'custom-glb' || unit.glbHash) {
        score += 0.14;
      }

      if (boardBoundsM) {
        const insideBoard =
          det.xM >= boardBoundsM[0] &&
          det.xM <= boardBoundsM[1] &&
          det.yM >= boardBoundsM[2] &&
          det.yM <= boardBoundsM[3];
        if (!insideBoard) score -= 0.45;
      }

      const dist = Math.hypot(unit.xM - det.xM, unit.yM - det.yM);
      if (dist < 0.25) {
        score += (0.25 - dist) * 0.4;
      }

      let colorScore = 0;
      if (modelColorSig && det.colorSignature) {
        colorScore = compareColorSignatures(modelColorSig, det.colorSignature);
        score += colorScore;
      }

      let yawRad: number | undefined;
      let confidence = det.occupancyScore;
      const obs = visual?.detObs[di];
      if (visual && obs && asset?.templates?.length) {
        const match = visual.matcher.matchMultiViewCrops(obs, [asset], det.estimatedDiameterM, det.estimatedHeightM);
        if (match) {
          yawRad = match.yawRad;
          score += (match.confidence - 0.5) * 1.2;
          confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * match.confidence);
        }
      }

      pairs.push({ unitIdx: ui, detIdx: di, score, colorScore, yawRad, confidence });
    }
  }

  pairs.sort((a, b) => b.score - a.score);
  let matchedCount = 0;

  for (const pair of pairs) {
    if (usedUnits.has(pair.unitIdx) || usedDets.has(pair.detIdx)) continue;
    // Refuse severely mismatched achromatic noise (e.g., flat paper/furniture shadows) when genuine color fails.
    if (pair.score < 0.1 && pair.colorScore < -0.25) continue;
    usedUnits.add(pair.unitIdx);
    usedDets.add(pair.detIdx);

    const det = detections[pair.detIdx];
    const target = out[pair.unitIdx];
    target.xM = det.xM;
    target.yM = det.yM;
    target.zM = det.zM;
    if (pair.yawRad !== undefined) {
      target.yawRad = pair.yawRad;
    }
    target.confidence = pair.confidence;
    matchedCount++;
  }

  return { units: out, matchedCount };
}

function compareColorSignatures(a: ColorSignature, b: ColorSignature): number {
  const cos = (x: [number, number, number], y: [number, number, number]) => {
    const nx = Math.hypot(x[0], x[1], x[2]);
    const ny = Math.hypot(y[0], y[1], y[2]);
    if (nx < 1e-4 || ny < 1e-4) return 0;
    return (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / (nx * ny);
  };

  let score = 0;
  // Compare dominant saturated paint accents when model is chromatic (e.g., orange/blue/red miniatures).
  if (a.saturatedFrac > 0.08) {
    if (b.saturatedFrac < 0.025) {
      // Painted mini vs flat black/grey paper or shadow: strong mismatch penalty.
      score -= 0.65;
    } else if (a.accentRgb && b.accentRgb) {
      const accentSim = cos(a.accentRgb, b.accentRgb);
      // Compare chromatic ratio deviations (hue invariance across room exposure).
      const aRg = a.accentRgb[0] - a.accentRgb[1];
      const aRb = a.accentRgb[0] - a.accentRgb[2];
      const bRg = b.accentRgb[0] - b.accentRgb[1];
      const bRb = b.accentRgb[0] - b.accentRgb[2];
      const hueDiff = Math.abs(aRg - bRg) + Math.abs(aRb - bRb);
      score += (accentSim - 0.85) * 2.5 + (0.28 - hueDiff) * 0.9;
    }
  }

  const meanSim = cos(a.meanRgb, b.meanRgb);
  const lumA = (a.meanRgb[0] + a.meanRgb[1] + a.meanRgb[2]) / 3;
  const lumB = (b.meanRgb[0] + b.meanRgb[1] + b.meanRgb[2]) / 3;
  score += (meanSim - 0.88) * 1.2 - Math.abs(lumA - lumB) * 0.35;
  return Math.max(-0.9, Math.min(0.95, score));
}

function matchAssetByGeometry(
  assets: UnitAssetMeta[],
  diamM: number,
  heightM: number,
): UnitAssetMeta | undefined {
  let best: UnitAssetMeta | undefined;
  let bestErr = Infinity;
  for (const a of assets) {
    const footprint = getEffectiveFootprintM(a);
    let err = Math.abs(footprint.nominalDiamM - diamM) * 2 + Math.abs(a.heightM - heightM);
    // Slightly prefer user-uploaded / scanned custom GLB models over generic built-in templates when sizes match closely.
    if (a.silhouette === 'custom-glb' || a.glbHash) {
      err -= 0.012;
    }
    if (err < bestErr) {
      bestErr = err;
      best = a;
    }
  }
  return best;
}

function extractBestMiniCrops(
  frames: BinaryMaskFrame[],
  det: DetectedMiniCandidate,
  maxCrops: number,
): { canvas: HTMLCanvasElement; cameraAzimuthRad: number; cameraElevationDeg: number }[] {
  const results: { canvas: HTMLCanvasElement; cameraAzimuthRad: number; cameraElevationDeg: number; area: number }[] = [];

  for (const f of frames) {
    if (!f.rgba) continue;
    const r = det.estimatedDiameterM * 0.65;
    const corners: [number, number, number][] = [
      [det.xM - r, det.yM - r, det.zM],
      [det.xM + r, det.yM + r, det.zM],
      [det.xM - r, det.yM + r, det.zM + det.estimatedHeightM],
      [det.xM + r, det.yM - r, det.zM + det.estimatedHeightM],
    ];
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const c of corners) {
      const p = projectBoardPoint(f.pose, f.intrinsics, c);
      if (p.zCam <= 0.05) continue;
      minU = Math.min(minU, p.u);
      maxU = Math.max(maxU, p.u);
      minV = Math.min(minV, p.v);
      maxV = Math.max(maxV, p.v);
    }
    const pad = 6;
    const x0 = Math.max(0, Math.floor(minU - pad));
    const y0 = Math.max(0, Math.floor(minV - pad));
    const x1 = Math.min(f.width, Math.ceil(maxU + pad));
    const y1 = Math.min(f.height, Math.ceil(maxV + pad));
    const cw = x1 - x0;
    const ch = y1 - y0;
    if (cw < 16 || ch < 16) continue;

    const src = document.createElement('canvas');
    src.width = f.width;
    src.height = f.height;
    const sctx = src.getContext('2d');
    if (!sctx) continue;
    sctx.putImageData(new ImageData(new Uint8ClampedArray(f.rgba), f.width, f.height), 0, 0);

    const crop = document.createElement('canvas');
    crop.width = 160;
    crop.height = 160;
    const cctx = crop.getContext('2d');
    if (!cctx) continue;
    cctx.drawImage(src, x0, y0, cw, ch, 0, 0, 160, 160);

    const cam = getCameraCenterInBoard(f.pose);
    const dx = cam[0] - det.xM;
    const dy = cam[1] - det.yM;
    const dz = cam[2] - det.zM;
    const horiz = Math.hypot(dx, dy);
    results.push({
      canvas: crop,
      cameraAzimuthRad: Math.atan2(dy, dx),
      cameraElevationDeg: (Math.atan2(dz, horiz) * 180) / Math.PI,
      area: cw * ch,
    });
  }

  return results
    .sort((a, b) => b.area - a.area)
    .slice(0, maxCrops)
    .map(({ canvas, cameraAzimuthRad, cameraElevationDeg }) => ({
      canvas,
      cameraAzimuthRad,
      cameraElevationDeg,
    }));
}

async function decodeDataUrlToRgba(
  dataUrl: string,
  width: number,
  height: number,
): Promise<Uint8ClampedArray> {
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to decode sweep frame image.'));
    img.src = dataUrl;
  });
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable');
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}
